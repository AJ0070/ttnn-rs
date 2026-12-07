//! Qwen2.5 text generation on a Tenstorrent device from Rust, checked token by token against
//! candle-transformers' qwen2::Model on CPU with the same checkpoint.
//! Usage: qwen2 <model_dir> <prompt_ids_comma_separated> [new_tokens]
//! The device path has no KV cache yet: every step re-runs the full (causal) sequence.
use anyhow::{anyhow, Result};
use candle_core::{DType as CD, Device as CDev, Tensor as CT};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen2::{Config, Model};
use std::collections::HashMap;
use std::time::Instant;
use ttnn::candle_interop::to_tt;
use ttnn::{DType, Device, Layout, Tensor, Unary};

struct Lin {
    w: Tensor,
    b: Option<Tensor>,
}
struct Layer {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    gate: Lin,
    up: Lin,
    down: Lin,
    ln1: Tensor,
    ln2: Tensor,
}
struct TtQwen2 {
    dev: Device,
    embed_rm: Tensor,
    embed_tile: Tensor,
    layers: Vec<Layer>,
    norm: Tensor,
    rot: Tensor,
    h: usize,
    nh: usize,
    nkv: usize,
    dh: usize,
    eps: f32,
    theta: f64,
}

fn get(w: &HashMap<String, CT>, n: &str) -> Result<CT> {
    w.get(n).cloned().ok_or_else(|| anyhow!("missing {n}"))
}

impl TtQwen2 {
    fn load(w: &HashMap<String, CT>, cfg: &serde_json::Value, dev: &Device) -> Result<Self> {
        let us = |k: &str| cfg[k].as_u64().unwrap() as usize;
        let (h, nh, nkv, nl) = (us("hidden_size"), us("num_attention_heads"), us("num_key_value_heads"), us("num_hidden_layers"));
        let dh = h / nh;
        let up = |t: &CT, l: Layout| -> Result<Tensor> { Ok(to_tt(t, dev, DType::BF16, l)?) };
        let lin = |p: &str, bias: bool| -> Result<Lin> {
            Ok(Lin {
                w: up(&get(w, &format!("{p}.weight"))?, Layout::Tile)?,
                b: if bias { Some(up(&get(w, &format!("{p}.bias"))?.unsqueeze(0)?, Layout::Tile)?) } else { None },
            })
        };
        let row = |n: &str| -> Result<Tensor> { up(&get(w, n)?.unsqueeze(0)?, Layout::Tile) };
        let mut layers = Vec::new();
        for l in 0..nl {
            let p = format!("model.layers.{l}");
            layers.push(Layer {
                q: lin(&format!("{p}.self_attn.q_proj"), true)?,
                k: lin(&format!("{p}.self_attn.k_proj"), true)?,
                v: lin(&format!("{p}.self_attn.v_proj"), true)?,
                o: lin(&format!("{p}.self_attn.o_proj"), false)?,
                gate: lin(&format!("{p}.mlp.gate_proj"), false)?,
                up: lin(&format!("{p}.mlp.up_proj"), false)?,
                down: lin(&format!("{p}.mlp.down_proj"), false)?,
                ln1: row(&format!("{p}.input_layernorm.weight"))?,
                ln2: row(&format!("{p}.post_attention_layernorm.weight"))?,
            });
        }
        // rotate_half(x) == x @ R with R[i+d/2, i] = -1, R[i-d/2, i] = 1
        let mut r = vec![0f32; dh * dh];
        for i in 0..dh / 2 {
            r[(i + dh / 2) * dh + i] = -1.0;
            r[i * dh + (i + dh / 2)] = 1.0;
        }
        let embed = get(w, "model.embed_tokens.weight")?;
        Ok(TtQwen2 {
            dev: dev.clone(),
            embed_rm: up(&embed, Layout::RowMajor)?,
            embed_tile: up(&embed, Layout::Tile)?,
            layers,
            norm: row("model.norm.weight")?,
            rot: Tensor::from_f32(dev, &r, &[dh, dh], DType::BF16, Layout::Tile)?,
            h,
            nh,
            nkv,
            dh,
            eps: cfg["rms_norm_eps"].as_f64().unwrap() as f32,
            theta: cfg["rope_theta"].as_f64().unwrap(),
        })
    }

    fn rope_tables(&self, s: usize, heads: usize) -> Result<(Tensor, Tensor)> {
        let (dh, half) = (self.dh, self.dh / 2);
        let mut cos = vec![0f32; heads * s * dh];
        let mut sin = vec![0f32; heads * s * dh];
        for hh in 0..heads {
            for p in 0..s {
                for i in 0..dh {
                    let inv = 1.0 / self.theta.powf((2 * (i % half)) as f64 / dh as f64);
                    let a = p as f64 * inv;
                    cos[(hh * s + p) * dh + i] = a.cos() as f32;
                    sin[(hh * s + p) * dh + i] = a.sin() as f32;
                }
            }
        }
        Ok((
            Tensor::from_f32(&self.dev, &cos, &[1, heads, s, dh], DType::BF16, Layout::Tile)?,
            Tensor::from_f32(&self.dev, &sin, &[1, heads, s, dh], DType::BF16, Layout::Tile)?,
        ))
    }

    /// Returns the final hidden states [1, S, H] (S padded to a multiple of 32).
    fn hidden(&self, ids: &[u32]) -> Result<(Tensor, usize)> {
        let s = (ids.len() + 31) / 32 * 32;
        let mut padded = ids.to_vec();
        padded.resize(s, 0);
        let tids = Tensor::from_u32(&self.dev, &padded, &[1, s], Layout::RowMajor)?;
        let (cq, sq) = self.rope_tables(s, self.nh)?;
        let (ck, sk) = self.rope_tables(s, self.nkv)?;
        let (h, nh, nkv, dh) = (self.h as i32, self.nh as i32, self.nkv as i32, self.dh as i32);
        let si = s as i32;
        let mut x = Tensor::embedding(&tids, &self.embed_rm, Layout::Tile)?;
        let scale = 1.0 / (self.dh as f32).sqrt();
        for l in &self.layers {
            let xn = x.rms_norm(Some(&l.ln1), self.eps)?;
            let proj = |li: &Lin, act: Option<Unary>| xn.linear(&li.w, li.b.as_ref(), true, act);
            let q = proj(&l.q, None)?.reshape(&[1, si, nh, dh])?.permute(&[0, 2, 1, 3])?;
            let k = proj(&l.k, None)?.reshape(&[1, si, nkv, dh])?.permute(&[0, 2, 1, 3])?;
            let v = proj(&l.v, None)?.reshape(&[1, si, nkv, dh])?.permute(&[0, 2, 1, 3])?;
            let q = q.mul(&cq)?.add(&q.matmul(&self.rot)?.mul(&sq)?)?;
            let k = k.mul(&ck)?.add(&k.matmul(&self.rot)?.mul(&sk)?)?;
            let a = Tensor::sdpa(&q, &k, &v, None, true, scale)?;
            let a = a.permute(&[0, 2, 1, 3])?.reshape(&[1, si, h])?;
            x = a.linear(&l.o.w, None, true, None)?.add(&x)?;
            let xn = x.rms_norm(Some(&l.ln2), self.eps)?;
            let g = xn.linear(&l.gate.w, None, true, Some(Unary::Silu))?;
            let u = xn.linear(&l.up.w, None, true, None)?;
            x = g.mul(&u)?.linear(&l.down.w, None, true, None)?.add(&x)?;
        }
        Ok((x.rms_norm(Some(&self.norm), self.eps)?, s))
    }

    fn next_token(&self, ids: &[u32]) -> Result<(u32, Vec<f32>)> {
        let (x, _) = self.hidden(ids)?;
        let n = ids.len() as i32;
        let last = x.slice(&[0, n - 1, 0], &[1, n, self.h as i32])?;
        let logits = last.matmul_t(&self.embed_tile, false, true)?.to_vec_f32()?;
        Ok((argmax(&logits), logits))
    }

    /// Teacher-forced logits at every position [S, V] (unpadded rows only).
    fn all_logits(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let (x, _) = self.hidden(ids)?;
        let n = ids.len() as i32;
        let x = x.slice(&[0, 0, 0], &[1, n, self.h as i32])?;
        Ok(x.matmul_t(&self.embed_tile, false, true)?.to_vec_f32()?)
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = a.get(1).ok_or_else(|| anyhow!("usage: qwen2 <model_dir> <ids> [n]"))?;
    let prompt: Vec<u32> = a[2].split(',').map(|x| x.trim().parse().unwrap()).collect();
    let n_new: usize = a.get(3).map(|x| x.parse().unwrap()).unwrap_or(24);
    let cfg_s = std::fs::read_to_string(format!("{dir}/config.json"))?;
    let cfg_v: serde_json::Value = serde_json::from_str(&cfg_s)?;
    let cfg: Config = serde_json::from_str(&cfg_s)?;
    let cpu = CDev::Cpu;
    let mut w = candle_core::safetensors::load(format!("{dir}/model.safetensors"), &cpu)?;
    for v in w.values_mut() {
        *v = v.to_dtype(CD::F32)?;
    }
    if !w.contains_key("lm_head.weight") {
        let e = w["model.embed_tokens.weight"].clone();
        w.insert("lm_head.weight".into(), e); // tied embeddings
    }

    // Candle CPU reference, greedy with its KV cache
    let mut model = Model::new(&cfg, VarBuilder::from_tensors(w.clone(), CD::F32, &cpu))?;
    let t = Instant::now();
    let mut ref_ids = prompt.clone();
    let mut logits = model.forward(&CT::new(prompt.as_slice(), &cpu)?.unsqueeze(0)?, 0)?;
    for _ in 0..n_new {
        let next = logits.flatten_all()?.argmax(0)?.to_scalar::<u32>()?;
        ref_ids.push(next);
        logits = model.forward(&CT::new(&[next], &cpu)?.unsqueeze(0)?, ref_ids.len() - 1)?;
    }
    let cpu_ms = t.elapsed().as_secs_f64() * 1e3;

    // Tenstorrent
    let dev = Device::open(0)?;
    let t = Instant::now();
    let tt = TtQwen2::load(&w, &cfg_v, &dev)?;
    dev.synchronize();
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut tt_ids = prompt.clone();
    let mut step_ms = Vec::new();
    for _ in 0..n_new {
        let t = Instant::now();
        let (next, _) = tt.next_token(&tt_ids)?;
        step_ms.push(t.elapsed().as_secs_f64() * 1e3);
        tt_ids.push(next);
    }
    let same = tt_ids.iter().zip(ref_ids.iter()).take_while(|(x, y)| x == y).count() - prompt.len();

    // Teacher-forced: device logits over the CPU sequence vs CPU per-position argmax
    let full = &ref_ids[..ref_ids.len() - 1];
    let lg = tt.all_logits(full)?;
    let vsz = lg.len() / full.len();
    let mut model2 = Model::new(&cfg, VarBuilder::from_tensors(w.clone(), CD::F32, &cpu))?;
    let mut agree = 0;
    let mut total = 0;
    for p in 0..full.len() {
        // CPU next-token at position p comes from the CPU sequence itself (positions after the prompt)
        if p + 1 >= prompt.len() {
            total += 1;
            if argmax(&lg[p * vsz..(p + 1) * vsz]) == ref_ids[p + 1] {
                agree += 1;
            }
        }
    }
    let _ = &mut model2;
    let warm: Vec<f64> = step_ms.iter().skip(2).cloned().collect();
    let warm_ms = if warm.is_empty() { 0.0 } else { warm.iter().sum::<f64>() / warm.len() as f64 };
    println!("RES qwen2 prompt_len {} new {} greedy_match {}/{} teacher_forced_top1 {}/{} {}", prompt.len(), n_new, same, n_new, agree, total,
        if same == n_new { "MATCH" } else { "DIVERGE" });
    println!("RES ids_cpu {}", ref_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    println!("RES ids_tt  {}", tt_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    println!("RES timing load_ms {load_ms:.0} tt_first_step_ms {:.0} tt_step_ms_warm {warm_ms:.1} cpu_total_ms {cpu_ms:.0} (device path re-runs the full sequence per token, no KV cache)", step_ms[0]);
    Ok(())
}
