//! Qwen2.5 KV-cache decode on a Tenstorrent device from Rust: prefill the prompt once, then
//! generate one token per step with paged_update_cache + scaled_dot_product_attention_decode.
//! Checked against candle-transformers qwen2 on CPU with the same checkpoint.
//! Usage: qwen2_decode <model_dir> <prompt_ids_comma_separated> [new_tokens]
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
        let (h, nh, nkv, nl) = (
            us("hidden_size"),
            us("num_attention_heads"),
            us("num_key_value_heads"),
            us("num_hidden_layers"),
        );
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

    /// cos/sin for one absolute position, shaped like the single-token q/k ([1, 1, heads, dh]).
    fn rope_at(&self, pos: usize, heads: usize) -> Result<(Tensor, Tensor)> {
        let (dh, half) = (self.dh, self.dh / 2);
        let mut cos = vec![0f32; heads * dh];
        let mut sin = vec![0f32; heads * dh];
        for hh in 0..heads {
            for i in 0..dh {
                let inv = 1.0 / self.theta.powf((2 * (i % half)) as f64 / dh as f64);
                let a = pos as f64 * inv;
                cos[hh * dh + i] = a.cos() as f32;
                sin[hh * dh + i] = a.sin() as f32;
            }
        }
        Ok((
            Tensor::from_f32(&self.dev, &cos, &[1, 1, heads, dh], DType::BF16, Layout::Tile)?,
            Tensor::from_f32(&self.dev, &sin, &[1, 1, heads, dh], DType::BF16, Layout::Tile)?,
        ))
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

    /// Prefill: final normed hidden states [1, S, H] plus post-rope K and V per layer, copied to
    /// the host to seed the decode caches. S is padded to a multiple of 32.
    fn prefill(&self, ids: &[u32]) -> Result<(Tensor, Vec<(Vec<f32>, Vec<f32>)>, usize)> {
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
        let mut kv_out = Vec::new();
        for l in &self.layers {
            let xn = x.rms_norm(Some(&l.ln1), self.eps)?;
            let proj = |li: &Lin, act: Option<Unary>| xn.linear(&li.w, li.b.as_ref(), true, act);
            let q = proj(&l.q, None)?.reshape(&[1, si, nh, dh])?.permute(&[0, 2, 1, 3])?;
            let k = proj(&l.k, None)?.reshape(&[1, si, nkv, dh])?.permute(&[0, 2, 1, 3])?;
            let v = proj(&l.v, None)?.reshape(&[1, si, nkv, dh])?.permute(&[0, 2, 1, 3])?;
            let q = q.mul(&cq)?.add(&q.matmul(&self.rot)?.mul(&sq)?)?;
            let k = k.mul(&ck)?.add(&k.matmul(&self.rot)?.mul(&sk)?)?;
            kv_out.push((k.to_vec_f32()?, v.to_vec_f32()?));
            let a = Tensor::sdpa(&q, &k, &v, None, true, scale)?;
            let a = a.permute(&[0, 2, 1, 3])?.reshape(&[1, si, h])?;
            x = a.linear(&l.o.w, None, true, None)?.add(&x)?;
            let xn = x.rms_norm(Some(&l.ln2), self.eps)?;
            let g = xn.linear(&l.gate.w, None, true, Some(Unary::Silu))?;
            let u = xn.linear(&l.up.w, None, true, None)?;
            x = g.mul(&u)?.linear(&l.down.w, None, true, None)?.add(&x)?;
        }
        Ok((x.rms_norm(Some(&self.norm), self.eps)?, kv_out, s))
    }

    /// Build the per-layer decode caches [1, nkv, max_seq, dh] on device from the prefill K/V.
    fn make_caches(
        &self,
        kv: &[(Vec<f32>, Vec<f32>)],
        n_real: usize,
        max_seq: usize,
    ) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
        let (nkv, dh) = (self.nkv, self.dh);
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for (kh, vh) in kv {
            let s = kh.len() / (nkv * dh);
            let mut kc = vec![0f32; nkv * max_seq * dh];
            let mut vc = vec![0f32; nkv * max_seq * dh];
            for hh in 0..nkv {
                for p in 0..n_real {
                    for d in 0..dh {
                        kc[(hh * max_seq + p) * dh + d] = kh[(hh * s + p) * dh + d];
                        vc[(hh * max_seq + p) * dh + d] = vh[(hh * s + p) * dh + d];
                    }
                }
            }
            ks.push(Tensor::from_f32(&self.dev, &kc, &[1, nkv, max_seq, dh], DType::BF16, Layout::Tile)?);
            vs.push(Tensor::from_f32(&self.dev, &vc, &[1, nkv, max_seq, dh], DType::BF16, Layout::Tile)?);
        }
        Ok((ks, vs))
    }

    fn logits_last(&self, x: &Tensor, n: usize) -> Result<Vec<f32>> {
        let last = x.slice(&[0, n as i32 - 1, 0], &[1, n as i32, self.h as i32])?;
        Ok(last.matmul_t(&self.embed_tile, false, true)?.to_vec_f32()?)
    }

    /// Logits at every position [S, V] from a full (no cache) forward, used to cross-check decode.
    fn all_logits(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let (x, _kv, _s) = self.prefill(ids)?;
        let n = ids.len() as i32;
        let x = x.slice(&[0, 0, 0], &[1, n, self.h as i32])?;
        Ok(x.matmul_t(&self.embed_tile, false, true)?.to_vec_f32()?)
    }

    /// One decode step: embed `token`, append K/V at cache row `pos`, attend over 0..=pos.
    fn decode_step(
        &self,
        token: u32,
        pos: usize,
        k_cache: &mut [Tensor],
        v_cache: &mut [Tensor],
    ) -> Result<Vec<f32>> {
        let tids = Tensor::from_u32(&self.dev, &[token], &[1, 1], Layout::RowMajor)?;
        let (cos, sin) = self.rope_at(pos, self.nh)?;
        let (ck, sk) = self.rope_at(pos, self.nkv)?;
        let scale = 1.0 / (self.dh as f32).sqrt();
        let (h, nh, nkv, dh) = (self.h as i32, self.nh as i32, self.nkv as i32, self.dh as i32);
        let mut x = Tensor::embedding(&tids, &self.embed_rm, Layout::Tile)?;
        for (li, l) in self.layers.iter().enumerate() {
            let xn = x.rms_norm(Some(&l.ln1), self.eps)?;
            let q = xn.linear(&l.q.w, l.q.b.as_ref(), true, None)?.reshape(&[1, 1, nh, dh])?;
            let k = xn.linear(&l.k.w, l.k.b.as_ref(), true, None)?.reshape(&[1, 1, nkv, dh])?;
            let v = xn.linear(&l.v.w, l.v.b.as_ref(), true, None)?.reshape(&[1, 1, nkv, dh])?;
            let q = q.mul(&cos)?.add(&q.matmul(&self.rot)?.mul(&sin)?)?;
            let k = k.mul(&ck)?.add(&k.matmul(&self.rot)?.mul(&sk)?)?;
            let ks = k.height_shard(1)?;
            let vs = v.height_shard(1)?;
            k_cache[li].paged_update_cache(&ks, &[pos as u32], None)?;
            v_cache[li].paged_update_cache(&vs, &[pos as u32], None)?;
            let a = Tensor::sdpa_decode(&q, &k_cache[li], &v_cache[li], &[pos as u32], Some(scale))?;
            let a = a.slice(&[0, 0, 0, 0], &[1, 1, nh, dh])?.reshape(&[1, 1, h])?;
            x = a.linear(&l.o.w, None, true, None)?.add(&x)?;
            let xn = x.rms_norm(Some(&l.ln2), self.eps)?;
            let g = xn.linear(&l.gate.w, None, true, Some(Unary::Silu))?;
            let u = xn.linear(&l.up.w, None, true, None)?;
            x = g.mul(&u)?.linear(&l.down.w, None, true, None)?.add(&x)?;
        }
        let xn = x.rms_norm(Some(&self.norm), self.eps)?;
        Ok(xn.matmul_t(&self.embed_tile, false, true)?.to_vec_f32()?)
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
    let dir = a.get(1).ok_or_else(|| anyhow!("usage: qwen2_decode <model_dir> <ids> [n]"))?;
    let prompt: Vec<u32> = a[2].split(',').map(|x| x.trim().parse().unwrap()).collect();
    let n_new: usize = a.get(3).map(|x| x.parse().unwrap()).unwrap_or(16);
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

    // Tenstorrent: prefill, seed caches, then decode one token at a time
    let dev = Device::open(0)?;
    let t = Instant::now();
    let tt = TtQwen2::load(&w, &cfg_v, &dev)?;
    dev.synchronize();
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let (x, kv, _s) = tt.prefill(&prompt)?;
    dev.synchronize();
    let prefill_ms = t.elapsed().as_secs_f64() * 1e3;
    let logits0 = tt.logits_last(&x, prompt.len())?;
    let max_seq = (prompt.len() + n_new + 31) / 32 * 32;
    let (mut kc, mut vc) = tt.make_caches(&kv, prompt.len(), max_seq)?;
    let mut tt_ids = prompt.clone();
    tt_ids.push(argmax(&logits0));
    let mut step_ms = Vec::new();
    for i in 0..n_new - 1 {
        let pos = prompt.len() + i;
        let token = *tt_ids.last().unwrap();
        let t = Instant::now();
        let lg = tt.decode_step(token, pos, &mut kc, &mut vc)?;
        step_ms.push(t.elapsed().as_secs_f64() * 1e3);
        tt_ids.push(argmax(&lg));
    }
    let same = tt_ids.iter().zip(ref_ids.iter()).take_while(|(x, y)| x == y).count() - prompt.len();

    // Teacher-forced decode on the CPU sequence: isolates the decode path from prefill divergence
    let (mut kc2, mut vc2) = tt.make_caches(&kv, prompt.len(), max_seq)?;
    let mut agree = 0;
    let mut total = 0;
    let mut tf_ms = Vec::new();
    let mut tf_argmax = Vec::new();
    for i in 0..n_new - 1 {
        let pos = prompt.len() + i;
        let t = Instant::now();
        let lg = tt.decode_step(ref_ids[pos], pos, &mut kc2, &mut vc2)?;
        tf_ms.push(t.elapsed().as_secs_f64() * 1e3);
        total += 1;
        let am = argmax(&lg);
        tf_argmax.push(am);
        if am == ref_ids[pos + 1] {
            agree += 1;
        }
    }

    // Sibling check: the same logits from a full no-cache forward at each decode position
    let full_ids = &ref_ids[..ref_ids.len() - 1];
    let lg_full = tt.all_logits(full_ids)?;
    let vsz = lg_full.len() / full_ids.len();
    let mut fagree = 0;
    for (i, &am) in tf_argmax.iter().enumerate() {
        let p = prompt.len() + i;
        if argmax(&lg_full[p * vsz..(p + 1) * vsz]) == am {
            fagree += 1;
        }
    }
    let warm: Vec<f64> = if step_ms.len() > 2 { step_ms.iter().skip(2).cloned().collect() } else { step_ms.clone() };
    let mean_ms = if warm.is_empty() { 0.0 } else { warm.iter().sum::<f64>() / warm.len() as f64 };
    let tf_warm: Vec<f64> = if tf_ms.len() > 2 { tf_ms.iter().skip(2).cloned().collect() } else { tf_ms.clone() };
    let tf_mean = if tf_warm.is_empty() { 0.0 } else { tf_warm.iter().sum::<f64>() / tf_warm.len() as f64 };
    println!(
        "RES qwen2_decode prompt_len {} new {} greedy_match {}/{} teacher_forced_top1 {}/{} cache_vs_full {}/{} {}",
        prompt.len(),
        n_new,
        same,
        n_new,
        agree,
        total,
        fagree,
        tf_argmax.len(),
        if same == n_new { "MATCH" } else { "DIVERGE" }
    );
    println!("RES ids_cpu {}", ref_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    println!("RES ids_tt  {}", tt_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    println!(
        "RES decode_timing load_ms {load_ms:.0} prefill_ms {prefill_ms:.0} first_decode_ms {:.0} decode_ms_warm {mean_ms:.1} decode_tokens_per_s {:.1} teacher_forced_ms_warm {tf_mean:.1} cpu_total_ms {cpu_ms:.0}",
        step_ms.first().copied().unwrap_or(0.0),
        if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 }
    );
    Ok(())
}
