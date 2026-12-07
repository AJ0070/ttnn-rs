//! BERT encoder on a Tenstorrent device from Rust, checked against candle-transformers' BertModel
//! on CPU with the SAME weights. Usage: bert [batch] [seq] [layers] [iters]
//! Env: TT_BERT_SDPA=1 uses the fused flash-attention op instead of matmul+softmax+matmul.
//!      BERT_SAFETENSORS=/path/model.safetensors loads real weights instead of Candle's random init.
use anyhow::Result;
use candle_core::{DType as CD, Device as CDev, Tensor as CT};
use candle_nn::{VarBuilder, VarMap};
use candle_transformers::models::bert::{BertModel, Config};
use std::collections::HashMap;
use std::time::Instant;
use ttnn::candle_interop::{ids_to_tt, to_candle, to_tt};
use ttnn::{DType, Device, Layout, Tensor, Unary};

struct Layer {
    q: (Tensor, Tensor),
    k: (Tensor, Tensor),
    v: (Tensor, Tensor),
    o: (Tensor, Tensor),
    ln1: (Tensor, Tensor),
    i: (Tensor, Tensor),
    out: (Tensor, Tensor),
    ln2: (Tensor, Tensor),
}

struct TtBert {
    word: Tensor,
    pos: Tensor,
    typ: Tensor,
    ln: (Tensor, Tensor),
    layers: Vec<Layer>,
    heads: usize,
    hidden: usize,
    eps: f32,
    sdpa: bool,
}

fn get(w: &HashMap<String, CT>, name: &str) -> Result<CT> {
    w.get(name).cloned().ok_or_else(|| anyhow::anyhow!("missing weight {name}"))
}

impl TtBert {
    fn load(w: &HashMap<String, CT>, n_layers: usize, dev: &Device, sdpa: bool) -> Result<Self> {
        let up = |n: &str, layout: Layout| -> Result<Tensor> { Ok(to_tt(&get(w, n)?, dev, DType::BF16, layout)?) };
        // linear: weight [out,in] (torch layout, used with transpose_w), bias as a [1,out] row
        let lin = |p: &str| -> Result<(Tensor, Tensor)> {
            let b = get(w, &format!("{p}.bias"))?.unsqueeze(0)?;
            Ok((up(&format!("{p}.weight"), Layout::Tile)?, to_tt(&b, dev, DType::BF16, Layout::Tile)?))
        };
        let ln = |p: &str| -> Result<(Tensor, Tensor)> {
            let g = get(w, &format!("{p}.weight"))?.unsqueeze(0)?;
            let b = get(w, &format!("{p}.bias"))?.unsqueeze(0)?;
            Ok((to_tt(&g, dev, DType::BF16, Layout::Tile)?, to_tt(&b, dev, DType::BF16, Layout::Tile)?))
        };
        let mut layers = Vec::new();
        for l in 0..n_layers {
            let p = format!("encoder.layer.{l}");
            layers.push(Layer {
                q: lin(&format!("{p}.attention.self.query"))?,
                k: lin(&format!("{p}.attention.self.key"))?,
                v: lin(&format!("{p}.attention.self.value"))?,
                o: lin(&format!("{p}.attention.output.dense"))?,
                ln1: ln(&format!("{p}.attention.output.LayerNorm"))?,
                i: lin(&format!("{p}.intermediate.dense"))?,
                out: lin(&format!("{p}.output.dense"))?,
                ln2: ln(&format!("{p}.output.LayerNorm"))?,
            });
        }
        Ok(TtBert {
            word: up("embeddings.word_embeddings.weight", Layout::RowMajor)?,
            pos: up("embeddings.position_embeddings.weight", Layout::RowMajor)?,
            typ: up("embeddings.token_type_embeddings.weight", Layout::RowMajor)?,
            ln: ln("embeddings.LayerNorm")?,
            layers,
            heads: 12,
            hidden: 768,
            eps: 1e-12,
            sdpa,
        })
    }

    fn forward(&self, ids: &Tensor, pos_ids: &Tensor, type_ids: &Tensor, b: usize, s: usize) -> Result<Tensor> {
        let (h, nh) = (self.hidden as i32, self.heads as i32);
        let dh = h / nh;
        let e = Tensor::embedding(ids, &self.word, Layout::Tile)?
            .add(&Tensor::embedding(pos_ids, &self.pos, Layout::Tile)?)?
            .add(&Tensor::embedding(type_ids, &self.typ, Layout::Tile)?)?;
        let mut x = e.layer_norm(Some(&self.ln.0), Some(&self.ln.1), self.eps)?;
        let scale = 1.0 / (dh as f32).sqrt();
        let (bi, si) = (b as i32, s as i32);
        for l in &self.layers {
            let heads = |t: Tensor| -> Result<Tensor> { Ok(t.reshape(&[bi, si, nh, dh])?.permute(&[0, 2, 1, 3])?) };
            let q = heads(x.linear(&l.q.0, Some(&l.q.1), true, None)?)?;
            let k = heads(x.linear(&l.k.0, Some(&l.k.1), true, None)?)?;
            let v = heads(x.linear(&l.v.0, Some(&l.v.1), true, None)?)?;
            let ctx = if self.sdpa {
                Tensor::sdpa(&q, &k, &v, None, false, scale)?
            } else {
                let scores = q.matmul_t(&k, false, true)?;
                scores.mul_scalar(scale)?.softmax(-1)?.matmul(&v)?
            };
            let ctx = ctx.permute(&[0, 2, 1, 3])?.reshape(&[bi, si, h])?;
            let a = ctx.linear(&l.o.0, Some(&l.o.1), true, None)?.add(&x)?;
            x = a.layer_norm(Some(&l.ln1.0), Some(&l.ln1.1), self.eps)?;
            let i = x.linear(&l.i.0, Some(&l.i.1), true, Some(Unary::Gelu))?;
            let o = i.linear(&l.out.0, Some(&l.out.1), true, None)?.add(&x)?;
            x = o.layer_norm(Some(&l.ln2.0), Some(&l.ln2.1), self.eps)?;
        }
        Ok(x)
    }
}

fn pcc(a: &CT, b: &CT) -> Result<(f64, f32)> {
    let a: Vec<f32> = a.flatten_all()?.to_vec1()?;
    let b: Vec<f32> = b.flatten_all()?.to_vec1()?;
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().map(|&x| x as f64).sum::<f64>() / n, b.iter().map(|&x| x as f64).sum::<f64>() / n);
    let (mut num, mut da, mut db, mut mx) = (0f64, 0f64, 0f64, 0f32);
    for (x, y) in a.iter().zip(b.iter()) {
        let (u, v) = (*x as f64 - ma, *y as f64 - mb);
        num += u * v;
        da += u * u;
        db += v * v;
        mx = mx.max((x - y).abs());
    }
    Ok((num / (da.sqrt() * db.sqrt()), mx))
}

fn main() -> Result<()> {
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let (b, s, n_layers, iters) = (
        *args.first().unwrap_or(&8),
        *args.get(1).unwrap_or(&128),
        *args.get(2).unwrap_or(&12),
        *args.get(3).unwrap_or(&10),
    );
    let sdpa = std::env::var("TT_BERT_SDPA").map(|v| v == "1").unwrap_or(false);
    let cfg_json = match std::env::var("BERT_CONFIG") {
        Ok(p) => {
            let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p)?)?;
            v["num_hidden_layers"] = serde_json::json!(n_layers);
            v.to_string()
        }
        Err(_) => format!(
            r#"{{"vocab_size":30522,"hidden_size":768,"num_hidden_layers":{n_layers},"num_attention_heads":12,
        "intermediate_size":3072,"hidden_act":"gelu","hidden_dropout_prob":0.1,"max_position_embeddings":512,
        "type_vocab_size":2,"initializer_range":0.02,"layer_norm_eps":1e-12,"pad_token_id":0,
        "position_embedding_type":"absolute","use_cache":true,"classifier_dropout":null,"model_type":"bert"}}"#
        ),
    };
    let cfg: Config = serde_json::from_str(&cfg_json)?;
    let cpu = CDev::Cpu;

    // Weights: real safetensors if given, else Candle's own initializers.
    let varmap = VarMap::new();
    let (model, weights): (BertModel, HashMap<String, CT>) = match std::env::var("BERT_SAFETENSORS") {
        Ok(path) => {
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&path], CD::F32, &cpu)? };
            let m = BertModel::load(vb, &cfg)?;
            let st = candle_core::safetensors::load(&path, &cpu)?;
            let st = st.into_iter().map(|(k, v)| (k.trim_start_matches("bert.").to_string(), v.to_dtype(CD::F32).unwrap())).collect();
            (m, st)
        }
        Err(_) => {
            let vb = VarBuilder::from_varmap(&varmap, CD::F32, &cpu);
            let m = BertModel::load(vb, &cfg)?;
            let w = varmap.data().lock().unwrap().iter().map(|(k, v)| (k.clone(), v.as_tensor().clone())).collect();
            (m, w)
        }
    };

    // Inputs: deterministic token ids, two segments.
    let ids: Vec<u32> = (0..b * s).map(|i| ((i * 2654435761usize) % 30000 + 100) as u32).collect();
    let typ: Vec<u32> = (0..b * s).map(|i| if i % s < s / 2 { 0 } else { 1 }).collect();
    let pos: Vec<u32> = (0..b * s).map(|i| (i % s) as u32).collect();
    let ids_c = CT::from_vec(ids, (b, s), &cpu)?;
    let typ_c = CT::from_vec(typ, (b, s), &cpu)?;
    let pos_c = CT::from_vec(pos, (b, s), &cpu)?;

    // Candle CPU reference
    let t = Instant::now();
    let reference = model.forward(&ids_c, &typ_c)?;
    let cpu_first = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    for _ in 0..iters.min(3) {
        let _ = model.forward(&ids_c, &typ_c)?;
    }
    let cpu_ms = t.elapsed().as_secs_f64() * 1e3 / iters.min(3) as f64;

    // Tenstorrent
    let t_open = Instant::now();
    let dev = Device::open(0)?;
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    let t_load = Instant::now();
    let tt = TtBert::load(&weights, n_layers, &dev, sdpa)?;
    let (tids, tpos, ttyp) = (ids_to_tt(&ids_c, &dev)?, ids_to_tt(&pos_c, &dev)?, ids_to_tt(&typ_c, &dev)?);
    dev.synchronize();
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let out = tt.forward(&tids, &tpos, &ttyp, b, s)?;
    dev.synchronize();
    let first_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    for _ in 0..iters {
        let _o = tt.forward(&tids, &tpos, &ttyp, b, s)?;
    }
    dev.synchronize();
    let tt_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let got = to_candle(&out, &cpu)?;
    let (p, mx) = pcc(&got, &reference)?;
    let ok = p > 0.99 && got.dims() == reference.dims();
    println!(
        "RES bert b={b} s={s} layers={n_layers} sdpa={sdpa} weights={} shape {:?} pcc {p:.6} max_abs {mx:.4} {}",
        if std::env::var("BERT_SAFETENSORS").is_ok() { "real" } else { "random" },
        got.dims(),
        if ok { "OK" } else { "FAIL" }
    );
    println!(
        "RES timing open_ms {open_ms:.0} load_ms {load_ms:.0} tt_first_ms {first_ms:.1} tt_ms {tt_ms:.2} cpu_first_ms {cpu_first:.1} cpu_ms {cpu_ms:.1} tokens_per_s_tt {:.0} tokens_per_s_cpu {:.0}",
        (b * s) as f64 / tt_ms * 1e3,
        (b * s) as f64 / cpu_ms * 1e3
    );
    Ok(())
}
