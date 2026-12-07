//! Every bound op on a Tenstorrent device vs the same op in Candle on CPU.
use anyhow::Result;
use candle_core::{DType as CD, Device as CDev, Tensor as CT, D};
use ttnn::candle_interop::{ids_to_tt, to_candle, to_tt};
use ttnn::{DType, Device, Layout, Tensor};

fn pcc(a: &CT, b: &CT) -> Result<(f32, f32)> {
    let a = a.flatten_all()?.to_dtype(CD::F32)?;
    let b = b.flatten_all()?.to_dtype(CD::F32)?;
    let am = a.mean_all()?.to_scalar::<f32>()?;
    let bm = b.mean_all()?.to_scalar::<f32>()?;
    let ac = (a.clone() - am as f64)?;
    let bc = (b.clone() - bm as f64)?;
    let num = (&ac * &bc)?.sum_all()?.to_scalar::<f32>()?;
    let den = ((&ac * &ac)?.sum_all()?.to_scalar::<f32>()? * (&bc * &bc)?.sum_all()?.to_scalar::<f32>()?).sqrt();
    let maxerr = (a - b)?.abs()?.max(0)?.to_scalar::<f32>()?;
    Ok((if den > 0.0 { num / den } else { 1.0 }, maxerr))
}

fn report(name: &str, tt: &Tensor, reference: &CT, cpu: &CDev) -> Result<bool> {
    let got = to_candle(tt, cpu)?;
    let (p, e) = pcc(&got, reference)?;
    let ok = p > 0.999 && got.dims() == reference.dims();
    println!("RES op {name:<18} shape {:?} pcc {p:.6} max_abs {e:.4} {}", got.dims(), if ok { "OK" } else { "FAIL" });
    Ok(ok)
}

fn main() -> Result<()> {
    let cpu = CDev::Cpu;
    let dev = Device::open(0)?;
    let (b, s, h, f) = (2usize, 64usize, 256usize, 512usize);
    let x = CT::randn(0f32, 1.0, (b, s, h), &cpu)?;
    let y = CT::randn(0f32, 1.0, (b, s, h), &cpu)?;
    let w = (CT::randn(0f32, 1.0, (f, h), &cpu)? * 0.05)?; // torch/candle layout [out, in]
    let bias = CT::randn(0f32, 1.0, f, &cpu)?;
    let g = ((CT::randn(0f32, 1.0, h, &cpu)? * 0.1)? + 1.0)?;
    let be = (CT::randn(0f32, 1.0, h, &cpu)? * 0.1)?;
    let tx = to_tt(&x, &dev, DType::BF16, Layout::Tile)?;
    let ty = to_tt(&y, &dev, DType::BF16, Layout::Tile)?;
    let mut all = true;

    all &= report("add", &tx.add(&ty)?, &(&x + &y)?, &cpu)?;
    all &= report("mul", &tx.mul(&ty)?, &(&x * &y)?, &cpu)?;
    all &= report("mul_scalar", &tx.mul_scalar(0.5)?, &(&x * 0.5)?, &cpu)?;
    all &= report("gelu", &tx.gelu()?, &x.gelu_erf()?, &cpu)?;
    all &= report("silu", &tx.silu()?, &candle_nn::ops::silu(&x)?, &cpu)?;
    all &= report("exp", &tx.exp()?, &x.exp()?, &cpu)?;
    all &= report("softmax", &tx.softmax(-1)?, &candle_nn::ops::softmax_last_dim(&x)?, &cpu)?;

    // matmul: [B,S,H] x [H,F]
    let wt = w.t()?.contiguous()?;
    let twt = to_tt(&wt, &dev, DType::BF16, Layout::Tile)?;
    all &= report("matmul", &tx.matmul(&twt)?, &x.broadcast_matmul(&wt)?, &cpu)?;
    // linear with bias and fused gelu, weight kept in torch layout [out,in] with transpose_b
    let tw = to_tt(&w, &dev, DType::BF16, Layout::Tile)?;
    let tb = to_tt(&bias.unsqueeze(0)?, &dev, DType::BF16, Layout::Tile)?;
    let lin_ref = x.broadcast_matmul(&wt)?.broadcast_add(&bias)?.gelu_erf()?;
    all &= report("linear+bias+gelu", &tx.linear(&tw, Some(&tb), true, Some(ttnn::Unary::Gelu))?, &lin_ref, &cpu)?;

    // layer_norm / rms_norm
    let tg = to_tt(&g.unsqueeze(0)?, &dev, DType::BF16, Layout::Tile)?;
    let tbe = to_tt(&be.unsqueeze(0)?, &dev, DType::BF16, Layout::Tile)?;
    let ln_ref = ref_layer_norm(&x, &g, &be, 1e-5)?;
    all &= report("layer_norm", &tx.layer_norm(Some(&tg), Some(&tbe), 1e-5)?, &ln_ref, &cpu)?;
    let rms_ref = ref_rms_norm(&x, &g, 1e-5)?;
    all &= report("rms_norm", &tx.rms_norm(Some(&tg), 1e-5)?, &rms_ref, &cpu)?;

    // embedding
    let vocab = 1000usize;
    let table = CT::randn(0f32, 1.0, (vocab, h), &cpu)?;
    let idv: Vec<u32> = (0..b * s).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
    let ids = CT::from_vec(idv, (b, s), &cpu)?;
    let ttab = to_tt(&table, &dev, DType::BF16, Layout::RowMajor)?;
    let temb = Tensor::embedding(&ids_to_tt(&ids, &dev)?, &ttab, Layout::Tile)?;
    let emb_ref = table.index_select(&ids.flatten_all()?, 0)?.reshape((b, s, h))?;
    all &= report("embedding", &temb, &emb_ref, &cpu)?;

    // reshape + permute (head split)
    let nh = 4usize;
    let tp = tx.reshape(&[b as i32, s as i32, nh as i32, (h / nh) as i32])?.permute(&[0, 2, 1, 3])?;
    let p_ref = x.reshape((b, s, nh, h / nh))?.permute((0, 2, 1, 3))?.contiguous()?;
    all &= report("reshape+permute", &tp, &p_ref, &cpu)?;

    // reductions
    all &= report("sum(-1)", &tx.sum(-1, true)?, &x.sum_keepdim(D::Minus1)?, &cpu)?;
    all &= report("mean(-1)", &tx.mean(-1, true)?, &x.mean_keepdim(D::Minus1)?, &cpu)?;

    // fused flash attention vs explicit softmax(QK^T/sqrt(d))V
    let (sq, dh) = (128usize, 64usize);
    let q = CT::randn(0f32, 1.0, (1, nh, sq, dh), &cpu)?;
    let k = CT::randn(0f32, 1.0, (1, nh, sq, dh), &cpu)?;
    let v = CT::randn(0f32, 1.0, (1, nh, sq, dh), &cpu)?;
    let scale = 1.0 / (dh as f64).sqrt();
    let att = (q.matmul(&k.t()?)? * scale)?;
    let att_ref = candle_nn::ops::softmax_last_dim(&att)?.matmul(&v)?;
    let (tq, tk, tv) = (to_tt(&q, &dev, DType::BF16, Layout::Tile)?, to_tt(&k, &dev, DType::BF16, Layout::Tile)?, to_tt(&v, &dev, DType::BF16, Layout::Tile)?);
    all &= report("sdpa(non-causal)", &Tensor::sdpa(&tq, &tk, &tv, None, false, scale as f32)?, &att_ref, &cpu)?;

    let _ = ids_unused(ids);
    println!("RES smoke {}", if all { "ALL_OK" } else { "SOME_FAIL" });
    Ok(())
}
fn ids_unused(_: CT) {}
fn ref_layer_norm(x: &CT, g: &CT, b: &CT, eps: f64) -> Result<CT> {
    let m = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&m)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(xc.broadcast_div(&(var + eps)?.sqrt()?)?.broadcast_mul(g)?.broadcast_add(b)?)
}
fn ref_rms_norm(x: &CT, g: &CT, eps: f64) -> Result<CT> {
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(x.broadcast_div(&(ms + eps)?.sqrt()?)?.broadcast_mul(g)?)
}
