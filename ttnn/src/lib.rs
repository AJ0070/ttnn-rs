//! Safe Rust API over TT-NN (Tenstorrent). Tensors live in device DRAM; every op runs on the
//! Tensix cores through the TT-NN C++ library. With the `candle` feature, Candle tensors convert
//! to and from device tensors.
pub mod sys;

use std::ffi::CStr;
use std::fmt;
use std::rc::Rc;

#[derive(Debug, Clone)]
pub struct Error(pub String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ttnn: {}", self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

fn last_error() -> Error {
    let msg = unsafe { CStr::from_ptr(sys::ttrs_last_error()) }.to_string_lossy().into_owned();
    Error(if msg.is_empty() { "null result".into() } else { msg })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    BF16 = 0,
    F32 = 1,
    BFP8 = 2,
    U32 = 3,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    RowMajor = 0,
    Tile = 1,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unary {
    Relu = 0,
    Gelu = 1,
    Silu = 2,
    Exp = 3,
    Tanh = 4,
    Sigmoid = 5,
    Neg = 6,
    Sqrt = 7,
    Rsqrt = 8,
    Recip = 9,
}
#[derive(Debug, Clone, Copy)]
enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
}

struct DeviceInner(*mut sys::ttrs_device);
impl Drop for DeviceInner {
    fn drop(&mut self) {
        unsafe { sys::ttrs_device_close(self.0) }
    }
}

/// An opened Tenstorrent device (one Wormhole or Blackhole chip). Cloning shares the handle;
/// the device closes when the last clone and every tensor on it are dropped.
#[derive(Clone)]
pub struct Device(Rc<DeviceInner>);

impl Device {
    pub fn open(id: i32) -> Result<Self> {
        Self::open_with(id, 32768, 0)
    }
    pub fn open_with(id: i32, l1_small_size: usize, trace_region_size: usize) -> Result<Self> {
        let p = unsafe { sys::ttrs_device_open(id, l1_small_size, trace_region_size) };
        if p.is_null() {
            return Err(last_error());
        }
        Ok(Device(Rc::new(DeviceInner(p))))
    }
    pub fn synchronize(&self) {
        unsafe { sys::ttrs_device_synchronize(self.0 .0) }
    }
}

/// A tensor resident on a Tenstorrent device.
pub struct Tensor {
    ptr: *mut sys::ttrs_tensor,
    _dev: Device,
}
impl Drop for Tensor {
    fn drop(&mut self) {
        unsafe { sys::ttrs_tensor_free(self.ptr) }
    }
}

impl Tensor {
    fn wrap(&self, p: *mut sys::ttrs_tensor) -> Result<Tensor> {
        if p.is_null() {
            Err(last_error())
        } else {
            Ok(Tensor { ptr: p, _dev: self._dev.clone() })
        }
    }
    pub fn from_f32(dev: &Device, data: &[f32], shape: &[usize], dtype: DType, layout: Layout) -> Result<Tensor> {
        let s: Vec<u32> = shape.iter().map(|&d| d as u32).collect();
        assert_eq!(data.len(), shape.iter().product::<usize>(), "data length does not match shape");
        let p = unsafe { sys::ttrs_tensor_from_f32(dev.0 .0, data.as_ptr(), s.as_ptr(), s.len(), dtype as i32, layout as i32) };
        if p.is_null() {
            return Err(last_error());
        }
        Ok(Tensor { ptr: p, _dev: dev.clone() })
    }
    pub fn from_u32(dev: &Device, data: &[u32], shape: &[usize], layout: Layout) -> Result<Tensor> {
        let s: Vec<u32> = shape.iter().map(|&d| d as u32).collect();
        assert_eq!(data.len(), shape.iter().product::<usize>(), "data length does not match shape");
        let p = unsafe { sys::ttrs_tensor_from_u32(dev.0 .0, data.as_ptr(), s.as_ptr(), s.len(), layout as i32) };
        if p.is_null() {
            return Err(last_error());
        }
        Ok(Tensor { ptr: p, _dev: dev.clone() })
    }
    pub fn shape(&self) -> Vec<usize> {
        let r = unsafe { sys::ttrs_tensor_rank(self.ptr) };
        let mut v = vec![0u32; r];
        unsafe { sys::ttrs_tensor_shape(self.ptr, v.as_mut_ptr()) };
        v.into_iter().map(|d| d as usize).collect()
    }
    pub fn dtype(&self) -> DType {
        match unsafe { sys::ttrs_tensor_dtype(self.ptr) } {
            1 => DType::F32,
            2 => DType::BFP8,
            3 => DType::U32,
            _ => DType::BF16,
        }
    }
    pub fn layout(&self) -> Layout {
        if unsafe { sys::ttrs_tensor_layout(self.ptr) } == 1 {
            Layout::Tile
        } else {
            Layout::RowMajor
        }
    }
    /// Copy back to host as f32 (row-major, logical shape).
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        let n: usize = self.shape().iter().product();
        let mut v = vec![0f32; n];
        if unsafe { sys::ttrs_tensor_to_f32(self.ptr, v.as_mut_ptr(), n) } != 0 {
            return Err(last_error());
        }
        Ok(v)
    }

    fn bin(&self, o: &Tensor, op: Bin) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_binary(self.ptr, o.ptr, op as i32) })
    }
    fn bin_s(&self, s: f32, op: Bin) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_binary_scalar(self.ptr, s, op as i32) })
    }
    pub fn add(&self, o: &Tensor) -> Result<Tensor> { self.bin(o, Bin::Add) }
    pub fn sub(&self, o: &Tensor) -> Result<Tensor> { self.bin(o, Bin::Sub) }
    pub fn mul(&self, o: &Tensor) -> Result<Tensor> { self.bin(o, Bin::Mul) }
    pub fn div(&self, o: &Tensor) -> Result<Tensor> { self.bin(o, Bin::Div) }
    pub fn add_scalar(&self, s: f32) -> Result<Tensor> { self.bin_s(s, Bin::Add) }
    pub fn mul_scalar(&self, s: f32) -> Result<Tensor> { self.bin_s(s, Bin::Mul) }
    pub fn unary(&self, op: Unary) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_unary(self.ptr, op as i32) })
    }
    pub fn relu(&self) -> Result<Tensor> { self.unary(Unary::Relu) }
    pub fn gelu(&self) -> Result<Tensor> { self.unary(Unary::Gelu) }
    pub fn silu(&self) -> Result<Tensor> { self.unary(Unary::Silu) }
    pub fn exp(&self) -> Result<Tensor> { self.unary(Unary::Exp) }
    pub fn tanh(&self) -> Result<Tensor> { self.unary(Unary::Tanh) }
    pub fn matmul(&self, o: &Tensor) -> Result<Tensor> { self.matmul_t(o, false, false) }
    pub fn matmul_t(&self, o: &Tensor, ta: bool, tb: bool) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_matmul(self.ptr, o.ptr, ta as i32, tb as i32) })
    }
    /// x @ w (+ bias), with an optional fused activation. `w` is [in, out] unless `transpose_w`.
    pub fn linear(&self, w: &Tensor, bias: Option<&Tensor>, transpose_w: bool, act: Option<Unary>) -> Result<Tensor> {
        let b = bias.map_or(std::ptr::null(), |b| b.ptr as *const _);
        let a = act.map_or(-1, |a| a as i32);
        self.wrap(unsafe { sys::ttrs_linear(self.ptr, w.ptr, b, transpose_w as i32, a) })
    }
    pub fn softmax(&self, dim: i32) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_softmax(self.ptr, dim) })
    }
    pub fn scale_mask_softmax(&self, scale: f32, mask: Option<&Tensor>, causal: bool) -> Result<Tensor> {
        let m = mask.map_or(std::ptr::null(), |m| m.ptr as *const _);
        self.wrap(unsafe { sys::ttrs_scale_mask_softmax(self.ptr, scale, m, causal as i32) })
    }
    pub fn layer_norm(&self, w: Option<&Tensor>, b: Option<&Tensor>, eps: f32) -> Result<Tensor> {
        let wp = w.map_or(std::ptr::null(), |t| t.ptr as *const _);
        let bp = b.map_or(std::ptr::null(), |t| t.ptr as *const _);
        self.wrap(unsafe { sys::ttrs_layer_norm(self.ptr, wp, bp, eps) })
    }
    pub fn rms_norm(&self, w: Option<&Tensor>, eps: f32) -> Result<Tensor> {
        let wp = w.map_or(std::ptr::null(), |t| t.ptr as *const _);
        self.wrap(unsafe { sys::ttrs_rms_norm(self.ptr, wp, eps) })
    }
    /// Gather rows of `weight` ([V, H], row-major) for u32 ids.
    pub fn embedding(ids: &Tensor, weight: &Tensor, out: Layout) -> Result<Tensor> {
        ids.wrap(unsafe { sys::ttrs_embedding(ids.ptr, weight.ptr, out as i32) })
    }
    pub fn reshape(&self, shape: &[i32]) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_reshape(self.ptr, shape.as_ptr(), shape.len()) })
    }
    pub fn permute(&self, dims: &[i64]) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_permute(self.ptr, dims.as_ptr(), dims.len()) })
    }
    pub fn transpose(&self, d0: i64, d1: i64) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_transpose(self.ptr, d0, d1) })
    }
    pub fn to_layout(&self, l: Layout) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_to_layout(self.ptr, l as i32) })
    }
    /// Move to a HEIGHT_SHARDED L1 layout over `num_cores` (needed by the cache update ops).
    pub fn height_shard(&self, num_cores: usize) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_height_shard(self.ptr, num_cores) })
    }
    pub fn to_dtype(&self, d: DType) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_typecast(self.ptr, d as i32) })
    }
    /// Fused flash attention: q,k,v [B, heads, S, D].
    pub fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, causal: bool, scale: f32) -> Result<Tensor> {
        let m = mask.map_or(std::ptr::null(), |m| m.ptr as *const _);
        q.wrap(unsafe { sys::ttrs_sdpa(q.ptr, k.ptr, v.ptr, m, causal as i32, scale) })
    }
    /// Slice [begins, ends) per dimension (step 1).
    pub fn slice(&self, begins: &[i32], ends: &[i32]) -> Result<Tensor> {
        assert_eq!(begins.len(), ends.len());
        self.wrap(unsafe { sys::ttrs_slice(self.ptr, begins.as_ptr(), ends.as_ptr(), begins.len()) })
    }
    pub fn sum(&self, dim: i32, keepdim: bool) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_sum(self.ptr, dim, keepdim as i32) })
    }
    pub fn mean(&self, dim: i32, keepdim: bool) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_mean(self.ptr, dim, keepdim as i32) })
    }
    /// Write one row per batch into the KV cache in place. `input` is [1, batch, heads, head_dim];
    /// `update_idxs` holds the cache row for each batch.
    pub fn paged_update_cache(&mut self, input: &Tensor, update_idxs: &[u32], share_cache: Option<bool>) -> Result<()> {
        let share = share_cache.map_or(-1, |s| s as i32);
        let rc = unsafe {
            sys::ttrs_paged_update_cache(
                self.ptr,
                input.ptr,
                update_idxs.as_ptr(),
                update_idxs.len(),
                std::ptr::null(),
                share,
                std::ptr::null(),
                0,
            )
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }
    /// Copy `input` [1, heads, seq, head_dim] into `cache` row `batch_idx` starting at `update_idx`.
    pub fn fill_cache(&self, input: &Tensor, batch_idx: u32, update_idx: u32) -> Result<Tensor> {
        self.wrap(unsafe { sys::ttrs_fill_cache(self.ptr, input.ptr, batch_idx, update_idx) })
    }
    /// Decode attention: q [1, batch, heads, head_dim], k/v [batch, kv_heads, max_seq, head_dim].
    /// `cur_pos` is the current token index per batch (inclusive). Output is [1, batch, padded_heads, head_dim].
    pub fn sdpa_decode(q: &Tensor, k: &Tensor, v: &Tensor, cur_pos: &[u32], scale: Option<f32>) -> Result<Tensor> {
        let (sp, hs) = match scale {
            Some(s) => (s, 1),
            None => (0.0, 0),
        };
        q.wrap(unsafe {
            sys::ttrs_sdpa_decode(
                q.ptr,
                k.ptr,
                v.ptr,
                1,
                std::ptr::null(),
                cur_pos.as_ptr(),
                cur_pos.len(),
                std::ptr::null(),
                sp,
                hs,
            )
        })
    }
    /// Paged decode attention over a page table.
    pub fn paged_sdpa_decode(q: &Tensor, k: &Tensor, v: &Tensor, page_table: &Tensor, scale: Option<f32>) -> Result<Tensor> {
        let (sp, hs) = match scale {
            Some(s) => (s, 1),
            None => (0.0, 0),
        };
        q.wrap(unsafe {
            sys::ttrs_paged_sdpa_decode(
                q.ptr, k.ptr, v.ptr, page_table.ptr, 1, std::ptr::null(), std::ptr::null(), sp, hs,
            )
        })
    }
}

#[cfg(feature = "candle")]
pub mod candle_interop {
    //! Moving tensors between Candle (host) and a Tenstorrent device.
    use super::*;
    use candle_core as cc;

    fn err(e: cc::Error) -> Error {
        Error(e.to_string())
    }

    /// Upload a Candle tensor (any float dtype, any device) to the Tenstorrent device.
    pub fn to_tt(t: &cc::Tensor, dev: &Device, dtype: DType, layout: Layout) -> Result<Tensor> {
        let shape = t.dims().to_vec();
        let data: Vec<f32> = t
            .to_dtype(cc::DType::F32)
            .and_then(|x| x.flatten_all())
            .and_then(|x| x.to_vec1())
            .map_err(err)?;
        Tensor::from_f32(dev, &data, &shape, dtype, layout)
    }
    /// Upload u32 ids (for embedding lookups).
    pub fn ids_to_tt(t: &cc::Tensor, dev: &Device) -> Result<Tensor> {
        let shape = t.dims().to_vec();
        let data: Vec<u32> = t
            .to_dtype(cc::DType::U32)
            .and_then(|x| x.flatten_all())
            .and_then(|x| x.to_vec1())
            .map_err(err)?;
        Tensor::from_u32(dev, &data, &shape, Layout::RowMajor)
    }
    /// Download into a Candle f32 tensor on `device` (normally Candle's CPU device).
    pub fn to_candle(t: &Tensor, device: &cc::Device) -> Result<cc::Tensor> {
        let v = t.to_vec_f32()?;
        cc::Tensor::from_vec(v, t.shape(), device).map_err(err)
    }
}
