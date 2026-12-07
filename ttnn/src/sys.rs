//! Raw declarations of the C ABI in shim/tt_shim.h.
#![allow(non_camel_case_types)]
use std::os::raw::{c_char, c_float, c_int};

#[repr(C)]
pub struct ttrs_device {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ttrs_tensor {
    _p: [u8; 0],
}

extern "C" {
    pub fn ttrs_last_error() -> *const c_char;
    pub fn ttrs_device_open(id: c_int, l1_small: usize, trace_region: usize) -> *mut ttrs_device;
    pub fn ttrs_device_close(d: *mut ttrs_device);
    pub fn ttrs_device_synchronize(d: *mut ttrs_device);
    pub fn ttrs_tensor_from_f32(d: *mut ttrs_device, data: *const c_float, shape: *const u32, rank: usize, dtype: c_int, layout: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_tensor_from_u32(d: *mut ttrs_device, data: *const u32, shape: *const u32, rank: usize, layout: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_tensor_to_f32(t: *const ttrs_tensor, out: *mut c_float, n: usize) -> c_int;
    pub fn ttrs_tensor_rank(t: *const ttrs_tensor) -> usize;
    pub fn ttrs_tensor_shape(t: *const ttrs_tensor, out: *mut u32);
    pub fn ttrs_tensor_dtype(t: *const ttrs_tensor) -> c_int;
    pub fn ttrs_tensor_layout(t: *const ttrs_tensor) -> c_int;
    pub fn ttrs_tensor_free(t: *mut ttrs_tensor);
    pub fn ttrs_binary(a: *const ttrs_tensor, b: *const ttrs_tensor, op: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_binary_scalar(a: *const ttrs_tensor, s: c_float, op: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_unary(a: *const ttrs_tensor, op: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_matmul(a: *const ttrs_tensor, b: *const ttrs_tensor, ta: c_int, tb: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_linear(x: *const ttrs_tensor, w: *const ttrs_tensor, b: *const ttrs_tensor, tb: c_int, act: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_softmax(a: *const ttrs_tensor, dim: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_scale_mask_softmax(a: *const ttrs_tensor, scale: c_float, mask: *const ttrs_tensor, causal: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_layer_norm(x: *const ttrs_tensor, w: *const ttrs_tensor, b: *const ttrs_tensor, eps: c_float) -> *mut ttrs_tensor;
    pub fn ttrs_rms_norm(x: *const ttrs_tensor, w: *const ttrs_tensor, eps: c_float) -> *mut ttrs_tensor;
    pub fn ttrs_embedding(ids: *const ttrs_tensor, w: *const ttrs_tensor, out_layout: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_reshape(a: *const ttrs_tensor, shape: *const i32, rank: usize) -> *mut ttrs_tensor;
    pub fn ttrs_permute(a: *const ttrs_tensor, dims: *const i64, rank: usize) -> *mut ttrs_tensor;
    pub fn ttrs_transpose(a: *const ttrs_tensor, d0: i64, d1: i64) -> *mut ttrs_tensor;
    pub fn ttrs_to_layout(a: *const ttrs_tensor, layout: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_height_shard(a: *const ttrs_tensor, num_cores: usize) -> *mut ttrs_tensor;
    pub fn ttrs_typecast(a: *const ttrs_tensor, dtype: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_sdpa(q: *const ttrs_tensor, k: *const ttrs_tensor, v: *const ttrs_tensor, mask: *const ttrs_tensor, causal: c_int, scale: c_float) -> *mut ttrs_tensor;
    pub fn ttrs_slice(a: *const ttrs_tensor, begins: *const i32, ends: *const i32, rank: usize) -> *mut ttrs_tensor;
    pub fn ttrs_sum(a: *const ttrs_tensor, dim: c_int, keepdim: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_mean(a: *const ttrs_tensor, dim: c_int, keepdim: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_paged_update_cache(cache: *mut ttrs_tensor, input: *const ttrs_tensor, update_idxs: *const u32, n_idxs: usize, update_idxs_tensor: *const ttrs_tensor, share_cache: c_int, page_table: *const ttrs_tensor, batch_offset: u32) -> c_int;
    pub fn ttrs_fill_cache(cache: *const ttrs_tensor, input: *const ttrs_tensor, batch_idx: u32, update_idx: u32) -> *mut ttrs_tensor;
    pub fn ttrs_sdpa_decode(q: *const ttrs_tensor, k: *const ttrs_tensor, v: *const ttrs_tensor, is_causal: c_int, mask: *const ttrs_tensor, cur_pos: *const u32, n_pos: usize, cur_pos_tensor: *const ttrs_tensor, scale: c_float, has_scale: c_int) -> *mut ttrs_tensor;
    pub fn ttrs_paged_sdpa_decode(q: *const ttrs_tensor, k: *const ttrs_tensor, v: *const ttrs_tensor, page_table: *const ttrs_tensor, is_causal: c_int, mask: *const ttrs_tensor, cur_pos_tensor: *const ttrs_tensor, scale: c_float, has_scale: c_int) -> *mut ttrs_tensor;
}
