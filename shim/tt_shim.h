/* C ABI over the TT-NN C++ library, for foreign-language bindings (Rust). */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct ttrs_device ttrs_device;
typedef struct ttrs_tensor ttrs_tensor;

enum tt_dtype { TT_BF16 = 0, TT_F32 = 1, TT_BFP8 = 2, TT_U32 = 3 };
enum tt_layout { TT_ROW_MAJOR = 0, TT_TILE = 1 };
enum ttrs_unary { TT_RELU = 0, TT_GELU = 1, TT_SILU = 2, TT_EXP = 3, TT_TANH = 4, TT_SIGMOID = 5, TT_NEG = 6, TT_SQRT = 7, TT_RSQRT = 8, TT_RECIP = 9 };
enum ttrs_binary { TT_ADD = 0, TT_SUB = 1, TT_MUL = 2, TT_DIV = 3 };

/* Last error message of the calling thread ("" if none). */
const char* ttrs_last_error(void);

ttrs_device* ttrs_device_open(int device_id, size_t l1_small_size, size_t trace_region_size);
void ttrs_device_close(ttrs_device* dev);
void ttrs_device_synchronize(ttrs_device* dev);

/* Host data -> device tensor. data has prod(shape) elements, row-major. */
ttrs_tensor* ttrs_tensor_from_f32(ttrs_device* dev, const float* data, const uint32_t* shape, size_t rank, int dtype, int layout);
ttrs_tensor* ttrs_tensor_from_u32(ttrs_device* dev, const uint32_t* data, const uint32_t* shape, size_t rank, int layout);
/* Device tensor -> host f32 (any float dtype). Returns 0 on success. */
int ttrs_tensor_to_f32(const ttrs_tensor* t, float* out, size_t n);
size_t ttrs_tensor_rank(const ttrs_tensor* t);
void ttrs_tensor_shape(const ttrs_tensor* t, uint32_t* out);
int ttrs_tensor_dtype(const ttrs_tensor* t);
int ttrs_tensor_layout(const ttrs_tensor* t);
void ttrs_tensor_free(ttrs_tensor* t);

ttrs_tensor* ttrs_binary(const ttrs_tensor* a, const ttrs_tensor* b, int op);
ttrs_tensor* ttrs_binary_scalar(const ttrs_tensor* a, float s, int op);
ttrs_tensor* ttrs_unary(const ttrs_tensor* a, int op);
ttrs_tensor* ttrs_matmul(const ttrs_tensor* a, const ttrs_tensor* b, int transpose_a, int transpose_b);
/* bias may be NULL. activation: -1 none, else ttrs_unary (RELU/GELU/SILU only). */
ttrs_tensor* ttrs_linear(const ttrs_tensor* x, const ttrs_tensor* w, const ttrs_tensor* bias, int transpose_b, int activation);
ttrs_tensor* ttrs_softmax(const ttrs_tensor* a, int dim);
ttrs_tensor* ttrs_scale_mask_softmax(const ttrs_tensor* a, float scale, const ttrs_tensor* mask /*nullable*/, int causal);
ttrs_tensor* ttrs_layer_norm(const ttrs_tensor* x, const ttrs_tensor* w, const ttrs_tensor* b, float eps);
ttrs_tensor* ttrs_rms_norm(const ttrs_tensor* x, const ttrs_tensor* w, float eps);
ttrs_tensor* ttrs_embedding(const ttrs_tensor* ids, const ttrs_tensor* weight, int out_layout);
ttrs_tensor* ttrs_reshape(const ttrs_tensor* a, const int32_t* shape, size_t rank);
ttrs_tensor* ttrs_permute(const ttrs_tensor* a, const int64_t* dims, size_t rank);
ttrs_tensor* ttrs_transpose(const ttrs_tensor* a, int64_t d0, int64_t d1);
ttrs_tensor* ttrs_to_layout(const ttrs_tensor* a, int layout);
/* Move to HEIGHT_SHARDED L1 over num_cores (row-major core rectangle), shard width = last dim. */
ttrs_tensor* ttrs_height_shard(const ttrs_tensor* a, size_t num_cores);
ttrs_tensor* ttrs_typecast(const ttrs_tensor* a, int dtype);
ttrs_tensor* ttrs_sdpa(const ttrs_tensor* q, const ttrs_tensor* k, const ttrs_tensor* v, const ttrs_tensor* mask /*nullable*/, int causal, float scale);
/* begins/ends per dim, step 1 */
ttrs_tensor* ttrs_slice(const ttrs_tensor* a, const int32_t* begins, const int32_t* ends, size_t rank);
ttrs_tensor* ttrs_sum(const ttrs_tensor* a, int dim, int keepdim);
ttrs_tensor* ttrs_mean(const ttrs_tensor* a, int dim, int keepdim);

/* KV cache. paged_update_cache writes one row per user in place: input [1, batch, heads, head_dim].
   update_idxs is used when update_idxs_tensor is NULL. share_cache: -1 nullopt, 0 false, 1 true.
   Returns 0 on success. */
int ttrs_paged_update_cache(ttrs_tensor* cache, const ttrs_tensor* input,
    const uint32_t* update_idxs, size_t n_idxs, const ttrs_tensor* update_idxs_tensor /*nullable*/,
    int share_cache, const ttrs_tensor* page_table /*nullable*/, uint32_t batch_offset);
ttrs_tensor* ttrs_fill_cache(const ttrs_tensor* cache, const ttrs_tensor* input, uint32_t batch_idx, uint32_t update_idx);

/* Decode attention. q [1, batch, heads, head_dim], k/v [batch, kv_heads, max_seq, head_dim].
   cur_pos holds the current token index per batch (inclusive). has_scale: 0 -> nullopt. */
ttrs_tensor* ttrs_sdpa_decode(const ttrs_tensor* q, const ttrs_tensor* k, const ttrs_tensor* v,
    int is_causal, const ttrs_tensor* mask /*nullable*/, const uint32_t* cur_pos, size_t n_pos,
    const ttrs_tensor* cur_pos_tensor /*nullable*/, float scale, int has_scale);
ttrs_tensor* ttrs_paged_sdpa_decode(const ttrs_tensor* q, const ttrs_tensor* k, const ttrs_tensor* v,
    const ttrs_tensor* page_table, int is_causal, const ttrs_tensor* mask /*nullable*/,
    const ttrs_tensor* cur_pos_tensor /*nullable*/, float scale, int has_scale);

#ifdef __cplusplus
}
#endif
