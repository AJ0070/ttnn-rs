// C ABI over the TT-NN C++ library (no Python). Every entry point catches C++ exceptions and
// reports them through ttrs_last_error(), so foreign callers never unwind through C++ frames.
#include "tt_shim.h"

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/normalization/layernorm/layernorm.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>

#include <exception>
#include <memory>
#include <string>
#include <vector>

struct ttrs_device {
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> dev;
};
struct ttrs_tensor {
    ttnn::Tensor t;
};

namespace {
thread_local std::string g_err;

template <typename F>
auto guard(F&& f) -> decltype(f()) {
    try {
        g_err.clear();
        return f();
    } catch (const std::exception& e) {
        g_err = e.what();
    } catch (...) {
        g_err = "unknown C++ exception";
    }
    return decltype(f())();
}

ttrs_tensor* wrap(ttnn::Tensor t) { return new ttrs_tensor{std::move(t)}; }

ttnn::DataType to_dtype(int d) {
    switch (d) {
        case TT_F32: return ttnn::DataType::FLOAT32;
        case TT_BFP8: return ttnn::DataType::BFLOAT8_B;
        case TT_U32: return ttnn::DataType::UINT32;
        default: return ttnn::DataType::BFLOAT16;
    }
}
int from_dtype(ttnn::DataType d) {
    switch (d) {
        case ttnn::DataType::FLOAT32: return TT_F32;
        case ttnn::DataType::BFLOAT8_B: return TT_BFP8;
        case ttnn::DataType::UINT32: return TT_U32;
        default: return TT_BF16;
    }
}
ttnn::Layout to_layout_enum(int l) { return l == TT_TILE ? ttnn::TILE_LAYOUT : ttnn::ROW_MAJOR_LAYOUT; }

ttnn::Shape make_shape(const uint32_t* shape, size_t rank) {
    return ttnn::Shape(ttsl::Span<const uint32_t>(shape, rank));
}
tt::tt_metal::TensorSpec make_spec(const ttnn::Shape& s, ttnn::DataType dt, ttnn::Layout l) {
    return tt::tt_metal::TensorSpec(
        s, tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(l), ttnn::DRAM_MEMORY_CONFIG));
}
}  // namespace

extern "C" {

const char* ttrs_last_error(void) { return g_err.c_str(); }

ttrs_device* ttrs_device_open(int device_id, size_t l1_small_size, size_t trace_region_size) {
    return guard([&]() -> ttrs_device* {
        auto d = ttnn::open_mesh_device(device_id, l1_small_size, trace_region_size);
        return new ttrs_device{std::move(d)};
    });
}
void ttrs_device_close(ttrs_device* dev) {
    guard([&]() -> int {
        if (dev) {
            ttnn::close_device(*dev->dev);
            delete dev;
        }
        return 0;
    });
}
void ttrs_device_synchronize(ttrs_device* dev) {
    guard([&]() -> int {
        tt::tt_metal::distributed::Synchronize(dev->dev.get(), std::nullopt);
        return 0;
    });
}

ttrs_tensor* ttrs_tensor_from_f32(ttrs_device* dev, const float* data, const uint32_t* shape, size_t rank, int dtype, int layout) {
    return guard([&]() -> ttrs_tensor* {
        auto s = make_shape(shape, rank);
        auto dt = to_dtype(dtype);
        auto spec = make_spec(s, dt, to_layout_enum(layout));
        size_t n = s.volume();
        if (dt == ttnn::DataType::BFLOAT16) {
            std::vector<bfloat16> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = bfloat16(data[i]);
            return wrap(ttnn::Tensor::from_vector(std::move(v), spec, dev->dev.get()));
        }
        std::vector<float> v(data, data + n);
        return wrap(ttnn::Tensor::from_vector(std::move(v), spec, dev->dev.get()));
    });
}
ttrs_tensor* ttrs_tensor_from_u32(ttrs_device* dev, const uint32_t* data, const uint32_t* shape, size_t rank, int layout) {
    return guard([&]() -> ttrs_tensor* {
        auto s = make_shape(shape, rank);
        auto spec = make_spec(s, ttnn::DataType::UINT32, to_layout_enum(layout));
        std::vector<uint32_t> v(data, data + s.volume());
        return wrap(ttnn::Tensor::from_vector(std::move(v), spec, dev->dev.get()));
    });
}
int ttrs_tensor_to_f32(const ttrs_tensor* t, float* out, size_t n) {
    int r = guard([&]() -> int {
        if (t->t.logical_shape().volume() != n) {
            g_err = "ttrs_tensor_to_f32: size mismatch";
            return 1;
        }
        auto dt = t->t.dtype();
        if (dt == ttnn::DataType::BFLOAT16) {
            auto v = t->t.to_vector<bfloat16>();
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(v[i]);
        } else if (dt == ttnn::DataType::UINT32) {
            auto v = t->t.to_vector<uint32_t>();
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(v[i]);
        } else {
            auto v = t->t.to_vector<float>();
            std::copy(v.begin(), v.end(), out);
        }
        return 0;
    });
    return g_err.empty() ? r : 1;
}
size_t ttrs_tensor_rank(const ttrs_tensor* t) { return t->t.logical_shape().rank(); }
void ttrs_tensor_shape(const ttrs_tensor* t, uint32_t* out) {
    const auto& s = t->t.logical_shape();
    for (size_t i = 0; i < s.rank(); ++i) out[i] = s[i];
}
int ttrs_tensor_dtype(const ttrs_tensor* t) { return from_dtype(t->t.dtype()); }
int ttrs_tensor_layout(const ttrs_tensor* t) { return t->t.layout() == ttnn::TILE_LAYOUT ? TT_TILE : TT_ROW_MAJOR; }
void ttrs_tensor_free(ttrs_tensor* t) {
    guard([&]() -> int {
        if (t) {
            t->t.deallocate();
            delete t;
        }
        return 0;
    });
}

ttrs_tensor* ttrs_binary(const ttrs_tensor* a, const ttrs_tensor* b, int op) {
    return guard([&]() -> ttrs_tensor* {
        switch (op) {
            case TT_SUB: return wrap(ttnn::subtract(a->t, b->t));
            case TT_MUL: return wrap(ttnn::multiply(a->t, b->t));
            case TT_DIV: return wrap(ttnn::divide(a->t, b->t));
            default: return wrap(ttnn::add(a->t, b->t));
        }
    });
}
ttrs_tensor* ttrs_binary_scalar(const ttrs_tensor* a, float s, int op) {
    return guard([&]() -> ttrs_tensor* {
        switch (op) {
            case TT_SUB: return wrap(ttnn::subtract(a->t, s));
            case TT_MUL: return wrap(ttnn::multiply(a->t, s));
            case TT_DIV: return wrap(ttnn::divide(a->t, s));
            default: return wrap(ttnn::add(a->t, s));
        }
    });
}
ttrs_tensor* ttrs_unary(const ttrs_tensor* a, int op) {
    return guard([&]() -> ttrs_tensor* {
        switch (op) {
            case TT_RELU: return wrap(ttnn::relu(a->t));
            case TT_GELU: return wrap(ttnn::gelu(a->t));
            case TT_SILU: return wrap(ttnn::silu(a->t));
            case TT_EXP: return wrap(ttnn::exp(a->t));
            case TT_TANH: return wrap(ttnn::tanh(a->t));
            case TT_SIGMOID: return wrap(ttnn::sigmoid(a->t));
            case TT_NEG: return wrap(ttnn::neg(a->t));
            case TT_SQRT: return wrap(ttnn::sqrt(a->t));
            case TT_RSQRT: return wrap(ttnn::rsqrt(a->t));
            case TT_RECIP: return wrap(ttnn::reciprocal(a->t));
            default: g_err = "unknown unary op"; return static_cast<ttrs_tensor*>(nullptr);
        }
    });
}
ttrs_tensor* ttrs_matmul(const ttrs_tensor* a, const ttrs_tensor* b, int transpose_a, int transpose_b) {
    return guard([&]() -> ttrs_tensor* { return wrap(ttnn::matmul(a->t, b->t, transpose_a != 0, transpose_b != 0)); });
}
ttrs_tensor* ttrs_linear(const ttrs_tensor* x, const ttrs_tensor* w, const ttrs_tensor* bias, int transpose_b, int activation) {
    return guard([&]() -> ttrs_tensor* {
        std::optional<const ttnn::Tensor> b = bias ? std::optional<const ttnn::Tensor>(bias->t) : std::nullopt;
        const char* name = activation == TT_RELU ? "relu" : activation == TT_GELU ? "gelu" : activation == TT_SILU ? "silu" : nullptr;
        const std::optional<const ttnn::Activation> act =
            name ? std::optional<const ttnn::Activation>(std::string(name)) : std::nullopt;
        return wrap(ttnn::linear(x->t, w->t, b, false, transpose_b != 0, std::nullopt, std::nullopt, std::nullopt, act));
    });
}
ttrs_tensor* ttrs_softmax(const ttrs_tensor* a, int dim) {
    return guard([&]() -> ttrs_tensor* { return wrap(ttnn::softmax(a->t, dim)); });
}
ttrs_tensor* ttrs_scale_mask_softmax(const ttrs_tensor* a, float scale, const ttrs_tensor* mask, int causal) {
    return guard([&]() -> ttrs_tensor* {
        std::optional<const ttnn::Tensor> m = mask ? std::optional<const ttnn::Tensor>(mask->t) : std::nullopt;
        return wrap(ttnn::scale_mask_softmax(a->t, scale, m, std::nullopt, causal != 0));
    });
}
ttrs_tensor* ttrs_layer_norm(const ttrs_tensor* x, const ttrs_tensor* w, const ttrs_tensor* b, float eps) {
    return guard([&]() -> ttrs_tensor* {
        std::optional<const ttnn::Tensor> wo = w ? std::optional<const ttnn::Tensor>(w->t) : std::nullopt;
        std::optional<const ttnn::Tensor> bo = b ? std::optional<const ttnn::Tensor>(b->t) : std::nullopt;
        return wrap(ttnn::layer_norm(x->t, eps, wo, bo));
    });
}
ttrs_tensor* ttrs_rms_norm(const ttrs_tensor* x, const ttrs_tensor* w, float eps) {
    return guard([&]() -> ttrs_tensor* {
        std::optional<const ttnn::Tensor> wo = w ? std::optional<const ttnn::Tensor>(w->t) : std::nullopt;
        return wrap(ttnn::rms_norm(x->t, eps, wo));
    });
}
ttrs_tensor* ttrs_embedding(const ttrs_tensor* ids, const ttrs_tensor* weight, int out_layout) {
    return guard([&]() -> ttrs_tensor* {
        return wrap(ttnn::embedding(ids->t, weight->t, std::nullopt, to_layout_enum(out_layout)));
    });
}
ttrs_tensor* ttrs_reshape(const ttrs_tensor* a, const int32_t* shape, size_t rank) {
    return guard([&]() -> ttrs_tensor* {
        return wrap(ttnn::reshape(a->t, ttsl::Span<const int32_t>(shape, rank)));
    });
}
ttrs_tensor* ttrs_permute(const ttrs_tensor* a, const int64_t* dims, size_t rank) {
    return guard([&]() -> ttrs_tensor* {
        ttsl::SmallVector<int64_t> d(dims, dims + rank);
        return wrap(ttnn::permute(a->t, d));
    });
}
ttrs_tensor* ttrs_transpose(const ttrs_tensor* a, int64_t d0, int64_t d1) {
    return guard([&]() -> ttrs_tensor* { return wrap(ttnn::transpose(a->t, d0, d1)); });
}
ttrs_tensor* ttrs_to_layout(const ttrs_tensor* a, int layout) {
    return guard([&]() -> ttrs_tensor* { return wrap(ttnn::to_layout(a->t, to_layout_enum(layout))); });
}
ttrs_tensor* ttrs_typecast(const ttrs_tensor* a, int dtype) {
    return guard([&]() -> ttrs_tensor* { return wrap(ttnn::typecast(a->t, to_dtype(dtype))); });
}
ttrs_tensor* ttrs_sdpa(const ttrs_tensor* q, const ttrs_tensor* k, const ttrs_tensor* v, const ttrs_tensor* mask, int causal, float scale) {
    return guard([&]() -> ttrs_tensor* {
        std::optional<ttnn::Tensor> m = mask ? std::optional<ttnn::Tensor>(mask->t) : std::nullopt;
        return wrap(ttnn::transformer::scaled_dot_product_attention(q->t, k->t, v->t, m, causal != 0, scale));
    });
}
ttrs_tensor* ttrs_slice(const ttrs_tensor* a, const int32_t* begins, const int32_t* ends, size_t rank) {
    return guard([&]() -> ttrs_tensor* {
        ttsl::SmallVector<int32_t> b(begins, begins + rank), e(ends, ends + rank), s(rank, 1);
        return wrap(ttnn::slice(a->t, b, e, s));
    });
}
ttrs_tensor* ttrs_sum(const ttrs_tensor* a, int dim, int keepdim) {
    return guard([&]() -> ttrs_tensor* { return wrap(ttnn::sum(a->t, dim, keepdim != 0)); });
}
ttrs_tensor* ttrs_mean(const ttrs_tensor* a, int dim, int keepdim) {
    return guard([&]() -> ttrs_tensor* { return wrap(ttnn::mean(a->t, dim, keepdim != 0)); });
}

}  // extern "C"
