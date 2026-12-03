#include "kernels/fused_quant_permute.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "utils/cuda_utils.h"

namespace mini_dynamoe {
namespace {

constexpr int kThreads = 256;

inline bool is_aligned(const void* ptr, std::uintptr_t alignment) {
    return ptr == nullptr ||
           (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1u)) == 0u;
}

__device__ __forceinline__ float silu_device(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ float block_max(float local,
                                           float* shared,
                                           int tid,
                                           int block_threads) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    local = warp_max(local);
    if (lane == 0) shared[warp] = local;
    __syncthreads();
    const int warps = block_threads / 32;
    float result = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < warps; ++i) result = fmaxf(result, shared[i]);
        shared[0] = result;
    }
    __syncthreads();
    return shared[0];
}

// -----------------------------------------------------------------------------
// Register-cached, single global read of x, float4/int4 scatter.
// -----------------------------------------------------------------------------
template <int VECS_PER_THREAD>
__global__ void fused_quant_permute_reg_cached_kernel(
    const __half* __restrict__ x,
    const std::int32_t* __restrict__ dest_row_indices,
    const std::uint8_t* __restrict__ is_int8_mask,
    __half* __restrict__ fp16_in_pool,
    std::int8_t* __restrict__ int8_in_pool,
    float* __restrict__ token_scale_pool,
    int width,
    int top_k) {
    const int token = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float shared_max[8];
    __shared__ float block_scale;

    const float4* source = reinterpret_cast<const float4*>(
        x + static_cast<std::int64_t>(token) * width);
    float4 registers[VECS_PER_THREAD];
#pragma unroll
    for (int v = 0; v < VECS_PER_THREAD; ++v) {
        registers[v] = source[tid * VECS_PER_THREAD + v];
    }

    bool any_int8 = false;
    for (int k = 0; k < top_k; ++k) {
        any_int8 = any_int8 || (is_int8_mask[token * top_k + k] != 0u);
    }

    float scale = 0.0f;
    if (any_int8) {
        float local_max = 0.0f;
#pragma unroll
        for (int v = 0; v < VECS_PER_THREAD; ++v) {
            const __half* values = reinterpret_cast<const __half*>(&registers[v]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_max = fmaxf(local_max, fabsf(__half2float(values[j])));
            }
        }
        const float maximum = block_max(local_max, shared_max, tid, blockDim.x);
        if (tid == 0) block_scale = fmaxf(maximum * (1.0f / 127.0f), 1e-8f);
        __syncthreads();
        scale = block_scale;
    }

    alignas(16) int8_t packed[8 * VECS_PER_THREAD];
    if (any_int8) {
#pragma unroll
        for (int v = 0; v < VECS_PER_THREAD; ++v) {
            const __half* values = reinterpret_cast<const __half*>(&registers[v]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int quantized = __float2int_rn(__fdiv_rn(__half2float(values[j]), scale));
                quantized = max(-128, min(127, quantized));
                packed[v * 8 + j] = static_cast<std::int8_t>(quantized);
            }
        }
    }

    for (int k = 0; k < top_k; ++k) {
        const int route = token * top_k + k;
        const int dest = dest_row_indices[route];
        if (is_int8_mask[route] != 0u) {
            if (tid == 0) token_scale_pool[dest] = scale;
            if constexpr (VECS_PER_THREAD == 2) {
                const int4 value = *reinterpret_cast<const int4*>(packed);
                *reinterpret_cast<int4*>(
                    int8_in_pool + static_cast<std::int64_t>(dest) * width +
                    tid * 16) = value;
            } else {
                const int2 value = *reinterpret_cast<const int2*>(packed);
                *reinterpret_cast<int2*>(
                    int8_in_pool + static_cast<std::int64_t>(dest) * width +
                    tid * 8) = value;
            }
        } else {
#pragma unroll
            for (int v = 0; v < VECS_PER_THREAD; ++v) {
                reinterpret_cast<float4*>(
                    fp16_in_pool + static_cast<std::int64_t>(dest) * width
                )[tid * VECS_PER_THREAD + v] = registers[v];
            }
        }
    }
}

__global__ void fused_quant_permute_generic_kernel(
    const __half* __restrict__ x,
    const std::int32_t* __restrict__ dest_row_indices,
    const std::uint8_t* __restrict__ is_int8_mask,
    __half* __restrict__ fp16_in_pool,
    std::int8_t* __restrict__ int8_in_pool,
    float* __restrict__ token_scale_pool,
    int width,
    int top_k) {
    const int token = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float shared_max[8];
    __shared__ float block_scale;

    bool any_int8 = false;
    for (int k = 0; k < top_k; ++k) {
        any_int8 = any_int8 || (is_int8_mask[token * top_k + k] != 0u);
    }

    float scale = 0.0f;
    if (any_int8) {
        float local_max = 0.0f;
        for (int col = tid; col < width; col += blockDim.x) {
            local_max = fmaxf(
                local_max,
                fabsf(__half2float(x[static_cast<std::int64_t>(token) * width + col])));
        }
        const float maximum = block_max(local_max, shared_max, tid, blockDim.x);
        if (tid == 0) block_scale = fmaxf(maximum * (1.0f / 127.0f), 1e-8f);
        __syncthreads();
        scale = block_scale;
    }

    for (int k = 0; k < top_k; ++k) {
        const int route = token * top_k + k;
        const int dest = dest_row_indices[route];
        if (is_int8_mask[route] != 0u) {
            if (tid == 0) token_scale_pool[dest] = scale;
            for (int col = tid; col < width; col += blockDim.x) {
                const float value =
                    __half2float(x[static_cast<std::int64_t>(token) * width + col]);
                int quantized = __float2int_rn(__fdiv_rn(value, scale));
                quantized = max(-128, min(127, quantized));
                int8_in_pool[static_cast<std::int64_t>(dest) * width + col] =
                    static_cast<std::int8_t>(quantized);
            }
        } else {
            for (int col = tid; col < width; col += blockDim.x) {
                fp16_in_pool[static_cast<std::int64_t>(dest) * width + col] =
                    x[static_cast<std::int64_t>(token) * width + col];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Vectorized Gated-FFN intermediate activation kernels.
// -----------------------------------------------------------------------------
__global__ void swiglu_fp16_vector_kernel(const __half* __restrict__ gate,
                                           const __half* __restrict__ up,
                                           __half* __restrict__ out,
                                           int64_t vector_count) {
    const int64_t index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= vector_count) return;
    const float4 g = reinterpret_cast<const float4*>(gate)[index];
    const float4 u = reinterpret_cast<const float4*>(up)[index];
    const __half* gv = reinterpret_cast<const __half*>(&g);
    const __half* uv = reinterpret_cast<const __half*>(&u);
    float4 result;
    __half* rv = reinterpret_cast<__half*>(&result);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        rv[j] = __float2half_rn(silu_device(__half2float(gv[j])) * __half2float(uv[j]));
    }
    reinterpret_cast<float4*>(out)[index] = result;
}

__global__ void swiglu_fp16_scalar_kernel(const __half* __restrict__ gate,
                                           const __half* __restrict__ up,
                                           __half* __restrict__ out,
                                           int64_t total) {
    const int64_t index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    out[index] = __float2half_rn(
        silu_device(__half2float(gate[index])) * __half2float(up[index]));
}

__global__ void dequant_swiglu_quant_vector_kernel(
    const std::int32_t* __restrict__ gate,
    const std::int32_t* __restrict__ up,
    const float* __restrict__ token_scale,
    const float* __restrict__ s_gate,
    const float* __restrict__ s_up,
    std::int8_t* __restrict__ out,
    float* __restrict__ out_scale,
    int width) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float shared_max[kThreads / 32];
    const float ts = token_scale[row];
    const std::int64_t row_offset = static_cast<std::int64_t>(row) * width;

    float local_max = 0.0f;
    for (int base = tid * 8; base < width; base += blockDim.x * 8) {
        const int4 g0 = *reinterpret_cast<const int4*>(gate + row_offset + base);
        const int4 g1 = *reinterpret_cast<const int4*>(gate + row_offset + base + 4);
        const int4 u0 = *reinterpret_cast<const int4*>(up + row_offset + base);
        const int4 u1 = *reinterpret_cast<const int4*>(up + row_offset + base + 4);
        const float4 sg0 = *reinterpret_cast<const float4*>(s_gate + base);
        const float4 sg1 = *reinterpret_cast<const float4*>(s_gate + base + 4);
        const float4 su0 = *reinterpret_cast<const float4*>(s_up + base);
        const float4 su1 = *reinterpret_cast<const float4*>(s_up + base + 4);
        const int* gp = reinterpret_cast<const int*>(&g0);
        const int* upv = reinterpret_cast<const int*>(&u0);
        const float* sgp = reinterpret_cast<const float*>(&sg0);
        const float* sup = reinterpret_cast<const float*>(&su0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gi = j < 4 ? gp[j] : reinterpret_cast<const int*>(&g1)[j - 4];
            const int ui = j < 4 ? upv[j] : reinterpret_cast<const int*>(&u1)[j - 4];
            const float sgj = j < 4 ? sgp[j] : reinterpret_cast<const float*>(&sg1)[j - 4];
            const float suj = j < 4 ? sup[j] : reinterpret_cast<const float*>(&su1)[j - 4];
            const float g = static_cast<float>(gi) * ts * sgj;
            const float u = static_cast<float>(ui) * ts * suj;
            local_max = fmaxf(local_max, fabsf(silu_device(g) * u));
        }
    }

    local_max = warp_max(local_max);
    if ((tid & 31) == 0) shared_max[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0) {
        float maximum = 0.0f;
        for (int i = 0; i < blockDim.x / 32; ++i) {
            maximum = fmaxf(maximum, shared_max[i]);
        }
        shared_max[0] = fmaxf(maximum / 127.0f, 1e-8f);
    }
    __syncthreads();
    const float scale = shared_max[0];
    if (tid == 0) out_scale[row] = scale;

    for (int base = tid * 8; base < width; base += blockDim.x * 8) {
        const int4 g0 = *reinterpret_cast<const int4*>(gate + row_offset + base);
        const int4 g1 = *reinterpret_cast<const int4*>(gate + row_offset + base + 4);
        const int4 u0 = *reinterpret_cast<const int4*>(up + row_offset + base);
        const int4 u1 = *reinterpret_cast<const int4*>(up + row_offset + base + 4);
        const float4 sg0 = *reinterpret_cast<const float4*>(s_gate + base);
        const float4 sg1 = *reinterpret_cast<const float4*>(s_gate + base + 4);
        const float4 su0 = *reinterpret_cast<const float4*>(s_up + base);
        const float4 su1 = *reinterpret_cast<const float4*>(s_up + base + 4);
        alignas(8) int8_t packed[8];
        const int* gp = reinterpret_cast<const int*>(&g0);
        const int* upv = reinterpret_cast<const int*>(&u0);
        const float* sgp = reinterpret_cast<const float*>(&sg0);
        const float* sup = reinterpret_cast<const float*>(&su0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gi = j < 4 ? gp[j] : reinterpret_cast<const int*>(&g1)[j - 4];
            const int ui = j < 4 ? upv[j] : reinterpret_cast<const int*>(&u1)[j - 4];
            const float sgj = j < 4 ? sgp[j] : reinterpret_cast<const float*>(&sg1)[j - 4];
            const float suj = j < 4 ? sup[j] : reinterpret_cast<const float*>(&su1)[j - 4];
            const float g = static_cast<float>(gi) * ts * sgj;
            const float u = static_cast<float>(ui) * ts * suj;
            int quantized = __float2int_rn(__fdiv_rn(silu_device(g) * u, scale));
            quantized = max(-128, min(127, quantized));
            packed[j] = static_cast<std::int8_t>(quantized);
        }
        *reinterpret_cast<int2*>(out + row_offset + base) =
            *reinterpret_cast<const int2*>(packed);
    }
}

__global__ void dequant_swiglu_quant_scalar_kernel(
    const std::int32_t* __restrict__ gate,
    const std::int32_t* __restrict__ up,
    const float* __restrict__ token_scale,
    const float* __restrict__ s_gate,
    const float* __restrict__ s_up,
    std::int8_t* __restrict__ out,
    float* __restrict__ out_scale,
    int width) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float shared_max[kThreads / 32];
    const float ts = token_scale[row];
    const std::int64_t row_offset = static_cast<std::int64_t>(row) * width;
    float local_max = 0.0f;
    for (int col = tid; col < width; col += blockDim.x) {
        const float g = static_cast<float>(gate[row_offset + col]) * ts * s_gate[col];
        const float u = static_cast<float>(up[row_offset + col]) * ts * s_up[col];
        local_max = fmaxf(local_max, fabsf(silu_device(g) * u));
    }
    local_max = warp_max(local_max);
    if ((tid & 31) == 0) shared_max[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0) {
        float maximum = 0.0f;
        for (int i = 0; i < blockDim.x / 32; ++i) {
            maximum = fmaxf(maximum, shared_max[i]);
        }
        shared_max[0] = fmaxf(maximum / 127.0f, 1e-8f);
    }
    __syncthreads();
    const float scale = shared_max[0];
    if (tid == 0) out_scale[row] = scale;
    for (int col = tid; col < width; col += blockDim.x) {
        const float g = static_cast<float>(gate[row_offset + col]) * ts * s_gate[col];
        const float u = static_cast<float>(up[row_offset + col]) * ts * s_up[col];
        int quantized = __float2int_rn(__fdiv_rn(silu_device(g) * u, scale));
        quantized = max(-128, min(127, quantized));
        out[row_offset + col] = static_cast<std::int8_t>(quantized);
    }
}

}  // namespace

void fused_quant_and_vectorized_permute_cuda(
    const __half* x,
    const std::int32_t* dest_row_indices,
    const std::uint8_t* is_int8_mask,
    __half* fp16_in_pool,
    std::int8_t* int8_in_pool,
    float* token_scale_pool,
    int num_tokens,
    int width,
    int top_k,
    cudaStream_t stream) {
    if (x == nullptr || dest_row_indices == nullptr || is_int8_mask == nullptr) {
        throw std::invalid_argument("fused_quant_and_vectorized_permute_cuda: null pointer");
    }
    if (num_tokens <= 0 || width <= 0 || top_k <= 0) {
        throw std::invalid_argument("fused_quant_and_vectorized_permute_cuda: invalid dimensions");
    }

    const bool aligned_16 = is_aligned(x, 16) &&
                            is_aligned(fp16_in_pool, 16) &&
                            is_aligned(int8_in_pool, 16);
    if (aligned_16 && width == 4096) {
        fused_quant_permute_reg_cached_kernel<2><<<num_tokens, 256, 0, stream>>>(
            x, dest_row_indices, is_int8_mask, fp16_in_pool, int8_in_pool,
            token_scale_pool, width, top_k);
    } else if (aligned_16 && width == 2048) {
        fused_quant_permute_reg_cached_kernel<1><<<num_tokens, 256, 0, stream>>>(
            x, dest_row_indices, is_int8_mask, fp16_in_pool, int8_in_pool,
            token_scale_pool, width, top_k);
    } else if (aligned_16 && width == 1024) {
        fused_quant_permute_reg_cached_kernel<1><<<num_tokens, 128, 0, stream>>>(
            x, dest_row_indices, is_int8_mask, fp16_in_pool, int8_in_pool,
            token_scale_pool, width, top_k);
    } else {
        fused_quant_permute_generic_kernel<<<num_tokens, kThreads, 0, stream>>>(
            x, dest_row_indices, is_int8_mask, fp16_in_pool, int8_in_pool,
            token_scale_pool, width, top_k);
    }
    CHECK_LAST_CUDA_ERROR();
}

void vectorized_swiglu_fp16_cuda(const __half* gate,
                                 const __half* up,
                                 __half* out,
                                 int rows,
                                 int width,
                                 cudaStream_t stream) {
    if (rows < 0 || width <= 0) {
        throw std::invalid_argument("vectorized_swiglu_fp16_cuda: invalid dimensions");
    }
    if (rows == 0) return;
    const int64_t total = static_cast<int64_t>(rows) * width;
    const bool aligned_16 = is_aligned(gate, 16) &&
                            is_aligned(up, 16) &&
                            is_aligned(out, 16);
    if (width % 8 == 0 && aligned_16) {
        const int64_t vectors = total / 8;
        const int blocks = static_cast<int>((vectors + kThreads - 1) / kThreads);
        swiglu_fp16_vector_kernel<<<blocks, kThreads, 0, stream>>>(
            gate, up, out, vectors);
    } else {
        const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
        swiglu_fp16_scalar_kernel<<<blocks, kThreads, 0, stream>>>(
            gate, up, out, total);
    }
    CHECK_LAST_CUDA_ERROR();
}

void vectorized_dequant_swiglu_quant_cuda(const std::int32_t* gate,
                                          const std::int32_t* up,
                                          const float* token_scale,
                                          const float* s_gate,
                                          const float* s_up,
                                          std::int8_t* out,
                                          float* out_scale,
                                          int rows,
                                          int width,
                                          cudaStream_t stream) {
    if (rows < 0 || width <= 0) {
        throw std::invalid_argument("vectorized_dequant_swiglu_quant_cuda: invalid dimensions");
    }
    if (rows == 0) return;
    const bool aligned = is_aligned(gate, 16) &&
                         is_aligned(up, 16) &&
                         is_aligned(s_gate, 16) &&
                         is_aligned(s_up, 16) &&
                         is_aligned(out, 8);
    if (width % 8 == 0 && aligned) {
        dequant_swiglu_quant_vector_kernel<<<rows, kThreads, 0, stream>>>(
            gate, up, token_scale, s_gate, s_up, out, out_scale, width);
    } else {
        dequant_swiglu_quant_scalar_kernel<<<rows, kThreads, 0, stream>>>(
            gate, up, token_scale, s_gate, s_up, out, out_scale, width);
    }
    CHECK_LAST_CUDA_ERROR();
}

}  // namespace mini_dynamoe
