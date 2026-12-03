#include "kernels/fused_unpermute_dequant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

__device__ __forceinline__ float dequant_half_round(float raw,
                                                   float token_scale,
                                                   float weight_scale,
                                                   float gate_weight) {
    return __half2float(__float2half_rn(raw * token_scale * weight_scale)) * gate_weight;
}

__global__ void fused_unpermute_dequant_vector_kernel(
    const __half* __restrict__ fp16_out_pool,
    const std::int32_t* __restrict__ int32_out_pool,
    const float* __restrict__ token_scales,
    const float* __restrict__ weight_scales,
    const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const std::int32_t* __restrict__ dest_row_indices,
    const std::uint8_t* __restrict__ is_int8_mask,
    __half* __restrict__ out,
    int top_k,
    int n_out) {
    const int token = blockIdx.x;
    const int col_base = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (col_base + 8 > n_out) return;

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        const int route = token * top_k + k;
        const int dest = dest_row_indices[route];
        const int expert = topk_ids[route];
        const float gate_weight = topk_weights[route];
        if (is_int8_mask[route] != 0u) {
            const int4* raw_ptr = reinterpret_cast<const int4*>(
                int32_out_pool + static_cast<std::int64_t>(dest) * n_out + col_base);
            const int4 raw0 = raw_ptr[0];
            const int4 raw1 = raw_ptr[1];
            const float4* scale_ptr = reinterpret_cast<const float4*>(
                weight_scales + static_cast<std::int64_t>(expert) * n_out + col_base);
            const float4 scale0 = scale_ptr[0];
            const float4 scale1 = scale_ptr[1];
            const float token_scale = token_scales[dest];
            const int* r0 = reinterpret_cast<const int*>(&raw0);
            const int* r1 = reinterpret_cast<const int*>(&raw1);
            const float* s0 = reinterpret_cast<const float*>(&scale0);
            const float* s1 = reinterpret_cast<const float*>(&scale1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int raw = j < 4 ? r0[j] : r1[j - 4];
                const float ws = j < 4 ? s0[j] : s1[j - 4];
                acc[j] += dequant_half_round(
                    static_cast<float>(raw), token_scale, ws, gate_weight);
            }
        } else {
            const float4 values = reinterpret_cast<const float4*>(
                fp16_out_pool + static_cast<std::int64_t>(dest) * n_out + col_base)[0];
            const __half* halves = reinterpret_cast<const __half*>(&values);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] += __half2float(halves[j]) * gate_weight;
            }
        }
    }

    float4 result;
    __half* result_halves = reinterpret_cast<__half*>(&result);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        result_halves[j] = __float2half_rn(acc[j]);
    }
    reinterpret_cast<float4*>(
        out + static_cast<std::int64_t>(token) * n_out + col_base)[0] = result;
}

__global__ void fused_unpermute_dequant_scalar_kernel(
    const __half* __restrict__ fp16_out_pool,
    const std::int32_t* __restrict__ int32_out_pool,
    const float* __restrict__ token_scales,
    const float* __restrict__ weight_scales,
    const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const std::int32_t* __restrict__ dest_row_indices,
    const std::uint8_t* __restrict__ is_int8_mask,
    __half* __restrict__ out,
    int top_k,
    int n_out) {
    const int token = blockIdx.x;
    for (int col = threadIdx.x; col < n_out; col += blockDim.x) {
        float accumulator = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int route = token * top_k + k;
            const int dest = dest_row_indices[route];
            const int expert = topk_ids[route];
            const float gate_weight = topk_weights[route];
            float value;
            if (is_int8_mask[route] != 0u) {
                const float raw = static_cast<float>(
                    int32_out_pool[static_cast<std::int64_t>(dest) * n_out + col]);
                const float token_scale = token_scales[dest];
                const float weight_scale =
                    weight_scales[static_cast<std::int64_t>(expert) * n_out + col];
                value = __half2float(__float2half_rn(raw * token_scale * weight_scale));
            } else {
                value = __half2float(
                    fp16_out_pool[static_cast<std::int64_t>(dest) * n_out + col]);
            }
            accumulator += value * gate_weight;
        }
        out[static_cast<std::int64_t>(token) * n_out + col] =
            __float2half_rn(accumulator);
    }
}

}  // namespace

void fused_unpermute_dequant_cuda(
    const __half* fp16_out_pool,
    const std::int32_t* int32_out_pool,
    const float* token_scales,
    const float* weight_scales,
    const std::int32_t* topk_ids,
    const float* topk_weights,
    const std::int32_t* dest_row_indices,
    const std::uint8_t* is_int8_mask,
    __half* out,
    int num_tokens,
    int top_k,
    int n_out,
    cudaStream_t stream) {
    if (topk_ids == nullptr || topk_weights == nullptr ||
        dest_row_indices == nullptr || is_int8_mask == nullptr || out == nullptr) {
        throw std::invalid_argument("fused_unpermute_dequant_cuda: null pointer");
    }
    if (num_tokens <= 0 || top_k <= 0 || n_out <= 0) {
        throw std::invalid_argument("fused_unpermute_dequant_cuda: invalid dimensions");
    }

    const bool aligned_16 = is_aligned(fp16_out_pool, 16) &&
                            is_aligned(int32_out_pool, 16) &&
                            is_aligned(weight_scales, 16) &&
                            is_aligned(out, 16);
    if (n_out % 8 == 0 && aligned_16) {
        const int blocks_y = (n_out / 8 + kThreads - 1) / kThreads;
        const dim3 grid(num_tokens, blocks_y);
        fused_unpermute_dequant_vector_kernel<<<grid, kThreads, 0, stream>>>(
            fp16_out_pool, int32_out_pool, token_scales, weight_scales,
            topk_ids, topk_weights, dest_row_indices, is_int8_mask,
            out, top_k, n_out);
    } else {
        fused_unpermute_dequant_scalar_kernel<<<num_tokens, kThreads, 0, stream>>>(
            fp16_out_pool, int32_out_pool, token_scales, weight_scales,
            topk_ids, topk_weights, dest_row_indices, is_int8_mask,
            out, top_k, n_out);
    }
    CHECK_LAST_CUDA_ERROR();
}

}  // namespace mini_dynamoe
