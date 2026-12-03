#include "kernels/fused_router_scan.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "utils/cuda_utils.h"

namespace mini_dynamoe {
namespace {

constexpr int kWarpsPerBlock = 8;
constexpr int kThreads = kWarpsPerBlock * 32;
constexpr float kNegInf = -__builtin_huge_valf();

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__global__ void router_topk_kernel(const void* logits,
                                   bool logits_is_half,
                                   int num_tokens,
                                   int num_experts,
                                   int top_k,
                                   std::int32_t* topk_ids,
                                   float* topk_weights) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * kWarpsPerBlock + warp_in_block;
    if (token >= num_tokens) return;

    float value = kNegInf;
    if (lane < num_experts) {
        if (logits_is_half) {
            value = __half2float(
                reinterpret_cast<const __half*>(logits)[token * num_experts + lane]);
        } else {
            value = reinterpret_cast<const float*>(logits)[token * num_experts + lane];
        }
    }

    const float max_logit = warp_max(value);
    const float exp_value = lane < num_experts ? __expf(value - max_logit) : 0.0f;
    const float sum_exp = warp_sum(exp_value);
    float probability = lane < num_experts ? exp_value / sum_exp : kNegInf;

    float selected[32];
#pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
        float best_probability = probability;
        int best_expert = lane;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_probability =
                __shfl_xor_sync(0xffffffffu, best_probability, offset);
            const int other_expert = __shfl_xor_sync(0xffffffffu, best_expert, offset);
            if (other_probability > best_probability ||
                (other_probability == best_probability && other_expert < best_expert)) {
                best_probability = other_probability;
                best_expert = other_expert;
            }
        }
        const int safe_expert = max(0, min(best_expert, num_experts - 1));
        if (lane == 0) {
            selected[k] = best_probability;
            topk_ids[token * top_k + k] = safe_expert;
        }
        if (lane == safe_expert) {
            probability = kNegInf;
        }
    }

    if (lane == 0) {
        float selected_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) selected_sum += selected[k];
        const float inv_sum = selected_sum > 0.0f ? 1.0f / selected_sum : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_weights[token * top_k + k] = selected[k] * inv_sum;
        }
    }
}

__global__ void router_scan_kernel(const std::int32_t* topk_ids,
                                   const float* topk_weights,
                                   const float* expert_sig,
                                   int num_tokens,
                                   int num_experts,
                                   int top_k,
                                   float gate_threshold_tau,
                                   int expert_capacity_limit,
                                   float sig_threshold,
                                   std::uint8_t* is_int8_mask,
                                   std::int32_t* reason_codes,
                                   std::int32_t* fp16_counts,
                                   std::int32_t* int8_counts,
                                   std::int32_t* fp16_expert_offsets,
                                   std::int32_t* int8_expert_offsets,
                                   std::int32_t* dest_row_indices) {
    __shared__ int fp16_shared[32];
    __shared__ int int8_shared[32];
    __shared__ int fp16_prefix[32];
    __shared__ int int8_prefix[32];
    __shared__ int fp16_cursor[32];
    __shared__ int int8_cursor[32];

    const int tid = threadIdx.x;
    if (tid < num_experts) {
        fp16_shared[tid] = 0;
        int8_shared[tid] = 0;
    }
    __syncthreads();

    // Deterministic token-major policy pass. This mirrors the Python
    // DynamoSwitchPolicy loop exactly, including FP16-only capacity counts.
    if (tid == 0) {
        const int routes = num_tokens * top_k;
        for (int route = 0; route < routes; ++route) {
            const int expert = topk_ids[route];
            const float weight = topk_weights[route];
            int reason = 0;
            bool int8 = false;

            if (weight < gate_threshold_tau) {
                int8 = true;
                reason = 1;  // low confidence
            } else if (fp16_shared[expert] >= expert_capacity_limit) {
                int8 = true;
                reason = 2;  // capacity overflow
            } else if (sig_threshold >= 0.0f && expert_sig[expert] < sig_threshold) {
                int8 = true;
                reason = 3;  // low significance
            } else {
                fp16_shared[expert] += 1;
            }

            is_int8_mask[route] = int8 ? 1u : 0u;
            reason_codes[route] = reason;
            if (int8) int8_shared[expert] += 1;
        }
    }
    __syncthreads();

    if (tid < num_experts) {
        fp16_counts[tid] = fp16_shared[tid];
        int8_counts[tid] = int8_shared[tid];
        fp16_prefix[tid] = fp16_shared[tid];
        int8_prefix[tid] = int8_shared[tid];
    }
    __syncthreads();

    // Shared-memory inclusive prefix scan over E <= 32 experts.
    for (int stride = 1; stride < num_experts; stride <<= 1) {
        int fp16_add = 0;
        int int8_add = 0;
        if (tid < num_experts && tid >= stride) {
            fp16_add = fp16_prefix[tid - stride];
            int8_add = int8_prefix[tid - stride];
        }
        __syncthreads();
        if (tid < num_experts) {
            fp16_prefix[tid] += fp16_add;
            int8_prefix[tid] += int8_add;
        }
        __syncthreads();
    }

    if (tid == 0) {
        fp16_expert_offsets[0] = 0;
        int8_expert_offsets[0] = 0;
    }
    if (tid < num_experts) {
        fp16_expert_offsets[tid + 1] = fp16_prefix[tid];
        int8_expert_offsets[tid + 1] = int8_prefix[tid];
        fp16_cursor[tid] = (tid == 0) ? 0 : fp16_prefix[tid - 1];
        int8_cursor[tid] = (tid == 0) ? 0 : int8_prefix[tid - 1];
    }
    __syncthreads();

    // Deterministic destination-row assignment in the same route order.
    if (tid == 0) {
        const int routes = num_tokens * top_k;
        for (int route = 0; route < routes; ++route) {
            const int expert = topk_ids[route];
            if (is_int8_mask[route]) {
                dest_row_indices[route] = int8_cursor[expert];
                int8_cursor[expert] += 1;
            } else {
                dest_row_indices[route] = fp16_cursor[expert];
                fp16_cursor[expert] += 1;
            }
        }
    }
}

}  // namespace

void fused_router_and_scan_cuda(
    const void* logits,
    bool logits_is_half,
    int num_tokens,
    int num_experts,
    int top_k,
    float gate_threshold_tau,
    int expert_capacity_limit,
    const float* expert_sig,
    float sig_threshold,
    std::int32_t* topk_ids,
    float* topk_weights,
    std::uint8_t* is_int8_mask,
    std::int32_t* reason_codes,
    std::int32_t* fp16_counts,
    std::int32_t* int8_counts,
    std::int32_t* fp16_expert_offsets,
    std::int32_t* int8_expert_offsets,
    std::int32_t* dest_row_indices,
    cudaStream_t stream) {
    if (logits == nullptr || expert_sig == nullptr || topk_ids == nullptr ||
        topk_weights == nullptr || is_int8_mask == nullptr ||
        reason_codes == nullptr || fp16_counts == nullptr ||
        int8_counts == nullptr || fp16_expert_offsets == nullptr ||
        int8_expert_offsets == nullptr || dest_row_indices == nullptr) {
        throw std::invalid_argument("fused_router_and_scan_cuda: null pointer");
    }
    if (num_tokens <= 0 || num_experts < 2 || num_experts > 32 ||
        top_k < 1 || top_k > num_experts) {
        throw std::invalid_argument("fused_router_and_scan_cuda: invalid dimensions");
    }
    if (expert_capacity_limit < 0) {
        throw std::invalid_argument("fused_router_and_scan_cuda: negative capacity");
    }

    const int blocks = (num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock;
    router_topk_kernel<<<blocks, kThreads, 0, stream>>>(
        logits, logits_is_half, num_tokens, num_experts, top_k,
        topk_ids, topk_weights);
    CHECK_LAST_CUDA_ERROR();

    router_scan_kernel<<<1, kThreads, 0, stream>>>(
        topk_ids, topk_weights, expert_sig, num_tokens, num_experts, top_k,
        gate_threshold_tau, expert_capacity_limit, sig_threshold,
        is_int8_mask, reason_codes, fp16_counts, int8_counts,
        fp16_expert_offsets, int8_expert_offsets, dest_row_indices);
    CHECK_LAST_CUDA_ERROR();
}

}  // namespace mini_dynamoe
