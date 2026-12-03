#pragma once
// =============================================================================
// DualMoE :: FusedRouterAndScan
// =============================================================================
#include <cstdint>
#include <cuda_runtime.h>

namespace mini_dynamoe {

// Fused gate softmax + Top-K + DynaMo policy + dual-precision offsets/dest.
// logits may be float32 or float16 (selected by logits_is_half).
// expert_sig has E floats; sig_threshold < 0 disables the significance rule.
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
    cudaStream_t stream = nullptr);

}  // namespace mini_dynamoe
