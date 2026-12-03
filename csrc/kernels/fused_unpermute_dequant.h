#pragma once
// =============================================================================
// DualMoE :: FusedUnpermuteDequant
// =============================================================================
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mini_dynamoe {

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
    cudaStream_t stream = nullptr);

}  // namespace mini_dynamoe
