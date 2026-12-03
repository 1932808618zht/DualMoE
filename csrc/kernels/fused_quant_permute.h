#pragma once
// =============================================================================
// DualMoE :: FusedQuantAndVectorizedPermute
// =============================================================================
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mini_dynamoe {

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
    cudaStream_t stream = nullptr);

// Gated-FFN intermediate activation kernels (register-cached / float4).
void vectorized_swiglu_fp16_cuda(
    const __half* gate,
    const __half* up,
    __half* out,
    int rows,
    int width,
    cudaStream_t stream = nullptr);

void vectorized_dequant_swiglu_quant_cuda(
    const std::int32_t* gate,
    const std::int32_t* up,
    const float* token_scale,
    const float* s_gate,
    const float* s_up,
    std::int8_t* out,
    float* out_scale,
    int rows,
    int width,
    cudaStream_t stream = nullptr);

}  // namespace mini_dynamoe
