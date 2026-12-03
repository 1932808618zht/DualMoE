#pragma once
// =============================================================================
// DualMoE :: Multi-stream DynamoRuntime
// =============================================================================
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "runtime/memory_pool.h"

namespace mini_dynamoe {

class DynamoRuntime {
public:
    explicit DynamoRuntime(std::shared_ptr<DualPrecisionExpertPool> pool,
                           int num_streams = 8);
    ~DynamoRuntime() noexcept;

    DynamoRuntime(const DynamoRuntime&) = delete;
    DynamoRuntime& operator=(const DynamoRuntime&) = delete;

    int num_streams() const { return num_streams_; }
    int num_experts() const { return pool_->num_experts(); }

    // Fork-Join multi-stream projection:
    //   fp16_out[fp16_total, N] = fp16_in[fp16_total, K] @ w_fp16[e].T
    //   int32_out[int8_total, N] = int8_in[int8_total, K] @ w_int8[e].T
    // Offsets are host vectors of length E+1 (control-plane metadata).
    void dispatch_dual_pool_linear_raw(
        const __half* fp16_in,
        const std::int8_t* int8_in,
        const __half* w_fp16,
        const std::int8_t* w_int8,
        __half* fp16_out,
        std::int32_t* int32_out,
        const std::vector<std::int32_t>& fp16_offsets,
        const std::vector<std::int32_t>& int8_offsets,
        int num_experts,
        int n_out,
        int k_in,
        cudaStream_t main_stream);

    // Gated-FFN MoE pipeline on pre-permuted precision pools.
    // Writes to out_ptr if non-null, otherwise pool_->fp16_final_pool().
    void forward_moe_stage4_raw(
        const __half* fp16_in,
        const std::int8_t* int8_in,
        const float* token_scales,
        const std::vector<std::int32_t>& fp16_offsets,
        const std::vector<std::int32_t>& int8_offsets,
        const std::int32_t* topk_ids,
        const float* topk_weights,
        const std::int32_t* dest_rows,
        const std::uint8_t* is_int8_mask,
        int num_tokens,
        int top_k,
        cudaStream_t main_stream,
        __half* out_ptr = nullptr);

    void forward_moe_cuda_raw(
        const __half* fp16_in,
        const std::int8_t* int8_in,
        const float* token_scales,
        const std::vector<std::int32_t>& fp16_offsets,
        const std::vector<std::int32_t>& int8_offsets,
        const std::int32_t* topk_ids,
        const float* topk_weights,
        const std::int32_t* dest_rows,
        const std::uint8_t* is_int8_mask,
        int num_tokens,
        int top_k,
        cudaStream_t main_stream,
        __half* out_ptr = nullptr);

    // Zero-allocation end-to-end MoE pipeline from raw tokens and router logits:
    //   1. fused_router_and_scan_cuda -> Arena routing slices
    //   2. fused_quant_and_vectorized_permute_cuda -> Arena activation pools
    //   3. Single async D2H copy of offsets into pinned host buffer + sync
    //   4. Multi-stream Gate/Up GEMMs -> SwiGLU -> Down GEMMs -> Unpermute
    void forward_moe_from_logits_raw(
        const __half* x,
        const void* logits,
        bool logits_is_half,
        const float* expert_sig,
        int num_tokens,
        float gate_threshold_tau,
        int expert_capacity_limit,
        float sig_threshold,
        __half* out_ptr,
        cudaStream_t main_stream);

    DualPrecisionExpertPool& pool() { return *pool_; }
    const DualPrecisionExpertPool& pool() const { return *pool_; }
    std::shared_ptr<DualPrecisionExpertPool> pool_shared() const { return pool_; }

private:
    void destroy_resources() noexcept;

    std::shared_ptr<DualPrecisionExpertPool> pool_;
    int num_streams_ = 8;
    std::vector<cudaStream_t> streams_;
    std::vector<cublasHandle_t> handles_;
    cudaEvent_t fork_event_ = nullptr;
    std::vector<cudaEvent_t> done_events_;
    int next_slot_ = 0;
};

}  // namespace mini_dynamoe
