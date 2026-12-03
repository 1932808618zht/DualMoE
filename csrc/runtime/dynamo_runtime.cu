#include "runtime/dynamo_runtime.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "kernels/fused_quant_permute.h"
#include "kernels/fused_router_scan.h"
#include "kernels/fused_unpermute_dequant.h"
#include "runtime/cublas_gemm.h"
#include "utils/cuda_utils.h"

namespace mini_dynamoe {
namespace {

int checked_total(const std::vector<std::int32_t>& offsets) {
    if (offsets.empty()) {
        throw std::invalid_argument("offsets must have E+1 entries");
    }
    if (offsets.front() != 0) {
        throw std::invalid_argument("offsets must start at zero");
    }
    for (std::size_t i = 1; i < offsets.size(); ++i) {
        if (offsets[i] < offsets[i - 1]) {
            throw std::invalid_argument("offsets must be non-decreasing");
        }
    }
    return offsets.back();
}

}  // namespace

DynamoRuntime::DynamoRuntime(std::shared_ptr<DualPrecisionExpertPool> pool,
                             int num_streams)
    : pool_(std::move(pool)), num_streams_(num_streams) {
    if (!pool_) {
        throw std::invalid_argument("DynamoRuntime: null pool");
    }
    if (num_streams_ < 1) {
        throw std::invalid_argument("DynamoRuntime: num_streams must be >= 1");
    }

    streams_.resize(num_streams_, nullptr);
    handles_.resize(num_streams_, nullptr);
    done_events_.resize(num_streams_, nullptr);

    try {
        CHECK_CUDA(cudaEventCreateWithFlags(&fork_event_, cudaEventDisableTiming));
        for (int i = 0; i < num_streams_; ++i) {
            CHECK_CUDA(cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking));
            CHECK_CUBLAS(cublasCreate(&handles_[i]));
            CHECK_CUBLAS(cublasSetStream(handles_[i], streams_[i]));
            CHECK_CUDA(cudaEventCreateWithFlags(&done_events_[i], cudaEventDisableTiming));
        }
    } catch (...) {
        destroy_resources();
        throw;
    }
}

void DynamoRuntime::destroy_resources() noexcept {
    for (auto& handle : handles_) {
        if (handle != nullptr) {
            cublasDestroy(handle);
            handle = nullptr;
        }
    }
    for (auto& event : done_events_) {
        if (event != nullptr) {
            cudaEventDestroy(event);
            event = nullptr;
        }
    }
    if (fork_event_ != nullptr) {
        cudaEventDestroy(fork_event_);
        fork_event_ = nullptr;
    }
    for (auto& stream : streams_) {
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
}

DynamoRuntime::~DynamoRuntime() noexcept { destroy_resources(); }

void DynamoRuntime::dispatch_dual_pool_linear_raw(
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
    cudaStream_t main_stream) {
    if (num_experts < 0) {
        throw std::invalid_argument("dispatch: num_experts must be >= 0");
    }
    if (static_cast<int>(fp16_offsets.size()) != num_experts + 1 ||
        static_cast<int>(int8_offsets.size()) != num_experts + 1) {
        throw std::invalid_argument("dispatch: offsets must have E+1 entries");
    }
    checked_total(fp16_offsets);
    checked_total(int8_offsets);
    if (n_out <= 0 || k_in <= 0) {
        throw std::invalid_argument("dispatch: n_out and k_in must be positive");
    }

    CHECK_CUDA(cudaEventRecord(fork_event_, main_stream));

    std::vector<bool> used(num_streams_, false);
    next_slot_ = 0;
    auto acquire_slot = [this, &used]() {
        const int slot = next_slot_ % num_streams_;
        next_slot_ += 1;
        used[slot] = true;
        return slot;
    };

    for (int expert = 0; expert < num_experts; ++expert) {
        const int fp16_begin = fp16_offsets[expert];
        const int fp16_rows = fp16_offsets[expert + 1] - fp16_begin;
        if (fp16_rows > 0) {
            const int slot = acquire_slot();
            CHECK_CUDA(cudaStreamWaitEvent(streams_[slot], fork_event_, 0));
            cublas_gemm_fp16(
                handles_[slot],
                fp16_in + static_cast<int64_t>(fp16_begin) * k_in,
                w_fp16 + static_cast<int64_t>(expert) * n_out * k_in,
                fp16_out + static_cast<int64_t>(fp16_begin) * n_out,
                fp16_rows, n_out, k_in);
            CHECK_CUDA(cudaEventRecord(done_events_[slot], streams_[slot]));
        }

        const int int8_begin = int8_offsets[expert];
        const int int8_rows = int8_offsets[expert + 1] - int8_begin;
        if (int8_rows > 0) {
            const int slot = acquire_slot();
            CHECK_CUDA(cudaStreamWaitEvent(streams_[slot], fork_event_, 0));
            cublas_gemm_int8_int32(
                handles_[slot],
                int8_in + static_cast<int64_t>(int8_begin) * k_in,
                w_int8 + static_cast<int64_t>(expert) * n_out * k_in,
                int32_out + static_cast<int64_t>(int8_begin) * n_out,
                int8_rows, n_out, k_in);
            CHECK_CUDA(cudaEventRecord(done_events_[slot], streams_[slot]));
        }
    }

    for (int slot = 0; slot < num_streams_; ++slot) {
        if (used[slot]) {
            CHECK_CUDA(cudaStreamWaitEvent(main_stream, done_events_[slot], 0));
        }
    }
}

void DynamoRuntime::forward_moe_stage4_raw(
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
    __half* out_ptr) {
    const int E = pool_->num_experts();
    const int H = pool_->d_model();
    const int I = pool_->d_ff();
    if (static_cast<int>(fp16_offsets.size()) != E + 1 ||
        static_cast<int>(int8_offsets.size()) != E + 1) {
        throw std::invalid_argument("forward_moe: offsets must have E+1 entries");
    }
    const int fp16_total = checked_total(fp16_offsets);
    const int int8_total = checked_total(int8_offsets);
    if (fp16_total + int8_total > pool_->max_routes()) {
        throw std::invalid_argument("forward_moe: route count exceeds pool capacity");
    }
    if (num_tokens <= 0 || top_k <= 0 ||
        num_tokens * top_k != fp16_total + int8_total) {
        throw std::invalid_argument("forward_moe: token/top_k/offsets mismatch");
    }
    if (num_tokens > pool_->max_tokens()) {
        throw std::invalid_argument("forward_moe: num_tokens exceeds pool capacity");
    }

    // Gate and Up projections: [., H] -> [., I], multi-stream dual precision.
    dispatch_dual_pool_linear_raw(
        fp16_in, int8_in,
        pool_->w_gate_fp16(), pool_->w_gate_int8(),
        pool_->fp16_hidden_pool(), pool_->int32_gate_pool(),
        fp16_offsets, int8_offsets,
        E, I, H, main_stream);
    dispatch_dual_pool_linear_raw(
        fp16_in, int8_in,
        pool_->w_up_fp16(), pool_->w_up_int8(),
        pool_->fp16_up_pool(), pool_->int32_up_pool(),
        fp16_offsets, int8_offsets,
        E, I, H, main_stream);

    // Vectorized intermediate activation and INT8 requantization.
    if (fp16_total > 0) {
        vectorized_swiglu_fp16_cuda(
            pool_->fp16_hidden_pool(), pool_->fp16_up_pool(),
            pool_->fp16_hidden_pool(), fp16_total, I, main_stream);
    }

    if (int8_total > 0) {
        for (int expert = 0; expert < E; ++expert) {
            const int begin = int8_offsets[expert];
            const int rows = int8_offsets[expert + 1] - begin;
            if (rows <= 0) continue;
            vectorized_dequant_swiglu_quant_cuda(
                pool_->int32_gate_pool() + static_cast<int64_t>(begin) * I,
                pool_->int32_up_pool() + static_cast<int64_t>(begin) * I,
                token_scales + begin,
                pool_->s_gate() + static_cast<int64_t>(expert) * I,
                pool_->s_up() + static_cast<int64_t>(expert) * I,
                pool_->int8_hidden_pool() + static_cast<int64_t>(begin) * I,
                pool_->hidden_scale_pool() + begin,
                rows, I, main_stream);
        }
    }

    // Down projection: [., I] -> [., H].
    dispatch_dual_pool_linear_raw(
        pool_->fp16_hidden_pool(), pool_->int8_hidden_pool(),
        pool_->w_down_fp16(), pool_->w_down_int8(),
        pool_->fp16_out_pool(), pool_->int32_out_pool(),
        fp16_offsets, int8_offsets,
        E, H, I, main_stream);

    // Vectorized unpermute + dual-factor dequant + Top-K reduction.
    __half* dst = (out_ptr != nullptr) ? out_ptr : pool_->fp16_final_pool();
    fused_unpermute_dequant_cuda(
        pool_->fp16_out_pool(), pool_->int32_out_pool(),
        pool_->hidden_scale_pool(), pool_->s_down(),
        topk_ids, topk_weights, dest_rows, is_int8_mask,
        dst, num_tokens, top_k, H, main_stream);
    CHECK_LAST_CUDA_ERROR();
}

void DynamoRuntime::forward_moe_cuda_raw(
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
    __half* out_ptr) {
    forward_moe_stage4_raw(
        fp16_in, int8_in, token_scales,
        fp16_offsets, int8_offsets,
        topk_ids, topk_weights, dest_rows, is_int8_mask,
        num_tokens, top_k, main_stream, out_ptr);
}

void DynamoRuntime::forward_moe_from_logits_raw(
    const __half* x,
    const void* logits,
    bool logits_is_half,
    const float* expert_sig,
    int num_tokens,
    float gate_threshold_tau,
    int expert_capacity_limit,
    float sig_threshold,
    __half* out_ptr,
    cudaStream_t main_stream) {
    if (x == nullptr || logits == nullptr || expert_sig == nullptr) {
        throw std::invalid_argument(
            "forward_moe_from_logits_raw: null input pointer");
    }
    const int E = pool_->num_experts();
    const int K = pool_->top_k();
    const int H = pool_->d_model();
    if (num_tokens <= 0 || num_tokens > pool_->max_tokens()) {
        throw std::invalid_argument(
            "forward_moe_from_logits_raw: num_tokens out of pool range");
    }
    if (expert_capacity_limit < 0) {
        expert_capacity_limit = static_cast<int>(
            1.25 * static_cast<double>(num_tokens) * K / static_cast<double>(E));
    }

    // Step 1: Fused router + policy scan directly into Arena routing slices.
    fused_router_and_scan_cuda(
        logits, logits_is_half, num_tokens, E, K,
        gate_threshold_tau, expert_capacity_limit,
        expert_sig, sig_threshold,
        pool_->topk_ids(),
        pool_->topk_weights(),
        pool_->is_int8_mask(),
        pool_->reason_codes(),
        pool_->fp16_counts(),
        pool_->int8_counts(),
        pool_->fp16_offsets(),
        pool_->int8_offsets(),
        pool_->dest_row_indices(),
        main_stream);

    // Step 2: Zero-sync fused quantization and vectorized permute into Arena pools.
    fused_quant_and_vectorized_permute_cuda(
        x,
        pool_->dest_row_indices(),
        pool_->is_int8_mask(),
        pool_->fp16_in_pool(),
        pool_->int8_in_pool(),
        pool_->token_scale_pool(),
        num_tokens, H, K,
        main_stream);

    // Step 3: Async D2H copy of expert offsets into pinned host buffer + single sync.
    const std::size_t offset_bytes =
        static_cast<std::size_t>(E + 1) * sizeof(std::int32_t);
    CHECK_CUDA(cudaMemcpyAsync(
        pool_->host_fp16_offsets(), pool_->fp16_offsets(),
        offset_bytes, cudaMemcpyDeviceToHost, main_stream));
    CHECK_CUDA(cudaMemcpyAsync(
        pool_->host_int8_offsets(), pool_->int8_offsets(),
        offset_bytes, cudaMemcpyDeviceToHost, main_stream));
    CHECK_CUDA(cudaStreamSynchronize(main_stream));

    std::vector<std::int32_t> fp16_offsets(
        pool_->host_fp16_offsets(), pool_->host_fp16_offsets() + (E + 1));
    std::vector<std::int32_t> int8_offsets(
        pool_->host_int8_offsets(), pool_->host_int8_offsets() + (E + 1));

    // Step 4: Multi-stream Gate/Up -> SwiGLU -> Down -> Fused Unpermute.
    forward_moe_cuda_raw(
        pool_->fp16_in_pool(),
        pool_->int8_in_pool(),
        pool_->token_scale_pool(),
        fp16_offsets,
        int8_offsets,
        pool_->topk_ids(),
        pool_->topk_weights(),
        pool_->dest_row_indices(),
        pool_->is_int8_mask(),
        num_tokens, K, main_stream, out_ptr);
}

}  // namespace mini_dynamoe
