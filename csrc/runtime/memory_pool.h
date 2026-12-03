#pragma once
// =============================================================================
// DualMoE :: DualPrecisionExpertPool
//
// Single cudaMalloc arena with 30 slices (256-byte aligned):
//   * 9 resident FP16 / INT8 expert weight and per-channel scale buffers
//   * 12 FP16 / INT8 / INT32 activation and output workspace buffers
//   * 9 routing metadata buffers (Top-K, precision mask, counts, offsets, dest)
// Plus a pinned host offset buffer for async D2H offset readback.
// =============================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mini_dynamoe {

struct DualPrecisionPoolConfig {
    int num_experts = 8;
    int max_tokens = 512;
    int top_k = 2;
    int d_model = 1024;
    int d_ff = 2816;
};

class DualPrecisionExpertPool {
public:
    explicit DualPrecisionExpertPool(const DualPrecisionPoolConfig& config);
    ~DualPrecisionExpertPool() noexcept;

    DualPrecisionExpertPool(const DualPrecisionExpertPool&) = delete;
    DualPrecisionExpertPool& operator=(const DualPrecisionExpertPool&) = delete;
    DualPrecisionExpertPool(DualPrecisionExpertPool&& other) noexcept;
    DualPrecisionExpertPool& operator=(DualPrecisionExpertPool&& other) noexcept;

    // ---- diagnostics ----
    std::size_t total_allocated_bytes() const { return total_bytes_; }
    int num_slices() const { return static_cast<int>(slices_.size()); }
    bool check_all_aligned_256() const;
    std::vector<std::pair<std::string, std::uintptr_t>> slice_addresses() const;

    // ---- configuration ----
    int num_experts() const { return config_.num_experts; }
    int max_tokens() const { return config_.max_tokens; }
    int top_k() const { return config_.top_k; }
    int max_routes() const { return max_routes_; }
    int d_model() const { return config_.d_model; }
    int d_ff() const { return config_.d_ff; }
    int device_index() const { return device_index_; }

    // ---- weight loading (device-to-device) ----
    void load_weights_raw(const void* w_gate_fp16,
                          const void* w_up_fp16,
                          const void* w_down_fp16,
                          const void* w_gate_int8,
                          const void* w_up_int8,
                          const void* w_down_int8,
                          const void* s_gate,
                          const void* s_up,
                          const void* s_down);

    // ---- weight views (9 slices) ----
    __half* w_gate_fp16() { return buffers_.w_gate_fp16; }
    __half* w_up_fp16() { return buffers_.w_up_fp16; }
    __half* w_down_fp16() { return buffers_.w_down_fp16; }
    std::int8_t* w_gate_int8() { return buffers_.w_gate_int8; }
    std::int8_t* w_up_int8() { return buffers_.w_up_int8; }
    std::int8_t* w_down_int8() { return buffers_.w_down_int8; }
    float* s_gate() { return buffers_.s_gate; }
    float* s_up() { return buffers_.s_up; }
    float* s_down() { return buffers_.s_down; }

    // ---- activation workspaces (12 slices) ----
    __half* fp16_in_pool() { return buffers_.fp16_in_pool; }
    std::int8_t* int8_in_pool() { return buffers_.int8_in_pool; }
    float* token_scale_pool() { return buffers_.token_scale_pool; }
    __half* fp16_hidden_pool() { return buffers_.fp16_hidden_pool; }
    __half* fp16_up_pool() { return buffers_.fp16_up_pool; }
    std::int32_t* int32_gate_pool() { return buffers_.int32_gate_pool; }
    std::int32_t* int32_up_pool() { return buffers_.int32_up_pool; }
    std::int8_t* int8_hidden_pool() { return buffers_.int8_hidden_pool; }
    float* hidden_scale_pool() { return buffers_.hidden_scale_pool; }
    __half* fp16_out_pool() { return buffers_.fp16_out_pool; }
    std::int32_t* int32_out_pool() { return buffers_.int32_out_pool; }
    __half* fp16_final_pool() { return buffers_.fp16_final_pool; }

    // ---- routing metadata workspaces (9 slices) ----
    std::int32_t* topk_ids() { return buffers_.topk_ids; }
    float* topk_weights() { return buffers_.topk_weights; }
    std::uint8_t* is_int8_mask() { return buffers_.is_int8_mask; }
    std::int32_t* reason_codes() { return buffers_.reason_codes; }
    std::int32_t* fp16_counts() { return buffers_.fp16_counts; }
    std::int32_t* int8_counts() { return buffers_.int8_counts; }
    std::int32_t* fp16_offsets() { return buffers_.fp16_offsets; }
    std::int32_t* int8_offsets() { return buffers_.int8_offsets; }
    std::int32_t* dest_row_indices() { return buffers_.dest_row_indices; }

    // ---- pinned host offset staging ----
    std::int32_t* host_fp16_offsets() { return host_offsets_; }
    std::int32_t* host_int8_offsets() {
        return host_offsets_ != nullptr ? host_offsets_ + (config_.num_experts + 1)
                                        : nullptr;
    }

private:
    struct Buffers {
        __half* w_gate_fp16 = nullptr;
        __half* w_up_fp16 = nullptr;
        __half* w_down_fp16 = nullptr;
        std::int8_t* w_gate_int8 = nullptr;
        std::int8_t* w_up_int8 = nullptr;
        std::int8_t* w_down_int8 = nullptr;
        float* s_gate = nullptr;
        float* s_up = nullptr;
        float* s_down = nullptr;

        __half* fp16_in_pool = nullptr;
        std::int8_t* int8_in_pool = nullptr;
        float* token_scale_pool = nullptr;
        __half* fp16_hidden_pool = nullptr;
        __half* fp16_up_pool = nullptr;
        std::int32_t* int32_gate_pool = nullptr;
        std::int32_t* int32_up_pool = nullptr;
        std::int8_t* int8_hidden_pool = nullptr;
        float* hidden_scale_pool = nullptr;
        __half* fp16_out_pool = nullptr;
        std::int32_t* int32_out_pool = nullptr;
        __half* fp16_final_pool = nullptr;

        std::int32_t* topk_ids = nullptr;
        float* topk_weights = nullptr;
        std::uint8_t* is_int8_mask = nullptr;
        std::int32_t* reason_codes = nullptr;
        std::int32_t* fp16_counts = nullptr;
        std::int32_t* int8_counts = nullptr;
        std::int32_t* fp16_offsets = nullptr;
        std::int32_t* int8_offsets = nullptr;
        std::int32_t* dest_row_indices = nullptr;
    };

    struct Slice {
        std::string name;
        void* pointer = nullptr;
        std::size_t bytes = 0;
        std::size_t offset = 0;
    };

    void allocate();
    void release() noexcept;
    void add_slice(const std::string& name, std::size_t bytes);
    void assign_pointers();

    DualPrecisionPoolConfig config_;
    int max_routes_ = 0;
    int device_index_ = 0;
    void* raw_buffer_ = nullptr;
    std::int32_t* host_offsets_ = nullptr;
    std::size_t total_bytes_ = 0;
    Buffers buffers_{};
    std::vector<Slice> slices_;
};

}  // namespace mini_dynamoe
