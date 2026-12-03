#include "runtime/memory_pool.h"

#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "utils/cuda_utils.h"

namespace mini_dynamoe {
namespace {
constexpr std::size_t kAlignment = 256;

std::size_t bytes_for(int64_t count, std::size_t element_size) {
    if (count < 0) {
        throw std::invalid_argument("DualPrecisionExpertPool: negative element count");
    }
    return static_cast<std::size_t>(count) * element_size;
}

class DeviceContextGuard {
public:
    explicit DeviceContextGuard(int target_device) : target_device_(target_device) {
        if (cudaGetDevice(&prev_device_) == cudaSuccess &&
            prev_device_ != target_device_) {
            if (cudaSetDevice(target_device_) == cudaSuccess) {
                switched_ = true;
            }
        }
    }
    ~DeviceContextGuard() noexcept {
        if (switched_) {
            cudaSetDevice(prev_device_);
        }
    }
    DeviceContextGuard(const DeviceContextGuard&) = delete;
    DeviceContextGuard& operator=(const DeviceContextGuard&) = delete;

private:
    int prev_device_ = -1;
    int target_device_ = -1;
    bool switched_ = false;
};
}  // namespace

DualPrecisionExpertPool::DualPrecisionExpertPool(
    const DualPrecisionPoolConfig& config)
    : config_(config) {
    if (config_.num_experts <= 0 || config_.max_tokens <= 0 ||
        config_.top_k <= 0 || config_.d_model <= 0 || config_.d_ff <= 0) {
        throw std::invalid_argument(
            "DualPrecisionExpertPool: all config dimensions must be positive");
    }
    max_routes_ = config_.max_tokens * config_.top_k;
    CHECK_CUDA(cudaGetDevice(&device_index_));
    allocate();
}

DualPrecisionExpertPool::~DualPrecisionExpertPool() noexcept { release(); }

DualPrecisionExpertPool::DualPrecisionExpertPool(
    DualPrecisionExpertPool&& other) noexcept {
    *this = std::move(other);
}

DualPrecisionExpertPool& DualPrecisionExpertPool::operator=(
    DualPrecisionExpertPool&& other) noexcept {
    if (this != &other) {
        release();
        config_ = other.config_;
        max_routes_ = other.max_routes_;
        device_index_ = other.device_index_;
        raw_buffer_ = other.raw_buffer_;
        host_offsets_ = other.host_offsets_;
        total_bytes_ = other.total_bytes_;
        buffers_ = other.buffers_;
        slices_ = std::move(other.slices_);

        other.raw_buffer_ = nullptr;
        other.host_offsets_ = nullptr;
        other.total_bytes_ = 0;
        other.max_routes_ = 0;
        other.buffers_ = Buffers{};
        other.slices_.clear();
    }
    return *this;
}

void DualPrecisionExpertPool::release() noexcept {
    DeviceContextGuard guard(device_index_);
    if (raw_buffer_ != nullptr) {
        cudaFree(raw_buffer_);
        raw_buffer_ = nullptr;
    }
    if (host_offsets_ != nullptr) {
        cudaFreeHost(host_offsets_);
        host_offsets_ = nullptr;
    }
    total_bytes_ = 0;
    slices_.clear();
    buffers_ = Buffers{};
}

void DualPrecisionExpertPool::add_slice(const std::string& name,
                                        std::size_t bytes) {
    Slice slice;
    slice.name = name;
    slice.bytes = bytes;
    slice.offset = total_bytes_;
    slices_.push_back(std::move(slice));
    total_bytes_ = align_up(total_bytes_ + bytes, kAlignment);
}

void DualPrecisionExpertPool::allocate() {
    const int E = config_.num_experts;
    const int N = config_.max_tokens;
    const int H = config_.d_model;
    const int I = config_.d_ff;
    const int R = max_routes_;

    // Resident expert weights (9 slices).
    add_slice("w_gate_fp16", bytes_for(int64_t(E) * I * H, sizeof(__half)));
    add_slice("w_up_fp16", bytes_for(int64_t(E) * I * H, sizeof(__half)));
    add_slice("w_down_fp16", bytes_for(int64_t(E) * H * I, sizeof(__half)));
    add_slice("w_gate_int8", bytes_for(int64_t(E) * I * H, sizeof(std::int8_t)));
    add_slice("w_up_int8", bytes_for(int64_t(E) * I * H, sizeof(std::int8_t)));
    add_slice("w_down_int8", bytes_for(int64_t(E) * H * I, sizeof(std::int8_t)));
    add_slice("s_gate", bytes_for(int64_t(E) * I, sizeof(float)));
    add_slice("s_up", bytes_for(int64_t(E) * I, sizeof(float)));
    add_slice("s_down", bytes_for(int64_t(E) * H, sizeof(float)));

    // Runtime activation workspaces (12 slices).
    add_slice("fp16_in_pool", bytes_for(int64_t(R) * H, sizeof(__half)));
    add_slice("int8_in_pool", bytes_for(int64_t(R) * H, sizeof(std::int8_t)));
    add_slice("token_scale_pool", bytes_for(R, sizeof(float)));

    add_slice("fp16_hidden_pool", bytes_for(int64_t(R) * I, sizeof(__half)));
    add_slice("fp16_up_pool", bytes_for(int64_t(R) * I, sizeof(__half)));
    add_slice("int32_gate_pool", bytes_for(int64_t(R) * I, sizeof(std::int32_t)));
    add_slice("int32_up_pool", bytes_for(int64_t(R) * I, sizeof(std::int32_t)));
    add_slice("int8_hidden_pool", bytes_for(int64_t(R) * I, sizeof(std::int8_t)));
    add_slice("hidden_scale_pool", bytes_for(R, sizeof(float)));

    add_slice("fp16_out_pool", bytes_for(int64_t(R) * H, sizeof(__half)));
    add_slice("int32_out_pool", bytes_for(int64_t(R) * H, sizeof(std::int32_t)));
    add_slice("fp16_final_pool", bytes_for(int64_t(N) * H, sizeof(__half)));

    // Routing metadata workspaces (9 slices).
    add_slice("topk_ids", bytes_for(R, sizeof(std::int32_t)));
    add_slice("topk_weights", bytes_for(R, sizeof(float)));
    add_slice("is_int8_mask", bytes_for(R, sizeof(std::uint8_t)));
    add_slice("reason_codes", bytes_for(R, sizeof(std::int32_t)));
    add_slice("fp16_counts", bytes_for(E, sizeof(std::int32_t)));
    add_slice("int8_counts", bytes_for(E, sizeof(std::int32_t)));
    add_slice("fp16_offsets", bytes_for(E + 1, sizeof(std::int32_t)));
    add_slice("int8_offsets", bytes_for(E + 1, sizeof(std::int32_t)));
    add_slice("dest_row_indices", bytes_for(R, sizeof(std::int32_t)));

    CHECK_CUDA(cudaMalloc(&raw_buffer_, total_bytes_));
    try {
        CHECK_CUDA(cudaMemset(raw_buffer_, 0, total_bytes_));
        const std::size_t host_bytes =
            bytes_for(int64_t(2) * (E + 1), sizeof(std::int32_t));
        CHECK_CUDA(cudaHostAlloc(
            reinterpret_cast<void**>(&host_offsets_), host_bytes,
            cudaHostAllocDefault));
        std::memset(host_offsets_, 0, host_bytes);
    } catch (...) {
        release();
        throw;
    }
    assign_pointers();
}

void DualPrecisionExpertPool::assign_pointers() {
    auto base = static_cast<char*>(raw_buffer_);
    for (auto& slice : slices_) {
        slice.pointer = base + slice.offset;
    }

    auto at = [this](const std::string& name) -> void* {
        for (auto& slice : slices_) {
            if (slice.name == name) return slice.pointer;
        }
        throw std::runtime_error("DualPrecisionExpertPool: missing slice " + name);
    };

    buffers_.w_gate_fp16 = static_cast<__half*>(at("w_gate_fp16"));
    buffers_.w_up_fp16 = static_cast<__half*>(at("w_up_fp16"));
    buffers_.w_down_fp16 = static_cast<__half*>(at("w_down_fp16"));
    buffers_.w_gate_int8 = static_cast<std::int8_t*>(at("w_gate_int8"));
    buffers_.w_up_int8 = static_cast<std::int8_t*>(at("w_up_int8"));
    buffers_.w_down_int8 = static_cast<std::int8_t*>(at("w_down_int8"));
    buffers_.s_gate = static_cast<float*>(at("s_gate"));
    buffers_.s_up = static_cast<float*>(at("s_up"));
    buffers_.s_down = static_cast<float*>(at("s_down"));

    buffers_.fp16_in_pool = static_cast<__half*>(at("fp16_in_pool"));
    buffers_.int8_in_pool = static_cast<std::int8_t*>(at("int8_in_pool"));
    buffers_.token_scale_pool = static_cast<float*>(at("token_scale_pool"));
    buffers_.fp16_hidden_pool = static_cast<__half*>(at("fp16_hidden_pool"));
    buffers_.fp16_up_pool = static_cast<__half*>(at("fp16_up_pool"));
    buffers_.int32_gate_pool = static_cast<std::int32_t*>(at("int32_gate_pool"));
    buffers_.int32_up_pool = static_cast<std::int32_t*>(at("int32_up_pool"));
    buffers_.int8_hidden_pool = static_cast<std::int8_t*>(at("int8_hidden_pool"));
    buffers_.hidden_scale_pool = static_cast<float*>(at("hidden_scale_pool"));
    buffers_.fp16_out_pool = static_cast<__half*>(at("fp16_out_pool"));
    buffers_.int32_out_pool = static_cast<std::int32_t*>(at("int32_out_pool"));
    buffers_.fp16_final_pool = static_cast<__half*>(at("fp16_final_pool"));

    buffers_.topk_ids = static_cast<std::int32_t*>(at("topk_ids"));
    buffers_.topk_weights = static_cast<float*>(at("topk_weights"));
    buffers_.is_int8_mask = static_cast<std::uint8_t*>(at("is_int8_mask"));
    buffers_.reason_codes = static_cast<std::int32_t*>(at("reason_codes"));
    buffers_.fp16_counts = static_cast<std::int32_t*>(at("fp16_counts"));
    buffers_.int8_counts = static_cast<std::int32_t*>(at("int8_counts"));
    buffers_.fp16_offsets = static_cast<std::int32_t*>(at("fp16_offsets"));
    buffers_.int8_offsets = static_cast<std::int32_t*>(at("int8_offsets"));
    buffers_.dest_row_indices = static_cast<std::int32_t*>(at("dest_row_indices"));
}

bool DualPrecisionExpertPool::check_all_aligned_256() const {
    if (raw_buffer_ == nullptr) return false;
    if (reinterpret_cast<std::uintptr_t>(raw_buffer_) % kAlignment != 0) {
        return false;
    }
    for (const auto& slice : slices_) {
        if (slice.pointer == nullptr) return false;
        if (reinterpret_cast<std::uintptr_t>(slice.pointer) % kAlignment != 0) {
            return false;
        }
    }
    return true;
}

std::vector<std::pair<std::string, std::uintptr_t>>
DualPrecisionExpertPool::slice_addresses() const {
    std::vector<std::pair<std::string, std::uintptr_t>> result;
    result.reserve(slices_.size());
    for (const auto& slice : slices_) {
        result.emplace_back(
            slice.name, reinterpret_cast<std::uintptr_t>(slice.pointer));
    }
    return result;
}

void DualPrecisionExpertPool::load_weights_raw(
    const void* w_gate_fp16,
    const void* w_up_fp16,
    const void* w_down_fp16,
    const void* w_gate_int8,
    const void* w_up_int8,
    const void* w_down_int8,
    const void* s_gate,
    const void* s_up,
    const void* s_down) {
    int active_device = -1;
    CHECK_CUDA(cudaGetDevice(&active_device));
    if (active_device != device_index_) {
        throw std::runtime_error(
            "DualPrecisionExpertPool::load_weights_raw: active CUDA device "
            "does not match pool device");
    }

    const int E = config_.num_experts;
    const int H = config_.d_model;
    const int I = config_.d_ff;

    struct Copy {
        const void* source;
        void* destination;
        std::size_t bytes;
    };
    const Copy copies[] = {
        {w_gate_fp16, buffers_.w_gate_fp16,
         bytes_for(int64_t(E) * I * H, sizeof(__half))},
        {w_up_fp16, buffers_.w_up_fp16,
         bytes_for(int64_t(E) * I * H, sizeof(__half))},
        {w_down_fp16, buffers_.w_down_fp16,
         bytes_for(int64_t(E) * H * I, sizeof(__half))},
        {w_gate_int8, buffers_.w_gate_int8,
         bytes_for(int64_t(E) * I * H, sizeof(std::int8_t))},
        {w_up_int8, buffers_.w_up_int8,
         bytes_for(int64_t(E) * I * H, sizeof(std::int8_t))},
        {w_down_int8, buffers_.w_down_int8,
         bytes_for(int64_t(E) * H * I, sizeof(std::int8_t))},
        {s_gate, buffers_.s_gate, bytes_for(int64_t(E) * I, sizeof(float))},
        {s_up, buffers_.s_up, bytes_for(int64_t(E) * I, sizeof(float))},
        {s_down, buffers_.s_down, bytes_for(int64_t(E) * H, sizeof(float))},
    };

    for (const auto& copy : copies) {
        if (copy.source == nullptr) {
            throw std::invalid_argument(
                "DualPrecisionExpertPool::load_weights_raw: null source pointer");
        }
        CHECK_CUDA(cudaMemcpy(copy.destination, copy.source, copy.bytes,
                              cudaMemcpyDeviceToDevice));
    }
}

}  // namespace mini_dynamoe
