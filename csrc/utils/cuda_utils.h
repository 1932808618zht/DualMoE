#pragma once
// =============================================================================
// DualMoE :: CUDA / cuBLAS error handling, alignment and timing utilities
// =============================================================================
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mini_dynamoe {

inline const char* cuda_error_name(cudaError_t status) {
    return cudaGetErrorName(status);
}

inline const char* cuda_error_message(cudaError_t status) {
    return cudaGetErrorString(status);
}

inline const char* cublas_error_name(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:          return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:  return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:     return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:    return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:    return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:    return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:   return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:    return "CUBLAS_STATUS_NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR:    return "CUBLAS_STATUS_LICENSE_ERROR";
        default:                             return "CUBLAS_STATUS_UNKNOWN";
    }
}

[[noreturn]] inline void throw_cuda_error(cudaError_t status,
                                          const char* expression,
                                          const char* file,
                                          int line) {
    std::ostringstream oss;
    oss << "CUDA error at " << file << ':' << line
        << " | " << expression << " -> "
        << cuda_error_name(status) << ": " << cuda_error_message(status);
    throw std::runtime_error(oss.str());
}

[[noreturn]] inline void throw_cublas_error(cublasStatus_t status,
                                            const char* expression,
                                            const char* file,
                                            int line) {
    std::ostringstream oss;
    oss << "cuBLAS error at " << file << ':' << line
        << " | " << expression << " -> " << cublas_error_name(status);
    throw std::runtime_error(oss.str());
}

}  // namespace mini_dynamoe

// -----------------------------------------------------------------------------
// Error-checking macros (defined before CudaTimer so its constructor can use
// CHECK_CUDA directly).
// -----------------------------------------------------------------------------
#define CHECK_CUDA(call)                                                          \
    do {                                                                          \
        cudaError_t _mini_dynamoe_status = (call);                                \
        if (_mini_dynamoe_status != cudaSuccess) {                                \
            ::mini_dynamoe::throw_cuda_error(_mini_dynamoe_status, #call,         \
                                             __FILE__, __LINE__);                 \
        }                                                                         \
    } while (0)

#define CHECK_LAST_CUDA_ERROR()                                                   \
    do {                                                                          \
        cudaError_t _mini_dynamoe_status = cudaGetLastError();                    \
        if (_mini_dynamoe_status != cudaSuccess) {                                \
            ::mini_dynamoe::throw_cuda_error(_mini_dynamoe_status,                \
                                             "CHECK_LAST_CUDA_ERROR()",           \
                                             __FILE__, __LINE__);                 \
        }                                                                         \
    } while (0)

#define CHECK_CUBLAS(call)                                                        \
    do {                                                                          \
        cublasStatus_t _mini_dynamoe_status = (call);                             \
        if (_mini_dynamoe_status != CUBLAS_STATUS_SUCCESS) {                      \
            ::mini_dynamoe::throw_cublas_error(_mini_dynamoe_status, #call,       \
                                               __FILE__, __LINE__);               \
        }                                                                         \
    } while (0)

namespace mini_dynamoe {

// Round `size` up to the next multiple of `alignment` (default 256 bytes).
// The 256-byte granularity intentionally exceeds the 128-bit float4 requirement
// and matches the alignment of the DualPrecisionExpertPool.
inline std::size_t align_up(std::size_t size, std::size_t alignment = 256) {
    if (alignment == 0) {
        throw std::invalid_argument("align_up: alignment must be non-zero");
    }
    const std::size_t remainder = size % alignment;
    if (remainder == 0) {
        return size;
    }
    return size + (alignment - remainder);
}

// RAII CUDA-event timer. Records into a stream and synchronises on stop().
// Usage:
//   CudaTimer timer;
//   timer.start(stream);
//   launch_kernel<<<...>>>(...);
//   timer.stop(stream);
//   std::cout << timer.elapsed_ms() << " ms\n";
class CudaTimer {
public:
    CudaTimer() {
        CHECK_CUDA(cudaEventCreateWithFlags(&start_, cudaEventDefault));
        cudaError_t status = cudaEventCreateWithFlags(&stop_, cudaEventDefault);
        if (status != cudaSuccess) {
            cudaEventDestroy(start_);
            start_ = nullptr;
            throw_cuda_error(status, "cudaEventCreateWithFlags(stop_)", __FILE__, __LINE__);
        }
    }

    ~CudaTimer() noexcept {
        if (start_ != nullptr) {
            cudaEventDestroy(start_);
        }
        if (stop_ != nullptr) {
            cudaEventDestroy(stop_);
        }
    }

    CudaTimer(const CudaTimer&) = delete;
    CudaTimer& operator=(const CudaTimer&) = delete;

    CudaTimer(CudaTimer&& other) noexcept
        : start_(other.start_), stop_(other.stop_), elapsed_ms_(other.elapsed_ms_),
          started_(other.started_), stopped_(other.stopped_) {
        other.start_ = nullptr;
        other.stop_ = nullptr;
    }

    CudaTimer& operator=(CudaTimer&& other) noexcept {
        if (this != &other) {
            if (start_ != nullptr) cudaEventDestroy(start_);
            if (stop_ != nullptr) cudaEventDestroy(stop_);
            start_ = other.start_;
            stop_ = other.stop_;
            elapsed_ms_ = other.elapsed_ms_;
            started_ = other.started_;
            stopped_ = other.stopped_;
            other.start_ = nullptr;
            other.stop_ = nullptr;
        }
        return *this;
    }

    void start(cudaStream_t stream = nullptr) {
        CHECK_CUDA(cudaEventRecord(start_, stream));
        started_ = true;
        stopped_ = false;
        elapsed_ms_ = 0.0f;
    }

    // Records the stop event, waits for it, and computes elapsed milliseconds.
    void stop(cudaStream_t stream = nullptr) {
        if (!started_) {
            throw std::runtime_error("CudaTimer::stop called before start");
        }
        CHECK_CUDA(cudaEventRecord(stop_, stream));
        CHECK_CUDA(cudaEventSynchronize(stop_));
        CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms_, start_, stop_));
        stopped_ = true;
    }

    float elapsed_ms() const {
        if (!stopped_) {
            throw std::runtime_error("CudaTimer::elapsed_ms called before a completed stop");
        }
        return elapsed_ms_;
    }

    float elapsed_seconds() const { return elapsed_ms() / 1000.0f; }

private:
    cudaEvent_t start_{nullptr};
    cudaEvent_t stop_{nullptr};
    float elapsed_ms_{0.0f};
    bool started_{false};
    bool stopped_{false};
};

}  // namespace mini_dynamoe
