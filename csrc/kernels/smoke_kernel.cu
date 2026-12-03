// =============================================================================
// DualMoE :: smoke kernel
//
// vector_add_fp16 demonstrates the two low-level techniques that will
// reuse in the fused permute/dequant kernels:
//   1. 128-bit global-memory transactions via `float4` (8 x __half per load);
//   2. packed half arithmetic via `__hadd2` (two FP16 additions per instruction).
// =============================================================================
#include "smoke_kernel.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "utils/cuda_utils.h"

namespace mini_dynamoe {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ void add_eight_half(const __half* __restrict__ a,
                                               const __half* __restrict__ b,
                                               __half* __restrict__ c,
                                               int64_t base) {
    // float4 = 16 bytes = 8 __half. Reinterpret each 4-byte lane as __half2,
    // then use the packed Half2 ALU instruction __hadd2.
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* c4 = reinterpret_cast<float4*>(c);

    const int64_t vec_index = base / 8;
    const float4 va = a4[vec_index];
    const float4 vb = b4[vec_index];

    const __half2* ha = reinterpret_cast<const __half2*>(&va);
    const __half2* hb = reinterpret_cast<const __half2*>(&vb);

    float4 vc;
    __half2* hc = reinterpret_cast<__half2*>(&vc);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        hc[i] = __hadd2(ha[i], hb[i]);
    }
    c4[vec_index] = vc;
}

__global__ void vector_add_fp16_vec8_kernel(const __half* __restrict__ a,
                                            const __half* __restrict__ b,
                                            __half* __restrict__ c,
                                            int64_t n) {
    const int64_t vector_index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t vector_count = (n + 7) / 8;
    if (vector_index >= vector_count) {
        return;
    }

    const int64_t base = vector_index * 8;
    if (base + 8 <= n) {
        add_eight_half(a, b, c, base);
    } else {
        // Tail (n % 8 != 0): scalar path, still correct for arbitrary lengths.
        for (int64_t i = base; i < n; ++i) {
            c[i] = __hadd(a[i], b[i]);
        }
    }
}

__global__ void vector_add_fp16_scalar_kernel(const __half* __restrict__ a,
                                              const __half* __restrict__ b,
                                              __half* __restrict__ c,
                                              int64_t n) {
    const int64_t index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = index; i < n; i += stride) {
        c[i] = __hadd(a[i], b[i]);
    }
}

inline bool is_aligned_16(const void* pointer) {
    return (reinterpret_cast<uintptr_t>(pointer) & 0xF) == 0;
}

inline int grid_size_for(int64_t work_items, int threads) {
    if (work_items <= 0) {
        return 0;
    }
    const int64_t blocks = (work_items + threads - 1) / threads;
    return static_cast<int>(std::min<int64_t>(blocks, 2147483647LL));
}

}  // namespace

void vector_add_fp16(const __half* a,
                     const __half* b,
                     __half* c,
                     int64_t n,
                     cudaStream_t stream) {
    if (n < 0) {
        throw std::invalid_argument("vector_add_fp16: n must be >= 0");
    }
    if (n == 0) {
        return;
    }
    if (a == nullptr || b == nullptr || c == nullptr) {
        throw std::invalid_argument("vector_add_fp16: null device pointer");
    }

    if (is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(c)) {
        const int64_t vectors = (n + 7) / 8;
        const int blocks = grid_size_for(vectors, kThreads);
        vector_add_fp16_vec8_kernel<<<blocks, kThreads, 0, stream>>>(a, b, c, n);
    } else {
        const int blocks = grid_size_for(n, kThreads);
        vector_add_fp16_scalar_kernel<<<blocks, kThreads, 0, stream>>>(a, b, c, n);
    }
    CHECK_LAST_CUDA_ERROR();
}

float timed_vector_add_fp16(const __half* a,
                            const __half* b,
                            __half* c,
                            int64_t n,
                            int warmup,
                            int iters,
                            cudaStream_t stream) {
    if (warmup < 0 || iters <= 0) {
        throw std::invalid_argument(
            "timed_vector_add_fp16: warmup >= 0 and iters > 0 are required");
    }
    for (int i = 0; i < warmup; ++i) {
        vector_add_fp16(a, b, c, n, stream);
    }
    CHECK_LAST_CUDA_ERROR();

    CudaTimer timer;
    timer.start(stream);
    for (int i = 0; i < iters; ++i) {
        vector_add_fp16(a, b, c, n, stream);
    }
    timer.stop(stream);
    CHECK_LAST_CUDA_ERROR();
    return timer.elapsed_ms() / static_cast<float>(iters);
}

}  // namespace mini_dynamoe
