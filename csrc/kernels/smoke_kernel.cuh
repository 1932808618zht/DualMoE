#pragma once
// =============================================================================
// DualMoE :: smoke-test kernel declarations
// =============================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace mini_dynamoe {

// 128-bit (float4) vectorised FP16 element-wise add on the current device.
// Falls back to a scalar kernel when either pointer is not 16-byte aligned.
void vector_add_fp16(const __half* a,
                     const __half* b,
                     __half* c,
                     int64_t n,
                     cudaStream_t stream = nullptr);

// Runs `warmup` untimed launches followed by `iters` timed launches.
// Returns the average kernel time in milliseconds (event-based, stream synced).
float timed_vector_add_fp16(const __half* a,
                            const __half* b,
                            __half* c,
                            int64_t n,
                            int warmup = 5,
                            int iters = 20,
                            cudaStream_t stream = nullptr);

}  // namespace mini_dynamoe
