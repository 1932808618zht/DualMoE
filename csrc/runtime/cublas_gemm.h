#pragma once
// =============================================================================
// DualMoE :: cuBLASGemmEx wrappers (row-major tensors)
// =============================================================================
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace mini_dynamoe {

// Row-major Y[M, N] = X[M, K] * W[N, K]^T.
// cuBLAS sees Y^T[N, M] = W[K, N]^T * X[K, M]^T:
//   transa = CUBLAS_OP_T, A = W, lda = K
//   transb = CUBLAS_OP_N, B = X, ldb = K
//   m = N, n = M, k = K, ldc = N
void cublas_gemm_fp16(cublasHandle_t handle,
                      const __half* X,
                      const __half* W,
                      __half* Y,
                      int M,
                      int N,
                      int K,
                      float alpha = 1.0f,
                      float beta = 0.0f);

void cublas_gemm_int8_int32(cublasHandle_t handle,
                            const std::int8_t* X_int8,
                            const std::int8_t* W_int8,
                            std::int32_t* Y_int32,
                            int M,
                            int N,
                            int K,
                            std::int32_t alpha = 1,
                            std::int32_t beta = 0);

}  // namespace mini_dynamoe
