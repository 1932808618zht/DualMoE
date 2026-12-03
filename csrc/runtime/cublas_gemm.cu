#include "runtime/cublas_gemm.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "utils/cuda_utils.h"

namespace mini_dynamoe {
namespace {

void validate_gemm_shape(int M, int N, int K) {
    if (M < 0 || N < 0 || K < 0) {
        throw std::invalid_argument("cublas_gemm: M/N/K must be non-negative");
    }
    if (K % 4 != 0) {
        throw std::invalid_argument(
            "cublas_gemm: K must be a multiple of 4 for Tensor Core kernels");
    }
    if (N % 4 != 0) {
        throw std::invalid_argument(
            "cublas_gemm: N must be a multiple of 4 for Tensor Core kernels");
    }
}

}  // namespace

void cublas_gemm_fp16(cublasHandle_t handle,
                      const __half* X,
                      const __half* W,
                      __half* Y,
                      int M,
                      int N,
                      int K,
                      float alpha,
                      float beta) {
    if (M == 0) return;  // empty expert branch: no-op
    validate_gemm_shape(M, N, K);
    if (handle == nullptr || X == nullptr || W == nullptr || Y == nullptr) {
        throw std::invalid_argument("cublas_gemm_fp16: null handle or pointer");
    }
    if (K == 0 || N == 0) return;

    float alpha_value = alpha;
    float beta_value = beta;
    CHECK_CUBLAS(cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha_value,
        W, CUDA_R_16F, K,
        X, CUDA_R_16F, K,
        &beta_value,
        Y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void cublas_gemm_int8_int32(cublasHandle_t handle,
                            const std::int8_t* X_int8,
                            const std::int8_t* W_int8,
                            std::int32_t* Y_int32,
                            int M,
                            int N,
                            int K,
                            std::int32_t alpha,
                            std::int32_t beta) {
    if (M == 0) return;  // empty expert branch: no-op
    validate_gemm_shape(M, N, K);
    if (handle == nullptr || X_int8 == nullptr || W_int8 == nullptr ||
        Y_int32 == nullptr) {
        throw std::invalid_argument(
            "cublas_gemm_int8_int32: null handle or pointer");
    }
    if (K == 0 || N == 0) return;

    std::int32_t alpha_value = alpha;
    std::int32_t beta_value = beta;
    CHECK_CUBLAS(cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha_value,
        W_int8, CUDA_R_8I, K,
        X_int8, CUDA_R_8I, K,
        &beta_value,
        Y_int32, CUDA_R_32I, N,
        CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

}  // namespace mini_dynamoe
