// =============================================================================
// DualMoE :: pybind11 bindings
// =============================================================================
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "kernels/fused_quant_permute.h"
#include "kernels/fused_router_scan.h"
#include "kernels/fused_unpermute_dequant.h"
#include "kernels/smoke_kernel.cuh"
#include "runtime/cublas_gemm.h"
#include "runtime/dynamo_runtime.h"
#include "runtime/memory_pool.h"
#include "utils/cuda_utils.h"

#ifndef MINI_DYNAMOE_CUDA_ARCH
#define MINI_DYNAMOE_CUDA_ARCH "unknown"
#endif

namespace py = pybind11;

namespace {

// -----------------------------------------------------------------------------
// Validation and tensor view helpers
// -----------------------------------------------------------------------------
void check_fp16_cuda_contiguous(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.scalar_type() == torch::kHalf,
                name, " must have dtype torch.float16");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_cuda_contiguous(const torch::Tensor& tensor,
                           c10::ScalarType dtype,
                           const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has the wrong dtype");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

std::vector<std::int32_t> to_i32_vector(const torch::Tensor& tensor,
                                        const char* name) {
    TORCH_CHECK(tensor.dim() == 1, name, " must be a 1-D tensor");
    torch::Tensor cpu = tensor.detach().to(torch::kCPU).to(torch::kInt32).contiguous();
    const auto* data = cpu.data_ptr<std::int32_t>();
    return std::vector<std::int32_t>(data, data + cpu.numel());
}

torch::Tensor to_i32_cuda(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    return tensor.detach().to(torch::kInt32).contiguous();
}

torch::Tensor to_u8_cuda(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    return tensor.detach().to(torch::kByte).contiguous();
}

torch::TensorOptions half_options(const mini_dynamoe::DualPrecisionExpertPool& pool) {
    return torch::TensorOptions()
        .dtype(torch::kHalf)
        .device(torch::kCUDA, pool.device_index());
}

torch::TensorOptions int8_options(const mini_dynamoe::DualPrecisionExpertPool& pool) {
    return torch::TensorOptions()
        .dtype(torch::kChar)
        .device(torch::kCUDA, pool.device_index());
}

torch::TensorOptions uint8_options(const mini_dynamoe::DualPrecisionExpertPool& pool) {
    return torch::TensorOptions()
        .dtype(torch::kByte)
        .device(torch::kCUDA, pool.device_index());
}

torch::TensorOptions int32_options(const mini_dynamoe::DualPrecisionExpertPool& pool) {
    return torch::TensorOptions()
        .dtype(torch::kInt)
        .device(torch::kCUDA, pool.device_index());
}

torch::TensorOptions float_options(const mini_dynamoe::DualPrecisionExpertPool& pool) {
    return torch::TensorOptions()
        .dtype(torch::kFloat)
        .device(torch::kCUDA, pool.device_index());
}

torch::Tensor make_pool_blob(
    std::shared_ptr<mini_dynamoe::DualPrecisionExpertPool> pool_sp,
    void* ptr,
    std::vector<int64_t> sizes,
    const torch::TensorOptions& opts) {
    return torch::from_blob(
        ptr,
        sizes,
        [keep = std::move(pool_sp)](void*) {},
        opts);
}

std::optional<torch::Tensor> resolve_out_tensor(const py::object& out_obj,
                                                int N,
                                                int H,
                                                int device_index) {
    if (out_obj.is_none()) {
        return std::nullopt;
    }
    torch::Tensor out_tensor = out_obj.cast<torch::Tensor>();
    check_fp16_cuda_contiguous(out_tensor, "out");
    TORCH_CHECK(out_tensor.dim() == 2 &&
                out_tensor.size(0) == N &&
                out_tensor.size(1) == H,
                "out must have shape [N, H]");
    TORCH_CHECK(out_tensor.device().index() == device_index,
                "out must reside on the same CUDA device as the pool");
    return out_tensor;
}

// -----------------------------------------------------------------------------
// Fused kernel helpers
// -----------------------------------------------------------------------------
struct RouterOutputs {
    torch::Tensor topk_ids;
    torch::Tensor topk_weights;
    torch::Tensor is_int8_mask;
    torch::Tensor reason_codes;
    torch::Tensor fp16_counts;
    torch::Tensor int8_counts;
    torch::Tensor fp16_offsets;
    torch::Tensor int8_offsets;
    torch::Tensor dest_row_indices;
};

RouterOutputs run_fused_router(const torch::Tensor& logits,
                               int top_k,
                               float gate_threshold_tau,
                               int expert_capacity_limit,
                               const torch::Tensor& expert_sig,
                               float sig_threshold) {
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2,
                "logits must be a 2-D CUDA tensor");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat ||
                logits.scalar_type() == torch::kHalf,
                "logits must be float32 or float16");
    TORCH_CHECK(logits.is_contiguous(), "logits must be contiguous");
    check_cuda_contiguous(expert_sig, torch::kFloat, "expert_sig");
    const int N = static_cast<int>(logits.size(0));
    const int E = static_cast<int>(logits.size(1));
    TORCH_CHECK(E >= 2 && E <= 32, "fused router supports 2 <= E <= 32");
    TORCH_CHECK(top_k >= 1 && top_k <= E, "invalid top_k");
    TORCH_CHECK(expert_sig.numel() == E, "expert_sig must have E entries");
    if (expert_capacity_limit < 0) {
        expert_capacity_limit = static_cast<int>(
            1.25 * static_cast<double>(N) * top_k / static_cast<double>(E));
    }

    const auto device = logits.device();
    const auto i32 = torch::TensorOptions().dtype(torch::kInt).device(device);
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(device);
    const auto u8 = torch::TensorOptions().dtype(torch::kByte).device(device);

    RouterOutputs out;
    out.topk_ids = torch::empty({N, top_k}, i32);
    out.topk_weights = torch::empty({N, top_k}, f32);
    out.is_int8_mask = torch::empty({N, top_k}, u8);
    out.reason_codes = torch::empty({N, top_k}, i32);
    out.fp16_counts = torch::empty({E}, i32);
    out.int8_counts = torch::empty({E}, i32);
    out.fp16_offsets = torch::empty({E + 1}, i32);
    out.int8_offsets = torch::empty({E + 1}, i32);
    out.dest_row_indices = torch::empty({N, top_k}, i32);

    mini_dynamoe::fused_router_and_scan_cuda(
        logits.data_ptr(),
        logits.scalar_type() == torch::kHalf,
        N, E, top_k,
        gate_threshold_tau, expert_capacity_limit,
        expert_sig.data_ptr<float>(), sig_threshold,
        out.topk_ids.data_ptr<std::int32_t>(),
        out.topk_weights.data_ptr<float>(),
        out.is_int8_mask.data_ptr<std::uint8_t>(),
        out.reason_codes.data_ptr<std::int32_t>(),
        out.fp16_counts.data_ptr<std::int32_t>(),
        out.int8_counts.data_ptr<std::int32_t>(),
        out.fp16_offsets.data_ptr<std::int32_t>(),
        out.int8_offsets.data_ptr<std::int32_t>(),
        out.dest_row_indices.data_ptr<std::int32_t>(),
        at::cuda::getCurrentCUDAStream());
    return out;
}

struct QuantOutputs {
    torch::Tensor fp16_in_pool;
    torch::Tensor int8_in_pool;
    torch::Tensor token_scales;
};

QuantOutputs run_fused_quant_permute(const torch::Tensor& x,
                                     const torch::Tensor& dest,
                                     const torch::Tensor& mask,
                                     int fp16_total,
                                     int int8_total) {
    check_fp16_cuda_contiguous(x, "x");
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0, "x must be [N, K]");
    const torch::Tensor dest_i32 = to_i32_cuda(dest, "dest_row_indices");
    const torch::Tensor mask_u8 = to_u8_cuda(mask, "is_int8_mask");
    TORCH_CHECK(dest_i32.dim() == 2 && mask_u8.sizes() == dest_i32.sizes(),
                "dest/mask must be [N, top_k]");
    TORCH_CHECK(dest_i32.size(0) == x.size(0), "dest rows must match x");

    const int N = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int top_k = static_cast<int>(dest_i32.size(1));
    TORCH_CHECK(fp16_total >= 0 && int8_total >= 0 &&
                fp16_total + int8_total == N * top_k,
                "fp16_total + int8_total must equal N * top_k");

    const auto half = torch::TensorOptions().dtype(torch::kHalf).device(x.device());
    const auto i8 = torch::TensorOptions().dtype(torch::kChar).device(x.device());
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(x.device());
    QuantOutputs out;
    out.fp16_in_pool = torch::empty({fp16_total, K}, half);
    out.int8_in_pool = torch::empty({int8_total, K}, i8);
    out.token_scales = torch::empty({int8_total}, f32);

    mini_dynamoe::fused_quant_and_vectorized_permute_cuda(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        dest_i32.data_ptr<std::int32_t>(),
        mask_u8.data_ptr<std::uint8_t>(),
        reinterpret_cast<__half*>(out.fp16_in_pool.data_ptr<at::Half>()),
        out.int8_in_pool.data_ptr<std::int8_t>(),
        out.token_scales.data_ptr<float>(),
        N, K, top_k,
        at::cuda::getCurrentCUDAStream());
    return out;
}

torch::Tensor run_fused_unpermute(const torch::Tensor& fp16_pool,
                                  const torch::Tensor& int32_pool,
                                  const torch::Tensor& token_scales,
                                  const torch::Tensor& weight_scales,
                                  const torch::Tensor& topk_ids,
                                  const torch::Tensor& topk_weights,
                                  const torch::Tensor& dest,
                                  const torch::Tensor& mask) {
    check_fp16_cuda_contiguous(fp16_pool, "fp16_out_pool");
    check_cuda_contiguous(int32_pool, torch::kInt, "int32_out_pool");
    check_cuda_contiguous(token_scales, torch::kFloat, "token_scales");
    check_cuda_contiguous(weight_scales, torch::kFloat, "weight_scales");
    TORCH_CHECK(topk_weights.is_cuda(), "topk_weights must be a CUDA tensor");
    TORCH_CHECK(weight_scales.dim() == 2, "weight_scales must be [E, n_out]");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_weights.sizes() == topk_ids.sizes() &&
                dest.sizes() == topk_ids.sizes() && mask.sizes() == topk_ids.sizes(),
                "routing tensors must share [N, top_k]");
    const int N = static_cast<int>(topk_ids.size(0));
    const int K = static_cast<int>(topk_ids.size(1));
    const int n_out = static_cast<int>(weight_scales.size(1));
    TORCH_CHECK(fp16_pool.dim() == 2 && fp16_pool.size(1) == n_out,
                "fp16_out_pool must have shape [fp16_total, n_out]");
    TORCH_CHECK(int32_pool.dim() == 2 && int32_pool.size(1) == n_out,
                "int32_out_pool must have shape [int8_total, n_out]");

    torch::Tensor out = torch::empty(
        {N, n_out},
        torch::TensorOptions().dtype(torch::kHalf).device(fp16_pool.device()));
    const torch::Tensor ids_i32 = to_i32_cuda(topk_ids, "topk_ids");
    const torch::Tensor dest_i32 = to_i32_cuda(dest, "dest");
    const torch::Tensor mask_u8 = to_u8_cuda(mask, "mask");
    const torch::Tensor weights_f32 = topk_weights.detach().to(torch::kFloat).contiguous();
    const torch::Tensor scales_f32 = token_scales.detach().to(torch::kFloat).contiguous();
    const torch::Tensor weight_scales_f32 =
        weight_scales.detach().to(torch::kFloat).contiguous();
    mini_dynamoe::fused_unpermute_dequant_cuda(
        reinterpret_cast<const __half*>(fp16_pool.data_ptr<at::Half>()),
        int32_pool.data_ptr<std::int32_t>(),
        scales_f32.data_ptr<float>(),
        weight_scales_f32.data_ptr<float>(),
        ids_i32.data_ptr<std::int32_t>(),
        weights_f32.data_ptr<float>(),
        dest_i32.data_ptr<std::int32_t>(),
        mask_u8.data_ptr<std::uint8_t>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        N, K, n_out,
        at::cuda::getCurrentCUDAStream());
    return out;
}

// -----------------------------------------------------------------------------
// Smoke / device diagnostics
// -----------------------------------------------------------------------------
torch::Tensor vector_add_fp16(const torch::Tensor& a, const torch::Tensor& b) {
    check_fp16_cuda_contiguous(a, "a");
    check_fp16_cuda_contiguous(b, "b");
    TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have identical shapes");
    TORCH_CHECK(a.numel() > 0, "empty tensors are not supported");

    torch::Tensor c = torch::empty_like(a);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    mini_dynamoe::vector_add_fp16(
        reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(c.data_ptr<at::Half>()),
        static_cast<int64_t>(a.numel()),
        stream);
    return c;
}

double timed_vector_add_fp16(const torch::Tensor& a,
                             const torch::Tensor& b,
                             int warmup,
                             int iters) {
    check_fp16_cuda_contiguous(a, "a");
    check_fp16_cuda_contiguous(b, "b");
    TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have identical shapes");
    TORCH_CHECK(a.numel() > 0, "empty tensors are not supported");
    TORCH_CHECK(warmup >= 0, "warmup must be >= 0");
    TORCH_CHECK(iters > 0, "iters must be > 0");

    torch::Tensor c = torch::empty_like(a);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    return static_cast<double>(mini_dynamoe::timed_vector_add_fp16(
        reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(c.data_ptr<at::Half>()),
        static_cast<int64_t>(a.numel()),
        warmup,
        iters,
        stream));
}

py::dict get_device_arch_info(int device) {
    int active_device = device;
    if (active_device < 0) {
        CHECK_CUDA(cudaGetDevice(&active_device));
    }

    cudaDeviceProp properties{};
    CHECK_CUDA(cudaGetDeviceProperties(&properties, active_device));

    const double memory_bandwidth_gbs =
        2.0 * static_cast<double>(properties.memoryClockRate) * 1e3 *
        (static_cast<double>(properties.memoryBusWidth) / 8.0) / 1e9;

    py::dict info;
    info["device_index"] = active_device;
    info["name"] = std::string(properties.name);
    info["major"] = properties.major;
    info["minor"] = properties.minor;
    info["compute_capability"] =
        std::to_string(properties.major) + "." + std::to_string(properties.minor);
    info["sm_count"] = properties.multiProcessorCount;
    info["total_memory_bytes"] = static_cast<int64_t>(properties.totalGlobalMem);
    info["total_memory_gib"] =
        static_cast<double>(properties.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    info["memory_clock_rate_khz"] = properties.memoryClockRate;
    info["memory_bus_width_bits"] = properties.memoryBusWidth;
    info["memory_bandwidth_gbs"] = memory_bandwidth_gbs;
    info["l2_cache_size_bytes"] = static_cast<int64_t>(properties.l2CacheSize);
    info["shared_memory_per_block_optin_bytes"] =
        static_cast<int64_t>(properties.sharedMemPerBlockOptin);
    info["max_threads_per_multi_processor"] = properties.maxThreadsPerMultiProcessor;
    info["warp_size"] = properties.warpSize;
    info["compiled_cuda_arch"] = std::string(MINI_DYNAMOE_CUDA_ARCH);

    int runtime_version = 0;
    int driver_version = 0;
    CHECK_CUDA(cudaRuntimeGetVersion(&runtime_version));
    CHECK_CUDA(cudaDriverGetVersion(&driver_version));
    info["cuda_runtime_version"] = runtime_version;
    info["cuda_driver_version"] = driver_version;
    return info;
}

void synchronize() { CHECK_CUDA(cudaDeviceSynchronize()); }

// -----------------------------------------------------------------------------
// Pool bindings
// -----------------------------------------------------------------------------
void load_pool_weights(mini_dynamoe::DualPrecisionExpertPool& pool,
                       const torch::Tensor& w_gate_fp16,
                       const torch::Tensor& w_up_fp16,
                       const torch::Tensor& w_down_fp16,
                       const torch::Tensor& w_gate_int8,
                       const torch::Tensor& w_up_int8,
                       const torch::Tensor& w_down_int8,
                       const torch::Tensor& s_gate,
                       const torch::Tensor& s_up,
                       const torch::Tensor& s_down) {
    const int E = pool.num_experts();
    const int H = pool.d_model();
    const int I = pool.d_ff();
    const auto half = torch::kHalf;
    const auto i8 = torch::kChar;
    const auto f32 = torch::kFloat;

    check_cuda_contiguous(w_gate_fp16, half, "w_gate_fp16");
    check_cuda_contiguous(w_up_fp16, half, "w_up_fp16");
    check_cuda_contiguous(w_down_fp16, half, "w_down_fp16");
    check_cuda_contiguous(w_gate_int8, i8, "w_gate_int8");
    check_cuda_contiguous(w_up_int8, i8, "w_up_int8");
    check_cuda_contiguous(w_down_int8, i8, "w_down_int8");
    check_cuda_contiguous(s_gate, f32, "s_gate");
    check_cuda_contiguous(s_up, f32, "s_up");
    check_cuda_contiguous(s_down, f32, "s_down");

    auto shape3 = [](const torch::Tensor& t, int e, int a, int b) {
        return t.dim() == 3 && t.size(0) == e && t.size(1) == a && t.size(2) == b;
    };
    auto shape2 = [](const torch::Tensor& t, int a, int b) {
        return t.dim() == 2 && t.size(0) == a && t.size(1) == b;
    };
    TORCH_CHECK(shape3(w_gate_fp16, E, I, H), "w_gate_fp16 must be [E, I, H]");
    TORCH_CHECK(shape3(w_up_fp16, E, I, H), "w_up_fp16 must be [E, I, H]");
    TORCH_CHECK(shape3(w_down_fp16, E, H, I), "w_down_fp16 must be [E, H, I]");
    TORCH_CHECK(shape3(w_gate_int8, E, I, H), "w_gate_int8 must be [E, I, H]");
    TORCH_CHECK(shape3(w_up_int8, E, I, H), "w_up_int8 must be [E, I, H]");
    TORCH_CHECK(shape3(w_down_int8, E, H, I), "w_down_int8 must be [E, H, I]");
    TORCH_CHECK(shape2(s_gate, E, I), "s_gate must be [E, I]");
    TORCH_CHECK(shape2(s_up, E, I), "s_up must be [E, I]");
    TORCH_CHECK(shape2(s_down, E, H), "s_down must be [E, H]");

    pool.load_weights_raw(
        w_gate_fp16.data_ptr(),
        w_up_fp16.data_ptr(),
        w_down_fp16.data_ptr(),
        w_gate_int8.data_ptr(),
        w_up_int8.data_ptr(),
        w_down_int8.data_ptr(),
        s_gate.data_ptr(),
        s_up.data_ptr(),
        s_down.data_ptr());
}

py::dict pool_views(std::shared_ptr<mini_dynamoe::DualPrecisionExpertPool> pool_sp) {
    auto& pool = *pool_sp;
    const int E = pool.num_experts();
    const int N = pool.max_tokens();
    const int K = pool.top_k();
    const int R = pool.max_routes();
    const int H = pool.d_model();
    const int I = pool.d_ff();
    const auto h = half_options(pool);
    const auto q = int8_options(pool);
    const auto u8 = uint8_options(pool);
    const auto i32 = int32_options(pool);
    const auto f = float_options(pool);

    py::dict views;
    views["w_gate_fp16"] = make_pool_blob(pool_sp, pool.w_gate_fp16(), {E, I, H}, h);
    views["w_up_fp16"] = make_pool_blob(pool_sp, pool.w_up_fp16(), {E, I, H}, h);
    views["w_down_fp16"] = make_pool_blob(pool_sp, pool.w_down_fp16(), {E, H, I}, h);
    views["w_gate_int8"] = make_pool_blob(pool_sp, pool.w_gate_int8(), {E, I, H}, q);
    views["w_up_int8"] = make_pool_blob(pool_sp, pool.w_up_int8(), {E, I, H}, q);
    views["w_down_int8"] = make_pool_blob(pool_sp, pool.w_down_int8(), {E, H, I}, q);
    views["s_gate"] = make_pool_blob(pool_sp, pool.s_gate(), {E, I}, f);
    views["s_up"] = make_pool_blob(pool_sp, pool.s_up(), {E, I}, f);
    views["s_down"] = make_pool_blob(pool_sp, pool.s_down(), {E, H}, f);

    views["fp16_in_pool"] = make_pool_blob(pool_sp, pool.fp16_in_pool(), {R, H}, h);
    views["int8_in_pool"] = make_pool_blob(pool_sp, pool.int8_in_pool(), {R, H}, q);
    views["token_scale_pool"] = make_pool_blob(pool_sp, pool.token_scale_pool(), {R}, f);
    views["fp16_hidden_pool"] = make_pool_blob(pool_sp, pool.fp16_hidden_pool(), {R, I}, h);
    views["fp16_up_pool"] = make_pool_blob(pool_sp, pool.fp16_up_pool(), {R, I}, h);
    views["int32_gate_pool"] = make_pool_blob(pool_sp, pool.int32_gate_pool(), {R, I}, i32);
    views["int32_up_pool"] = make_pool_blob(pool_sp, pool.int32_up_pool(), {R, I}, i32);
    views["int8_hidden_pool"] = make_pool_blob(pool_sp, pool.int8_hidden_pool(), {R, I}, q);
    views["hidden_scale_pool"] = make_pool_blob(pool_sp, pool.hidden_scale_pool(), {R}, f);
    views["fp16_out_pool"] = make_pool_blob(pool_sp, pool.fp16_out_pool(), {R, H}, h);
    views["int32_out_pool"] = make_pool_blob(pool_sp, pool.int32_out_pool(), {R, H}, i32);
    views["fp16_final_pool"] = make_pool_blob(pool_sp, pool.fp16_final_pool(), {N, H}, h);

    views["topk_ids"] = make_pool_blob(pool_sp, pool.topk_ids(), {N, K}, i32);
    views["topk_weights"] = make_pool_blob(pool_sp, pool.topk_weights(), {N, K}, f);
    views["is_int8_mask"] = make_pool_blob(pool_sp, pool.is_int8_mask(), {N, K}, u8);
    views["reason_codes"] = make_pool_blob(pool_sp, pool.reason_codes(), {N, K}, i32);
    views["fp16_counts"] = make_pool_blob(pool_sp, pool.fp16_counts(), {E}, i32);
    views["int8_counts"] = make_pool_blob(pool_sp, pool.int8_counts(), {E}, i32);
    views["fp16_offsets"] = make_pool_blob(pool_sp, pool.fp16_offsets(), {E + 1}, i32);
    views["int8_offsets"] = make_pool_blob(pool_sp, pool.int8_offsets(), {E + 1}, i32);
    views["dest_row_indices"] = make_pool_blob(pool_sp, pool.dest_row_indices(), {N, K}, i32);
    return views;
}

py::dict pool_slice_addresses(mini_dynamoe::DualPrecisionExpertPool& pool) {
    py::dict result;
    for (const auto& entry : pool.slice_addresses()) {
        result[py::str(entry.first)] = py::int_(entry.second);
    }
    return result;
}

// -----------------------------------------------------------------------------
// Standalone cuBLAS GEMM wrappers (reuse ATen's current cuBLAS handle)
// -----------------------------------------------------------------------------
torch::Tensor cublas_gemm_fp16_tc(const torch::Tensor& X, const torch::Tensor& W) {
    check_fp16_cuda_contiguous(X, "X");
    check_fp16_cuda_contiguous(W, "W");
    TORCH_CHECK(X.dim() == 2 && W.dim() == 2, "X and W must be 2-D");
    TORCH_CHECK(X.size(1) == W.size(1), "X/W K dimensions must match");
    const int M = static_cast<int>(X.size(0));
    const int K = static_cast<int>(X.size(1));
    const int N = static_cast<int>(W.size(0));
    torch::Tensor Y = torch::empty({M, N}, X.options());
    if (M == 0) return Y;

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    mini_dynamoe::cublas_gemm_fp16(
        handle,
        reinterpret_cast<const __half*>(X.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(W.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
        M, N, K);
    return Y;
}

torch::Tensor cublas_gemm_int8_tc(const torch::Tensor& X, const torch::Tensor& W) {
    check_cuda_contiguous(X, torch::kChar, "X");
    check_cuda_contiguous(W, torch::kChar, "W");
    TORCH_CHECK(X.dim() == 2 && W.dim() == 2, "X and W must be 2-D");
    TORCH_CHECK(X.size(1) == W.size(1), "X/W K dimensions must match");
    const int M = static_cast<int>(X.size(0));
    const int K = static_cast<int>(X.size(1));
    const int N = static_cast<int>(W.size(0));
    torch::Tensor Y = torch::empty(
        {M, N}, torch::TensorOptions().dtype(torch::kInt).device(X.device()));
    if (M == 0) return Y;

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    mini_dynamoe::cublas_gemm_int8_int32(
        handle,
        reinterpret_cast<const std::int8_t*>(X.data_ptr()),
        reinterpret_cast<const std::int8_t*>(W.data_ptr()),
        Y.data_ptr<std::int32_t>(),
        M, N, K);
    return Y;
}

// -----------------------------------------------------------------------------
// Runtime bindings
// -----------------------------------------------------------------------------
void dispatch_dual_pool_linear(
    mini_dynamoe::DynamoRuntime& runtime,
    const torch::Tensor& fp16_in,
    const torch::Tensor& int8_in,
    const torch::Tensor& w_fp16,
    const torch::Tensor& w_int8,
    const torch::Tensor& fp16_out,
    const torch::Tensor& int32_out,
    const torch::Tensor& fp16_offsets,
    const torch::Tensor& int8_offsets) {
    check_fp16_cuda_contiguous(fp16_in, "fp16_in");
    check_cuda_contiguous(int8_in, torch::kChar, "int8_in");
    check_fp16_cuda_contiguous(w_fp16, "w_fp16");
    check_cuda_contiguous(w_int8, torch::kChar, "w_int8");
    check_fp16_cuda_contiguous(fp16_out, "fp16_out");
    check_cuda_contiguous(int32_out, torch::kInt, "int32_out");
    TORCH_CHECK(fp16_in.dim() == 2 && int8_in.dim() == 2,
                "activation pools must be 2-D");
    TORCH_CHECK(w_fp16.dim() == 3 && w_int8.dim() == 3,
                "expert weights must be [E, N, K]");
    TORCH_CHECK(fp16_out.dim() == 2 && int32_out.dim() == 2,
                "output pools must be 2-D");

    const auto fp16_offsets_host = to_i32_vector(fp16_offsets, "fp16_offsets");
    const auto int8_offsets_host = to_i32_vector(int8_offsets, "int8_offsets");
    TORCH_CHECK(fp16_offsets_host.size() == int8_offsets_host.size(),
                "offset vectors must have the same length");
    const int E = static_cast<int>(fp16_offsets_host.size()) - 1;
    TORCH_CHECK(E > 0, "offsets must contain E+1 entries");
    TORCH_CHECK(static_cast<int>(w_fp16.size(0)) == E &&
                static_cast<int>(w_int8.size(0)) == E,
                "weight E dimension must match offsets");
    const int K = static_cast<int>(w_fp16.size(2));
    const int N = static_cast<int>(w_fp16.size(1));
    TORCH_CHECK(static_cast<int>(fp16_in.size(1)) == K,
                "fp16_in K dimension must match weights");
    TORCH_CHECK(static_cast<int>(int8_in.size(1)) == K,
                "int8_in K dimension must match weights");
    TORCH_CHECK(static_cast<int>(fp16_out.size(1)) == N &&
                static_cast<int>(int32_out.size(1)) == N,
                "output N dimension must match weights");
    const int fp16_total = fp16_offsets_host.back();
    const int int8_total = int8_offsets_host.back();
    TORCH_CHECK(static_cast<int>(fp16_in.size(0)) == fp16_total,
                "fp16_in rows must match fp16_offsets.back()");
    TORCH_CHECK(static_cast<int>(int8_in.size(0)) == int8_total,
                "int8_in rows must match int8_offsets.back()");
    TORCH_CHECK(static_cast<int>(fp16_out.size(0)) == fp16_total,
                "fp16_out rows must match fp16_offsets.back()");
    TORCH_CHECK(static_cast<int>(int32_out.size(0)) == int8_total,
                "int32_out rows must match int8_offsets.back()");

    runtime.dispatch_dual_pool_linear_raw(
        reinterpret_cast<const __half*>(fp16_in.data_ptr<at::Half>()),
        reinterpret_cast<const std::int8_t*>(int8_in.data_ptr()),
        reinterpret_cast<const __half*>(w_fp16.data_ptr<at::Half>()),
        reinterpret_cast<const std::int8_t*>(w_int8.data_ptr()),
        reinterpret_cast<__half*>(fp16_out.data_ptr<at::Half>()),
        int32_out.data_ptr<std::int32_t>(),
        fp16_offsets_host,
        int8_offsets_host,
        E, N, K,
        at::cuda::getCurrentCUDAStream());
}

torch::Tensor forward_moe_dispatch(
    mini_dynamoe::DynamoRuntime& runtime,
    const torch::Tensor& fp16_in,
    const torch::Tensor& int8_in,
    const torch::Tensor& token_scales,
    const torch::Tensor& fp16_offsets,
    const torch::Tensor& int8_offsets,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& dest_rows,
    const torch::Tensor& is_int8_mask,
    py::object out = py::none()) {
    auto pool_sp = runtime.pool_shared();
    auto& pool = *pool_sp;
    const int H = pool.d_model();

    check_fp16_cuda_contiguous(fp16_in, "fp16_in");
    check_cuda_contiguous(int8_in, torch::kChar, "int8_in");
    check_cuda_contiguous(token_scales, torch::kFloat, "token_scales");
    TORCH_CHECK(topk_weights.is_cuda(), "topk_weights must be a CUDA tensor");
    TORCH_CHECK(fp16_in.dim() == 2 && fp16_in.size(1) == H,
                "fp16_in must be [fp16_total, H]");
    TORCH_CHECK(int8_in.dim() == 2 && int8_in.size(1) == H,
                "int8_in must be [int8_total, H]");
    TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be [N, top_k]");

    const auto fp16_offsets_host = to_i32_vector(fp16_offsets, "fp16_offsets");
    const auto int8_offsets_host = to_i32_vector(int8_offsets, "int8_offsets");
    const int E = pool.num_experts();
    TORCH_CHECK(static_cast<int>(fp16_offsets_host.size()) == E + 1 &&
                static_cast<int>(int8_offsets_host.size()) == E + 1,
                "offsets must have E+1 entries");
    const int fp16_total = fp16_offsets_host.back();
    const int int8_total = int8_offsets_host.back();
    TORCH_CHECK(static_cast<int>(fp16_in.size(0)) == fp16_total,
                "fp16_in rows mismatch");
    TORCH_CHECK(static_cast<int>(int8_in.size(0)) == int8_total,
                "int8_in rows mismatch");
    TORCH_CHECK(token_scales.numel() == int8_total,
                "token_scales must have int8_total entries");

    const int N = static_cast<int>(topk_ids.size(0));
    const int top_k = static_cast<int>(topk_ids.size(1));
    TORCH_CHECK(topk_weights.sizes() == topk_ids.sizes(),
                "topk_weights shape mismatch");
    TORCH_CHECK(dest_rows.sizes() == topk_ids.sizes(),
                "dest_rows shape mismatch");
    TORCH_CHECK(is_int8_mask.sizes() == topk_ids.sizes(),
                "is_int8_mask shape mismatch");
    TORCH_CHECK(N <= pool.max_tokens(), "N exceeds pool capacity");

    auto out_tensor = resolve_out_tensor(out, N, H, pool.device_index());
    __half* out_ptr = out_tensor.has_value()
        ? reinterpret_cast<__half*>(out_tensor->data_ptr<at::Half>())
        : nullptr;

    const torch::Tensor ids_i32 = to_i32_cuda(topk_ids, "topk_ids");
    const torch::Tensor dest_i32 = to_i32_cuda(dest_rows, "dest_rows");
    const torch::Tensor mask_u8 = to_u8_cuda(is_int8_mask, "is_int8_mask");
    const torch::Tensor weights_f32 =
        topk_weights.detach().to(torch::kFloat).contiguous();

    runtime.forward_moe_cuda_raw(
        reinterpret_cast<const __half*>(fp16_in.data_ptr<at::Half>()),
        reinterpret_cast<const std::int8_t*>(int8_in.data_ptr()),
        token_scales.data_ptr<float>(),
        fp16_offsets_host,
        int8_offsets_host,
        ids_i32.data_ptr<std::int32_t>(),
        weights_f32.data_ptr<float>(),
        dest_i32.data_ptr<std::int32_t>(),
        mask_u8.data_ptr<std::uint8_t>(),
        N, top_k,
        at::cuda::getCurrentCUDAStream(),
        out_ptr);

    if (out_tensor.has_value()) {
        return *out_tensor;
    }
    return make_pool_blob(pool_sp, pool.fp16_final_pool(), {N, H}, half_options(pool))
        .clone();
}

py::dict forward_moe_cuda_from_logits(
    mini_dynamoe::DynamoRuntime& runtime,
    const torch::Tensor& x,
    const torch::Tensor& logits,
    const torch::Tensor& expert_sig,
    float gate_threshold_tau,
    int expert_capacity_limit,
    float sig_threshold,
    py::object out = py::none()) {
    auto pool_sp = runtime.pool_shared();
    auto& pool = *pool_sp;
    const int E = pool.num_experts();
    const int K = pool.top_k();
    const int H = pool.d_model();

    check_fp16_cuda_contiguous(x, "x");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == H, "x must be [N, H]");
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2,
                "logits must be a 2-D CUDA tensor");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat ||
                logits.scalar_type() == torch::kHalf,
                "logits must be float32 or float16");
    TORCH_CHECK(logits.is_contiguous(), "logits must be contiguous");
    check_cuda_contiguous(expert_sig, torch::kFloat, "expert_sig");

    const int N = static_cast<int>(logits.size(0));
    TORCH_CHECK(N > 0 && N <= pool.max_tokens(),
                "x/logits token count exceeds pool max_tokens");
    TORCH_CHECK(N == x.size(0), "x/logits token count mismatch");
    TORCH_CHECK(static_cast<int>(logits.size(1)) == E, "logits E mismatch");
    TORCH_CHECK(expert_sig.numel() == E, "expert_sig must have E entries");

    auto out_tensor = resolve_out_tensor(out, N, H, pool.device_index());
    __half* out_ptr = out_tensor.has_value()
        ? reinterpret_cast<__half*>(out_tensor->data_ptr<at::Half>())
        : nullptr;

    runtime.forward_moe_from_logits_raw(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        logits.data_ptr(),
        logits.scalar_type() == torch::kHalf,
        expert_sig.data_ptr<float>(),
        N,
        gate_threshold_tau,
        expert_capacity_limit,
        sig_threshold,
        out_ptr,
        at::cuda::getCurrentCUDAStream());

    const int fp16_total = pool.host_fp16_offsets()[E];
    const int int8_total = pool.host_int8_offsets()[E];
    const auto h = half_options(pool);
    const auto q = int8_options(pool);
    const auto u8 = uint8_options(pool);
    const auto i32 = int32_options(pool);
    const auto f = float_options(pool);

    py::dict result;
    if (out_tensor.has_value()) {
        result["output"] = *out_tensor;
    } else {
        result["output"] =
            make_pool_blob(pool_sp, pool.fp16_final_pool(), {N, H}, h).clone();
    }
    result["topk_ids"] = make_pool_blob(pool_sp, pool.topk_ids(), {N, K}, i32);
    result["topk_weights"] = make_pool_blob(pool_sp, pool.topk_weights(), {N, K}, f);
    result["is_int8_mask"] = make_pool_blob(pool_sp, pool.is_int8_mask(), {N, K}, u8);
    result["reason_codes"] = make_pool_blob(pool_sp, pool.reason_codes(), {N, K}, i32);
    result["fp16_counts"] = make_pool_blob(pool_sp, pool.fp16_counts(), {E}, i32);
    result["int8_counts"] = make_pool_blob(pool_sp, pool.int8_counts(), {E}, i32);
    result["fp16_expert_offsets"] = make_pool_blob(pool_sp, pool.fp16_offsets(), {E + 1}, i32);
    result["int8_expert_offsets"] = make_pool_blob(pool_sp, pool.int8_offsets(), {E + 1}, i32);
    result["dest_row_indices"] = make_pool_blob(pool_sp, pool.dest_row_indices(), {N, K}, i32);
    result["fp16_in_pool"] = make_pool_blob(pool_sp, pool.fp16_in_pool(), {fp16_total, H}, h);
    result["int8_in_pool"] = make_pool_blob(pool_sp, pool.int8_in_pool(), {int8_total, H}, q);
    result["token_scales"] = make_pool_blob(pool_sp, pool.token_scale_pool(), {int8_total}, f);
    return result;
}

py::dict fused_router_and_scan_binding(const torch::Tensor& logits,
                                       int top_k,
                                       float gate_threshold_tau,
                                       int expert_capacity_limit,
                                       const torch::Tensor& expert_sig,
                                       float sig_threshold) {
    RouterOutputs out = run_fused_router(
        logits, top_k, gate_threshold_tau, expert_capacity_limit,
        expert_sig, sig_threshold);
    py::dict result;
    result["topk_ids"] = out.topk_ids;
    result["topk_weights"] = out.topk_weights;
    result["is_int8_mask"] = out.is_int8_mask;
    result["reason_codes"] = out.reason_codes;
    result["fp16_counts"] = out.fp16_counts;
    result["int8_counts"] = out.int8_counts;
    result["fp16_expert_offsets"] = out.fp16_offsets;
    result["int8_expert_offsets"] = out.int8_offsets;
    result["dest_row_indices"] = out.dest_row_indices;
    return result;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fused_quant_and_vectorized_permute_binding(const torch::Tensor& x,
                                           const torch::Tensor& dest,
                                           const torch::Tensor& mask,
                                           int fp16_total,
                                           int int8_total) {
    QuantOutputs out = run_fused_quant_permute(
        x, dest, mask, fp16_total, int8_total);
    return std::make_tuple(out.fp16_in_pool, out.int8_in_pool, out.token_scales);
}

torch::Tensor fused_unpermute_dequant_binding(
    const torch::Tensor& fp16_pool,
    const torch::Tensor& int32_pool,
    const torch::Tensor& token_scales,
    const torch::Tensor& weight_scales,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& dest,
    const torch::Tensor& mask) {
    return run_fused_unpermute(
        fp16_pool, int32_pool, token_scales, weight_scales,
        topk_ids, topk_weights, dest, mask);
}

// Negative test helper: invalid lda must be caught by CHECK_CUBLAS.
void cublas_bug_drill_bad_lda() {
    constexpr int M = 2;
    constexpr int N = 4;
    constexpr int K = 8;
    void* x = nullptr;
    void* w = nullptr;
    void* y = nullptr;
    CHECK_CUDA(cudaMalloc(&x, sizeof(__half) * M * K));
    CHECK_CUDA(cudaMalloc(&w, sizeof(__half) * N * K));
    CHECK_CUDA(cudaMalloc(&y, sizeof(__half) * M * N));

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    float alpha = 1.0f;
    float beta = 0.0f;
    try {
        CHECK_CUBLAS(cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N, M, K,
            &alpha,
            w, CUDA_R_16F, K - 1,
            x, CUDA_R_16F, K,
            &beta,
            y, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } catch (...) {
        cudaFree(x);
        cudaFree(w);
        cudaFree(y);
        throw;
    }
    cudaFree(x);
    cudaFree(w);
    cudaFree(y);
    throw std::runtime_error("invalid lda check unexpectedly succeeded");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DualMoE: C++/CUDA runtime and fused kernels";

    m.def("vector_add_fp16", &vector_add_fp16,
          "Vectorised FP16 element-wise add (128-bit float4 loads/stores)",
          py::arg("a"), py::arg("b"));
    m.def("timed_vector_add_fp16", &timed_vector_add_fp16,
          "Average kernel time in milliseconds using cudaEvent_t",
          py::arg("a"), py::arg("b"), py::arg("warmup") = 5,
          py::arg("iters") = 20);
    m.def("get_device_arch_info", &get_device_arch_info,
          "Query CUDA device architecture and memory topology",
          py::arg("device") = -1);
    m.def("synchronize", &synchronize, "cudaDeviceSynchronize with error check");

    py::class_<mini_dynamoe::DualPrecisionExpertPool,
               std::shared_ptr<mini_dynamoe::DualPrecisionExpertPool>>(
        m, "DualPrecisionExpertPool")
        .def(py::init([](int num_experts, int max_tokens, int top_k,
                         int d_model, int d_ff) {
                 return std::make_shared<mini_dynamoe::DualPrecisionExpertPool>(
                     mini_dynamoe::DualPrecisionPoolConfig{
                         num_experts, max_tokens, top_k, d_model, d_ff});
             }),
             py::arg("num_experts"), py::arg("max_tokens"), py::arg("top_k"),
             py::arg("d_model"), py::arg("d_ff"))
        .def("total_allocated_bytes",
             &mini_dynamoe::DualPrecisionExpertPool::total_allocated_bytes)
        .def("num_slices", &mini_dynamoe::DualPrecisionExpertPool::num_slices)
        .def("check_all_aligned_256",
             &mini_dynamoe::DualPrecisionExpertPool::check_all_aligned_256)
        .def("slice_addresses", &pool_slice_addresses)
        .def("views", &pool_views)
        .def("load_weights", &load_pool_weights,
             py::arg("w_gate_fp16"), py::arg("w_up_fp16"), py::arg("w_down_fp16"),
             py::arg("w_gate_int8"), py::arg("w_up_int8"), py::arg("w_down_int8"),
             py::arg("s_gate"), py::arg("s_up"), py::arg("s_down"));

    py::class_<mini_dynamoe::DynamoRuntime>(m, "DynamoRuntime")
        .def(py::init<std::shared_ptr<mini_dynamoe::DualPrecisionExpertPool>, int>(),
             py::arg("pool"), py::arg("num_streams") = 8)
        .def("num_streams", &mini_dynamoe::DynamoRuntime::num_streams)
        .def("num_experts", &mini_dynamoe::DynamoRuntime::num_experts)
        .def("dispatch_dual_pool_linear", &dispatch_dual_pool_linear,
             py::arg("fp16_in"), py::arg("int8_in"),
             py::arg("w_fp16"), py::arg("w_int8"),
             py::arg("fp16_out"), py::arg("int32_out"),
             py::arg("fp16_offsets"), py::arg("int8_offsets"))
        .def("forward_moe_dispatch", &forward_moe_dispatch,
             py::arg("fp16_in"), py::arg("int8_in"), py::arg("token_scales"),
             py::arg("fp16_offsets"), py::arg("int8_offsets"),
             py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("dest_rows"), py::arg("is_int8_mask"),
             py::arg("out") = py::none())
        .def("forward_moe_cuda", &forward_moe_dispatch,
             py::arg("fp16_in"), py::arg("int8_in"), py::arg("token_scales"),
             py::arg("fp16_offsets"), py::arg("int8_offsets"),
             py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("dest_rows"), py::arg("is_int8_mask"),
             py::arg("out") = py::none())
        .def("forward_moe_cuda_from_logits", &forward_moe_cuda_from_logits,
             py::arg("x"), py::arg("logits"), py::arg("expert_sig"),
             py::arg("gate_threshold_tau") = 0.35f,
             py::arg("expert_capacity_limit") = -1,
             py::arg("sig_threshold") = 0.05f,
             py::arg("out") = py::none());

    m.def("fused_router_and_scan_cuda", &fused_router_and_scan_binding,
          py::arg("logits"), py::arg("top_k"),
          py::arg("gate_threshold_tau") = 0.35f,
          py::arg("expert_capacity_limit") = -1,
          py::arg("expert_sig"), py::arg("sig_threshold") = 0.05f);
    m.def("fused_quant_and_vectorized_permute_cuda",
          &fused_quant_and_vectorized_permute_binding,
          py::arg("x"), py::arg("dest_row_indices"), py::arg("is_int8_mask"),
          py::arg("fp16_total"), py::arg("int8_total"));
    m.def("fused_unpermute_dequant_cuda", &fused_unpermute_dequant_binding,
          py::arg("fp16_out_pool"), py::arg("int32_out_pool"),
          py::arg("token_scales"), py::arg("weight_scales"),
          py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("dest_row_indices"), py::arg("is_int8_mask"));

    m.def("cublas_gemm_fp16_tc", &cublas_gemm_fp16_tc,
          "Row-major FP16 GEMM via cuBLASGemmEx Tensor Cores",
          py::arg("X"), py::arg("W"));
    m.def("cublas_gemm_int8_tc", &cublas_gemm_int8_tc,
          "Row-major INT8->INT32 GEMM via cuBLASGemmEx Tensor Cores",
          py::arg("X"), py::arg("W"));
    m.def("cublas_bug_drill_bad_lda", &cublas_bug_drill_bad_lda,
          "Verify invalid lda error handling in CHECK_CUBLAS");

    m.attr("__version__") = "0.2.0";
    m.attr("compiled_arch") = std::string(MINI_DYNAMOE_CUDA_ARCH);
}
