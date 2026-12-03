"""hand-written CUDA kernels: parity, sanitizer-friendly bounds, benchmark.

Run on NVIDIA A100-SXM4-80GB:
    pytest -v -s tests/test_cuda_kernels.py
"""
from __future__ import annotations

import csv
import gc
import time
from pathlib import Path
from typing import Dict, Tuple

import pytest
import torch

from mini_dynamoe import _C

if _C is None:
    pytest.skip("mini_dynamoe._C is not built", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA tests require CUDA", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402
from mini_dynamoe.dynamo_policy import (  # noqa: E402
    DynamoSwitchPolicy,
    compute_expert_significance,
    generate_synthetic_routing_logits,
)
from mini_dynamoe.ref_moe import (  # noqa: E402
    RefMoELayer,
    quantize_activations_per_token,
)
from mini_dynamoe.triton_kernels import (  # noqa: E402
    fused_quant_and_permute_triton,
    fused_unpermute_and_dequant_triton,
    triton_moe_forward,
)
from tests.utils_verify import compute_metrics  # noqa: E402

DEVICE = torch.device("cuda:0")
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


# -----------------------------------------------------------------------------
# Reference helpers
# -----------------------------------------------------------------------------
def _quant_permute_reference(
    x: torch.Tensor,
    dest_row_indices: torch.Tensor,
    is_int8_mask: torch.Tensor,
    fp16_total: int,
    int8_total: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = x.shape
    top_k = dest_row_indices.shape[1]
    mask = is_int8_mask.to(torch.bool).cpu()
    dest = dest_row_indices.to(torch.int64).cpu()
    fp16_pool = torch.zeros((fp16_total, k), dtype=torch.float16, device=x.device)
    int8_pool = torch.zeros((int8_total, k), dtype=torch.int8, device=x.device)
    scales = torch.zeros((int8_total,), dtype=torch.float32, device=x.device)
    for token_id in range(n):
        for k_idx in range(top_k):
            row = int(dest[token_id, k_idx].item())
            if bool(mask[token_id, k_idx]):
                q, s = quantize_activations_per_token(x[token_id:token_id + 1])
                int8_pool[row] = q[0]
                scales[row] = s[0]
            else:
                fp16_pool[row] = x[token_id].to(torch.float16)
    return fp16_pool, int8_pool, scales


def _unpermute_reference(
    fp16_pool: torch.Tensor,
    int32_pool: torch.Tensor,
    token_scales: torch.Tensor,
    weight_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    dest_row_indices: torch.Tensor,
    is_int8_mask: torch.Tensor,
) -> torch.Tensor:
    n, top_k = topk_ids.shape
    n_out = weight_scales.shape[1]
    out = torch.zeros((n, n_out), dtype=torch.float32, device=fp16_pool.device)
    mask = is_int8_mask.to(torch.bool)
    for token_id in range(n):
        for k_idx in range(top_k):
            row = int(dest_row_indices[token_id, k_idx].item())
            expert = int(topk_ids[token_id, k_idx].item())
            if bool(mask[token_id, k_idx]):
                raw = int32_pool[row].to(torch.float32)
                value = (
                    raw * token_scales[row] * weight_scales[expert]
                ).to(torch.float16).to(torch.float32)
            else:
                value = fp16_pool[row].to(torch.float32)
            out[token_id] += value * topk_weights[token_id, k_idx].to(torch.float32)
    return out.to(torch.float16)


def _offsets_from_counts(counts) -> torch.Tensor:
    values = [0]
    for count in counts:
        values.append(values[-1] + int(count))
    return torch.tensor(values, dtype=torch.int32)


def _route_from_logits(logits: torch.Tensor, top_k: int):
    probs = F.softmax(logits.to(DEVICE).to(torch.float32), dim=-1)
    weights, ids = torch.topk(probs, top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return probs, ids.to(torch.int64), weights.to(torch.float32), {
        "logits": logits.to(DEVICE).to(torch.float32),
        "probs": probs,
        "topk_ids": ids.to(torch.int64),
        "topk_weights": weights.to(torch.float32),
    }


def _bench(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def _bench_median(fn, trials: int = 3, warmup: int = 20, iters: int = 100) -> float:
    samples = sorted(_bench(fn, warmup=warmup, iters=iters) for _ in range(trials))
    return samples[len(samples) // 2]


def _bench_cpu(fn, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iters


# -----------------------------------------------------------------------------
# 1. Router + deterministic scan parity
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("num_experts", [8, 16, 32])
def test_fused_router_and_scan_cuda_parity(num_experts: int):
    torch.manual_seed(100 + num_experts)
    n, top_k = 128, 2
    logits = torch.randn(n, num_experts, device=DEVICE)
    expert_sig = torch.softmax(torch.randn(num_experts, device=DEVICE), dim=0)
    tau = 0.35
    capacity = int(1.25 * n * top_k / num_experts)
    sig_threshold = 0.05

    got = _C.fused_router_and_scan_cuda(
        logits, top_k, tau, capacity, expert_sig, sig_threshold
    )
    probs = F.softmax(logits, dim=-1)
    reference_weights, reference_ids = torch.topk(probs, top_k, dim=-1)
    reference_weights = reference_weights / reference_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-12)
    reference = DynamoSwitchPolicy(
        gate_threshold_tau=tau,
        expert_capacity_limit=capacity,
        sig_threshold=sig_threshold,
    )(reference_ids, reference_weights, expert_sig)

    assert torch.equal(got["topk_ids"].to(torch.int64), reference_ids), "topk ids"
    torch.testing.assert_close(
        got["topk_weights"], reference_weights, rtol=2e-5, atol=2e-6
    )
    assert torch.equal(
        got["is_int8_mask"].to(torch.bool), reference["is_int8_mask"]
    ), "is_int8_mask"
    assert torch.equal(
        got["fp16_expert_offsets"].to(torch.int64),
        reference["fp16_expert_offsets"].to(torch.int64),
    ), "fp16 offsets"
    assert torch.equal(
        got["int8_expert_offsets"].to(torch.int64),
        reference["int8_expert_offsets"].to(torch.int64),
    ), "int8 offsets"
    assert torch.equal(
        got["dest_row_indices"].to(torch.int64),
        reference["dest_row_indices"].to(torch.int64),
    ), "dest rows"
    assert torch.equal(
        got["reason_codes"].to(torch.int64),
        reference["reason_codes"].to(torch.int64),
    ), "reason codes"
    print(f"\n[router] E={num_experts}: ids/mask/offsets/dest/reasons exact, "
          f"weights atol=2e-6")


# -----------------------------------------------------------------------------
# 2. Quant + vectorized permute bit exactness
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("width", [1024, 2048, 4096, 1000])
def test_fused_quant_and_vectorized_permute_bit_exact(width: int):
    torch.manual_seed(200 + width)
    n, e, top_k = 37, 8, 2
    x = torch.randn(n, width, device=DEVICE, dtype=torch.float16)
    logits = torch.randn(n, e, device=DEVICE)
    probs, ids, weights, _ = _route_from_logits(logits, top_k)
    schedule = DynamoSwitchPolicy(
        gate_threshold_tau=0.35,
        expert_capacity_limit=10 ** 9,
        sig_threshold=None,
    )(ids, weights, torch.full((e,), 1.0 / e, device=DEVICE))
    fp16_total = int(schedule["fp16_total"])
    int8_total = int(schedule["int8_total"])

    got = _C.fused_quant_and_vectorized_permute_cuda(
        x, schedule["dest_row_indices"], schedule["is_int8_mask"],
        fp16_total, int8_total)
    ref = _quant_permute_reference(
        x, schedule["dest_row_indices"], schedule["is_int8_mask"],
        fp16_total, int8_total)

    assert torch.equal(got[0], ref[0]), f"FP16 pool mismatch at K={width}"
    assert torch.equal(got[1], ref[1]), f"INT8 pool mismatch at K={width}"
    torch.testing.assert_close(got[2], ref[2], rtol=1e-6, atol=1e-7)
    print(f"\n[quant+permute] K={width}: bit-exact, fp16={fp16_total}, "
          f"int8={int8_total}")


# -----------------------------------------------------------------------------
# 3. Vectorized unpermute + dequant
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("n_out", [1000, 1024, 4096])
def test_fused_unpermute_dequant_cuda_exactness(n_out: int):
    torch.manual_seed(300 + n_out)
    n, e, top_k = 257, 8, 2
    logits = torch.randn(n, e, device=DEVICE)
    _, ids, weights, _ = _route_from_logits(logits, top_k)
    schedule = DynamoSwitchPolicy(
        gate_threshold_tau=0.35,
        expert_capacity_limit=10 ** 9,
        sig_threshold=None,
    )(ids, weights, torch.full((e,), 1.0 / e, device=DEVICE))
    fp16_total = int(schedule["fp16_total"])
    int8_total = int(schedule["int8_total"])

    fp16_pool = torch.randn(fp16_total, n_out, device=DEVICE, dtype=torch.float16)
    int32_pool = torch.randint(
        -2_000_000, 2_000_000, (int8_total, n_out),
        device=DEVICE, dtype=torch.int32)
    token_scales = torch.rand(int8_total, device=DEVICE) * 9e-5 + 1e-5
    weight_scales = torch.rand(e, n_out, device=DEVICE) * 4e-4 + 1e-4

    got = _C.fused_unpermute_dequant_cuda(
        fp16_pool, int32_pool, token_scales, weight_scales,
        ids, weights, schedule["dest_row_indices"], schedule["is_int8_mask"])
    ref = _unpermute_reference(
        fp16_pool, int32_pool, token_scales, weight_scales,
        ids, weights, schedule["dest_row_indices"], schedule["is_int8_mask"])
    metrics = compute_metrics(got, ref)
    print(f"\n[unpermute] N_out={n_out}: {metrics}")
    assert metrics["cosine_sim"] >= 0.99999
    assert metrics["max_abs_error"] < 1e-3


# -----------------------------------------------------------------------------
# 4. Full CUDA MoE parity and zero-allocation inference
# -----------------------------------------------------------------------------
def test_end_to_end_full_cuda_moe_parity():
    torch.manual_seed(400)
    E, N, K, H, I = 8, 64, 2, 128, 256
    layer = RefMoELayer(d_model=H, d_ff=I, num_experts=E, top_k=K).to(DEVICE).eval()
    layer.refresh_int8_cache()
    cache = layer._ensure_int8_cache()

    pool = _C.DualPrecisionExpertPool(E, N, K, H, I)
    pool.load_weights(
        layer.w_gate.detach().half(), layer.w_up.detach().half(),
        layer.w_down.detach().half(),
        cache["w_gate"][0], cache["w_up"][0], cache["w_down"][0],
        cache["w_gate"][1], cache["w_up"][1], cache["w_down"][1],
    )
    runtime = _C.DynamoRuntime(pool, 8)

    x = torch.randn(N, H, device=DEVICE, dtype=torch.float16)
    logits = generate_synthetic_routing_logits(N, E, "zipf", zipf_s=1.3, seed=5)
    probs, ids, weights, routing = _route_from_logits(logits, K)
    sig = compute_expert_significance(probs, layer.expert_activation_energies(x))
    capacity = int(1.25 * N * K / E)
    schedule = DynamoSwitchPolicy(0.35, capacity, 0.05)(ids, weights, sig)
    fp16_total = int(schedule["fp16_total"])
    int8_total = int(schedule["int8_total"])
    assert fp16_total > 0 and int8_total > 0

    fp16_in, int8_in, scales = _C.fused_quant_and_vectorized_permute_cuda(
        x, schedule["dest_row_indices"], schedule["is_int8_mask"],
        fp16_total, int8_total)

    def cuda_forward():
        return runtime.forward_moe_cuda(
            fp16_in, int8_in, scales,
            schedule["fp16_expert_offsets"].cpu(),
            schedule["int8_expert_offsets"].cpu(),
            ids, weights, schedule["dest_row_indices"], schedule["is_int8_mask"])

    with torch.no_grad():
        ref_mixed = layer(x, mode="dynamo_switch", is_int8_mask=schedule, routing=routing)
        ref_fp16 = layer(x, mode="fp16", routing=routing)
    out_cpp = cuda_forward()
    torch.cuda.synchronize()
    mixed_metrics = compute_metrics(out_cpp, ref_mixed)
    fp16_metrics = compute_metrics(out_cpp, ref_fp16)
    print(f"\n[full CUDA MoE] fp16={fp16_total}, int8={int8_total}")
    print(f"  vs dynamo_switch: {mixed_metrics}")
    print(f"  vs fp16:          {fp16_metrics}")
    assert mixed_metrics["cosine_sim"] >= 0.999
    assert fp16_metrics["cosine_sim"] >= 0.995

    # Warm up any lazy cuBLAS/runtime allocation, then verify strict peak zero-alloc.
    out_buf = torch.empty((N, H), device=DEVICE, dtype=torch.float16)
    logits_dev = logits.to(DEVICE).float().contiguous()
    for _ in range(2):
        runtime.forward_moe_cuda_from_logits(
            x, logits_dev, sig, 0.35, capacity, 0.05, out=out_buf)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        result = runtime.forward_moe_cuda_from_logits(
            x, logits_dev, sig, 0.35, capacity, 0.05, out=out_buf)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    after = torch.cuda.memory_allocated()
    assert peak == before, f"peak allocation increased by {peak - before} bytes"
    assert after == before, f"inference allocated {after - before} bytes"
    assert pool.views()["fp16_in_pool"].abs().sum().item() > 0.0
    print(f"  strict peak allocation delta: {peak - before} bytes")

    high_metrics = compute_metrics(result["output"], ref_mixed)
    print(f"  forward_moe_cuda_from_logits vs dynamo_switch: {high_metrics}")
    assert high_metrics["cosine_sim"] >= 0.999


# -----------------------------------------------------------------------------
# 4b. Boundary and safety unit tests
# -----------------------------------------------------------------------------
def _make_small_runtime(e=8, max_tokens=64, top_k=2, h=128, i=256, seed=700):
    torch.manual_seed(seed)
    layer = RefMoELayer(d_model=h, d_ff=i, num_experts=e, top_k=top_k).to(DEVICE).eval()
    layer.refresh_int8_cache()
    cache = layer._ensure_int8_cache()
    pool = _C.DualPrecisionExpertPool(e, max_tokens, top_k, h, i)
    pool.load_weights(
        layer.w_gate.detach().half(), layer.w_up.detach().half(),
        layer.w_down.detach().half(),
        cache["w_gate"][0], cache["w_up"][0], cache["w_down"][0],
        cache["w_gate"][1], cache["w_up"][1], cache["w_down"][1],
    )
    runtime = _C.DynamoRuntime(pool, 8)
    return layer, pool, runtime


def test_boundary_all_fp16_and_all_int8():
    E, N, K, H, I = 8, 32, 2, 128, 256
    layer, pool, runtime = _make_small_runtime(E, N, K, H, I, seed=701)
    x = torch.randn(N, H, device=DEVICE, dtype=torch.float16)
    logits = torch.randn(N, E, device=DEVICE, dtype=torch.float32)
    sig = torch.full((E,), 1.0 / E, device=DEVICE, dtype=torch.float32)
    _, _, _, routing = _route_from_logits(logits, K)

    with torch.no_grad():
        ref_fp16 = layer(x, mode="fp16", routing=routing)
        ref_int8 = layer(x, mode="static_int8", routing=routing)

    out_buf = torch.empty((N, H), device=DEVICE, dtype=torch.float16)
    res_fp16 = runtime.forward_moe_cuda_from_logits(
        x, logits, sig, 0.0, 10 ** 9, -1.0, out=out_buf)
    torch.cuda.synchronize()
    assert res_fp16["int8_in_pool"].shape[0] == 0
    assert res_fp16["fp16_in_pool"].shape[0] == N * K
    assert compute_metrics(res_fp16["output"], ref_fp16)["cosine_sim"] >= 0.9999

    res_int8 = runtime.forward_moe_cuda_from_logits(
        x, logits, sig, 1.01, 10 ** 9, -1.0, out=out_buf)
    torch.cuda.synchronize()
    assert res_int8["fp16_in_pool"].shape[0] == 0
    assert res_int8["int8_in_pool"].shape[0] == N * K
    assert compute_metrics(res_int8["output"], ref_int8)["cosine_sim"] >= 0.999


def test_boundary_single_token():
    E, N, K, H, I = 8, 1, 2, 128, 256
    layer, pool, runtime = _make_small_runtime(E, 16, K, H, I, seed=702)
    x = torch.randn(N, H, device=DEVICE, dtype=torch.float16)
    logits = torch.randn(N, E, device=DEVICE, dtype=torch.float32)
    sig = torch.full((E,), 1.0 / E, device=DEVICE, dtype=torch.float32)
    probs, ids, weights, routing = _route_from_logits(logits, K)
    schedule = DynamoSwitchPolicy(0.35, 10, 0.05)(ids, weights, sig)

    with torch.no_grad():
        ref = layer(x, mode="dynamo_switch", is_int8_mask=schedule, routing=routing)
    res = runtime.forward_moe_cuda_from_logits(x, logits, sig, 0.35, 10, 0.05)
    torch.cuda.synchronize()
    assert res["output"].shape == (1, H)
    assert torch.isfinite(res["output"]).all()
    assert compute_metrics(res["output"], ref)["cosine_sim"] >= 0.999


def test_boundary_fp16_logits():
    E, N, K, H, I = 8, 32, 2, 128, 256
    layer, pool, runtime = _make_small_runtime(E, N, K, H, I, seed=703)
    x = torch.randn(N, H, device=DEVICE, dtype=torch.float16)
    logits_fp16 = torch.randn(N, E, device=DEVICE, dtype=torch.float16)
    sig = torch.full((E,), 1.0 / E, device=DEVICE, dtype=torch.float32)
    _, ids, weights, routing = _route_from_logits(logits_fp16.float(), K)
    schedule = DynamoSwitchPolicy(0.35, 100, 0.05)(ids, weights, sig)

    with torch.no_grad():
        ref = layer(x, mode="dynamo_switch", is_int8_mask=schedule, routing=routing)
    res = runtime.forward_moe_cuda_from_logits(x, logits_fp16, sig, 0.35, 100, 0.05)
    torch.cuda.synchronize()
    assert torch.isfinite(res["output"]).all()
    assert compute_metrics(res["output"], ref)["cosine_sim"] >= 0.999


def test_boundary_consecutive_calls_and_lifetime_safety():
    E, N, K, H, I = 8, 16, 2, 128, 256
    _, pool, rt = _make_small_runtime(E, N, K, H, I, seed=704)
    x1 = torch.randn(N, H, device=DEVICE, dtype=torch.float16)
    x2 = torch.randn(N, H, device=DEVICE, dtype=torch.float16) * 2.0
    logits1 = torch.randn(N, E, device=DEVICE, dtype=torch.float32)
    logits2 = torch.randn(N, E, device=DEVICE, dtype=torch.float32)
    sig = torch.full((E,), 1.0 / E, device=DEVICE, dtype=torch.float32)

    res1 = rt.forward_moe_cuda_from_logits(x1, logits1, sig, 0.35, 32, 0.05)
    y1 = res1["output"]
    y1_ref = y1.clone()
    res2 = rt.forward_moe_cuda_from_logits(x2, logits2, sig, 0.35, 32, 0.05)
    y2 = res2["output"]
    torch.cuda.synchronize()
    assert torch.equal(y1, y1_ref), "second call overwrote first call output"
    assert not torch.equal(y1, y2)

    # Keep a view into the Arena as well to verify custom deleter keeps pool alive.
    topk_view = res1["topk_ids"]
    del res1, res2, rt, pool
    gc.collect()
    torch.cuda.synchronize()
    assert torch.equal(y1, y1_ref)
    assert int(topk_view.min().item()) >= 0


def test_boundary_unaligned_slice_and_nan_logits():
    E, N, K, H = 8, 16, 2, 1024
    buf = torch.randn(N * H + 1, device=DEVICE, dtype=torch.float16)
    x_unaligned = buf[1:].view(N, H)
    assert x_unaligned.is_contiguous() and (x_unaligned.data_ptr() % 16 != 0)

    logits = torch.randn(N, E, device=DEVICE, dtype=torch.float32)
    _, ids, weights, _ = _route_from_logits(logits, K)
    schedule = DynamoSwitchPolicy(0.35, 10 ** 9, None)(
        ids, weights, torch.full((E,), 1.0 / E, device=DEVICE))
    fp16_total = int(schedule["fp16_total"])
    int8_total = int(schedule["int8_total"])
    got = _C.fused_quant_and_vectorized_permute_cuda(
        x_unaligned, schedule["dest_row_indices"], schedule["is_int8_mask"],
        fp16_total, int8_total)
    ref = _quant_permute_reference(
        x_unaligned, schedule["dest_row_indices"], schedule["is_int8_mask"],
        fp16_total, int8_total)
    assert torch.equal(got[0], ref[0])
    assert torch.equal(got[1], ref[1])

    nan_logits = torch.full((N, E), float("nan"), device=DEVICE, dtype=torch.float32)
    sig = torch.full((E,), 1.0 / E, device=DEVICE, dtype=torch.float32)
    router_out = _C.fused_router_and_scan_cuda(nan_logits, K, 0.35, 32, sig, 0.05)
    torch.cuda.synchronize()
    ids_nan = router_out["topk_ids"]
    assert int(ids_nan.min().item()) >= 0 and int(ids_nan.max().item()) < E


def test_boundary_cpu_topk_weights_raises():
    E, N, K, H, I = 8, 8, 2, 128, 256
    _, pool, rt = _make_small_runtime(E, N, K, H, I, seed=705)
    fp16_pool = torch.zeros((N * K, H), device=DEVICE, dtype=torch.float16)
    int32_pool = torch.zeros((0, H), device=DEVICE, dtype=torch.int32)
    int8_in = torch.zeros((0, H), device=DEVICE, dtype=torch.int8)
    token_scales = torch.zeros((0,), device=DEVICE, dtype=torch.float32)
    weight_scales = torch.ones((E, H), device=DEVICE, dtype=torch.float32)
    topk_ids = torch.zeros((N, K), device=DEVICE, dtype=torch.int32)
    topk_weights_cpu = torch.full((N, K), 0.5, device="cpu", dtype=torch.float32)
    dest = torch.arange(N * K, device=DEVICE, dtype=torch.int32).view(N, K)
    mask = torch.zeros((N, K), device=DEVICE, dtype=torch.uint8)
    fp16_off = _offsets_from_counts([N * K] + [0] * (E - 1))
    int8_off = _offsets_from_counts([0] * E)

    with pytest.raises(RuntimeError):
        _C.fused_unpermute_dequant_cuda(
            fp16_pool, int32_pool, token_scales, weight_scales,
            topk_ids, topk_weights_cpu, dest, mask)
    with pytest.raises(RuntimeError):
        rt.forward_moe_cuda(
            fp16_pool, int8_in, token_scales, fp16_off, int8_off,
            topk_ids, topk_weights_cpu, dest, mask)


# -----------------------------------------------------------------------------
# 5. Three-way benchmark: Eager vs Triton vs Hand-written CUDA
# -----------------------------------------------------------------------------
def test_three_way_kernel_benchmark_eager_vs_triton_vs_cuda():
    torch.manual_seed(500)
    N, E, TOP_K, K_IN, N_OUT = 512, 8, 2, 4096, 4096
    logits = torch.randn(N, E, device=DEVICE)
    sig = torch.softmax(torch.randn(E, device=DEVICE), dim=0)
    capacity = int(1.25 * N * TOP_K / E)

    probs = F.softmax(logits, dim=-1)
    ref_weights, ref_ids = torch.topk(probs, TOP_K, dim=-1)
    ref_weights = ref_weights / ref_weights.sum(-1, keepdim=True).clamp_min(1e-12)

    def python_router():
        policy = DynamoSwitchPolicy(0.35, capacity, 0.05)
        return policy(ref_ids, ref_weights, sig)

    def cuda_router():
        return _C.fused_router_and_scan_cuda(logits, TOP_K, 0.35, capacity, sig, 0.05)

    router_py_ms = _bench_cpu(python_router)
    router_cuda_ms = _bench_median(cuda_router, warmup=20, iters=100)

    schedule = DynamoSwitchPolicy(0.35, capacity, 0.05)(
        ref_ids, ref_weights, sig)
    dest = schedule["dest_row_indices"]
    mask = schedule["is_int8_mask"]
    fp16_total = int((~mask.to(torch.bool)).sum().item())
    int8_total = int(mask.to(torch.bool).sum().item())
    x = torch.randn(N, K_IN, device=DEVICE, dtype=torch.float16)

    def eager_quant():
        fp16_pool = torch.empty((fp16_total, K_IN), dtype=torch.float16, device=DEVICE)
        int8_pool = torch.empty((int8_total, K_IN), dtype=torch.int8, device=DEVICE)
        scales = torch.empty((int8_total,), dtype=torch.float32, device=DEVICE)
        tokens = torch.arange(N, device=DEVICE).repeat_interleave(TOP_K)
        mask_flat = mask.to(torch.bool).reshape(-1)
        dest_flat = dest.reshape(-1)
        fp16_rows = tokens[~mask_flat]
        int8_rows = tokens[mask_flat]
        fp16_pool.index_copy_(0, dest_flat[~mask_flat], x[fp16_rows])
        if int8_total:
            rows = x[int8_rows].to(torch.float32)
            s = torch.clamp(rows.abs().amax(-1) / 127.0, min=1e-8)
            q = torch.clamp(torch.round(rows / s.unsqueeze(-1)), -128, 127).to(torch.int8)
            int8_pool.index_copy_(0, dest_flat[mask_flat], q)
            scales.index_copy_(0, dest_flat[mask_flat], s)
        return fp16_pool, int8_pool, scales

    def triton_quant():
        return fused_quant_and_permute_triton(
            x, dest, mask, fp16_total, int8_total)

    def cuda_quant():
        return _C.fused_quant_and_vectorized_permute_cuda(
            x, dest, mask, fp16_total, int8_total)

    q_eager_ms = _bench_median(eager_quant)
    q_triton_ms = _bench_median(triton_quant)
    q_cuda_ms = _bench_median(cuda_quant)

    fp16_pool = torch.randn(fp16_total, N_OUT, device=DEVICE, dtype=torch.float16)
    int32_pool = torch.randint(
        -2_000_000, 2_000_000, (int8_total, N_OUT),
        device=DEVICE, dtype=torch.int32)
    token_scales = torch.rand(int8_total, device=DEVICE) * 9e-5 + 1e-5
    weight_scales = torch.rand(E, N_OUT, device=DEVICE) * 4e-4 + 1e-4

    tokens = torch.arange(N, device=DEVICE).repeat_interleave(TOP_K)
    ids_flat = ref_ids.reshape(-1)
    weights_flat = ref_weights.reshape(-1)
    mask_flat = mask.to(torch.bool).reshape(-1)
    dest_flat = dest.reshape(-1)
    fp16_tokens = tokens[~mask_flat]
    int8_tokens = tokens[mask_flat]
    fp16_dest = dest_flat[~mask_flat]
    int8_dest = dest_flat[mask_flat]
    fp16_gate = weights_flat[~mask_flat]
    int8_gate = weights_flat[mask_flat]
    int8_experts = ids_flat[mask_flat]

    def eager_unpermute():
        out = torch.zeros((N, N_OUT), dtype=torch.float32, device=DEVICE)
        out.index_add_(
            0, fp16_tokens,
            fp16_pool[fp16_dest].to(torch.float32) * fp16_gate.unsqueeze(-1))
        if int8_total:
            raw = int32_pool[int8_dest].to(torch.float32)
            value = (
                raw * token_scales[int8_dest].unsqueeze(-1)
                * weight_scales[int8_experts]
            ).to(torch.float16).to(torch.float32)
            out.index_add_(
                0, int8_tokens, value * int8_gate.unsqueeze(-1))
        return out.to(torch.float16)

    def triton_unpermute():
        return fused_unpermute_and_dequant_triton(
            fp16_pool, int32_pool, token_scales, weight_scales,
            ref_ids, ref_weights, dest, mask)

    def cuda_unpermute():
        return _C.fused_unpermute_dequant_cuda(
            fp16_pool, int32_pool, token_scales, weight_scales,
            ref_ids, ref_weights, dest, mask)

    u_eager_ms = _bench_median(eager_unpermute)
    u_triton_ms = _bench_median(triton_unpermute)
    u_cuda_ms = _bench_median(cuda_unpermute)

    # End-to-end gated-FFN layer at the same dimensions.
    layer = RefMoELayer(
        d_model=K_IN, d_ff=N_OUT, num_experts=E, top_k=TOP_K
    ).to(DEVICE).eval()
    layer.refresh_int8_cache()
    cache = layer._ensure_int8_cache()
    pool = _C.DualPrecisionExpertPool(E, N, TOP_K, K_IN, N_OUT)
    pool.load_weights(
        layer.w_gate.detach().half(), layer.w_up.detach().half(),
        layer.w_down.detach().half(),
        cache["w_gate"][0], cache["w_up"][0], cache["w_down"][0],
        cache["w_gate"][1], cache["w_up"][1], cache["w_down"][1],
    )
    runtime = _C.DynamoRuntime(pool, 8)
    x_half = x.to(torch.float16)
    routing = {
        "logits": logits,
        "probs": probs,
        "topk_ids": ref_ids,
        "topk_weights": ref_weights,
    }

    def eager_moe():
        return layer(x_half, mode="dynamo_switch", is_int8_mask=schedule, routing=routing)

    def triton_moe():
        return triton_moe_forward(layer, x_half, schedule, routing=routing)

    # Full C++ path: fused quant/permute + multi-stream GEMMs +
    # vectorized SwiGLU + fused unpermute, matching the Eager/Triton scope.
    def cuda_moe_full():
        cuda_fp16, cuda_int8, cuda_scales = _C.fused_quant_and_vectorized_permute_cuda(
            x_half, dest, mask, fp16_total, int8_total)
        return runtime.forward_moe_cuda(
            cuda_fp16, cuda_int8, cuda_scales,
            schedule["fp16_expert_offsets"].cpu(),
            schedule["int8_expert_offsets"].cpu(),
            ref_ids, ref_weights, dest, mask)

    moe_eager_ms = _bench_median(eager_moe, warmup=3, iters=20)
    moe_triton_ms = _bench_median(triton_moe, warmup=3, iters=20)
    moe_cuda_ms = _bench_median(cuda_moe_full, warmup=3, iters=20)

    quant_bw = lambda ms: (
        (N * K_IN * 2 + fp16_total * K_IN * 2 + int8_total * K_IN + int8_total * 4)
        / (ms * 1e-3) / 1e9
    )
    unperm_bw = lambda ms: (
        (fp16_total * N_OUT * 2 + int8_total * N_OUT * 4
         + int8_total * N_OUT * 4 + N * N_OUT * 2)
        / (ms * 1e-3) / 1e9
    )

    rows = [
        {
            "stage": "router_schedule",
            "pytorch_ms": router_py_ms,
            "triton_ms": None,
            "cuda_ms": router_cuda_ms,
        },
        {
            "stage": "quant_permute",
            "pytorch_ms": q_eager_ms,
            "triton_ms": q_triton_ms,
            "cuda_ms": q_cuda_ms,
            "eager_bw_gbs": quant_bw(q_eager_ms),
            "triton_bw_gbs": quant_bw(q_triton_ms),
            "cuda_bw_gbs": quant_bw(q_cuda_ms),
        },
        {
            "stage": "dequant_unpermute",
            "pytorch_ms": u_eager_ms,
            "triton_ms": u_triton_ms,
            "cuda_ms": u_cuda_ms,
            "eager_bw_gbs": unperm_bw(u_eager_ms),
            "triton_bw_gbs": unperm_bw(u_triton_ms),
            "cuda_bw_gbs": unperm_bw(u_cuda_ms),
        },
        {
            "stage": "end_to_end_moe",
            "pytorch_ms": moe_eager_ms,
            "triton_ms": moe_triton_ms,
            "cuda_ms": moe_cuda_ms,
        },
    ]

    print("\n[cuda three-way benchmark] N=512 E=8 top_k=2 K_in=4096 N_out=4096")
    print("  +--------------------+-------------+-------------+-------------+"
          "-------------+-------------+")
    print("  | stage              | eager(ms)   | triton(ms)  | cuda(ms)    |"
          " cuda/eager  | cuda/triton |")
    print("  +--------------------+-------------+-------------+-------------+"
          "-------------+-------------+")
    for row in rows:
        triton_text = "     n/a   " if row["triton_ms"] is None else f"{row['triton_ms']:11.4f}"
        triton_speed = "    n/a   " if row["triton_ms"] is None else f"{row['triton_ms'] / row['cuda_ms']:9.2f}x"
        print(f"  | {row['stage']:18s} | {row['pytorch_ms']:11.4f} | "
              f"{triton_text} | {row['cuda_ms']:11.4f} | "
              f"{row['pytorch_ms'] / row['cuda_ms']:9.2f}x | {triton_speed:>9s} |")
    print("  +--------------------+-------------+-------------+-------------+"
          "-------------+-------------+")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "cuda_benchmark.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "stage", "pytorch_ms", "triton_ms", "cuda_ms",
                "cuda_speedup_vs_pytorch", "cuda_speedup_vs_triton",
                "eager_bw_gbs", "triton_bw_gbs", "cuda_bw_gbs",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "stage": row["stage"],
                "pytorch_ms": f"{row['pytorch_ms']:.6f}",
                "triton_ms": "" if row["triton_ms"] is None else f"{row['triton_ms']:.6f}",
                "cuda_ms": f"{row['cuda_ms']:.6f}",
                "cuda_speedup_vs_pytorch": f"{row['pytorch_ms'] / row['cuda_ms']:.4f}",
                "cuda_speedup_vs_triton": "" if row["triton_ms"] is None
                    else f"{row['triton_ms'] / row['cuda_ms']:.4f}",
                "eager_bw_gbs": f"{row.get('eager_bw_gbs', 0.0):.2f}",
                "triton_bw_gbs": "" if "triton_bw_gbs" not in row
                    else f"{row['triton_bw_gbs']:.2f}",
                "cuda_bw_gbs": f"{row.get('cuda_bw_gbs', 0.0):.2f}",
            })
    print(f"[cuda benchmark] CSV -> {csv_path}")
    assert all(row["cuda_ms"] > 0 for row in rows)
