"""Triton precision and performance tests (NVIDIA A100-SXM4-80GB).

Local M1 Mac:
    pytest tests/test_triton_kernels.py     -> skipped (triton not installed)

NVIDIA A100-SXM4-80GB:
    pytest -v -s tests/test_triton_kernels.py
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Tuple

import pytest
import torch

triton = pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("Triton tests require a CUDA device", allow_module_level=True)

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
# Helpers
# -----------------------------------------------------------------------------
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


def _reference_quant_permute(
    x: torch.Tensor,
    dest_row_indices: torch.Tensor,
    is_int8_mask: torch.Tensor,
    fp16_total: int,
    int8_total: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = x.shape
    top_k = dest_row_indices.shape[1]
    x_half = x.to(torch.float16)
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
                fp16_pool[row] = x_half[token_id]
    return fp16_pool, int8_pool, scales


def _reference_unpermute(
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
            route = token_id * top_k + k_idx
            row = int(dest_row_indices[token_id, k_idx].item())
            expert_id = int(topk_ids[token_id, k_idx].item())
            if bool(mask[token_id, k_idx]):
                raw = int32_pool[row].to(torch.float32)
                value = (
                    raw * token_scales[row] * weight_scales[expert_id]
                ).to(torch.float16).to(torch.float32)
            else:
                value = fp16_pool[row].to(torch.float32)
            out[token_id] += value * topk_weights[token_id, k_idx].to(torch.float32)
    return out.to(torch.float16)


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
    """Median of independent 20-warmup / 100-iteration trials."""
    samples = sorted(_bench(fn, warmup=warmup, iters=iters) for _ in range(trials))
    return samples[len(samples) // 2]


# -----------------------------------------------------------------------------
# 1. Quant + permute exactness (non-power-of-two K, tail mask)
# -----------------------------------------------------------------------------
def test_triton_quant_permute_exact_match():
    torch.manual_seed(3)
    n, k, e, top_k = 37, 1000, 8, 2
    x = torch.randn(n, k, device=DEVICE, dtype=torch.float16)
    logits = torch.randn(n, e, device=DEVICE)
    _, ids, weights, _ = _route_from_logits(logits, top_k)
    schedule = DynamoSwitchPolicy(
        gate_threshold_tau=0.35,
        expert_capacity_limit=10 ** 9,
        sig_threshold=None,
    )(ids, weights, torch.full((e,), 1.0 / e, device=DEVICE))
    fp16_total = int(schedule["fp16_total"])
    int8_total = int(schedule["int8_total"])

    got = fused_quant_and_permute_triton(
        x, schedule["dest_row_indices"], schedule["is_int8_mask"],
        fp16_total, int8_total,
    )
    ref = _reference_quant_permute(
        x, schedule["dest_row_indices"], schedule["is_int8_mask"],
        fp16_total, int8_total,
    )

    print(f"\n[quant_permute] N={n} K={k} top_k={top_k} "
          f"fp16_total={fp16_total} int8_total={int8_total}")
    assert torch.equal(got[0], ref[0]), "FP16 pool must be bit-exact"
    assert torch.equal(got[1], ref[1]), "INT8 pool must be bit-exact"
    torch.testing.assert_close(got[2], ref[2], rtol=1e-6, atol=1e-7)
    print("[quant_permute] FP16/INT8 pools and token scales are exact")


# -----------------------------------------------------------------------------
# 2. Unpermute + dual-factor dequant exactness
# -----------------------------------------------------------------------------
def test_triton_unpermute_dequant_exact_match():
    torch.manual_seed(4)
    n, e, top_k, n_out = 257, 8, 2, 1000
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
        -2_000_000, 2_000_000, (int8_total, n_out), device=DEVICE, dtype=torch.int32
    )
    token_scales = torch.rand(int8_total, device=DEVICE) * 9e-5 + 1e-5
    weight_scales = torch.rand(e, n_out, device=DEVICE) * 4e-4 + 1e-4

    got = fused_unpermute_and_dequant_triton(
        fp16_pool, int32_pool, token_scales, weight_scales,
        ids, weights, schedule["dest_row_indices"], schedule["is_int8_mask"],
    )
    ref = _reference_unpermute(
        fp16_pool, int32_pool, token_scales, weight_scales,
        ids, weights, schedule["dest_row_indices"], schedule["is_int8_mask"],
    )
    metrics = compute_metrics(got, ref)
    print(f"\n[unpermute_dequant] N={n} N_out={n_out} "
          f"fp16={fp16_total} int8={int8_total}: {metrics}")
    assert metrics["cosine_sim"] >= 0.99999
    assert metrics["max_abs_error"] < 1e-3


# -----------------------------------------------------------------------------
# 3. End-to-end MoE parity with RefMoELayer
# -----------------------------------------------------------------------------
def test_triton_end_to_end_moe_parity():
    torch.manual_seed(5)
    layer = RefMoELayer(
        d_model=128, d_ff=256, num_experts=8, top_k=2, mode="fp16"
    ).to(DEVICE).eval()
    layer.refresh_int8_cache()
    n = 64
    x = torch.randn(n, 128, device=DEVICE, dtype=torch.float16)
    logits = generate_synthetic_routing_logits(n, 8, "zipf", zipf_s=1.3, seed=3)
    probs, ids, weights, routing = _route_from_logits(logits, 2)
    sig = compute_expert_significance(probs, layer.expert_activation_energies(x))
    schedule = DynamoSwitchPolicy(
        gate_threshold_tau=0.35, expert_capacity_limit=None, sig_threshold=0.05
    )(ids, weights, sig)
    assert int(schedule["fp16_total"]) > 0 and int(schedule["int8_total"]) > 0

    ref = layer(
        x, mode="dynamo_switch", is_int8_mask=schedule, routing=routing
    )
    got = triton_moe_forward(layer, x, schedule, routing=routing)
    metrics = compute_metrics(got, ref)
    print(f"\n[end_to_end_moe] N={n}, fp16={schedule['fp16_total']}, "
          f"int8={schedule['int8_total']}: {metrics}")
    assert metrics["cosine_sim"] >= 0.9995, metrics


# -----------------------------------------------------------------------------
# 4. Benchmarks: Triton fused vs PyTorch eager
# -----------------------------------------------------------------------------
def test_triton_vs_pytorch_eager_benchmark():
    torch.manual_seed(6)
    n, e, top_k, k_in, n_out = 512, 8, 2, 4096, 4096
    x = torch.randn(n, k_in, device=DEVICE, dtype=torch.float16)
    logits = torch.randn(n, e, device=DEVICE)
    _, ids, weights, _ = _route_from_logits(logits, top_k)
    schedule = DynamoSwitchPolicy(
        gate_threshold_tau=0.35,
        expert_capacity_limit=10 ** 9,
        sig_threshold=None,
    )(ids, weights, torch.full((e,), 1.0 / e, device=DEVICE))
    fp16_total = int(schedule["fp16_total"])
    int8_total = int(schedule["int8_total"])
    dest = schedule["dest_row_indices"]
    mask = schedule["is_int8_mask"]

    tokens = torch.arange(n, device=DEVICE).repeat_interleave(top_k)
    mask_flat = mask.reshape(-1)
    dest_flat = dest.reshape(-1)
    ids_flat = ids.reshape(-1)
    weights_flat = weights.reshape(-1)
    fp16_dest = dest_flat[~mask_flat]
    int8_dest = dest_flat[mask_flat]
    fp16_tokens = tokens[~mask_flat]
    int8_tokens = tokens[mask_flat]
    fp16_gate_weights = weights_flat[~mask_flat]
    int8_gate_weights = weights_flat[mask_flat]
    int8_experts = ids_flat[mask_flat]

    # Runtime control plane packs the schedule metadata once; the operator
    # benchmark then measures only the fused data path (same convention as
    # precomputed eager indices).
    ids_i32 = ids.to(torch.int32).contiguous()
    dest_i32 = dest.to(torch.int32).contiguous()
    mask_u8 = mask.to(torch.uint8).contiguous()

    def eager_quant_permute():
        fp16_pool = torch.empty((fp16_total, k_in), dtype=torch.float16, device=DEVICE)
        int8_pool = torch.empty((int8_total, k_in), dtype=torch.int8, device=DEVICE)
        scales = torch.empty((int8_total,), dtype=torch.float32, device=DEVICE)
        fp16_pool.index_copy_(0, fp16_dest, x[fp16_tokens])
        if int8_total:
            rows = x[int8_tokens].to(torch.float32)
            max_abs = rows.abs().amax(dim=-1)
            s = torch.clamp(max_abs / 127.0, min=1e-8)
            q = torch.clamp(torch.round(rows / s.unsqueeze(-1)), -128, 127).to(torch.int8)
            int8_pool.index_copy_(0, int8_dest, q)
            scales.index_copy_(0, int8_dest, s)
        return fp16_pool, int8_pool, scales

    def triton_quant_permute():
        return fused_quant_and_permute_triton(
            x, dest_i32, mask_u8, fp16_total, int8_total
        )

    # Correctness smoke before timing.
    eager_q = eager_quant_permute()
    triton_q = triton_quant_permute()
    assert torch.equal(eager_q[0], triton_q[0])
    int8_metrics = compute_metrics(triton_q[1], eager_q[1])
    assert int8_metrics["cosine_sim"] >= 0.99999, int8_metrics
    torch.testing.assert_close(eager_q[2], triton_q[2], rtol=1e-5, atol=1e-7)

    # Pools for the unpermute benchmark.
    fp16_pool = torch.randn(fp16_total, n_out, device=DEVICE, dtype=torch.float16)
    int32_pool = torch.randint(
        -2_000_000, 2_000_000, (int8_total, n_out), device=DEVICE, dtype=torch.int32
    )
    token_scales = torch.rand(int8_total, device=DEVICE) * 9e-5 + 1e-5
    weight_scales = torch.rand(e, n_out, device=DEVICE) * 4e-4 + 1e-4
    fp16_dest_n = fp16_dest
    int8_dest_n = int8_dest

    def eager_dequant_unpermute():
        out = torch.zeros((n, n_out), dtype=torch.float32, device=DEVICE)
        if fp16_total:
            out.index_add_(
                0, fp16_tokens,
                fp16_pool[fp16_dest_n].to(torch.float32)
                * fp16_gate_weights.unsqueeze(-1),
            )
        if int8_total:
            raw = int32_pool[int8_dest_n].to(torch.float32)
            value = (
                raw * token_scales[int8_dest_n].unsqueeze(-1)
                * weight_scales[int8_experts]
            ).to(torch.float16).to(torch.float32)
            out.index_add_(
                0, int8_tokens, value * int8_gate_weights.unsqueeze(-1)
            )
        return out.to(torch.float16)

    def triton_dequant_unpermute():
        return fused_unpermute_and_dequant_triton(
            fp16_pool, int32_pool, token_scales, weight_scales,
            ids_i32, weights, dest_i32, mask_u8,
        )

    eager_q_ms = _bench_median(eager_quant_permute)
    triton_q_ms = _bench_median(triton_quant_permute)
    eager_u_ms = _bench_median(eager_dequant_unpermute)
    triton_u_ms = _bench_median(triton_dequant_unpermute)

    quant_speedup = eager_q_ms / triton_q_ms
    unperm_speedup = eager_u_ms / triton_u_ms
    print("\n[triton benchmark] N=512 E=8 top_k=2 K_in=4096 N_out=4096")
    print("  +----------------------+-------------+-------------+----------+")
    print("  | stage                | eager (ms)  | triton (ms) | speedup  |")
    print("  +----------------------+-------------+-------------+----------+")
    print(f"  | quant + permute      | {eager_q_ms:11.4f} | {triton_q_ms:11.4f} "
          f"| {quant_speedup:7.2f}x |")
    print(f"  | dequant + unpermute  | {eager_u_ms:11.4f} | {triton_u_ms:11.4f} "
          f"| {unperm_speedup:7.2f}x |")
    print("  +----------------------+-------------+-------------+----------+")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "triton_benchmark.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["stage", "eager_ms", "triton_ms", "speedup"],
        )
        writer.writeheader()
        writer.writerow({
            "stage": "quant_permute",
            "eager_ms": f"{eager_q_ms:.6f}",
            "triton_ms": f"{triton_q_ms:.6f}",
            "speedup": f"{quant_speedup:.4f}",
        })
        writer.writerow({
            "stage": "dequant_unpermute",
            "eager_ms": f"{eager_u_ms:.6f}",
            "triton_ms": f"{triton_u_ms:.6f}",
            "speedup": f"{unperm_speedup:.4f}",
        })
    print(f"[triton benchmark] CSV -> {csv_path}")

    assert triton_q_ms > 0.0 and triton_u_ms > 0.0
    assert quant_speedup > 0.0 and unperm_speedup > 0.0
