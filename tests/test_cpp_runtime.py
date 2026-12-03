"""C++ runtime tests: 256B pool, cuBLAS, multi-stream, end-to-end.

Run on NVIDIA A100-SXM4-80GB:
    pytest -v -s tests/test_cpp_runtime.py
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Tuple

import pytest
import torch

import mini_dynamoe
from mini_dynamoe import _C

if _C is None:
    pytest.skip("mini_dynamoe._C is not built", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("C++ runtime tests require CUDA", allow_module_level=True)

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
from tests.utils_verify import compute_metrics  # noqa: E402

DEVICE = torch.device("cuda:0")
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _int8_reference(X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Exact INT8 x INT8 -> INT32 reference; pad M for torch._int_mm."""
    M = X.size(0)
    N, K = W.shape
    if M == 0:
        return torch.empty((0, N), dtype=torch.int32, device=X.device)
    W_t = W.to(torch.int8).t().contiguous()
    if M < 17:
        padded = torch.zeros((17, K), dtype=torch.int8, device=X.device)
        padded[:M] = X
        return torch._int_mm(padded, W_t)[:M]
    return torch._int_mm(X, W_t)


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


# -----------------------------------------------------------------------------
# 1. Memory pool
# -----------------------------------------------------------------------------
def test_memory_pool_single_alloc_and_256b_alignment():
    E, N_MAX, K, H, I = 8, 64, 2, 128, 256
    pool = _C.DualPrecisionExpertPool(E, N_MAX, K, H, I)
    assert pool.check_all_aligned_256()
    assert pool.num_slices() == 30
    assert pool.total_allocated_bytes() > 0
    assert pool.total_allocated_bytes() % 256 == 0

    addresses = pool.slice_addresses()
    assert len(addresses) == pool.num_slices()
    for name, address in addresses.items():
        assert address % 256 == 0, f"{name} is not 256B aligned: {address:#x}"

    w_gate = (torch.randn(E, I, H, device=DEVICE) * 0.02).half().contiguous()
    w_up = (torch.randn(E, I, H, device=DEVICE) * 0.02).half().contiguous()
    w_down = (torch.randn(E, H, I, device=DEVICE) * 0.02).half().contiguous()
    q_gate = torch.randint(-128, 127, (E, I, H), device=DEVICE, dtype=torch.int8)
    q_up = torch.randint(-128, 127, (E, I, H), device=DEVICE, dtype=torch.int8)
    q_down = torch.randint(-128, 127, (E, H, I), device=DEVICE, dtype=torch.int8)
    s_gate = torch.rand(E, I, device=DEVICE) * 0.01 + 1e-5
    s_up = torch.rand(E, I, device=DEVICE) * 0.01 + 1e-5
    s_down = torch.rand(E, H, device=DEVICE) * 0.01 + 1e-5
    pool.load_weights(w_gate, w_up, w_down, q_gate, q_up, q_down,
                      s_gate, s_up, s_down)

    views = pool.views()
    assert views["w_gate_fp16"].shape == (E, I, H)
    assert views["w_down_int8"].shape == (E, H, I)
    assert views["fp16_in_pool"].shape == (N_MAX * K, H)
    assert views["int8_in_pool"].shape == (N_MAX * K, H)
    assert views["fp16_final_pool"].shape == (N_MAX, H)
    assert views["topk_ids"].shape == (N_MAX, K)
    assert views["fp16_offsets"].shape == (E + 1,)
    print(f"\n[pool] bytes={pool.total_allocated_bytes()} slices={pool.num_slices()} "
          f"aligned=256B")


# -----------------------------------------------------------------------------
# 2. cuBLAS exactness across M = 0, 1, 7, 16, 33, 128, 512
# -----------------------------------------------------------------------------
def test_cublas_gemm_fp16_and_int8_exactness():
    torch.manual_seed(21)
    K, N = 4096, 4096
    W_fp16 = (torch.randn(N, K, device=DEVICE) * 0.02).half().contiguous()
    W_int8 = torch.randint(-128, 127, (N, K), device=DEVICE, dtype=torch.int8)

    print("\n[cublas] M sweep")
    for M in (0, 1, 7, 16, 33, 128, 512):
        X_fp16 = torch.randn(M, K, device=DEVICE, dtype=torch.float16)
        Y_fp16 = _C.cublas_gemm_fp16_tc(X_fp16, W_fp16)
        ref_fp16 = torch.matmul(X_fp16, W_fp16.t())
        if M == 0:
            assert Y_fp16.shape == (0, N)
            fp16_cos = 1.0
        else:
            fp16_cos = compute_metrics(Y_fp16, ref_fp16)["cosine_sim"]
            assert fp16_cos >= 0.99999, (M, fp16_cos)

        X_int8 = torch.randint(-128, 127, (M, K), device=DEVICE, dtype=torch.int8)
        Y_int8 = _C.cublas_gemm_int8_tc(X_int8, W_int8)
        ref_int8 = _int8_reference(X_int8, W_int8)
        int8_exact = torch.equal(Y_int8, ref_int8)
        assert int8_exact, f"INT8 mismatch at M={M}"
        print(f"  M={M:4d}: fp16_cos={fp16_cos:.8f}, int8_bit_exact={int8_exact}")


# -----------------------------------------------------------------------------
# 3. Multi-stream dual-pool linear dispatch
# -----------------------------------------------------------------------------
def test_multi_stream_dual_pool_linear_dispatch():
    torch.manual_seed(22)
    E, N, K = 8, 1024, 1024
    fp16_offsets = _offsets_from_counts([0, 13, 0, 24, 0, 43, 0, 48])
    int8_offsets = _offsets_from_counts([0, 7, 0, 22, 0, 35, 0, 32])
    fp16_total = int(fp16_offsets[-1])
    int8_total = int(int8_offsets[-1])

    fp16_in = torch.randn(fp16_total, K, device=DEVICE, dtype=torch.float16)
    int8_in = torch.randint(-128, 127, (int8_total, K), device=DEVICE, dtype=torch.int8)
    w_fp16 = torch.randn(E, N, K, device=DEVICE, dtype=torch.float16) * 0.02
    w_int8 = torch.randint(-128, 127, (E, N, K), device=DEVICE, dtype=torch.int8)
    fp16_out = torch.zeros(fp16_total, N, device=DEVICE, dtype=torch.float16)
    int32_out = torch.zeros(int8_total, N, device=DEVICE, dtype=torch.int32)

    pool = _C.DualPrecisionExpertPool(E, 64, 2, 128, 128)
    runtime_multi = _C.DynamoRuntime(pool, 8)
    runtime_serial = _C.DynamoRuntime(pool, 1)
    runtime_multi.dispatch_dual_pool_linear(
        fp16_in, int8_in, w_fp16, w_int8, fp16_out, int32_out,
        fp16_offsets.cpu(), int8_offsets.cpu())
    torch.cuda.synchronize()

    # Warm up cuBLAS workspaces, then check the PyTorch allocator delta.
    runtime_multi.dispatch_dual_pool_linear(
        fp16_in, int8_in, w_fp16, w_int8, fp16_out, int32_out,
        fp16_offsets.cpu(), int8_offsets.cpu())
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for _ in range(5):
        runtime_multi.dispatch_dual_pool_linear(
            fp16_in, int8_in, w_fp16, w_int8, fp16_out, int32_out,
            fp16_offsets.cpu(), int8_offsets.cpu())
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    assert after == before, f"inference allocated {after - before} bytes"

    fp16_single = torch.zeros_like(fp16_out)
    int32_single = torch.zeros_like(int32_out)
    runtime_serial.dispatch_dual_pool_linear(
        fp16_in, int8_in, w_fp16, w_int8, fp16_single, int32_single,
        fp16_offsets.cpu(), int8_offsets.cpu())
    torch.cuda.synchronize()
    assert torch.equal(fp16_out, fp16_single), "multi-stream FP16 != single stream"
    assert torch.equal(int32_out, int32_single), "multi-stream INT8 != single stream"

    ref_fp16 = torch.zeros_like(fp16_out)
    ref_int8 = torch.zeros_like(int32_out)
    for e in range(E):
        lo, hi = int(fp16_offsets[e]), int(fp16_offsets[e + 1])
        if hi > lo:
            ref_fp16[lo:hi] = torch.matmul(fp16_in[lo:hi], w_fp16[e].t())
        lo, hi = int(int8_offsets[e]), int(int8_offsets[e + 1])
        if hi > lo:
            ref_int8[lo:hi] = _int8_reference(int8_in[lo:hi], w_int8[e])

    fp16_metrics = compute_metrics(fp16_out, ref_fp16)
    assert fp16_metrics["cosine_sim"] >= 0.99999
    assert torch.equal(int32_out, ref_int8), "INT32 dispatch is not bit-exact"
    print(f"\n[dispatch] fp16_total={fp16_total} int8_total={int8_total}")
    print(f"  fp16 vs torch: {fp16_metrics}")
    print("  int8 vs exact: bit-exact")
    print(f"  inference allocation delta: {after - before} bytes")


# -----------------------------------------------------------------------------
# 4. End-to-end C++ MoE parity
# -----------------------------------------------------------------------------
def test_cpp_runtime_end_to_end_moe_parity():
    torch.manual_seed(23)
    E, N, K, H, I = 8, 64, 2, 128, 256
    layer = RefMoELayer(d_model=H, d_ff=I, num_experts=E, top_k=K).to(DEVICE).eval()
    layer.refresh_int8_cache()
    cache = layer._ensure_int8_cache()
    pool = _C.DualPrecisionExpertPool(E, N, K, H, I)
    pool.load_weights(
        layer.w_gate.detach().half(),
        layer.w_up.detach().half(),
        layer.w_down.detach().half(),
        cache["w_gate"][0], cache["w_up"][0], cache["w_down"][0],
        cache["w_gate"][1], cache["w_up"][1], cache["w_down"][1],
    )
    runtime = _C.DynamoRuntime(pool, 8)

    x = torch.randn(N, H, device=DEVICE, dtype=torch.float16)
    logits = generate_synthetic_routing_logits(N, E, "zipf", zipf_s=1.3, seed=4)
    probs, ids, weights, routing = _route_from_logits(logits, K)
    sig = compute_expert_significance(probs, layer.expert_activation_energies(x))
    schedule = DynamoSwitchPolicy(
        gate_threshold_tau=0.35, expert_capacity_limit=None, sig_threshold=0.05
    )(ids, weights, sig)
    fp16_total = int(schedule["fp16_total"])
    int8_total = int(schedule["int8_total"])
    assert fp16_total > 0 and int8_total > 0

    fp16_in, int8_in, scales = _quant_permute_reference(
        x, schedule["dest_row_indices"], schedule["is_int8_mask"],
        fp16_total, int8_total)
    with torch.no_grad():
        ref_mixed = layer(
            x, mode="dynamo_switch", is_int8_mask=schedule, routing=routing
        )
        ref_fp16 = layer(x, mode="fp16", routing=routing)
    out_cpp = runtime.forward_moe_dispatch(
        fp16_in, int8_in, scales,
        schedule["fp16_expert_offsets"].cpu(),
        schedule["int8_expert_offsets"].cpu(),
        ids, weights, schedule["dest_row_indices"], schedule["is_int8_mask"],
    )
    torch.cuda.synchronize()

    mixed_metrics = compute_metrics(out_cpp, ref_mixed)
    fp16_metrics = compute_metrics(out_cpp, ref_fp16)
    print(f"\n[end-to-end] fp16_total={fp16_total} int8_total={int8_total}")
    print(f"  C++ vs RefMoELayer(dynamo_switch): {mixed_metrics}")
    print(f"  C++ vs RefMoELayer(fp16):          {fp16_metrics}")
    assert mixed_metrics["cosine_sim"] >= 0.999, mixed_metrics
    assert fp16_metrics["cosine_sim"] >= 0.995, fp16_metrics


# -----------------------------------------------------------------------------
# 5. Benchmark: PyTorch loop vs C++ serial vs C++ multi-stream
# -----------------------------------------------------------------------------
def test_multi_stream_vs_serial_and_pytorch_benchmark():
    torch.manual_seed(24)
    E, N_TOK, K, K_IN, N_OUT = 8, 512, 2, 4096, 4096
    R = N_TOK * K
    pool = _C.DualPrecisionExpertPool(E, 64, 2, 128, 128)
    runtime_multi = _C.DynamoRuntime(pool, 8)
    runtime_serial = _C.DynamoRuntime(pool, 1)

    x_fp16 = (torch.randn(R, K_IN, device=DEVICE) * 0.02).half()
    x_int8 = torch.randint(-128, 127, (R, K_IN), device=DEVICE, dtype=torch.int8)
    w_fp16 = (torch.randn(E, N_OUT, K_IN, device=DEVICE) * 0.02).half()
    w_int8 = torch.randint(-128, 127, (E, N_OUT, K_IN), device=DEVICE, dtype=torch.int8)

    workloads = {
        "all_fp16": (
            _offsets_from_counts([R // E] * E),
            _offsets_from_counts([0] * E),
        ),
        "mixed": (
            _offsets_from_counts([R // E // 2] * E),
            _offsets_from_counts([R // E // 2] * E),
        ),
        "all_int8": (
            _offsets_from_counts([0] * E),
            _offsets_from_counts([R // E] * E),
        ),
    }

    rows = []
    for name, (f_off, i_off) in workloads.items():
        f_total, i_total = int(f_off[-1]), int(i_off[-1])
        in_fp16 = x_fp16[:f_total] if f_total else x_fp16[:0]
        in_int8 = x_int8[:i_total] if i_total else x_int8[:0]
        out_fp16 = torch.empty(f_total, N_OUT, device=DEVICE, dtype=torch.float16)
        out_int32 = torch.empty(i_total, N_OUT, device=DEVICE, dtype=torch.int32)
        f_off_cpu, i_off_cpu = f_off.cpu(), i_off.cpu()

        def pytorch_loop():
            for e in range(E):
                lo, hi = int(f_off[e]), int(f_off[e + 1])
                if hi > lo:
                    torch.mm(in_fp16[lo:hi], w_fp16[e].t(), out=out_fp16[lo:hi])
                lo, hi = int(i_off[e]), int(i_off[e + 1])
                if hi > lo:
                    out_int32[lo:hi] = torch._int_mm(
                        in_int8[lo:hi], w_int8[e].t().contiguous()
                    )

        def cpp_serial():
            runtime_serial.dispatch_dual_pool_linear(
                in_fp16, in_int8, w_fp16, w_int8, out_fp16, out_int32,
                f_off_cpu, i_off_cpu)

        def cpp_multi():
            runtime_multi.dispatch_dual_pool_linear(
                in_fp16, in_int8, w_fp16, w_int8, out_fp16, out_int32,
                f_off_cpu, i_off_cpu)

        py_ms = _bench(pytorch_loop)
        serial_ms = _bench(cpp_serial)
        multi_ms = _bench(cpp_multi)
        rows.append({
            "workload": name,
            "pytorch_ms": py_ms,
            "cpp_serial_ms": serial_ms,
            "cpp_multi_ms": multi_ms,
            "speedup_vs_pytorch": py_ms / multi_ms,
            "speedup_multi_vs_serial": serial_ms / multi_ms,
        })
        print(f"  {name:9s}: pytorch={py_ms:.4f} ms, serial={serial_ms:.4f} ms, "
              f"multi={multi_ms:.4f} ms")

    print("\n[cpp runtime benchmark] N=512 E=8 top_k=2 K_in=4096 N_out=4096")
    print("  +-----------+-------------+-------------+-------------+----------+")
    print("  | workload  | pytorch(ms) | serial(ms)  | multi(ms)   | speedup  |")
    print("  +-----------+-------------+-------------+-------------+----------+")
    for row in rows:
        print(f"  | {row['workload']:9s} | {row['pytorch_ms']:11.4f} | "
              f"{row['cpp_serial_ms']:11.4f} | {row['cpp_multi_ms']:11.4f} | "
              f"{row['speedup_vs_pytorch']:7.2f}x |")
    print("  +-----------+-------------+-------------+-------------+----------+")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "cpp_runtime_benchmark.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["workload", "pytorch_ms", "cpp_serial_ms", "cpp_multi_ms",
                        "speedup_vs_pytorch", "speedup_multi_vs_serial"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "workload": row["workload"],
                "pytorch_ms": f"{row['pytorch_ms']:.6f}",
                "cpp_serial_ms": f"{row['cpp_serial_ms']:.6f}",
                "cpp_multi_ms": f"{row['cpp_multi_ms']:.6f}",
                "speedup_vs_pytorch": f"{row['speedup_vs_pytorch']:.4f}",
                "speedup_multi_vs_serial": f"{row['speedup_multi_vs_serial']:.4f}",
            })
    print(f"[cpp runtime benchmark] CSV -> {csv_path}")
    assert all(row["cpp_multi_ms"] > 0 for row in rows)
