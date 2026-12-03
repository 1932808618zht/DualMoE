#!/usr/bin/env python3
"""End-to-end and operator ablation benchmarks for DualMoE.

Outputs:
  results/benchmarks/exp1_e2e_scaling.csv
  results/benchmarks/exp2_zipf_skew_tail_latency.csv
  results/benchmarks/exp3_cross_dataset_adaptation.csv
  results/benchmarks/exp4_roofline_points.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from mini_dynamoe import _C  # noqa: E402
from mini_dynamoe.dynamo_policy import (  # noqa: E402
    DynamoSwitchPolicy,
    compute_expert_significance,
    generate_synthetic_routing_logits,
    synthesize_baseline_significance,
)
from mini_dynamoe.ref_moe import RefMoELayer  # noqa: E402
from mini_dynamoe.triton_kernels import (  # noqa: E402
    fused_quant_and_permute_triton,
    fused_unpermute_and_dequant_triton,
    triton_moe_forward,
)

DEVICE = torch.device("cuda:0")
OUT_DIR = ROOT / "results" / "benchmarks"
H, I, E, TOP_K = 1024, 2816, 8, 2


def detect_gpu_specs() -> Tuple[str, float, float, float]:
    """Return (gpu_name, peak_bw_gbs, peak_fp16_tflops, peak_int8_tops)."""
    info = _C.get_device_arch_info()
    name = str(info["name"])
    upper = name.upper()
    if "A100" in upper and "80" in upper:
        return name, 2039.0, 312.0, 624.0
    if "A100" in upper:
        return name, 1555.0, 312.0, 624.0
    if "3090" in upper:
        return name, 936.1, 142.0, 284.0
    if "4090" in upper:
        return name, 1008.0, 165.2, 330.3
    return name, float(info["memory_bandwidth_gbs"]), 142.0, 284.0


GPU_NAME = "unknown"
PEAK_BW_GBS = 2039.0
PEAK_FP16_TFLOPS = 312.0
PEAK_INT8_TOPS = 624.0


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().float().reshape(-1)
    y = b.detach().float().reshape(-1)
    return float((torch.dot(x, y) / (x.norm() * y.norm()).clamp_min(1e-12)).item())


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().float().reshape(-1)
    y = b.detach().float().reshape(-1)
    return float(((x - y).norm() / y.norm().clamp_min(1e-12)).item())


def measure(fn, warmup: int = 20, iters: int = 100) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts, ends = [], []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        starts.append(start)
        ends.append(end)
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    if not times:
        return 0.0, 0.0
    return times[len(times) // 2], times[min(len(times) - 1, int(0.99 * (len(times) - 1)))]


def make_layer(max_tokens: int, h: int = H, i: int = I, seed: int = 6301):
    torch.manual_seed(seed)
    layer = RefMoELayer(d_model=h, d_ff=i, num_experts=E, top_k=TOP_K).to(DEVICE).eval()
    layer.refresh_int8_cache()
    cache = layer._ensure_int8_cache()
    pool = _C.DualPrecisionExpertPool(E, max_tokens, TOP_K, h, i)
    pool.load_weights(
        layer.w_gate.detach().half(), layer.w_up.detach().half(),
        layer.w_down.detach().half(),
        cache["w_gate"][0], cache["w_up"][0], cache["w_down"][0],
        cache["w_gate"][1], cache["w_up"][1], cache["w_down"][1],
    )
    runtime = _C.DynamoRuntime(pool, 8)
    return layer, pool, runtime


def routing_from_logits(logits: torch.Tensor):
    logits_dev = logits.to(DEVICE).float().contiguous()
    probs = F.softmax(logits_dev, dim=-1)
    weights, ids = torch.topk(probs, TOP_K, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    return probs, ids.to(torch.int64), weights.float(), {
        "logits": logits_dev, "probs": probs,
        "topk_ids": ids.to(torch.int64), "topk_weights": weights.float(),
    }


def schedule_policy(ids, weights, sig, capacity=None, tau=0.35, sig_threshold=0.05):
    return DynamoSwitchPolicy(tau, capacity, sig_threshold)(ids, weights, sig)


def write_csv(name: str, rows: List[Dict[str, object]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.8f}" if isinstance(v, float) else v)
                             for k, v in row.items()})
    print(f"[bench] wrote {path}")


def experiment1(layer, pool, runtime):
    print("[exp1] E2E scaling (full pipeline from logits)")
    baselines = [
        "PyTorch_Eager_FP16",
        "PyTorch_Eager_Mixed",
        "Triton_Fused_cuBLAS_Mixed",
        "Cpp_Static_FP16",
        "Cpp_Static_INT8",
        "Cpp_Runtime_Switchable",
    ]
    rows = []
    for N in [16, 32, 64, 128, 256, 512, 1024]:
        x = torch.randn(N, H, device=DEVICE, dtype=torch.float16)
        logits = torch.randn(N, E, device=DEVICE, dtype=torch.float32)
        probs, ids, weights, routing = routing_from_logits(logits)
        sig = torch.full((E,), 1.0 / E, device=DEVICE, dtype=torch.float32)
        capacity = int(1.25 * N * TOP_K / E)
        mixed = schedule_policy(ids, weights, sig, capacity=capacity, tau=0.35, sig_threshold=0.05)
        mixed_ratio = float(mixed["int8_ratio"])
        out_buf = torch.empty((N, H), device=DEVICE, dtype=torch.float16)

        def eager_fp16():
            with torch.no_grad():
                return layer(x, mode="fp16", routing=routing)

        def eager_mixed():
            with torch.no_grad():
                return layer(x, mode="dynamo_switch", is_int8_mask=mixed, routing=routing)

        def triton_mixed():
            return triton_moe_forward(layer, x, mixed, routing=routing)

        def cpp_fp16():
            return runtime.forward_moe_cuda_from_logits(
                x, logits, sig, 0.0, 10 ** 9, -1.0, out=out_buf
            )

        def cpp_int8():
            return runtime.forward_moe_cuda_from_logits(
                x, logits, sig, 1.01, 10 ** 9, -1.0, out=out_buf
            )

        def cpp_mixed():
            return runtime.forward_moe_cuda_from_logits(
                x, logits, sig, 0.35, capacity, 0.05, out=out_buf
            )

        fns = [eager_fp16, eager_mixed, triton_mixed, cpp_fp16, cpp_int8, cpp_mixed]
        ratios = [0.0, mixed_ratio, mixed_ratio, 0.0, 1.0, mixed_ratio]
        eager_p50 = None
        for name, fn, ratio in zip(baselines, fns, ratios):
            p50, p99 = measure(fn)
            if eager_p50 is None:
                eager_p50 = p50
            rows.append({
                "gpu_name": GPU_NAME,
                "experiment": "exp1_e2e_scaling",
                "N": N,
                "baseline": name,
                "p50_ms": p50,
                "p99_ms": p99,
                "throughput_tokens_per_sec": N / (p50 * 1e-3) if p50 > 0 else 0.0,
                "speedup_vs_eager": eager_p50 / p50 if p50 > 0 else 0.0,
                "int8_route_ratio": ratio,
            })
        print(f"  N={N:4d}: eager_fp16={rows[-6]['p50_ms']:.3f}ms, "
              f"eager_mixed={rows[-5]['p50_ms']:.3f}ms, "
              f"triton={rows[-4]['p50_ms']:.3f}ms, "
              f"cpp_mixed={rows[-1]['p50_ms']:.3f}ms")
    write_csv("exp1_e2e_scaling.csv", rows)


def experiment2(layer, pool, runtime):
    print("[exp2] Zipf skew tail latency (full pipeline from logits)")
    rows = []
    N = 512
    out_buf = torch.empty((N, layer.d_model), device=DEVICE, dtype=torch.float16)
    for skew in [0.0, 0.5, 1.0, 1.2, 1.5, 2.0]:
        torch.manual_seed(6400 + int(skew * 10))
        x = torch.randn(N, layer.d_model, device=DEVICE, dtype=torch.float16)
        logits = generate_synthetic_routing_logits(
            N, E, "zipf", zipf_s=skew, seed=6400 + int(skew * 10)
        ).to(DEVICE).float().contiguous()
        if skew >= 1.99:
            logits[:, 0] += 3.0
        probs, ids, weights, routing = routing_from_logits(logits)
        sig = compute_expert_significance(probs, layer.expert_activation_energies(x)).contiguous()
        capacity = int(1.25 * N * TOP_K / E)
        with torch.no_grad():
            ref = layer(x, mode="fp16", routing=routing)
        hot_share = float(torch.bincount(ids[:, 0], minlength=E).max().item()) / N

        configs = [
            ("Static_FP16", 0.0, 10 ** 9, -1.0),
            ("Static_INT8", 1.01, 10 ** 9, -1.0),
            ("Mini_DynaMoE_Runtime_Switchable", 0.35, capacity, 0.05),
        ]
        for name, tau, cap, sig_th in configs:
            def run_fn(tau=tau, cap=cap, sig_th=sig_th):
                return runtime.forward_moe_cuda_from_logits(
                    x, logits, sig, tau, cap, sig_th, out=out_buf
                )

            p50, p99 = measure(run_fn)
            res = run_fn()
            torch.cuda.synchronize()
            out = res["output"]
            int8_ratio = float(res["is_int8_mask"].float().mean().item())
            rows.append({
                "gpu_name": GPU_NAME,
                "experiment": "exp2_zipf_skew",
                "zipf_s": skew,
                "strategy": name,
                "p50_ms": p50,
                "p99_ms": p99,
                "hot_expert_share": hot_share,
                "int8_route_ratio": int8_ratio,
                "cosine_sim": cosine_sim(out, ref),
                "rel_l2_error": rel_l2(out, ref),
            })
        print(f"  s={skew:.1f}: hot_share={hot_share:.3f}, "
              f"mixed_p99={rows[-1]['p99_ms']:.3f}ms")
    write_csv("exp2_zipf_skew_tail_latency.csv", rows)


def coding_logits(N: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    logits = 0.5 * torch.randn(N, E, generator=g).to(DEVICE)
    hot = torch.tensor([6, 7], dtype=torch.int64)
    primary = hot[torch.randint(2, (N,), generator=g)]
    secondary = torch.where(primary == 6, torch.full_like(primary, 7),
                            torch.full_like(primary, 6))
    rows = torch.arange(N)
    logits[rows, primary] += 3.1
    logits[rows, secondary] += 1.25
    return logits.to(DEVICE).float().contiguous()


def experiment3(layer, pool, runtime):
    print("[exp3] cross-dataset adaptation (full pipeline from logits)")
    N = 256
    SIG_THRESHOLD = 0.20
    out_buf = torch.empty((N, H), device=DEVICE, dtype=torch.float16)
    torch.manual_seed(6500)
    x_a = (torch.randn(N, H, device=DEVICE) * 1.4).half()
    x_b = (torch.randn(N, H, device=DEVICE) * 1.1 + 0.25).half()
    x_c = (torch.randn(N, H, device=DEVICE) * 1.8 - 0.2).half()
    logits_a = generate_synthetic_routing_logits(N, E, "dataset_A_wikitext", seed=6501).to(DEVICE).float().contiguous()
    logits_b = generate_synthetic_routing_logits(N, E, "dataset_B_c4", seed=6502).to(DEVICE).float().contiguous()
    logits_c = coding_logits(N, 6503)
    datasets = {"A_wikitext": (x_a, logits_a), "B_c4": (x_b, logits_b),
                "C_coding_math": (x_c, logits_c)}
    parsed = {}
    for name, (x, logits) in datasets.items():
        probs, ids, weights, routing = routing_from_logits(logits)
        sig = compute_expert_significance(probs, layer.expert_activation_energies(x)).contiguous()
        parsed[name] = (x, logits, routing, probs, ids, weights, sig)
    sig_a = parsed["A_wikitext"][6]
    sig_b = parsed["B_c4"][6]
    sig_c = parsed["C_coding_math"][6]
    sig_joint = synthesize_baseline_significance([sig_a, sig_b, sig_c]).contiguous()
    capacity = int(1.25 * N * TOP_K / E)

    rows = []
    for name, (x, logits, routing, probs, ids, weights, sig) in parsed.items():
        with torch.no_grad():
            ref = layer(x, mode="fp16", routing=routing)
        strategies = [
            ("Static_INT8", 1.01, 10 ** 9, sig, -1.0),
            ("Static_Calibration_A", 0.35, capacity, sig_a, SIG_THRESHOLD),
            ("DynaMo_Synthesized_Baseline", 0.35, capacity, sig_joint, SIG_THRESHOLD),
            ("Mini_DynaMoE_Full_Runtime", 0.35, capacity, sig, SIG_THRESHOLD),
        ]
        for strategy, tau, cap, s_vec, s_th in strategies:
            def run_fn(tau=tau, cap=cap, s_vec=s_vec, s_th=s_th):
                return runtime.forward_moe_cuda_from_logits(
                    x, logits, s_vec, tau, cap, s_th, out=out_buf
                )

            p50, p99 = measure(run_fn)
            res = run_fn()
            torch.cuda.synchronize()
            out = res["output"]
            int8_ratio = float(res["is_int8_mask"].float().mean().item())
            rows.append({
                "gpu_name": GPU_NAME,
                "experiment": "exp3_cross_dataset",
                "dataset": name,
                "strategy": strategy,
                "p50_ms": p50,
                "p99_ms": p99,
                "cosine_sim": cosine_sim(out, ref),
                "rel_l2_error": rel_l2(out, ref),
                "int8_route_ratio": int8_ratio,
            })
        print(f"  dataset={name}: synth_int8={rows[-2]['int8_route_ratio']:.3f}, "
              f"full_int8={rows[-1]['int8_route_ratio']:.3f}, "
              f"full_cos={rows[-1]['cosine_sim']:.6f}")
    write_csv("exp3_cross_dataset_adaptation.csv", rows)


def experiment4():
    print("[exp4] Roofline points")
    torch.manual_seed(6600)
    N, K = 1024, 4096
    x = torch.randn(N, K, device=DEVICE, dtype=torch.float16)
    logits = torch.randn(N, E, device=DEVICE)
    probs, ids, weights, _ = routing_from_logits(logits)
    sig = torch.full((E,), 1.0 / E, device=DEVICE)
    schedule = schedule_policy(ids, weights, sig)
    fp16_total = int(schedule["fp16_total"])
    int8_total = int(schedule["int8_total"])
    dest, mask = schedule["dest_row_indices"], schedule["is_int8_mask"]

    def eager_quant():
        fp16_pool = torch.empty((fp16_total, K), dtype=torch.float16, device=DEVICE)
        int8_pool = torch.empty((int8_total, K), dtype=torch.int8, device=DEVICE)
        scales = torch.empty((int8_total,), dtype=torch.float32, device=DEVICE)
        tokens = torch.arange(N, device=DEVICE).repeat_interleave(TOP_K)
        m = mask.to(torch.bool).reshape(-1)
        d = dest.reshape(-1)
        fp16_pool.index_copy_(0, d[~m], x[tokens[~m]])
        if int8_total:
            rows = x[tokens[m]].float()
            s = torch.clamp(rows.abs().amax(-1) / 127.0, min=1e-8)
            q = torch.clamp(torch.round(rows / s.unsqueeze(-1)), -128, 127).to(torch.int8)
            int8_pool.index_copy_(0, d[m], q)
            scales.index_copy_(0, d[m], s)
        return fp16_pool, int8_pool, scales

    def triton_quant():
        return fused_quant_and_permute_triton(x, dest, mask, fp16_total, int8_total)

    def cuda_quant():
        return _C.fused_quant_and_vectorized_permute_cuda(x, dest, mask, fp16_total, int8_total)

    q_eager = measure(eager_quant)[0]
    q_triton = measure(triton_quant)[0]
    q_cuda = measure(cuda_quant)[0]

    fp16_pool = torch.randn(fp16_total, K, device=DEVICE, dtype=torch.float16)
    int32_pool = torch.randint(-2_000_000, 2_000_000, (int8_total, K),
                               device=DEVICE, dtype=torch.int32)
    scales = torch.rand(int8_total, device=DEVICE) * 9e-5 + 1e-5
    weight_scales = torch.rand(E, K, device=DEVICE) * 4e-4 + 1e-4
    u_cuda = measure(lambda: _C.fused_unpermute_dequant_cuda(
        fp16_pool, int32_pool, scales, weight_scales,
        ids, weights, dest, mask))[0]
    u_triton = measure(lambda: fused_unpermute_and_dequant_triton(
        fp16_pool, int32_pool, scales, weight_scales,
        ids, weights, dest, mask))[0]

    W_fp16 = (torch.randn(K, K, device=DEVICE) * 0.02).half()
    W_int8 = torch.randint(-128, 127, (K, K), device=DEVICE, dtype=torch.int8)
    X_fp16 = torch.randn(N, K, device=DEVICE, dtype=torch.float16)
    X_int8 = torch.randint(-128, 127, (N, K), device=DEVICE, dtype=torch.int8)
    fp16_gemm = measure(lambda: _C.cublas_gemm_fp16_tc(X_fp16, W_fp16))[0]
    int8_gemm = measure(lambda: _C.cublas_gemm_int8_tc(X_int8, W_int8))[0]

    mixed_pool = _C.DualPrecisionExpertPool(E, 64, TOP_K, 128, 128)
    mixed_runtime = _C.DynamoRuntime(mixed_pool, 8)
    W_mixed_fp16 = (torch.randn(E, K, K, device=DEVICE) * 0.02).half()
    W_mixed_int8 = torch.randint(-128, 127, (E, K, K), device=DEVICE, dtype=torch.int8)
    out_fp16 = torch.empty(fp16_total, K, device=DEVICE, dtype=torch.float16)
    out_int32 = torch.empty(int8_total, K, device=DEVICE, dtype=torch.int32)
    f_in, i_in, _ = cuda_quant()
    f_off = schedule["fp16_expert_offsets"].cpu()
    i_off = schedule["int8_expert_offsets"].cpu()
    mixed_gemm = measure(lambda: mixed_runtime.dispatch_dual_pool_linear(
        f_in, i_in, W_mixed_fp16, W_mixed_int8, out_fp16, out_int32,
        f_off, i_off))[0]

    def point(point_name, kind, latency, flops, byte_count, peak_tflops):
        ai = flops / byte_count if byte_count else 0.0
        achieved_tflops = flops / (latency * 1e-3) / 1e12 if latency > 0 else 0.0
        achieved_bw = byte_count / (latency * 1e-3) / 1e9 if latency > 0 else 0.0
        roof = min(peak_tflops, PEAK_BW_GBS * ai / 1000.0)
        return {
            "gpu_name": GPU_NAME,
            "point": point_name, "kind": kind, "ai_flops_per_byte": ai,
            "bytes": byte_count, "flops": flops, "latency_ms": latency,
            "achieved_tflops": achieved_tflops, "achieved_bw_gbs": achieved_bw,
            "peak_tflops": peak_tflops, "roof_tflops": roof,
        }

    q_bytes = N * K * 2 + fp16_total * K * 2 + int8_total * K + int8_total * 4
    u_bytes = (
        fp16_total * K * 2
        + int8_total * K * 4
        + E * K * 4
        + int8_total * 4
        + N * K * 2
    )
    gemm_flops = 2 * N * K * K
    fp16_bytes = (N * K + K * K + N * K) * 2
    int8_bytes = (N * K + K * K) + N * K * 4

    active_fp16_experts = sum(
        1 for e in range(E) if int(f_off[e + 1]) > int(f_off[e])
    )
    active_int8_experts = sum(
        1 for e in range(E) if int(i_off[e + 1]) > int(i_off[e])
    )
    mixed_gemm_flops = 2 * (fp16_total + int8_total) * K * K
    mixed_gemm_bytes = (
        (fp16_total * K * 2 + active_fp16_experts * K * K * 2 + fp16_total * K * 2)
        + (int8_total * K + active_int8_experts * K * K + int8_total * K * 4)
    )

    rows = [
        point("PyTorch_Eager_Quant", "memory", q_eager, 2 * N * K, int(q_bytes), PEAK_FP16_TFLOPS),
        point("Triton_Fused_Quant", "memory", q_triton, 2 * N * K, int(q_bytes), PEAK_FP16_TFLOPS),
        point("CUDA_Register_Quant", "memory", q_cuda, 2 * N * K, int(q_bytes), PEAK_FP16_TFLOPS),
        point("Triton_Unpermute_Dequant", "memory", u_triton, 2 * N * K, int(u_bytes), PEAK_FP16_TFLOPS),
        point("CUDA_Vector_Unpermute", "memory", u_cuda, 2 * N * K, int(u_bytes), PEAK_FP16_TFLOPS),
        point("Static_FP16_GEMM", "fp16", fp16_gemm, gemm_flops, int(fp16_bytes), PEAK_FP16_TFLOPS),
        point("DynaMo_Mixed_GEMM", "mixed", mixed_gemm, mixed_gemm_flops, int(mixed_gemm_bytes), PEAK_FP16_TFLOPS),
        point("W8A8_INT8_GEMM", "int8", int8_gemm, gemm_flops, int(int8_bytes), PEAK_INT8_TOPS),
    ]
    write_csv("exp4_roofline_points.csv", rows)


def main():
    global GPU_NAME, PEAK_BW_GBS, PEAK_FP16_TFLOPS, PEAK_INT8_TOPS
    if _C is None:
        raise SystemExit("CUDA extension is not built")
    GPU_NAME, PEAK_BW_GBS, PEAK_FP16_TFLOPS, PEAK_INT8_TOPS = detect_gpu_specs()
    print(f"[bench] GPU={GPU_NAME} peak_bw={PEAK_BW_GBS} GB/s "
          f"fp16={PEAK_FP16_TFLOPS} TFLOPS int8={PEAK_INT8_TOPS} TOPS")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    layer, pool, runtime = make_layer(1024)
    experiment1(layer, pool, runtime)
    del layer, pool, runtime
    torch.cuda.empty_cache()
    layer2, pool2, runtime2 = make_layer(1024, h=4096, i=4096, seed=6302)
    experiment2(layer2, pool2, runtime2)
    del layer2, pool2, runtime2
    torch.cuda.empty_cache()
    layer3, pool3, runtime3 = make_layer(1024, seed=6303)
    experiment3(layer3, pool3, runtime3)
    del layer3, pool3, runtime3
    torch.cuda.empty_cache()
    experiment4()
    print("[bench] all four experiments complete")


if __name__ == "__main__":
    main()
