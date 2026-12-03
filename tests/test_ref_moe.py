"""CPU verification: FP16 vs W8A8 vs DynaMo runtime switching.

Run locally on M1:
    pytest -v -s tests/test_ref_moe.py
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

import pytest
import torch
import torch.nn.functional as F

from mini_dynamoe.dynamo_policy import (
    REASON_CAPACITY,
    DynamoSwitchPolicy,
    cluster_experts_by_significance,
    compute_expert_significance,
    generate_synthetic_routing_logits,
    synthesize_baseline_significance,
)
from mini_dynamoe.ref_moe import RefMoELayer
from tests.utils_verify import compute_metrics, load_golden, save_golden

D_MODEL = 128
D_FF = 256
NUM_EXPERTS = 8
TOP_K = 2
NUM_TOKENS = 96
SEED = 2026
DEVICE = torch.device(
    os.environ.get(
        "MINI_DYNAMOE_TEST_DEVICE",
        "cuda" if torch.cuda.is_available() else "cpu",
    )
)


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def layer() -> RefMoELayer:
    torch.manual_seed(SEED)
    model = RefMoELayer(
        d_model=D_MODEL,
        d_ff=D_FF,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        mode="fp16",
    ).to(DEVICE)
    model.eval()

    # LLM expert weights are heavy-tailed: a small fraction of outlier weights
    # dominates each per-channel scale. Inject 1% outliers (x6) so the W8A8
    # error is visible instead of being hidden by well-conditioned Gaussian
    # weights. This is a numerical stress test, not a model-quality claim.
    generator = torch.Generator().manual_seed(SEED + 1)
    with torch.no_grad():
        for weight in (model.w_gate, model.w_up, model.w_down):
            outlier_mask = torch.rand(
                weight.shape, generator=generator
            ).to(weight.device) < 0.01
            weight[outlier_mask] *= 6.0
    model.refresh_int8_cache()
    return model


@pytest.fixture(scope="module")
def tokens() -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED + 2)
    x = torch.randn(NUM_TOKENS, D_MODEL, generator=generator).to(DEVICE)
    # A few activation outliers per token make per-token symmetric INT8 harder,
    # which is exactly the phenomenon DynaMo protects against with FP16 routes.
    outlier_mask = torch.rand(x.shape, generator=generator).to(DEVICE) < 0.005
    x[outlier_mask] *= 8.0
    return x


def _route_from_logits(
    logits: torch.Tensor,
    top_k: int = TOP_K,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    logits = logits.to(DEVICE)
    probs = F.softmax(logits.to(torch.float32), dim=-1)
    topk_weights, topk_ids = torch.topk(probs, top_k, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    routing = {
        "logits": logits,
        "probs": probs,
        "topk_ids": topk_ids.to(torch.int64),
        "topk_weights": topk_weights.to(torch.float32),
    }
    return probs, topk_ids, topk_weights, routing


def _fmt(metrics: Dict[str, float]) -> str:
    return (
        f"cos={metrics['cosine_sim']:.8f}  "
        f"max_abs={metrics['max_abs_error']:.6e}  "
        f"mean_abs={metrics['mean_abs_error']:.6e}  "
        f"rel_l2={metrics['rel_l2_error']:.6e}"
    )


def _assert_schedule_consistent(schedule, topk_ids: torch.Tensor) -> None:
    """Every route must land on a unique row of its expert's precision pool."""
    mask = schedule.is_int8_mask
    num_experts = int(schedule.fp16_counts.numel())
    assert schedule.expert_offsets.shape == (2, num_experts + 1)
    assert int(schedule.fp16_counts.sum().item()) == int((~mask).sum().item())
    assert int(schedule.int8_counts.sum().item()) == int(mask.sum().item())
    dest = schedule.dest_row_indices
    assert dest.shape == topk_ids.shape

    for expert_id in range(num_experts):
        for use_int8, offsets, counts in (
            (False, schedule.fp16_expert_offsets, schedule.fp16_counts),
            (True, schedule.int8_expert_offsets, schedule.int8_counts),
        ):
            selected = (topk_ids == expert_id) & (mask == use_int8)
            rows = dest[selected].sort().values
            expected = torch.arange(
                int(offsets[expert_id].item()),
                int(offsets[expert_id + 1].item()),
                dtype=rows.dtype,
                device=rows.device,
            )
            assert torch.equal(rows, expected), (
                f"dest rows for expert {expert_id} int8={use_int8} are inconsistent: "
                f"{rows.tolist()} != {expected.tolist()} (count={int(counts[expert_id])})"
            )


# -----------------------------------------------------------------------------
# 1. Static W8A8 precision vs FP16
# -----------------------------------------------------------------------------
def test_w8a8_precision_vs_fp16(layer: RefMoELayer, tokens: torch.Tensor, tmp_path):
    with torch.no_grad():
        out_fp16 = layer(tokens, mode="fp16")
        out_int8 = layer(tokens, mode="static_int8")

    metrics = compute_metrics(out_int8, out_fp16)
    print("\n[test_w8a8_precision_vs_fp16]")
    print(f"  fp16 range      : [{out_fp16.min().item():+.4f}, {out_fp16.max().item():+.4f}]")
    print(f"  static_int8     : {_fmt(metrics)}")
    print(f"  rel_l2          : {metrics['rel_l2_error'] * 100:.3f}%")

    assert metrics["cosine_sim"] >= 0.992, (
        f"W8A8 cosine {metrics['cosine_sim']:.6f} < required 0.992"
    )

    # Golden bundle export/load round-trip.
    golden_path = tmp_path / "runtime_smoke.pt"
    save_golden(
        golden_path,
        {
            "input_tokens": tokens,
            "output_fp16": out_fp16,
            "output_w8a8": out_int8,
        },
        metadata={
            "stage": 2,
            "d_model": D_MODEL,
            "d_ff": D_FF,
            "num_experts": NUM_EXPERTS,
            "top_k": TOP_K,
            "seed": SEED,
        },
    )
    loaded = load_golden(golden_path)
    assert torch.equal(loaded["output_fp16"], out_fp16.cpu())
    assert torch.equal(loaded["output_w8a8"], out_int8.cpu())
    assert golden_path.is_file()


# -----------------------------------------------------------------------------
# 2. Gate-threshold trade-off curve
# -----------------------------------------------------------------------------
def test_dynamo_switch_tradeoff_curve(layer: RefMoELayer, tokens: torch.Tensor):
    routing = layer.route(tokens)
    topk_ids = routing["topk_ids"]
    topk_weights = routing["topk_weights"]
    # Uniform significance + no capacity limit isolates the gate-threshold rule.
    expert_sig = torch.full((NUM_EXPERTS,), 1.0 / NUM_EXPERTS)

    with torch.no_grad():
        out_fp16 = layer(tokens, mode="fp16", routing=routing)
        out_int8 = layer(tokens, mode="static_int8", routing=routing)

    rows = []
    taus = [i / 10.0 for i in range(11)]
    for tau in taus:
        policy = DynamoSwitchPolicy(
            gate_threshold_tau=tau,
            expert_capacity_limit=10**9,
            sig_threshold=None,
        )
        schedule = policy(topk_ids, topk_weights, expert_sig)
        with torch.no_grad():
            out_mixed = layer(
                tokens,
                mode="dynamo_switch",
                is_int8_mask=schedule,
                routing=routing,
            )
        metrics = compute_metrics(out_mixed, out_fp16)
        rows.append((tau, schedule.int8_ratio, metrics["cosine_sim"],
                     metrics["max_abs_error"]))

    print("\n[test_dynamo_switch_tradeoff_curve] gate-threshold scan")
    print("  +-------+------------+----------------+----------------+")
    print("  |  tau  | INT8 ratio |  cosine vs FP16|   max_abs_err  |")
    print("  +-------+------------+----------------+----------------+")
    for tau, ratio, cosine, max_abs in rows:
        print(f"  | {tau:5.2f} |  {ratio:8.2%}  |   {cosine:.8f} |  {max_abs:.6e} |")
    print("  +-------+------------+----------------+----------------+")

    ratios = [row[1] for row in rows]
    cosines = [row[2] for row in rows]

    assert all(ratios[i] <= ratios[i + 1] + 1e-12 for i in range(len(ratios) - 1)), (
        f"INT8 ratio must be non-decreasing in tau: {ratios}"
    )
    assert all(cosines[i] >= cosines[i + 1] - 2e-5 for i in range(len(cosines) - 1)), (
        f"cosine should trend down as more routes go INT8: {cosines}"
    )
    assert cosines[0] >= 0.999999
    assert abs(cosines[-1] - compute_metrics(out_int8, out_fp16)["cosine_sim"]) < 1e-7
    assert min(cosines) >= 0.996, (
        f"mixed-precision cosine {min(cosines):.6f} < required 0.996"
    )
    assert ratios[0] == 0.0 and abs(ratios[-1] - 1.0) < 1e-12


# -----------------------------------------------------------------------------
# 3. Zipf congestion + cross-dataset adaptation
# -----------------------------------------------------------------------------
def test_zipf_skew_and_cross_dataset_adaptation(layer: RefMoELayer):
    torch.manual_seed(SEED + 10)
    x_zipf = (torch.randn(128, D_MODEL) * 1.4).to(DEVICE)
    logits_zipf = generate_synthetic_routing_logits(
        num_tokens=x_zipf.shape[0],
        num_experts=NUM_EXPERTS,
        dist_type="zipf",
        zipf_s=1.5,
        seed=11,
    )
    probs_z, ids_z, weights_z, routing_z = _route_from_logits(logits_zipf)
    energies_z = layer.expert_activation_energies(x_zipf)
    sig_z = compute_expert_significance(probs_z, energies_z)

    policy = DynamoSwitchPolicy(
        gate_threshold_tau=0.35,
        expert_capacity_limit=None,  # default int(1.25 * N * K / E)
        sig_threshold=0.05,
    )
    schedule_z = policy(ids_z, weights_z, sig_z)
    _assert_schedule_consistent(schedule_z, ids_z)

    with torch.no_grad():
        out_z_fp16 = layer(x_zipf, mode="fp16", routing=routing_z)
        out_z_int8 = layer(x_zipf, mode="static_int8", routing=routing_z)
        out_z_mixed = layer(
            x_zipf, mode="dynamo_switch", is_int8_mask=schedule_z, routing=routing_z
        )
    m_z_int8 = compute_metrics(out_z_int8, out_z_fp16)
    m_z_mixed = compute_metrics(out_z_mixed, out_z_fp16)

    hot_expert = int(torch.argmax(schedule_z.fp16_counts + schedule_z.int8_counts).item())
    capacity_reasoned = int((schedule_z.reason_codes == REASON_CAPACITY).sum().item())

    print("\n[test_zipf_skew_and_cross_dataset_adaptation]")
    print(f"  Zipf s=1.5, hot expert={hot_expert}, significance={sig_z.tolist()}")
    print(schedule_z.summary())
    print(f"  capacity-overflow routes={capacity_reasoned}, "
          f"int8_ratio={schedule_z.int8_ratio:.2%}")
    print(f"  static_int8 vs FP16 : {_fmt(m_z_int8)}")
    print(f"  dynamo_switch       : {_fmt(m_z_mixed)}")

    assert hot_expert == 0, "Zipf s=1.5 should congest expert 0"
    assert int(schedule_z.int8_counts[hot_expert]) > 0, (
        "hot expert must overflow into the INT8 stream"
    )
    assert capacity_reasoned > 0, "capacity rule must fire under Zipf skew"
    assert schedule_z.int8_ratio > 0.25
    assert m_z_mixed["cosine_sim"] > m_z_int8["cosine_sim"], (
        "mixed policy must be more accurate than all-INT8 under congestion"
    )
    assert m_z_mixed["cosine_sim"] >= 0.996

    # ---- Dataset A (wikitext) -> Dataset B (c4) -----------------------------
    x_a = (torch.randn(128, D_MODEL) * 1.4).to(DEVICE)
    x_b = (torch.randn(128, D_MODEL) * 1.1 + 0.25).to(DEVICE)
    logits_a = generate_synthetic_routing_logits(
        128, NUM_EXPERTS, "dataset_A_wikitext", seed=21
    )
    logits_b = generate_synthetic_routing_logits(
        128, NUM_EXPERTS, "dataset_B_c4", seed=22
    )
    probs_a, ids_a, weights_a, routing_a = _route_from_logits(logits_a)
    probs_b, ids_b, weights_b, routing_b = _route_from_logits(logits_b)
    sig_a = compute_expert_significance(probs_a, layer.expert_activation_energies(x_a))
    sig_b = compute_expert_significance(probs_b, layer.expert_activation_energies(x_b))
    sig_joint = synthesize_baseline_significance([sig_a, sig_b])

    clusters = cluster_experts_by_significance(
        torch.stack([sig_a, sig_b], dim=0), num_clusters=3, seed=0
    )

    # Stale calibration (A) vs adapted calibration (B) vs joint baseline.
    schedule_stale = policy(
        ids_b, weights_b, sig_a, gate_threshold_tau=0.35, sig_threshold=0.05
    )
    schedule_adapted = policy(
        ids_b, weights_b, sig_b, gate_threshold_tau=0.35, sig_threshold=0.05
    )
    schedule_joint = policy(
        ids_b, weights_b, sig_joint, gate_threshold_tau=0.35, sig_threshold=0.05
    )
    for built_schedule in (schedule_stale, schedule_adapted, schedule_joint):
        _assert_schedule_consistent(built_schedule, ids_b)

    with torch.no_grad():
        out_b_fp16 = layer(x_b, mode="fp16", routing=routing_b)
        out_b_int8 = layer(x_b, mode="static_int8", routing=routing_b)
        out_b_stale = layer(
            x_b, mode="dynamo_switch", is_int8_mask=schedule_stale, routing=routing_b
        )
        out_b_adapted = layer(
            x_b, mode="dynamo_switch", is_int8_mask=schedule_adapted, routing=routing_b
        )
        out_b_joint = layer(
            x_b, mode="dynamo_switch", is_int8_mask=schedule_joint, routing=routing_b
        )

    m_stale = compute_metrics(out_b_stale, out_b_fp16)
    m_adapted = compute_metrics(out_b_adapted, out_b_fp16)
    m_joint = compute_metrics(out_b_joint, out_b_fp16)
    m_static = compute_metrics(out_b_int8, out_b_fp16)

    print("\n  Cross-dataset A(wikitext) -> B(c4), evaluation on B")
    _print_significance(sig_a, sig_b, sig_joint)
    print(f"  cluster labels (3 clusters): {clusters['labels'].tolist()}")
    print(f"  cluster centers            : {clusters['centers'].tolist()}")
    print(f"  static_int8                : {_fmt(m_static)}")
    print(f"  stale A-calib mixed        : {_fmt(m_stale)}  "
          f"(int8={schedule_stale.int8_ratio:.2%})")
    print(f"  adapted B-calib mixed      : {_fmt(m_adapted)}  "
          f"(int8={schedule_adapted.int8_ratio:.2%})")
    print(f"  joint baseline mixed       : {_fmt(m_joint)}  "
          f"(int8={schedule_joint.int8_ratio:.2%})")

    labels = clusters["labels"]
    assert labels[0].item() == labels[1].item(), "A-hot experts should cluster together"
    assert labels[4].item() == labels[5].item(), "B-hot experts should cluster together"
    assert labels[0].item() != labels[4].item(), "A-hot and B-hot should separate"
    assert m_adapted["cosine_sim"] > m_static["cosine_sim"]
    assert m_adapted["cosine_sim"] >= 0.996
    assert m_adapted["cosine_sim"] >= m_stale["cosine_sim"] - 1e-6
    # B-calibrated significance must protect at least one B-hot expert.
    assert float(schedule_adapted.fp16_counts[4] + schedule_adapted.fp16_counts[5]) > 0


def _print_significance(sig_a: torch.Tensor, sig_b: torch.Tensor, sig_joint: torch.Tensor):
    header = "  expert |  S_exp(A) |  S_exp(B) |  joint"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for expert_id in range(sig_a.numel()):
        print(
            f"  {expert_id:>6d} | {sig_a[expert_id].item():9.4f} | "
            f"{sig_b[expert_id].item():9.4f} | {sig_joint[expert_id].item():.4f}"
        )
