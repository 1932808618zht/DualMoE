"""DynaMo-style cross-dataset expert significance & runtime switch policy.

aligns the control plane with the DATE 2026 paper *DynaMo: Runtime
Switchable Quantization for MoE with Cross-Dataset Adaptation*:

  * Eq. (1)/(2) intuition: an expert is "significant" for a data distribution
    when it is routed frequently AND its activation outputs carry high L2
    energy. ``compute_expert_significance`` fuses both factors into
    ``S_exp in [0, 1]^E`` (L1-normalised by default).
  * Runtime switch: per (token, k) route, downgrade to the high-throughput
    W8A8-INT8 stream when ANY of the three criteria fires:
      1. low-confidence secondary route: ``topk_weight < tau``;
      2. hot-expert queue congestion: the expert already accepted
         ``expert_capacity_limit`` FP16 routes in this batch (tail-latency
         clipping);
      3. low-significance expert under the current/cross dataset:
         ``expert_sig[e] < sig_threshold``.
  * The returned ``RoutingSchedule`` is a dict-like metadata contract for the
    contiguous dual-precision expert pools.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = [
    "RoutingSchedule",
    "DynamoSwitchPolicy",
    "compute_expert_significance",
    "generate_synthetic_routing_logits",
    "synthesize_baseline_significance",
    "cluster_experts_by_significance",
    "REASON_FP16",
    "REASON_LOW_CONFIDENCE",
    "REASON_CAPACITY",
    "REASON_LOW_SIGNIFICANCE",
]

# Reason codes stored in RoutingSchedule["reason_codes"].
REASON_FP16 = 0
REASON_LOW_CONFIDENCE = 1
REASON_CAPACITY = 2
REASON_LOW_SIGNIFICANCE = 3

REASON_NAMES = {
    REASON_FP16: "fp16",
    REASON_LOW_CONFIDENCE: "low_confidence",
    REASON_CAPACITY: "capacity_overflow",
    REASON_LOW_SIGNIFICANCE: "low_significance",
}


class RoutingSchedule(dict):
    """Dict-like routing metadata with attribute access.

    Required keys
    -------------
    fp16_counts : LongTensor [E]
    int8_counts : LongTensor [E]
    expert_offsets : LongTensor [2, E + 1]
        Row 0 = FP16 pool offsets, row 1 = INT8 pool offsets. Row ``p`` is a
        standard inclusive/exclusive prefix sum, so expert ``e`` occupies rows
        ``expert_offsets[p, e] : expert_offsets[p, e + 1]`` in pool ``p``.
    dest_row_indices : LongTensor [N, K]
        Global destination row in the corresponding pool for every route.
    """

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def summary(self) -> str:
        int8_counts = self["int8_counts"]
        fp16_counts = self["fp16_counts"]
        lines = [
            "RoutingSchedule("
            f"int8_ratio={self['int8_ratio']:.4f}, "
            f"fp16_total={int(self['fp16_total'])}, "
            f"int8_total={int(self['int8_total'])}, "
            f"capacity={self['expert_capacity_limit']})",
            "  expert | fp16 | int8 | total | int8_ratio",
        ]
        for expert_id in range(int8_counts.numel()):
            fp16 = int(fp16_counts[expert_id])
            int8 = int(int8_counts[expert_id])
            total = fp16 + int8
            ratio = int8 / total if total else 0.0
            lines.append(
                f"  {expert_id:>6d} | {fp16:>4d} | {int8:>4d} | {total:>5d} | {ratio:>9.2%}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:  # keep notebooks tidy
        return self.summary()


def _as_float_tensor(value: Union[torch.Tensor, Sequence[float]], name: str) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
    return tensor.to(torch.float32)


# -----------------------------------------------------------------------------
# Cross-dataset expert significance
# -----------------------------------------------------------------------------
def compute_expert_significance(
    gate_weights: torch.Tensor,
    expert_activations: Optional[torch.Tensor] = None,
    topk_ids: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    normalize: str = "l1",
) -> torch.Tensor:
    """Compute the DynaMo expert significance vector ``S_exp``.

    Args:
        gate_weights: Either full routing probabilities ``[N, E]`` or per-route
            Top-K gate weights ``[N, K]`` (then ``topk_ids`` is required).
        expert_activations: Optional activation magnitude evidence:
            - ``[E]``       : pre-aggregated mean L2 energies;
            - ``[N, E]``    : per-token, per-expert L2 norms (full);
            - ``[N, K]``    : per-route L2 norms (with ``topk_ids``);
            - ``[N, E, D]`` / ``[N, K, D]``: raw expert outputs; L2 norm over
              the last dimension is taken first.
            If omitted, only routing frequency contributes.
        topk_ids: ``[N, K]`` expert ids for sparse gate weights/energies.
        eps: Numerical floor.
        normalize: ``"l1"`` (default; scores sum to 1), ``"max"`` (max is 1),
            or ``"none"``.

    Returns:
        ``[E]`` float32 significance scores in ``[0, 1]``.
    """
    if normalize not in ("l1", "max", "none"):
        raise ValueError("normalize must be 'l1', 'max' or 'none'")

    gates = _as_float_tensor(gate_weights, "gate_weights")
    if gates.dim() == 1:
        gates = gates.unsqueeze(0)
    if gates.dim() != 2:
        raise ValueError(f"gate_weights must be [N, E] or [N, K], got {tuple(gates.shape)}")

    ids: Optional[torch.Tensor] = None
    if topk_ids is not None:
        ids = torch.as_tensor(topk_ids, dtype=torch.int64, device=gates.device)
        if ids.dim() != 2:
            raise ValueError("topk_ids must be [N, K]")
        if ids.shape != gates.shape:
            raise ValueError(
                f"topk_ids {tuple(ids.shape)} must match gate_weights {tuple(gates.shape)}"
            )

    # A [N, K] gate tensor with matching topk_ids is treated as sparse Top-K
    # weights; [N, E] is treated as full routing probabilities.
    sparse_gates = ids is not None and gates.shape[1] <= ids.shape[1]
    num_tokens = gates.shape[0]

    if sparse_gates:
        assert ids is not None
        num_experts = int(ids.max().item()) + 1 if ids.numel() else 0
        mass = torch.zeros((num_tokens, num_experts), dtype=torch.float32, device=gates.device)
        mass.scatter_add_(1, ids, gates)
        freq = mass.mean(dim=0)
    else:
        num_experts = gates.shape[1]
        freq = gates.mean(dim=0)

    # If activations reveal a larger expert count (e.g. experts never routed in
    # this calibration batch), extend the frequency vector with zeros.
    if expert_activations is not None:
        acts = _as_float_tensor(expert_activations, "expert_activations").to(gates.device)
        if acts.ndim in (2, 3) and acts.shape[1] > num_experts:
            num_experts = acts.shape[1]
    if num_experts == 0:
        raise ValueError("could not infer num_experts")

    if freq.numel() < num_experts:
        freq = F.pad(freq, (0, num_experts - freq.numel()))

    # ---- activation energy ------------------------------------------------
    if expert_activations is None:
        energy = torch.ones(num_experts, dtype=torch.float32, device=gates.device)
    else:
        acts = _as_float_tensor(expert_activations, "expert_activations").to(gates.device)
        if acts.ndim == 3:
            acts = acts.norm(dim=-1)  # [N, E] or [N, K]
        if acts.ndim == 1:
            if acts.numel() != num_experts:
                raise ValueError(
                    f"1-D activations must have E={num_experts} values, got {acts.numel()}"
                )
            energy = acts
        elif acts.ndim == 2:
            if acts.shape[1] == num_experts:
                # Full [N, E] energy matrix.
                energy = acts.mean(dim=0)
            elif ids is not None and acts.shape == ids.shape:
                # Sparse [N, K] route energies.
                sums = torch.zeros(
                    (num_tokens, num_experts), dtype=torch.float32, device=acts.device
                )
                counts = torch.zeros_like(sums)
                sums.scatter_add_(1, ids, acts)
                counts.scatter_add_(
                    1, ids, torch.ones_like(acts, dtype=torch.float32)
                )
                energy = sums.sum(dim=0) / counts.sum(dim=0).clamp_min(1.0)
            else:
                raise ValueError(
                    "2-D activations must be [N, E] full energies or [N, K] with topk_ids"
                )
        else:
            raise ValueError("expert_activations must be [E], [N, E], [N, K] or 3-D")

        if energy.numel() < num_experts:
            energy = F.pad(energy, (0, num_experts - energy.numel()))

    # ---- fuse frequency x activation energy --------------------------------
    freq = freq.clamp_min(0).to(torch.float32)
    freq_sum = freq.sum()
    freq_norm = freq / freq_sum if float(freq_sum) > eps else torch.full_like(
        freq, 1.0 / num_experts
    )

    energy = energy.clamp_min(0).to(torch.float32)
    energy_max = energy.max()
    energy_norm = energy / energy_max if float(energy_max) > eps else torch.ones_like(energy)

    significance = freq_norm * energy_norm
    if normalize == "l1":
        total = significance.sum()
        if float(total) > eps:
            significance = significance / total
        else:
            significance = torch.full_like(significance, 1.0 / num_experts)
    elif normalize == "max":
        maximum = significance.max()
        if float(maximum) > eps:
            significance = significance / maximum
    return significance.clamp(0.0, 1.0)


def synthesize_baseline_significance(
    significance_scores: Sequence[torch.Tensor],
    dataset_weights: Optional[Sequence[float]] = None,
    normalize: str = "l1",
) -> torch.Tensor:
    """Fit a joint multi-dataset "Synthesized Baseline Significance" vector.

    Args:
        significance_scores: Iterable of per-dataset ``S_exp`` vectors ``[E]``.
        dataset_weights: Optional non-negative weights (default uniform).
        normalize: Passed through to the final L1/max normalization.
    """
    if len(significance_scores) == 0:
        raise ValueError("significance_scores must contain at least one dataset")
    matrix = torch.stack([_as_float_tensor(s, "significance") for s in significance_scores], 0)
    if matrix.dim() != 2:
        raise ValueError("each significance vector must be 1-D [E]")
    if dataset_weights is None:
        weights = torch.full((matrix.shape[0],), 1.0 / matrix.shape[0],
                             dtype=torch.float32, device=matrix.device)
    else:
        if len(dataset_weights) != matrix.shape[0]:
            raise ValueError("dataset_weights length must match number of datasets")
        weights = torch.as_tensor(dataset_weights, dtype=torch.float32, device=matrix.device)
        weights = weights / weights.sum().clamp_min(1e-12)
    fused = (matrix * weights.unsqueeze(-1)).sum(dim=0)
    if normalize == "l1":
        fused = fused / fused.sum().clamp_min(1e-12)
    elif normalize == "max":
        fused = fused / fused.max().clamp_min(1e-12)
    elif normalize != "none":
        raise ValueError("normalize must be 'l1', 'max' or 'none'")
    return fused.clamp(0.0, 1.0)


def cluster_experts_by_significance(
    significance_matrix: torch.Tensor,
    num_clusters: int = 2,
    num_iters: int = 100,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Cluster experts by their cross-dataset significance profiles (k-means).

    Args:
        significance_matrix: ``[D, E]`` -- one significance row per dataset.
        num_clusters: Number of expert clusters.
        num_iters: Maximum k-means iterations.
        seed: Deterministic k-means++ initialization seed.

    Returns:
        Dict with ``labels [E]``, ``centers [C, D]`` and scalar ``inertia``.
    """
    matrix = _as_float_tensor(significance_matrix, "significance_matrix")
    if matrix.dim() != 2:
        raise ValueError("significance_matrix must be [D, E]")
    num_datasets, num_experts = matrix.shape
    if num_clusters < 1 or num_clusters > num_experts:
        raise ValueError("require 1 <= num_clusters <= num_experts")

    input_device = matrix.device
    # Control-plane clustering is tiny; run k-means on CPU so the deterministic
    # CPU generator / multinomial path is identical on Mac and CUDA hosts.
    points = matrix.t().contiguous().cpu()  # [E, D]
    generator = torch.Generator(device="cpu").manual_seed(seed)

    # k-means++ initialization.
    centers: List[torch.Tensor] = []
    first = int(torch.randint(num_experts, (1,), generator=generator).item())
    centers.append(points[first].clone())
    for _ in range(1, num_clusters):
        distances = torch.stack(
            [((points - center) ** 2).sum(dim=-1) for center in centers], dim=0
        ).min(dim=0).values
        total = distances.sum()
        if float(total) <= 1e-12:
            index = len(centers) % num_experts
        else:
            index = int(torch.multinomial(distances / total, 1, generator=generator).item())
        centers.append(points[index].clone())
    center_tensor = torch.stack(centers, dim=0)

    labels = torch.zeros(num_experts, dtype=torch.int64)
    for iteration in range(num_iters):
        distances = torch.cdist(points, center_tensor)  # [E, C]
        new_labels = distances.argmin(dim=1)
        if iteration > 0 and torch.equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for cluster_id in range(num_clusters):
            members = labels == cluster_id
            if bool(members.any()):
                center_tensor[cluster_id] = points[members].mean(dim=0)
            else:
                # Re-seed an empty cluster with the farthest point.
                farthest = int(distances.min(dim=1).values.argmax().item())
                center_tensor[cluster_id] = points[farthest]
                labels[farthest] = cluster_id

    final_distances = torch.cdist(points, center_tensor)
    inertia = final_distances.min(dim=1).values.pow(2).sum()
    return {
        "labels": labels.to(input_device),
        "centers": center_tensor.to(input_device),
        "inertia": inertia.to(input_device),
    }


# -----------------------------------------------------------------------------
# Synthetic cross-dataset routing generator
# -----------------------------------------------------------------------------
def generate_synthetic_routing_logits(
    num_tokens: int,
    num_experts: int,
    dist_type: str = "uniform",
    zipf_s: float = 1.2,
    seed: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate synthetic gating logits for routing-load experiments.

    Supported ``dist_type`` values:
        - ``"uniform"``             : all experts equally popular on average;
        - ``"zipf"``                : Zipf popularity, ``p_r ~ 1 / (r+1)^s``,
          controlled by ``zipf_s``; a single hot expert dominates and creates
          the queue-congestion pattern that the capacity rule must clip;
        - ``"dataset_A_wikitext"``  : hot experts {0, 1};
        - ``"dataset_B_c4"``        : hot experts {4, 5} (cross-dataset shift).

    Returns:
        ``[num_tokens, num_experts]`` float logits (not probabilities).
    """
    if num_tokens <= 0 or num_experts <= 0:
        raise ValueError("num_tokens and num_experts must be positive")
    if dist_type not in ("uniform", "zipf", "dataset_A_wikitext", "dataset_B_c4"):
        raise ValueError(
            "dist_type must be uniform | zipf | dataset_A_wikitext | dataset_B_c4"
        )
    if zipf_s < 0:
        raise ValueError("zipf_s must be non-negative")

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed))

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float32)

    if dist_type == "uniform":
        logits = 0.6 * randn(num_tokens, num_experts)
    elif dist_type == "zipf":
        ranks = torch.arange(num_experts, dtype=torch.float32)
        popularity = 1.0 / (ranks + 1.0).pow(float(zipf_s))
        popularity = popularity / popularity.sum()
        chosen = torch.multinomial(
            popularity, num_tokens, replacement=True, generator=generator
        )
        logits = 0.45 * randn(num_tokens, num_experts)
        logits[torch.arange(num_tokens), chosen] += 3.0 + 0.35 * float(zipf_s)
    else:
        hot = (0, 1) if dist_type == "dataset_A_wikitext" else (4, 5)
        if max(hot) >= num_experts:
            raise ValueError(
                f"{dist_type} needs at least {max(hot) + 1} experts, got {num_experts}"
            )
        primary = torch.tensor(hot, dtype=torch.int64)[
            torch.randint(len(hot), (num_tokens,), generator=generator)
        ]
        secondary = torch.where(
            primary == hot[0],
            torch.full_like(primary, hot[1]),
            torch.full_like(primary, hot[0]),
        )
        logits = 0.5 * randn(num_tokens, num_experts)
        rows = torch.arange(num_tokens)
        logits[rows, primary] += 3.1
        logits[rows, secondary] += 1.25

    logits = logits.to(dtype=dtype)
    if device is not None:
        logits = logits.to(device)
    return logits


# -----------------------------------------------------------------------------
# Dual-criterion runtime switch policy
# -----------------------------------------------------------------------------
class DynamoSwitchPolicy:
    """Per-route FP16 / W8A8-INT8 runtime switch.

    The three downgrade criteria are evaluated in this priority order:
        1. low-confidence secondary route  (``weight < gate_threshold_tau``);
        2. hot-expert queue congestion     (FP16 count already at capacity);
        3. cross-dataset low significance  (``expert_sig[e] < sig_threshold``).
    Everything else stays on the high-precision FP16 path.
    """

    def __init__(
        self,
        gate_threshold_tau: float = 0.35,
        expert_capacity_limit: Optional[int] = None,
        sig_threshold: Optional[float] = 0.05,
        capacity_factor: float = 1.25,
    ) -> None:
        if not (0.0 <= float(gate_threshold_tau) <= 1.0):
            raise ValueError("gate_threshold_tau must be in [0, 1]")
        if expert_capacity_limit is not None and int(expert_capacity_limit) < 0:
            raise ValueError("expert_capacity_limit must be >= 0")
        if sig_threshold is not None and not (0.0 <= float(sig_threshold) <= 1.0):
            raise ValueError("sig_threshold must be in [0, 1]")
        if capacity_factor <= 0:
            raise ValueError("capacity_factor must be > 0")

        self.gate_threshold_tau = float(gate_threshold_tau)
        self.expert_capacity_limit = (
            None if expert_capacity_limit is None else int(expert_capacity_limit)
        )
        self.sig_threshold = None if sig_threshold is None else float(sig_threshold)
        self.capacity_factor = float(capacity_factor)

    def __call__(
        self,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_sig: torch.Tensor,
        gate_threshold_tau: Optional[float] = None,
        expert_capacity_limit: Optional[int] = None,
        sig_threshold: Optional[float] = None,
    ) -> RoutingSchedule:
        """Build a per-route schedule for one batch.

        Args:
            topk_ids: ``[N, K]`` expert ids (int).
            topk_weights: ``[N, K]`` normalized Top-K gate weights.
            expert_sig: ``[E]`` significance under the current data distribution.
            gate_threshold_tau: Optional per-call override.
            expert_capacity_limit: Optional per-call override (FP16 routes per
                expert). Defaults to ``int(1.25 * N * K / E)``.
            sig_threshold: Optional per-call override.

        Returns:
            :class:`RoutingSchedule` with the mask, counts, pool offsets and
            destination rows.
        """
        ids = torch.as_tensor(topk_ids, dtype=torch.int64)
        if ids.dim() != 2:
            raise ValueError(f"topk_ids must be [N, K], got {tuple(ids.shape)}")
        weights = _as_float_tensor(topk_weights, "topk_weights")
        if weights.shape != ids.shape:
            raise ValueError(
                f"topk_weights {tuple(weights.shape)} must match topk_ids {tuple(ids.shape)}"
            )
        sig = _as_float_tensor(expert_sig, "expert_sig").flatten()
        if sig.numel() == 0:
            raise ValueError("expert_sig must contain at least one expert")
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= sig.numel()):
            raise ValueError("topk_ids contains an out-of-range expert id")

        num_tokens, top_k = ids.shape
        num_experts = sig.numel()

        tau = self.gate_threshold_tau if gate_threshold_tau is None else float(gate_threshold_tau)
        if not (0.0 <= tau <= 1.0):
            raise ValueError("gate_threshold_tau must be in [0, 1]")

        if expert_capacity_limit is None:
            capacity = self.expert_capacity_limit
            if capacity is None:
                capacity = int(self.capacity_factor * num_tokens * top_k / num_experts)
        else:
            capacity = int(expert_capacity_limit)
        if capacity < 0:
            raise ValueError("expert_capacity_limit must be >= 0")

        threshold = self.sig_threshold if sig_threshold is None else sig_threshold
        threshold = None if threshold is None else float(threshold)
        if threshold is not None and not (0.0 <= threshold <= 1.0):
            raise ValueError("sig_threshold must be in [0, 1]")

        device = ids.device
        ids_cpu = ids.detach().to("cpu")
        weights_cpu = weights.detach().to("cpu")
        sig_cpu = sig.detach().to("cpu")

        is_int8 = torch.zeros((num_tokens, top_k), dtype=torch.bool)
        reason_codes = torch.zeros((num_tokens, top_k), dtype=torch.int64)
        fp16_counts = torch.zeros(num_experts, dtype=torch.int64)
        int8_counts = torch.zeros(num_experts, dtype=torch.int64)
        low_confidence_counts = torch.zeros(num_experts, dtype=torch.int64)
        capacity_counts = torch.zeros(num_experts, dtype=torch.int64)
        low_significance_counts = torch.zeros(num_experts, dtype=torch.int64)

        for token_id in range(num_tokens):
            for k in range(top_k):
                expert_id = int(ids_cpu[token_id, k].item())
                weight = float(weights_cpu[token_id, k].item())

                if weight < tau:
                    is_int8[token_id, k] = True
                    reason_codes[token_id, k] = REASON_LOW_CONFIDENCE
                elif int(fp16_counts[expert_id]) >= capacity:
                    is_int8[token_id, k] = True
                    reason_codes[token_id, k] = REASON_CAPACITY
                    capacity_counts[expert_id] += 1
                elif threshold is not None and float(sig_cpu[expert_id].item()) < threshold:
                    is_int8[token_id, k] = True
                    reason_codes[token_id, k] = REASON_LOW_SIGNIFICANCE
                else:
                    reason_codes[token_id, k] = REASON_FP16
                    fp16_counts[expert_id] += 1

                if bool(is_int8[token_id, k]):
                    int8_counts[expert_id] += 1
                    reason = int(reason_codes[token_id, k].item())
                    if reason == REASON_LOW_CONFIDENCE:
                        low_confidence_counts[expert_id] += 1
                    elif reason == REASON_LOW_SIGNIFICANCE:
                        low_significance_counts[expert_id] += 1

        # Prefix-sum offsets for the two contiguous expert pools.
        fp16_offsets = torch.zeros(num_experts + 1, dtype=torch.int64)
        int8_offsets = torch.zeros(num_experts + 1, dtype=torch.int64)
        if num_experts > 0:
            fp16_offsets[1:] = torch.cumsum(fp16_counts, dim=0)
            int8_offsets[1:] = torch.cumsum(int8_counts, dim=0)

        fp16_cursor = fp16_offsets[:-1].clone()
        int8_cursor = int8_offsets[:-1].clone()
        dest_rows = torch.zeros((num_tokens, top_k), dtype=torch.int64)
        for token_id in range(num_tokens):
            for k in range(top_k):
                expert_id = int(ids_cpu[token_id, k].item())
                if bool(is_int8[token_id, k]):
                    dest_rows[token_id, k] = int8_cursor[expert_id]
                    int8_cursor[expert_id] += 1
                else:
                    dest_rows[token_id, k] = fp16_cursor[expert_id]
                    fp16_cursor[expert_id] += 1

        int8_total = int(int8_counts.sum().item())
        fp16_total = int(fp16_counts.sum().item())
        total_routes = int8_total + fp16_total
        schedule = RoutingSchedule(
            {
                "is_int8_mask": is_int8.to(device),
                "fp16_counts": fp16_counts.to(device),
                "int8_counts": int8_counts.to(device),
                "expert_offsets": torch.stack([fp16_offsets, int8_offsets], dim=0).to(device),
                "fp16_expert_offsets": fp16_offsets.to(device),
                "int8_expert_offsets": int8_offsets.to(device),
                "dest_row_indices": dest_rows.to(device),
                "dest_is_int8": is_int8.to(device),
                "reason_codes": reason_codes.to(device),
                "expert_capacity_limit": int(capacity),
                "gate_threshold_tau": float(tau),
                "sig_threshold": threshold,
                "int8_ratio": (int8_total / total_routes) if total_routes else 0.0,
                "fp16_total": fp16_total,
                "int8_total": int8_total,
                "low_confidence_counts": low_confidence_counts.to(device),
                "capacity_overflow_counts": capacity_counts.to(device),
                "low_significance_counts": low_significance_counts.to(device),
            }
        )
        return schedule
