"""FP16 and pseudo-quantized W8A8 MoE golden baseline ().

This module is deliberately pure PyTorch so it runs on the local M1 Mac CPU and
on the NVIDIA A100-SXM4-80GB with identical semantics. It is the numerical reference for the
Triton (), cuBLAS () and hand-written CUDA () kernels.

Quantization contract
---------------------
Weights: per-output-channel symmetric INT8.
    weight_scale[e, n] = clamp(max_k |W[e, n, k]| / 127, min=1e-8)
    W_int8 = clamp(round(W / weight_scale), -128, 127)

Activations: per-token dynamic symmetric INT8.
    token_scale[m] = clamp(max_k |X[m, k]| / 127, min=1e-8)
    X_int8 = clamp(round(X / token_scale), -128, 127)

GEMM: exact INT32 accumulation followed by dual-factor dequantization:
    acc_int32 = X_int8 @ W_int8.T
    out_fp16  = (acc_int32 * token_scale[:, None] * weight_scale[None, :]).half()

`RefMoELayer` supports three modes:
    - "fp16"           : all routes use the FP16 expert MLP;
    - "static_int8"    : all routes use the W8A8 expert MLP;
    - "dynamo_switch"  : per-(token, k) routing mask decides FP16 vs W8A8.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "quantize_weights_per_channel",
    "quantize_activations_per_token",
    "w8a8_gemm_dequant_ref",
    "RefMoELayer",
]

_QUANT_EPS = 1e-8
_VALID_MODES = ("fp16", "static_int8", "dynamo_switch")


# -----------------------------------------------------------------------------
# Quantization primitives
# -----------------------------------------------------------------------------
def quantize_weights_per_channel(
    W_fp16: torch.Tensor,
    eps: float = _QUANT_EPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 weight quantization.

    Args:
        W_fp16: Expert weights with shape ``[E, N_out, K_in]`` (or a single
            expert ``[N_out, K_in]``). Both linear projections and gated-FFN
            weight tensors are supported.
        eps: Minimum scale to keep all-zero rows well defined.

    Returns:
        ``(W_int8, weight_scale)`` where ``W_int8`` is int8 with the same shape
        and ``weight_scale`` has shape ``[..., N_out]`` (float32).
    """
    if W_fp16.dim() not in (2, 3):
        raise ValueError(
            f"W_fp16 must be [E, N_out, K_in] or [N_out, K_in], got {tuple(W_fp16.shape)}"
        )
    W = W_fp16.detach().to(torch.float32)
    max_abs = W.abs().amax(dim=-1)                       # [..., N_out]
    weight_scale = torch.clamp(max_abs / 127.0, min=eps)
    W_int8 = torch.clamp(
        torch.round(W / weight_scale.unsqueeze(-1)), -128, 127
    ).to(torch.int8)
    return W_int8, weight_scale


def quantize_activations_per_token(
    X: torch.Tensor,
    eps: float = _QUANT_EPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token dynamic symmetric INT8 activation quantization.

    Args:
        X: Token matrix ``[M, K_in]``.
        eps: Minimum scale.

    Returns:
        ``(X_int8 [M, K_in], token_scale [M])``. ``token_scale`` is float32.
    """
    if X.dim() != 2:
        raise ValueError(f"X must be [M, K_in], got {tuple(X.shape)}")
    X_f32 = X.detach().to(torch.float32)
    max_abs = X_f32.abs().amax(dim=-1)                   # [M]
    token_scale = torch.clamp(max_abs / 127.0, min=eps)
    X_int8 = torch.clamp(
        torch.round(X_f32 / token_scale.unsqueeze(-1)), -128, 127
    ).to(torch.int8)
    return X_int8, token_scale


def _dequantize_weights_per_channel(
    W_int8: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct FP16 weights (useful for diagnostics/tests)."""
    return (W_int8.to(torch.float32) * weight_scale.unsqueeze(-1)).to(torch.float16)


def w8a8_gemm_dequant_ref(
    X_int8: torch.Tensor,
    token_scale: torch.Tensor,
    W_int8_e: torch.Tensor,
    weight_scale_e: torch.Tensor,
) -> torch.Tensor:
    """Reference W8A8 GEMM with exact INT32 accumulation and dequantization.

    Args:
        X_int8: ``[M, K_in]`` int8 activations.
        token_scale: ``[M]`` per-token activation scales.
        W_int8_e: ``[N_out, K_in]`` int8 weights of ONE expert.
        weight_scale_e: ``[N_out]`` per-channel weight scales.

    Returns:
        ``[M, N_out]`` FP16 output, matching an INT8 Tensor-Core GEMM followed
        by the two-factor dequantization epilogue.
    """
    if X_int8.dim() != 2 or W_int8_e.dim() != 2:
        raise ValueError("X_int8 must be [M, K] and W_int8_e must be [N_out, K]")
    if X_int8.shape[1] != W_int8_e.shape[1]:
        raise ValueError(
            f"K mismatch: X_int8 {tuple(X_int8.shape)} vs W_int8_e {tuple(W_int8_e.shape)}"
        )
    if token_scale.numel() != X_int8.shape[0]:
        raise ValueError("token_scale must have one value per activation row")
    if weight_scale_e.numel() != W_int8_e.shape[0]:
        raise ValueError("weight_scale_e must have one value per output channel")

    # Exact integer inner product. CPU uses int32 matmul; CUDA uses cuBLASLt
    # INT8 Tensor Cores via torch._int_mm (with an exact FP64 fallback for
    # shapes the int8 kernel does not accept).
    X_q = X_int8.to(torch.int8)
    W_q = W_int8_e.to(torch.int8)
    if X_q.device.type == "cuda":
        X_q = X_q.contiguous()
        W_t = W_q.t().contiguous()
        try:
            if X_q.shape[0] < 17:
                # _int_mm requires M > 16; zero-pad and slice back.
                padded = torch.zeros(
                    (17, X_q.shape[1]), dtype=torch.int8, device=X_q.device
                )
                padded[: X_q.shape[0]] = X_q
                acc_int32 = torch._int_mm(padded, W_t)[: X_q.shape[0]]
            else:
                acc_int32 = torch._int_mm(X_q, W_t)
        except (RuntimeError, AttributeError):
            acc_int32 = torch.matmul(
                X_q.to(torch.float64), W_q.to(torch.float64).t()
            ).to(torch.int32)
    else:
        acc_int32 = torch.matmul(
            X_q.to(torch.int32),
            W_q.to(torch.int32).t(),
        )
    scale = token_scale.to(torch.float32).unsqueeze(-1) * \
        weight_scale_e.to(torch.float32).unsqueeze(0)
    out = acc_int32.to(torch.float32) * scale
    return out.to(torch.float16)


# -----------------------------------------------------------------------------
# Reference MoE layer
# -----------------------------------------------------------------------------
class RefMoELayer(nn.Module):
    """Top-K gated MoE with FP16 / W8A8 / DynaMo switchable expert execution.

    Each expert is a gated FFN:
        h = SiLU(x @ W_gate[e].T) * (x @ W_up[e].T)
        y = h @ W_down[e].T

    The gating network is kept in FP32 (control plane). Expert weights are FP16
    parameters, matching the downstream CUDA runtime.
    """

    def __init__(
        self,
        d_model: int = 128,
        d_ff: int = 256,
        num_experts: int = 8,
        top_k: int = 2,
        mode: str = "fp16",
    ) -> None:
        super().__init__()
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if top_k < 1 or top_k > num_experts:
            raise ValueError("require 1 <= top_k <= num_experts")

        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.mode = mode

        self.gate = nn.Linear(self.d_model, self.num_experts, bias=False)
        self.w_gate = nn.Parameter(torch.empty(self.num_experts, self.d_ff, self.d_model))
        self.w_up = nn.Parameter(torch.empty(self.num_experts, self.d_ff, self.d_model))
        self.w_down = nn.Parameter(torch.empty(self.num_experts, self.d_model, self.d_ff))

        self._int8_cache: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None
        self.reset_parameters()

    # -- initialization -------------------------------------------------------
    def reset_parameters(self) -> None:
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.05)
        for weight in (self.w_gate, self.w_up, self.w_down):
            nn.init.normal_(weight, mean=0.0, std=0.02)
        self._int8_cache = None

    def _apply(self, fn, recurse: bool = True):
        # Device/dtype changes invalidate the cached int8 weights.
        self._int8_cache = None
        return super()._apply(fn, recurse)

    # -- routing (control plane) ---------------------------------------------
    @torch.no_grad()
    def route(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute softmax Top-K routing weights and expert ids.

        Returns a dict with ``logits [N,E]``, ``probs [N,E]``,
        ``topk_ids [N,K]`` and normalized ``topk_weights [N,K]``.
        """
        if x.dim() != 2 or x.shape[1] != self.d_model:
            raise ValueError(f"x must be [N, {self.d_model}], got {tuple(x.shape)}")
        logits = self.gate(x.to(torch.float32))
        probs = F.softmax(logits, dim=-1)
        topk_weights, topk_ids = torch.topk(probs, self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return {
            "logits": logits,
            "probs": probs,
            "topk_ids": topk_ids.to(torch.int64),
            "topk_weights": topk_weights.to(torch.float32),
        }

    # -- int8 weight cache ----------------------------------------------------
    def refresh_int8_cache(self) -> "RefMoELayer":
        """Quantize all expert weights once (per-channel symmetric INT8)."""
        cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for name in ("w_gate", "w_up", "w_down"):
            weight = getattr(self, name).detach().to(torch.float16)
            cache[name] = quantize_weights_per_channel(weight)
        self._int8_cache = cache
        return self

    def _ensure_int8_cache(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        if self._int8_cache is None:
            self.refresh_int8_cache()
        assert self._int8_cache is not None
        return self._int8_cache

    # -- expert execution -----------------------------------------------------
    def _expert_forward_fp16(self, x: torch.Tensor, expert_id: int) -> torch.Tensor:
        # Parameters are kept in FP32 for stable initialization; execution is
        # explicitly cast to FP16 to match the hardware data path.
        wg = self.w_gate[expert_id].to(torch.float16)
        wu = self.w_up[expert_id].to(torch.float16)
        wd = self.w_down[expert_id].to(torch.float16)
        hidden = F.silu(x @ wg.t()) * (x @ wu.t())
        return hidden @ wd.t()

    def _expert_forward_w8a8(self, x: torch.Tensor, expert_id: int) -> torch.Tensor:
        cache = self._ensure_int8_cache()
        wg_q, wg_s = cache["w_gate"]
        wu_q, wu_s = cache["w_up"]
        wd_q, wd_s = cache["w_down"]

        # Gate and Up share the same quantized activation (one per-token scale).
        x_q, x_s = quantize_activations_per_token(x)
        hidden_gate = w8a8_gemm_dequant_ref(x_q, x_s, wg_q[expert_id], wg_s[expert_id])
        hidden_up = w8a8_gemm_dequant_ref(x_q, x_s, wu_q[expert_id], wu_s[expert_id])
        hidden = (F.silu(hidden_gate.to(torch.float32)) *
                  hidden_up.to(torch.float32)).to(torch.float16)

        hidden_q, hidden_s = quantize_activations_per_token(hidden)
        return w8a8_gemm_dequant_ref(hidden_q, hidden_s, wd_q[expert_id], wd_s[expert_id])

    @torch.no_grad()
    def expert_activation_energies(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-token per-expert output L2 energy, shape ``[N, E]``.

        Used by :func:`mini_dynamoe.dynamo_policy.compute_expert_significance`
        to estimate expert activation magnitude on a calibration batch.
        """
        x_half = x.to(torch.float16)
        energies = []
        for expert_id in range(self.num_experts):
            output = self._expert_forward_fp16(x_half, expert_id).to(torch.float32)
            energies.append(output.norm(dim=-1))
        return torch.stack(energies, dim=-1)

    # -- public forward -------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        mode: Optional[str] = None,
        is_int8_mask: Optional[torch.Tensor] = None,
        routing: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Run the MoE layer.

        Args:
            x: ``[N, d_model]`` tokens (any float dtype; internals use FP16).
            mode: overrides ``self.mode`` for this call.
            is_int8_mask: ``[N, top_k]`` bool mask from ``DynamoSwitchPolicy``.
                Required for ``mode="dynamo_switch"``. A RoutingSchedule dict is
                also accepted.
            routing: optional precomputed ``route()`` output. Useful for
                synthetic/cross-dataset routing experiments.
        """
        if x.dim() != 2 or x.shape[1] != self.d_model:
            raise ValueError(f"x must be [N, {self.d_model}], got {tuple(x.shape)}")
        active_mode = self.mode if mode is None else mode
        if active_mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {active_mode!r}")

        routing = self.route(x) if routing is None else routing
        topk_ids = routing["topk_ids"].to(device=x.device, dtype=torch.int64)
        topk_weights = routing["topk_weights"].to(device=x.device, dtype=torch.float32)
        n = x.shape[0]
        if topk_ids.shape != (n, self.top_k) or topk_weights.shape != (n, self.top_k):
            raise ValueError(
                f"routing tensors must be [N, top_k] = [{n}, {self.top_k}]"
            )

        if active_mode == "fp16":
            mask = torch.zeros((n, self.top_k), dtype=torch.bool, device=x.device)
        elif active_mode == "static_int8":
            mask = torch.ones((n, self.top_k), dtype=torch.bool, device=x.device)
        else:
            if is_int8_mask is None:
                raise ValueError(
                    "dynamo_switch requires is_int8_mask from DynamoSwitchPolicy"
                )
            if isinstance(is_int8_mask, dict):
                is_int8_mask = is_int8_mask["is_int8_mask"]
            mask = is_int8_mask.to(dtype=torch.bool, device=x.device)
            if mask.shape != (n, self.top_k):
                raise ValueError(
                    f"is_int8_mask must be [{n}, {self.top_k}], got {tuple(mask.shape)}"
                )

        x_half = x.to(torch.float16)
        output = torch.zeros((n, self.d_model), dtype=torch.float32, device=x.device)

        # Group routes by (expert, precision) to avoid launching one GEMM per
        # token and to mirror the contiguous expert-pool schedule.
        for expert_id in range(self.num_experts):
            selected = (topk_ids == expert_id).nonzero(as_tuple=False)  # [R, 2]
            if selected.numel() == 0:
                continue
            token_index = selected[:, 0]
            k_index = selected[:, 1]
            route_is_int8 = mask[token_index, k_index]

            for use_int8 in (False, True):
                group = route_is_int8 == use_int8
                if not bool(group.any()):
                    continue
                rows = group.nonzero(as_tuple=False).squeeze(-1)
                tokens = token_index[rows]
                weights = topk_weights[tokens, k_index[rows]]
                expert_input = x_half[tokens]

                if use_int8:
                    expert_output = self._expert_forward_w8a8(expert_input, expert_id)
                else:
                    expert_output = self._expert_forward_fp16(expert_input, expert_id)

                output.index_add_(
                    0,
                    tokens,
                    expert_output.to(torch.float32) * weights.unsqueeze(-1),
                )

        return output.to(torch.float16)

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, d_ff={self.d_ff}, "
                f"num_experts={self.num_experts}, top_k={self.top_k}, mode={self.mode}")
