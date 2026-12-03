"""Triton fused kernels for DualMoE.

Two fused operators mirror the CUDA plan:

1. ``fused_quant_and_permute_triton``
   route gather + per-token dynamic symmetric INT8 quantization + scatter into
   two contiguous expert pools (FP16 and INT8), in one kernel launch.

2. ``fused_unpermute_and_dequant_triton``
   gather expert-pool outputs, INT32 dual-factor dequantization, Top-K gate
   weighting and per-token reduction, in one kernel launch (no atomics).

``triton_moe_forward`` composes these kernels with per-expert GEMMs to match
``RefMoELayer(mode="dynamo_switch")`` end to end.

The module is only imported on CUDA/Triton hosts; ``tests/test_triton_kernels.py``
skips cleanly on the local M1 Mac via ``pytest.importorskip("triton")``.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

import triton
import triton.language as tl

from .ref_moe import quantize_activations_per_token, w8a8_gemm_dequant_ref

__all__ = [
    "fused_quant_and_permute_triton",
    "fused_unpermute_and_dequant_triton",
    "triton_moe_forward",
]


# -----------------------------------------------------------------------------
# Kernel 1: fused gather + per-token quantize + scatter
# -----------------------------------------------------------------------------
_QUANT_CONFIGS = [
    triton.Config({"BLOCK_K": block}, num_warps=warps, num_stages=stages)
    for block in (256, 512, 1024)
    for warps in (4, 8)
    for stages in (2, 3, 4)
]


@triton.autotune(configs=_QUANT_CONFIGS, key=["K", "top_k"])
@triton.jit
def _fused_quant_and_permute_kernel(
    x_ptr,                 # *fp16 [N, K]
    dest_ptr,              # *i32  [N * top_k]
    mask_ptr,              # *u8   [N * top_k]
    fp16_pool_ptr,         # *fp16 [fp16_total, K]
    int8_pool_ptr,         # *i8   [int8_total, K]
    scales_ptr,            # *fp32 [int8_total]
    K: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    route = tl.program_id(0)
    token_id = route // top_k
    k_idx = route % top_k
    dest_row = tl.load(dest_ptr + route).to(tl.int32)
    use_int8 = tl.load(mask_ptr + route)

    offs = tl.arange(0, BLOCK_K)
    if use_int8:
        # Pass 1: online absmax over the full token row.
        max_abs = 0.0
        for block_start in range(0, K, BLOCK_K):
            cols = block_start + offs
            valid = cols < K
            values = tl.load(
                x_ptr + token_id * K + cols, mask=valid, other=0.0
            ).to(tl.float32)
            max_abs = tl.maximum(max_abs, tl.max(tl.abs(values), axis=0))

        scale = tl.maximum(max_abs / 127.0, 1e-8)
        tl.store(scales_ptr + dest_row, scale)

        # Pass 2: round-to-nearest-even, clamp, pack to int8. Use division
        # (not reciprocal multiplication) to match torch.round(x / scale).
        for block_start in range(0, K, BLOCK_K):
            cols = block_start + offs
            valid = cols < K
            values = tl.load(
                x_ptr + token_id * K + cols, mask=valid, other=0.0
            ).to(tl.float32)
            quantized = tl.extra.cuda.libdevice.rint(values / scale)
            quantized = tl.minimum(tl.maximum(quantized, -128.0), 127.0)
            tl.store(
                int8_pool_ptr + dest_row * K + cols,
                quantized.to(tl.int8),
                mask=valid,
            )
    else:
        # FP16 routes: pure vectorized gather/copy, no quantization.
        for block_start in range(0, K, BLOCK_K):
            cols = block_start + offs
            valid = cols < K
            values = tl.load(
                x_ptr + token_id * K + cols, mask=valid, other=0.0
            ).to(tl.float16)
            tl.store(fp16_pool_ptr + dest_row * K + cols, values, mask=valid)


def fused_quant_and_permute_triton(
    x: torch.Tensor,
    dest_row_indices: torch.Tensor,
    is_int8_mask: torch.Tensor,
    fp16_total: int,
    int8_total: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused route gather + per-token INT8 quantization + pool scatter.

    Args:
        x: ``[N, K]`` FP16 CUDA token matrix.
        dest_row_indices: ``[N, top_k]`` destination row in the precision pool.
        is_int8_mask: ``[N, top_k]`` bool/uint8 route precision flags.
        fp16_total: number of FP16 routes.
        int8_total: number of INT8 routes.

    Returns:
        ``(fp16_in_pool [fp16_total, K] fp16,
           int8_in_pool  [int8_total, K] int8,
           int8_token_scales [int8_total] fp32)``
    """
    if not x.is_cuda:
        raise ValueError("fused_quant_and_permute_triton requires CUDA tensors")
    if x.dim() != 2:
        raise ValueError(f"x must be [N, K], got {tuple(x.shape)}")
    if x.dtype != torch.float16:
        raise ValueError("x must be torch.float16")
    if dest_row_indices.shape != is_int8_mask.shape or dest_row_indices.dim() != 2:
        raise ValueError("dest_row_indices and is_int8_mask must both be [N, top_k]")

    n, k = x.shape
    top_k = dest_row_indices.shape[1]
    if n * top_k != dest_row_indices.numel():
        raise ValueError("invalid route matrix")

    x = x.contiguous()
    dest = dest_row_indices.to(torch.int32).reshape(-1).contiguous()
    mask = is_int8_mask.to(torch.uint8).reshape(-1).contiguous()
    fp16_total = int(fp16_total)
    int8_total = int(int8_total)

    fp16_pool = torch.empty((fp16_total, k), dtype=torch.float16, device=x.device)
    int8_pool = torch.empty((int8_total, k), dtype=torch.int8, device=x.device)
    scales = torch.empty((int8_total,), dtype=torch.float32, device=x.device)

    _fused_quant_and_permute_kernel[(n * top_k,)](
        x, dest, mask, fp16_pool, int8_pool, scales,
        K=k, top_k=top_k,
    )
    return fp16_pool, int8_pool, scales


# -----------------------------------------------------------------------------
# Kernel 2: fused gather + dual-factor dequant + Top-K gate reduction
# -----------------------------------------------------------------------------
_UNPERMUTE_CONFIGS = [
    triton.Config({"BLOCK_N": block}, num_warps=warps, num_stages=stages)
    for block in (256, 512, 1024)
    for warps in (4, 8)
    for stages in (2, 3, 4)
]


@triton.autotune(
    configs=_UNPERMUTE_CONFIGS,
    key=["N_out", "top_k"],
    warmup=50,
    rep=200,
)
@triton.jit
def _fused_unpermute_and_dequant_kernel(
    fp16_pool_ptr,         # *fp16 [fp16_total, N_out]
    int32_pool_ptr,        # *i32  [int8_total, N_out]
    token_scales_ptr,      # *fp32 [int8_total]
    weight_scales_ptr,     # *fp32 [E, N_out]
    topk_ids_ptr,          # *i32  [N, top_k]
    topk_weights_ptr,      # *fp32 [N, top_k]
    dest_ptr,              # *i32  [N, top_k]
    mask_ptr,              # *u8   [N, top_k]
    out_ptr,               # *fp16 [N, N_out]
    N_out: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token_id = tl.program_id(0)
    block_id = tl.program_id(1)
    offs = tl.arange(0, BLOCK_N)
    cols = block_id * BLOCK_N + offs
    valid = cols < N_out
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k_idx in range(0, top_k):
        route = token_id * top_k + k_idx
        dest_row = tl.load(dest_ptr + route).to(tl.int32)
        expert_id = tl.load(topk_ids_ptr + route).to(tl.int32)
        gate_weight = tl.load(topk_weights_ptr + route).to(tl.float32)
        use_int8 = tl.load(mask_ptr + route)

        if use_int8:
            raw_int32 = tl.load(
                int32_pool_ptr + dest_row * N_out + cols,
                mask=valid,
                other=0,
            ).to(tl.float32)
            token_scale = tl.load(token_scales_ptr + dest_row).to(tl.float32)
            weight_scale = tl.load(
                weight_scales_ptr + expert_id * N_out + cols,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            # Match the reference epilogue: dequantized value is rounded to
            # FP16 before the gate-weighted accumulation.
            value = (raw_int32 * token_scale * weight_scale).to(tl.float16)
            value = value.to(tl.float32)
        else:
            value = tl.load(
                fp16_pool_ptr + dest_row * N_out + cols,
                mask=valid,
                other=0.0,
            ).to(tl.float32)

        acc += value * gate_weight

    tl.store(
        out_ptr + token_id * N_out + cols,
        acc.to(tl.float16),
        mask=valid,
    )


def fused_unpermute_and_dequant_triton(
    fp16_out_pool: torch.Tensor,
    int32_out_pool: torch.Tensor,
    int8_token_scales: torch.Tensor,
    weight_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    dest_row_indices: torch.Tensor,
    is_int8_mask: torch.Tensor,
) -> torch.Tensor:
    """Fused gather + dual-factor dequant + Top-K weighted reduction.

    Args:
        fp16_out_pool: ``[fp16_total, N_out]`` FP16 expert outputs.
        int32_out_pool: ``[int8_total, N_out]`` raw INT32 GEMM outputs.
        int8_token_scales: ``[int8_total]`` activation scales.
        weight_scales: ``[E, N_out]`` per-channel weight scales.
        topk_ids: ``[N, top_k]`` expert ids.
        topk_weights: ``[N, top_k]`` normalized gate weights.
        dest_row_indices: ``[N, top_k]`` destination rows in the pools.
        is_int8_mask: ``[N, top_k]`` route precision flags.

    Returns:
        ``[N, N_out]`` FP16 output.
    """
    if not fp16_out_pool.is_cuda:
        raise ValueError("fused_unpermute_and_dequant_triton requires CUDA")
    if topk_ids.dim() != 2:
        raise ValueError("topk_ids must be [N, top_k]")
    n, top_k = topk_ids.shape
    n_out = weight_scales.shape[1]
    if fp16_out_pool.shape[1] != n_out or int32_out_pool.shape[1] != n_out:
        raise ValueError("pool N_out mismatch")
    if dest_row_indices.shape != (n, top_k) or is_int8_mask.shape != (n, top_k):
        raise ValueError("routing metadata shape mismatch")

    out = torch.empty((n, n_out), dtype=torch.float16, device=fp16_out_pool.device)
    grid = lambda meta: (n, triton.cdiv(n_out, meta["BLOCK_N"]))
    _fused_unpermute_and_dequant_kernel[grid](
        fp16_out_pool.contiguous(),
        int32_out_pool.contiguous(),
        int8_token_scales.to(torch.float32).contiguous(),
        weight_scales.to(torch.float32).contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        dest_row_indices.to(torch.int32).reshape(-1).contiguous(),
        is_int8_mask.to(torch.uint8).reshape(-1).contiguous(),
        out,
        N_out=n_out,
        top_k=top_k,
    )
    return out


# -----------------------------------------------------------------------------
# End-to-end Triton MoE forward (gated FFN, mixed precision)
# -----------------------------------------------------------------------------
def _int8_gemm_int32(x_int8: torch.Tensor, weight_int8: torch.Tensor) -> torch.Tensor:
    """Exact INT8 -> INT32 GEMM for one expert (M x K) @ (K x N_out)."""
    x_q = x_int8.to(torch.int8).contiguous()
    w_q = weight_int8.to(torch.int8)
    w_t = w_q.t().contiguous()
    m = x_q.shape[0]
    try:
        if m < 17:
            padded = torch.zeros((17, x_q.shape[1]), dtype=torch.int8, device=x_q.device)
            padded[:m] = x_q
            return torch._int_mm(padded, w_t)[:m]
        return torch._int_mm(x_q, w_t)
    except (RuntimeError, AttributeError):
        return torch.matmul(
            x_q.to(torch.float64), w_q.to(torch.float64).t()
        ).to(torch.int32)


@torch.no_grad()
def triton_moe_forward(
    layer,
    x: torch.Tensor,
    schedule,
    routing: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """Mixed-precision gated-FFN MoE using the two fused Triton kernels.

    This mirrors ``RefMoELayer.forward(mode="dynamo_switch")``:
      quant/permute -> per-expert Gate/Up -> per-expert Down -> unpermute/dequant.

    Args:
        layer: ``RefMoELayer`` on CUDA with FP16 expert weights / INT8 cache.
        x: ``[N, d_model]`` FP16 tokens.
        schedule: ``RoutingSchedule`` from ``DynamoSwitchPolicy``.
        routing: optional ``layer.route(x)`` output.

    Returns:
        ``[N, d_model]`` FP16 output.
    """
    if not x.is_cuda:
        raise ValueError("triton_moe_forward requires CUDA")
    if x.dtype != torch.float16:
        x = x.to(torch.float16)
    routing = layer.route(x) if routing is None else routing
    topk_ids = routing["topk_ids"].to(device=x.device, dtype=torch.int64)
    topk_weights = routing["topk_weights"].to(device=x.device, dtype=torch.float32)

    mask = schedule["is_int8_mask"].to(device=x.device, dtype=torch.bool)
    dest = schedule["dest_row_indices"].to(device=x.device, dtype=torch.int64)
    fp16_total = int(schedule["fp16_total"])
    int8_total = int(schedule["int8_total"])
    fp16_offsets = schedule["fp16_expert_offsets"].to("cpu")
    int8_offsets = schedule["int8_expert_offsets"].to("cpu")

    fp16_in, int8_in, token_scales = fused_quant_and_permute_triton(
        x, dest, mask, fp16_total, int8_total
    )

    cache = layer._ensure_int8_cache()
    wg_i8, wg_s = cache["w_gate"]
    wu_i8, wu_s = cache["w_up"]
    wd_i8, wd_s = cache["w_down"]

    d_ff = layer.d_ff
    d_model = layer.d_model
    fp16_hidden = torch.empty(
        (fp16_total, d_ff), dtype=torch.float16, device=x.device
    )
    int8_hidden_q = torch.empty(
        (int8_total, d_ff), dtype=torch.int8, device=x.device
    )
    int8_hidden_scales = torch.empty(
        (int8_total,), dtype=torch.float32, device=x.device
    )

    for expert_id in range(layer.num_experts):
        fp_lo = int(fp16_offsets[expert_id].item())
        fp_hi = int(fp16_offsets[expert_id + 1].item())
        i8_lo = int(int8_offsets[expert_id].item())
        i8_hi = int(int8_offsets[expert_id + 1].item())

        if fp_hi > fp_lo:
            expert_input = fp16_in[fp_lo:fp_hi]
            wg = layer.w_gate[expert_id].to(torch.float16)
            wu = layer.w_up[expert_id].to(torch.float16)
            hidden = F.silu(expert_input @ wg.t()) * (expert_input @ wu.t())
            fp16_hidden[fp_lo:fp_hi] = hidden

        if i8_hi > i8_lo:
            expert_input_q = int8_in[i8_lo:i8_hi]
            expert_scales = token_scales[i8_lo:i8_hi]
            hidden_gate = w8a8_gemm_dequant_ref(
                expert_input_q, expert_scales, wg_i8[expert_id], wg_s[expert_id]
            )
            hidden_up = w8a8_gemm_dequant_ref(
                expert_input_q, expert_scales, wu_i8[expert_id], wu_s[expert_id]
            )
            hidden = (
                F.silu(hidden_gate.to(torch.float32)) * hidden_up.to(torch.float32)
            ).to(torch.float16)
            hidden_q, hidden_scale = quantize_activations_per_token(hidden)
            int8_hidden_q[i8_lo:i8_hi] = hidden_q
            int8_hidden_scales[i8_lo:i8_hi] = hidden_scale

    fp16_out_pool = torch.empty(
        (fp16_total, d_model), dtype=torch.float16, device=x.device
    )
    int32_out_pool = torch.empty(
        (int8_total, d_model), dtype=torch.int32, device=x.device
    )

    for expert_id in range(layer.num_experts):
        fp_lo = int(fp16_offsets[expert_id].item())
        fp_hi = int(fp16_offsets[expert_id + 1].item())
        i8_lo = int(int8_offsets[expert_id].item())
        i8_hi = int(int8_offsets[expert_id + 1].item())

        if fp_hi > fp_lo:
            wd = layer.w_down[expert_id].to(torch.float16)
            fp16_out_pool[fp_lo:fp_hi] = fp16_hidden[fp_lo:fp_hi] @ wd.t()

        if i8_hi > i8_lo:
            int32_out_pool[i8_lo:i8_hi] = _int8_gemm_int32(
                int8_hidden_q[i8_lo:i8_hi], wd_i8[expert_id]
            )

    return fused_unpermute_and_dequant_triton(
        fp16_out_pool,
        int32_out_pool,
        int8_hidden_scales,
        wd_s,
        topk_ids,
        topk_weights,
        dest,
        mask,
    )
