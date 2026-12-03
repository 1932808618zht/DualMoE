"""Numerical verification helpers and Golden-tensor I/O ()."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Union

import torch

__all__ = [
    "compute_metrics",
    "save_golden",
    "load_golden",
    "GOLDEN_FORMAT_VERSION",
]

GOLDEN_FORMAT_VERSION = 1


def _as_float64(tensor: Union[torch.Tensor, Any], name: str) -> torch.Tensor:
    value = tensor if isinstance(tensor, torch.Tensor) else torch.as_tensor(tensor)
    return value.detach().to(torch.float64).cpu()


def compute_metrics(
    out_test: torch.Tensor,
    out_ref: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compare a candidate output against the FP16 golden reference.

    Returns:
        ``cosine_sim``, ``max_abs_error``, ``mean_abs_error`` and
        ``rel_l2_error`` as Python floats.
    """
    test = _as_float64(out_test, "out_test")
    ref = _as_float64(out_ref, "out_ref")
    if test.shape != ref.shape:
        raise ValueError(f"shape mismatch: {tuple(test.shape)} vs {tuple(ref.shape)}")

    test_flat = test.reshape(-1)
    ref_flat = ref.reshape(-1)
    diff = test_flat - ref_flat

    dot = torch.dot(test_flat, ref_flat)
    test_norm = torch.linalg.vector_norm(test_flat)
    ref_norm = torch.linalg.vector_norm(ref_flat)
    denom = (test_norm * ref_norm).clamp_min(eps)
    if float(test_norm) <= eps and float(ref_norm) <= eps:
        cosine = 1.0
    else:
        cosine = float((dot / denom).clamp(-1.0, 1.0).item())

    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.abs().mean().item()) if diff.numel() else 0.0
    rel_l2 = float((torch.linalg.vector_norm(diff) / ref_norm.clamp_min(eps)).item())

    return {
        "cosine_sim": cosine,
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "rel_l2_error": rel_l2,
    }


def save_golden(
    path: Union[str, Path],
    tensors: Mapping[str, torch.Tensor],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Export Golden tensors to a single ``.pt`` bundle.

    The payload is ``{"format_version", "metadata", "tensors"}`` so future
    stages can reject incompatible Golden files instead of silently comparing
    apples to oranges.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(tensors, Mapping) or not tensors:
        raise ValueError("tensors must be a non-empty mapping name -> tensor")

    payload: Dict[str, Any] = {
        "format_version": GOLDEN_FORMAT_VERSION,
        "metadata": dict(metadata or {}),
        "tensors": {
            str(name): value.detach().to("cpu").contiguous()
            if isinstance(value, torch.Tensor)
            else value
            for name, value in tensors.items()
        },
    }
    torch.save(payload, destination)
    return destination


def load_golden(
    path: Union[str, Path],
    with_metadata: bool = False,
) -> Union[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load a Golden bundle created by :func:`save_golden`."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, MutableMapping) or "tensors" not in payload:
        raise ValueError(f"{path} is not a DualMoE Golden bundle")
    version = payload.get("format_version")
    if version != GOLDEN_FORMAT_VERSION:
        raise ValueError(
            f"unsupported Golden format version {version!r}; "
            f"expected {GOLDEN_FORMAT_VERSION}"
        )
    if with_metadata:
        return payload
    return payload["tensors"]
