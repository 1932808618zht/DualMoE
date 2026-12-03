"""DualMoE package init.

The compiled CUDA extension `_C` is OPTIONAL. On a local Apple Silicon Mac
without nvcc, `import mini_dynamoe` must still work so that the pure-PyTorch
golden baseline and Dynamo policy can be developed/tested on CPU:

    try:
        from . import _C
    except ImportError:
        _C = None

The heavy PyTorch modules are imported lazily via __getattr__ so that importing
the package itself stays cheap and does not require torch at all.
"""
from __future__ import annotations

__version__ = "0.2.0"

# Preload torch when available so that libc10/libtorch shared libraries are in
# the process before the optional compiled extension `_C` is dlopen'ed. This
# makes a bare `import mini_dynamoe` work without requiring the caller to
# import torch first.
try:
    import torch as _torch  # noqa: F401
except ImportError:  # pure use without torch is still importable
    _torch = None

try:
    from . import _C  # type: ignore[attr-defined]
except ImportError:  # no CUDA extension on macOS / unbuilt source tree
    _C = None  # type: ignore[assignment]
finally:
    del _torch

HAS_CUDA_EXTENSION = _C is not None

_LAZY_ATTRIBUTES = {
    # ref_moe
    "RefMoELayer",
    "quantize_weights_per_channel",
    "quantize_activations_per_token",
    "w8a8_gemm_dequant_ref",
    # dynamo_policy
    "DynamoSwitchPolicy",
    "RoutingSchedule",
    "compute_expert_significance",
    "generate_synthetic_routing_logits",
    "synthesize_baseline_significance",
    "cluster_experts_by_significance",
}

_CPP_ATTRIBUTES = {
    "DualPrecisionExpertPool",
    "DynamoRuntime",
    "cublas_gemm_fp16_tc",
    "cublas_gemm_int8_tc",
}

__all__ = [
    "_C",
    "HAS_CUDA_EXTENSION",
    "__version__",
    "RefMoELayer",
    "DynamoSwitchPolicy",
    "RoutingSchedule",
    "quantize_weights_per_channel",
    "quantize_activations_per_token",
    "w8a8_gemm_dequant_ref",
    "compute_expert_significance",
    "generate_synthetic_routing_logits",
    "synthesize_baseline_significance",
    "cluster_experts_by_significance",
    "DualPrecisionExpertPool",
    "DynamoRuntime",
    "cublas_gemm_fp16_tc",
    "cublas_gemm_int8_tc",
]


def __getattr__(name: str):
    if name in _CPP_ATTRIBUTES:
        if _C is None:
            raise AttributeError(
                f"module {__name__!r} has no compiled CUDA extension for {name!r}"
            )
        return getattr(_C, name)
    if name in _LAZY_ATTRIBUTES:
        if name in {"RefMoELayer", "quantize_weights_per_channel",
                    "quantize_activations_per_token", "w8a8_gemm_dequant_ref"}:
            from . import ref_moe

            return getattr(ref_moe, name)
        from . import dynamo_policy

        return getattr(dynamo_policy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
