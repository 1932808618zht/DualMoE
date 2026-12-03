#!/usr/bin/env python3
"""Build script for DualMoE.

On CUDA hosts this builds the optional C++/CUDA extension `mini_dynamoe._C`
targeting the active GPU compute capability (or `MINI_DYNAMOE_CUDA_ARCH`).
On macOS without nvcc it installs as a pure Python package.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent


def cuda_toolkit_available() -> bool:
    """Return True when nvcc is available to compile the CUDA extension."""
    force = os.environ.get("MINI_DYNAMOE_FORCE_CUDA", "").strip().lower()
    if force in {"0", "false", "no", "off"}:
        return False
    if force in {"1", "true", "yes", "on"}:
        return True

    if sys.platform == "darwin":
        return False
    if shutil.which("nvcc") is not None:
        return True
    cuda_home = os.environ.get("CUDA_HOME") or "/usr/local/cuda"
    return (Path(cuda_home) / "bin" / "nvcc").is_file()


def _normalize_arch(raw: str) -> str:
    cleaned = raw.strip().lower().replace("sm_", "").replace("compute_", "")
    if "." in cleaned:
        parts = cleaned.split(".", 1)
        cleaned = f"{parts[0]}{parts[1]}"
    if not re.fullmatch(r"\d{2,3}", cleaned):
        raise ValueError(f"Invalid MINI_DYNAMOE_CUDA_ARCH value: {raw!r}")
    return cleaned


def detect_cuda_arch() -> str:
    """Resolve target SM architecture from env override, torch, or nvidia-smi."""
    override = os.environ.get("MINI_DYNAMOE_CUDA_ARCH", "").strip()
    if override:
        return _normalize_arch(override)

    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"{major}{minor}"
    except Exception:
        pass

    if shutil.which("nvidia-smi") is not None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            first = out.strip().splitlines()[0].strip()
            if first:
                return _normalize_arch(first)
        except Exception:
            pass

    return "80"


def build_extensions():
    """Create the torch CUDAExtension, or [] for a pure-Python install."""
    if not cuda_toolkit_available():
        print(
            "[dualmoe] nvcc not found -> installing pure Python package "
            "(CUDA extension `_C` will be None)."
        )
        return [], {}

    try:
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    except ImportError as exc:  # pragma: no cover - CUDA host only
        raise RuntimeError(
            "CUDA build requested but PyTorch is not importable. "
            "Install torch first: pip install torch"
        ) from exc

    arch = detect_cuda_arch()
    print(f"[dualmoe] Building CUDA extension for sm_{arch}")

    nvcc_flags = [
        "-O3",
        "-lineinfo",
        "-std=c++17",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
    ]
    cxx_flags = ["-O3", "-std=c++17", "-fPIC"]

    extension = CUDAExtension(
        name="mini_dynamoe._C",
        sources=[
            "csrc/bindings.cpp",
            "csrc/kernels/smoke_kernel.cu",
            "csrc/kernels/fused_router_scan.cu",
            "csrc/kernels/fused_quant_permute.cu",
            "csrc/kernels/fused_unpermute_dequant.cu",
            "csrc/runtime/memory_pool.cu",
            "csrc/runtime/cublas_gemm.cu",
            "csrc/runtime/dynamo_runtime.cu",
        ],
        include_dirs=[str(ROOT / "csrc")],
        libraries=["cublas"],
        extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        define_macros=[
            ("TORCH_EXTENSION_NAME", "_C"),
            ("MINI_DYNAMOE_CUDA_ARCH", f'"{arch}"'),
        ],
    )
    return [extension], {"build_ext": BuildExtension}


ext_modules, cmdclass = build_extensions()

setup(
    name="mini-dynamoe",
    version="0.2.0",
    description=(
        "DualMoE: runtime-switchable FP16/INT8 MoE inference runtime "
        "(PyTorch reference + C++/CUDA/Triton kernels)."
    ),
    author="Haotian Zhang",
    python_requires=">=3.9",
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    include_package_data=True,
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    install_requires=["torch>=2.0"],
    extras_require={"test": ["pytest>=7.0"]},
    zip_safe=False,
)
