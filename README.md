# DualMoE

A standalone single-GPU **C++17 / CUDA** systems study of runtime-switchable mixed-precision Mixture-of-Experts (MoE) inference targeting native NVIDIA Ampere FP16 and INT8 Tensor Cores (weight-and-activation INT8 quantization), inspired by *DynaMo: Runtime Switchable Quantization for MoE with Cross-Dataset Adaptation* (DATE 2026) and benchmarked on **NVIDIA A100-SXM4-80GB (`sm_80`)**.

![DualMoE System Architecture & Static Memory Arena](results/figures/fig0_system_architecture.png)

## Highlights (NVIDIA A100-SXM4-80GB, `sm_80`)

- **Three Primary Fused CUDA Operator Stages** (paired with fused FP16 SwiGLU and INT8 dequant-SwiGLU-requant kernels):
  - **K1 (`router_topk_kernel` + `router_scan_kernel`)**: Warp-shuffle top-$k$ softmax + deterministic on-chip Hillis-Steele expert prefix scan ($E \le 32$, 768 B shared memory) in **0.228 ms**.
  - **K2 (`fused_quant_permute_reg_cached`)**: Single-pass register-cached per-token symmetric INT8 quantization + 128-bit (`float4`/`int4`) dual-pool permutation — **-89.83% DRAM traffic** (`90.64 MB -> 9.22 MB` in Nsight Compute), **17.41×** vs. PyTorch Eager, **3.00×** vs. Triton (`0.0264 ms`).
  - **K3 (`fused_unpermute_dequant_vector`)**: Lock-free inverse gather into private FP32 registers (`float acc[8]`, zero `atomicAdd`), verified at **184 `sm_80` SASS instructions** — **1,146.59 GB/s** effective DRAM bandwidth (`56.31%` NCU memory throughput), **6.76×** vs. Eager, **2.58×** vs. Triton (`0.0334 ms`).
- **30-Slice 256-Byte-Aligned Static Memory Arena**: Single `cudaMalloc` partitioned into 30 named buffers (9 resident weight/scale slices, 12 FP16/INT8/INT32 activation workspaces, and 9 router metadata slices) — **0 B steady-state PyTorch allocator peak delta** with pre-allocated output.
- **8-Stream Fork-Join cuBLAS Tensor Core Dispatcher**: Dynamic round-robin dispatch across 8 non-blocking worker streams + 1 caller stream with row-major zero-copy `cublasGemmEx` (`CUBLAS_COMPUTE_32F` / `CUBLAS_COMPUTE_32I`).

## Performance Summary (A100-SXM4-80GB)

### Per-Stage Microbenchmarks (`N=512, E=8, k=2, H=I=4096`)

| Pipeline Stage | PyTorch Eager (ms) | Triton Fused (ms) | DualMoE CUDA (ms) | vs. Eager | vs. Triton |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Router + Prefix Scan* | 60.829 | — | **0.228** | —* | — |
| Quant + Permute | 0.460 | 0.079 | **0.0264** | **17.41×** | **3.00×** |
| Unpermute + Dequant | 0.226 | 0.086 | **0.0334** | **6.76×** | **2.58×** |
| **End-to-End MoE (post-routing)** | **15.532** | **11.739** | **0.924** | **16.80×** | **12.70×** |

*\*Python router times host policy on pre-computed top-$k$ (`perf_counter`); CUDA times GPU top-$k$ + policy + prefix scan (`cudaEvent`), so no direct ratio is reported. End-to-End MoE compares all backends on unified post-routing inputs.*

### Multi-Stream Dispatch, Scaling, and Validation Highlights

- **8-Stream cuBLAS GEMM (`N=512, E=8, H=I=4096`)**: Mixed-precision **0.316 ms** (**10.19×** vs. PyTorch `3.216 ms`, **1.19×** vs. single-stream C++ `0.375 ms`); all-INT8 **0.171 ms** (**17.23×** vs. PyTorch `2.953 ms`, **1.17×** vs. single-stream C++ `0.200 ms`).
- **Batch Scaling (`N=1024, H=1024, I=2816`)**: Switchable full `from_logits` pipeline reaches **1.099M tokens/s** (`0.932 ms`, **10.40×** vs. PyTorch Eager Mixed, **6.41×** vs. Triton Mixed); Static INT8 reaches **1.548M tokens/s** (`0.662 ms`).
- **Zipf Routing Skew (`s=2.0`, 73.24% hot expert)**: Capacity-guarded INT8 offloading reduces $p_{99}$ tail latency by **11.5%** vs. Static FP16 (`0.984 ms` vs. `1.112 ms`) while preserving cosine similarity **0.999704**.
- **Synthetic Domain-Shift Adaptation (Domain C, $\theta_{\mathrm{sig}}=0.20$)**: Target-domain batch significance updates restore cosine similarity to **0.999812** and cut relative $L_2$ error by **34.4%** (`0.029535 -> 0.019389`).
- **Pretrained-Model Validation (`results/extended_validation/`)**: Evaluated on a separate multi-layer harness for `OLMoE-1B-7B-0924` and `Qwen1.5-MoE-A2.7B` across WikiText-2, C4, and Python corpora, DualMoE's FP16 path matches HuggingFace FP16 within $\le 0.004$ and $\le 0.002$ PPL respectively; the accompanying step-by-step ablation confirms fused SwiGLU delivers the largest single step reduction (`5.28×`, `2.301 -> 0.436 ms`).

![Nsight Compute DRAM Traffic & Bandwidth](results/figures/fig2_ncu_dram_traffic_bandwidth.png)

![NVIDIA A100-SXM4-80GB Dual-Precision Roofline](results/figures/fig5_a100_roofline_trajectory.png)

## Quick Start & Testing

```bash
# Build the C++17 / CUDA extension (requires CUDA 12.x + PyTorch 2.x; installs as package `mini_dynamoe`)
pip install -e . --no-build-isolation
```

### Unit Tests (`tests/`)

| Test File | Environment | What It Verifies | Command |
| :--- | :--- | :--- | :--- |
| `tests/test_ref_moe.py` | CPU (no GPU needed) | PyTorch golden reference, three-tier FP16/INT8 policy, and golden bundle round-trip | `pytest -v tests/test_ref_moe.py` |
| `tests/test_triton_kernels.py` | CUDA GPU | OpenAI Triton fused quantization-permutation and unpermutation-dequantization parity | `pytest -v tests/test_triton_kernels.py` |
| `tests/test_cpp_runtime.py` | CUDA GPU | 30-slice 256B static memory arena, 8-stream cuBLAS dispatch, and end-to-end runtime parity | `pytest -v tests/test_cpp_runtime.py` |
| `tests/test_cuda_kernels.py` | CUDA GPU | Warp-shuffle top-$k$ router/scan, register-cached quant+permute, vectorized unpermute, 16B alignment fallback, and 0 B steady-state allocation | `pytest -v tests/test_cuda_kernels.py` |

Run the entire test suite on a CUDA GPU with `pytest -v tests/`.

### Benchmarks & Figure Generation (`scripts/`)

```bash
# Re-run the 4 core single-layer A100 benchmarks (scaling, Zipf skew, domain shift, Roofline)
python3 scripts/run_benchmarks.py

# Regenerate all paper figures from CSVs in results/ (CPU-only, no GPU required)
python3 scripts/plot_figures.py
```

## Repository Layout

```text
├── csrc/                        # CUDA kernels, 30-slice 256B static arena, 8-stream cuBLAS runtime, pybind11
├── python/mini_dynamoe/         # PyTorch golden reference, precision policy contract, Triton fused baseline
├── tests/                       # Core CPU/GPU unit tests + verification utilities (utils_verify.py)
├── scripts/                     # Standalone benchmark runner (run_benchmarks.py) and figure generator (plot_figures.py)
├── results/
│   ├── benchmarks/              # Core single-layer A100 CSVs (microbenchmarks, multi-stream, scaling, skew, shift, Roofline)
│   ├── profiling/               # Core single-layer A100 NCU metrics, NSYS stream timeline, and sm_80 SASS summary
│   ├── extended_validation/     # Separate extended-harness CSVs (OLMoE/Qwen1.5-MoE PPL & step-by-step ablation ladder)
│   └── figures/                 # Publication-ready SVG, PDF, and 300 DPI PNG figures
└── docs/                        # IEEE double-column technical report (PDF + LaTeX source)
```

## Technical Report

The IEEE double-column technical report (six pages of main text plus one page of references) is provided at [`docs/DualMoE_Technical_Report.pdf`](docs/DualMoE_Technical_Report.pdf) (LaTeX source: [`docs/DualMoE_Technical_Report.tex`](docs/DualMoE_Technical_Report.tex), compiled with `tectonic -X compile DualMoE_Technical_Report.tex`).
