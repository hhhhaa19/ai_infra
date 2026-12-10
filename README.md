# ai_infra — hand-written CUDA kernels carried into real inference paths

[中文版 README](README.zh-CN.md) · [Notes site](https://hhhhaa19.github.io/ai_infra/)

A hand-written **RMSNorm CUDA kernel** taken all the way into a real inference path:
**kernel → PyTorch custom op (eager and `torch.compile`) → LLaMA-style decoder layer → ONNX → TensorRT plugin**,
with every step benchmarked against the baseline it replaces (PyTorch eager, CUB, Inductor/Triton, TensorRT's own layers).
Alongside it: a **hand-written SGEMM** optimized step by step toward cuBLAS (plus an FP16 Tensor Core WMMA version),
other operators (FlashAttention-style attention, softmax, scan, transpose, conv), and **on-device deployment of the ACT
robot policy and SmolVLA** on a Jetson AGX Orin with TensorRT.

## Results

All numbers below are measured and come from the notes in [`site/`](site/) (published at
https://hhhhaa19.github.io/ai_infra/); each step there records what changed, why, and how it was timed.
Times on different GPUs are not comparable with each other.

| Work | Hardware | Result |
|---|---|---|
| RMSNorm kernel as a PyTorch op | Orin | 4096 × 8192 FP32: 1396 μs vs 5666 μs eager → **4.1× faster**, ~192 GB/s = **~94% of peak bandwidth** (204.8 GB/s) |
| RMSNorm in a decoder layer (eager) | Orin | decode b1 1436 → 1290 μs (**−10%**, from fewer kernel launches); prefill −1.5% |
| Fused add + RMSNorm under `torch.compile` | A100 | Plain custom op blocked Inductor's fusion (slower than compile alone). Fused add+RMSNorm + row-count dispatch + float4: whole-layer decode b1 GPU kernel time **278.0 vs Inductor 276.4 μs**; with CUDA Graph 212.4 vs 211.2 μs (+0.6%), b8 even |
| RMSNorm as a TensorRT plugin | Orin | Same kernel as an ONNX custom node; error ~1e-6; decode b1 1.33 ms vs 1.32 ms for TensorRT's own engine (parity) |
| SGEMM (FP32), 4096³ | Orin | naive **408 → 2895 GFLOPS** (shared tiling → 8×8 register tiling → bank-conflict-free layout → float4 + padding → double buffering) = **85% of cuBLAS** (3415) |
| FP16 Tensor Core GEMM (WMMA), 4096³ | A100 | 17.6 → 66.6 TFLOPS with shared-memory tiling (cuBLAS GemmEx 237.1, i.e. 28%) |
| FlashAttention-style attention, N=1024 d=64 | Orin | naive 7.25 → **1.84 ms** (2.34 TFLOPS, ~44% of FP32 peak) via tiling + online softmax, register tiling, float4, double buffering |
| ACT policy (LeRobot, ALOHA) on TensorRT | Orin | FP32 **17.0 ms → FP16 5.56 ms → 3.70 ms** with CUDA Graph; FP16 rel L2 error ≤ 1.1e-3 |

## Hardware

- **Jetson AGX Orin** (sm_87, JetPack 5.1.2, CUDA 11.4, TensorRT 8.5, torch 2.1): main development and all on-device benchmarks, clocks locked with `jetson_clocks`.
- **A100** (sm_80) on an HPC cluster via **Slurm**: `torch.compile` / Inductor comparisons and Tensor Core GEMM.

## Repository map

```
src/
  rmsnorm/          ★ main line: RMSNorm
    kernels.cu        all kernel variants (strided loop, register-resident, warp-per-row, float4, fused add+RMSNorm)
    launch.cuh        variant selection + launch (CUDA only; shared by the PyTorch op and the TensorRT plugin)
    cuda_bench/       standalone CUDA benchmarks, CUB comparison, Nsight Compute driver
    torch/            PyTorch extension: torch.ops.ai_infra.rms_norm / fused_add_rms_norm (CUDA + Meta impls), tests, benches
    tensorrt/         TensorRT plugin that runs the ONNX RmsNorm node
  llama/            LLaMA-style decoder layer: eager / ours / fused, torch.compile, CUDA Graph, ONNX export, TensorRT check
  gemm/             SGEMM versions + FP16 WMMA, bench vs cuBLAS
  attention/        naive → FlashAttention-style v1–v4
  softmax/ scan/ transpose/ conv/ reduction/   other hand-written operators with benches
  act/              ACT policy: ONNX export, TensorRT accuracy check
  vla/              SmolVLA: ONNX export of vision / prefix / denoise, C++ TensorRT runtime (vla_infer.cu)
  tensorrt_intro/   first ResNet → ONNX → TensorRT exercise (C++ engine build and inference)
  basics/           early exercises
scripts/            Orin environment setup, Quest environment, trtexec engine builds
site/               the notes website (GitHub Pages)
```

## Build and run

On Orin, from the repo root:

```bash
export PATH=/usr/local/cuda/bin:$PATH
sudo jetson_clocks                     # lock clocks before timing

# CMake targets: gemm_bench, rmsnorm_* benches, rmsnorm_trt_plugin, vla_infer, TensorRT intro programs
cmake -S . -B build-orin -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release
cmake --build build-orin -j6
build-orin/gemm_bench                  # correctness vs CPU/cuBLAS, then 1024/2048/4096 timings

# single-file operator benches
nvcc -O3 -std=c++17 -arch=sm_87 -o build-orin/attention_bench src/attention/attention_bench.cu

# PyTorch op tests (first run compiles the extension)
python src/rmsnorm/torch/test.py
python src/llama/check_fused_layer.py

# decoder layer → ONNX → TensorRT with the RMSNorm plugin
python src/llama/export_onnx.py ours
scripts/build_trt_engines.sh ours
TRT_PLUGINS=build-orin/librmsnorm_trt_plugin.so python src/llama/trt_check.py build-onnx/layer_ours/ours
```

For an A100, use `-DCMAKE_CUDA_ARCHITECTURES=80` / `-arch=sm_80`. Timing method throughout: warm up, wrap N calls in
CUDA events, divide by N, take the median of several rounds. See [README.zh-CN.md](README.zh-CN.md) for the full command list.

## Notes

https://hhhhaa19.github.io/ai_infra/ — per operator and deployment step: where the bottleneck is, how it was found
(Nsight Compute / Nsight Systems / profiler), what changed, and how much faster it got (notes are in Chinese).
