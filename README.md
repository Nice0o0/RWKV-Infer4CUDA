<div align="center">
  <h1>RWKV-Infer4CUDA</h1>
  <p><strong>High-Performance Pure-CUDA Inference Engine &amp; OpenAI-Compatible Server for RWKV-7</strong></p>

  ![CI](https://img.shields.io/badge/CI-passing-2EA44F?logo=githubactions&logoColor=white)
  ![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
  ![CUDA](https://img.shields.io/badge/CUDA-12.x%20%C2%B7%2013.x-76B900?logo=nvidia&logoColor=white)
  ![SM](https://img.shields.io/badge/SM-75%20%C2%B7%2080%20%C2%B7%2086%20%C2%B7%2089%20%C2%B7%2090%20%C2%B7%20100%20%C2%B7%20120-76B900?logo=nvidia&logoColor=white)
  [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
</div>

[中文说明](README_zh.md)

**RWKV-Infer4CUDA** is a lightweight, standalone CUDA inference engine and OpenAI-compatible serving stack built specifically for **RWKV-7** on NVIDIA GPUs (Turing `sm_75` through Blackwell `sm_120`, with Ampere `sm_80+` Tensor Core fast paths). It delivers FP16 / W8A16 / SB6 (4–6 bit) quantized CUDA kernels, a reusable C++ library (`rwkv::backend`), a streaming CLI, and a Drogon-based HTTP server featuring continuous batching, VRAM/RAM prefix caching, SQLite session state persistence, and hot-swappable MiSS/NoRA inference adapters.

---

## Quick Start

### Option A: Download Pre-built Release (Recommended, No Build Required)

Grab the latest Windows or Linux x64 archive from **[GitHub Releases](https://github.com/Nice0o0/RWKV-Infer4CUDA/releases)** — each package bundles `rwkv_infer_server`, `rwkv_cli`, `rwkv_quantize`, the RWKV World vocab (`rwkv_vocab_v20230424.txt`), and all required CUDA / runtime shared libraries (`sm_75`–`sm_120`, RTX 20 / 30 / 40 / 50 / A100 / H100 / B200). Unzip and run directly:

**Windows (PowerShell):**

```powershell
$env:RWKV_CUDA_GRAPH = "1"
.\rwkv_infer_server.exe `
  --model-path C:\path\to\rwkv7-g1m-2.9b.pth `
  --vocab-path .\rwkv_vocab_v20230424.txt `
  --host 127.0.0.1 --port 8000
```

**Linux (Bash):**

```bash
RWKV_CUDA_GRAPH=1 ./rwkv_infer_server \
  --model-path /path/to/rwkv7-g1m-2.9b.pth \
  --vocab-path ./rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 --port 8000
```

### Option B: Build from Source

- **Toolchain**: CMake >= 3.24, C++17 compiler (MSVC 2022 / GCC / Clang), CUDA Toolkit >= 12.x (`sm_75+`, `sm_80+` recommended for Tensor Core fast paths)
- **Libraries**: `sqlite3`, `jsoncpp`, `openssl`, `zlib`, and optional `drogon` (for the OpenAI HTTP server; automatically resolved via `vcpkg.json` on Windows)

**Windows (Visual Studio 2022 + vcpkg):**

```powershell
# Replace 120 with your GPU arch: RTX 20=75, RTX 30=86, RTX 40=89, RTX 50=120, A100=80, H100=90 (or "75;80;86;89;90;100;120")
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE=G:/vcpkg/scripts/buildsystems/vcpkg.cmake `
  -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build build --config Release --parallel
```

**Linux (Ninja / Make):**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="native"
cmake --build build -j
```

### Offline W8A16 Quantization (Optional)

```powershell
.\rwkv_quantize.exe model.pth model_w8.rwkvq
```

### Launch OpenAI-Compatible HTTP Server

```powershell
$env:RWKV_CUDA_GRAPH = "1"
.\build\Release\rwkv_infer_server.exe `
  --model-path path\to\model_w8.rwkvq `
  --vocab-path assets\rwkv_vocab_v20230424.txt `
  --host 127.0.0.1 --port 8000 `
  --decode-batch-size 64 --chunk-size 128
```

Call via the standard OpenAI API:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "Explain RWKV-7 in one sentence."}],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

See [docs/http-api.md](docs/http-api.md) for the full HTTP API specification.

### 4. Streaming CLI, Benchmarks & Tests

```powershell
# Streaming one-shot CLI (omit --prompt for interactive multi-turn chat)
.\build\Release\rwkv_cli.exe `
  --model path\to\model_w8.rwkvq `
  --vocab assets\rwkv_vocab_v20230424.txt `
  --prompt "Hello, introduce yourself briefly." --max-tokens 128

# End-to-end Decode / Prefill benchmark
$env:RWKV_CUDA_GRAPH = "1"
.\build\Release\rwkv_model_bench.exe path\to\model_w8.rwkvq --batches 1,8,32,64 --prefill-tokens 128,512

# Run all 19 unit tests
ctest --test-dir build -C Release --output-on-failure
```

---

## Benchmarks & Performance Gains

Measured head-to-head against upstream **rwkv_lightning_cuda v1.8.16** on **NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB GDDR7, `sm_120`)** using identical HTTP batch serving settings (`RWKV_CUDA_GRAPH=1`, prefix cache off, `max_tokens=64`, `/v1/batch/completions`):

- **Up to +54.9% E2E throughput (+65.4% pure decode)** on **RWKV-7 2.9B W8A16** (`bsz=32`: `2,932.9` vs `1,893.4 tok/s` E2E; `3,513.1` vs `2,123.5 tok/s` decode; `bsz=1` latency **-23.9%**; `bsz=128` reaches **3,801.3 tok/s** E2E / **4,503.2 tok/s** decode).
- **Up to +36.7% E2E throughput (+42.8% pure decode)** on **RWKV-7 7.2B W8A16** (`bsz=32`: `1,384.6` vs `1,013.1 tok/s`; 12 GB peak at `bsz=60` reaches **1,666.0 tok/s** E2E / **2,025.8 tok/s** decode).
- **+6.1% to +33.1% E2E throughput** across all batch sizes on **RWKV-7 2.9B BF16/FP16** (`bsz=128` reaches **4,078.0 tok/s** E2E / **4,860.8 tok/s** decode; `bsz=1` streaming TTFT drops **-41.5%**).

These speedups come directly from Nsight Compute–guided CUDA kernel optimizations—including a single-kernel persistent-state **Chunkwise DPLR Tensor Core WKV-7** prefill engine (`C=16`, midpoint-centered TF32 `mma.m16n8k8` + FP16 `ldmatrix`/`mma.m16n8k16`, up to **2.17× faster** than scalar WKV with 3× lower FP64 error), zero-bank-conflict W8A16 SMEM swizzling, a dedicated `bm32_bn128` MMA tile eliminating 50% wasted compute at `M=32`, 256-thread 3-stage `bm128` prefill MMA, 16B vectorized WKV-7 decode state staging, 95.5%-occupancy `uint4` FP16 GEMV, and single-pass register-cached `LayerNorm + TokenShift`.

![Throughput comparison 2.9B W8A16](assets/throughput_2p9b_w8a16.png)
![E2E latency comparison 2.9B W8A16](assets/latency_2p9b_w8a16.png)
![Throughput comparison 7.2B W8A16](assets/throughput_7p2b_w8a16.png)

### Key Operating Points (RWKV-Infer4CUDA / rwkv_lightning_cuda v1.8.16)

| Model / Precision | Batch | E2E Latency (s) ↓ | E2E Throughput (tok/s) ↑ | Pure Decode (tok/s) ↑ | E2E Gain ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **2.9B W8A16** | 1 | **0.333** / 0.437 | **192.5** / 146.5 | **201.7** / 152.1 | **+31.4%** |
| **2.9B W8A16** | 8 | **0.513** / 0.794 | **997.2** / 644.6 | **1,098.4** / 687.0 | **+54.7%** |
| **2.9B W8A16** | 32 | **0.698** / 1.082 | **2,932.9** / 1,893.4 | **3,513.1** / 2,123.5 | **+54.9%** |
| **2.9B W8A16** | 128 | **2.155** / 2.368 | **3,801.3** / 3,459.2 | **4,503.2** / 4,086.1 | **+9.9%** |
| **7.2B W8A16** | 1 | **0.669** / 0.762 | **95.7** / 84.0 | **98.9** / 86.5 | **+13.9%** |
| **7.2B W8A16** | 32 | **1.479** / 2.022 | **1,384.6** / 1,013.1 | **1,644.0** / 1,151.5 | **+36.7%** |
| **7.2B W8A16** | 60 | **2.305** / 2.634 | **1,666.0** / 1,457.8 | **2,025.8** / 1,742.0 | **+14.3%** |
| **2.9B FP16** | 8 | **0.717** / 0.954 | **713.9** / 536.5 | **749.9** / 557.4 | **+33.1%** |
| **2.9B FP16** | 128 | **2.009** / 2.131 | **4,078.0** / 3,844.2 | **4,860.8** / 4,530.0 | **+6.1%** |

Full per-batch tables, TTFT charts, test conditions, and raw JSON: **[docs/benchmark.md](docs/benchmark.md)** · [docs/benchmark_rtx5070ti.json](docs/benchmark_rtx5070ti.json).

---

## Core CUDA Kernel Optimizations & Features

- **W8A16 Tensor Core GEMM & GEMV** ([quant/kernels/w8a16.cu](quant/kernels/w8a16.cu))
  - 4-warp cross-tile register-pipelined `64×64×32` Prefill MMA kernel (`4` stages, `4` CTAs/SM, L2 Group-M swizzle + fast `w8_dequant_raw`) and dedicated `bm32_bn128` Decode kernel;
  - 16B Zero-Bank-Conflict SMEM Swizzle for Raw-KN layout + IEEE-754 bit-trick INT8→FP16 dequantization;
  - Lock-free W8A16 tuning cache & `split_k=1` fast path.
- **WKV-7 Kernels** ([cuda/modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.cu](cuda/modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.cu))
  - **Chunkwise DPLR Tensor Core Prefill** (`wkv_fp16_chunk_dplr_kernel`, `T >= 16` on `sm_80+` with SM-occupancy & chunk-fill auto-routing): single-kernel persistent-state 4-warp column-partitioned design (`45 KiB` static SMEM, `0` local stack, zero extra HBM workspace, 100% CUDA Graph safe); uses midpoint-centered TF32 `mma.m16n8k8` + 4-step nilpotent doubling for `(I-M)^{-1}` + FP16 `ldmatrix`/`mma.m16n8k16`, achieving **33.3% Tensor Core active** and **1.47×–2.17×** raw kernel speedup over scalar `seq_v2` (**3× lower error** vs CPU FP64);
  - `wkv_fp16_seq_v2` (short `T < 16` / `< sm_80` fallback) overlaps double-buffered `v_ptr` `cp.async` prefetch with `exp2f` / `HFMA2`;
  - `wkv_fp16_one_cp` keeps binary `[B, H, K, V]` layout compatibility while staging the state via padded SMEM (`16B cp.async.cg` / `uint4` writeback), cutting registers from 112 to 56 and global memory requests by 7–10×.
- **Modular RWKV-7 CUDA Kernels** ([cuda/modeling_rwkv7/kernels/](cuda/modeling_rwkv7/kernels/))
  - **Linear & Low-Rank** (`linear/projection.cu`): fused multi-group Tensor Core (`mma.m16n8k16`) low-rank projections (`att_lowrank` + `att_lowrank_out` with fused `tanh`/`sigmoid`/`vres_gate`), 16B `uint4` `exact`/`exact4` FP16 GEMV, and cuBLASLt dispatch;
  - **Normalization & Mixing** (`normalization/layer_norm.cu`, `mixing/sparse_ffn.cu`, `mixing/time_channel_mix.cu`): unified single-pass register-cached `uint4` `LayerNorm + TokenShift` (`C=1024/2048/2560/4096`), coalesced sparse Cmix (`no-fc`) including dedicated `C_TILE=2560` kernel & measured per-layer sparsity routing for 2.9B/7.2B.
- **Serving & Library Capabilities**
  - OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/batch/completions`, `/v1/models`, `/state/*`), continuous batching, VRAM/RAM prefix caching, SQLite state persistence, dynamic model switching, and MiSS/NoRA inference adapters.

---

## Project Layout & C++ Library Integration

```text
RWKV-Infer4CUDA/
├── CMakeLists.txt              # Pure-CUDA CMake root configuration
├── LICENSE                     # MIT License
├── VERSION                     # Release version
├── vcpkg.json                  # Dependencies (drogon, sqlite3, jsoncpp, openssl, zlib)
├── assets/                     # RWKV vocabulary & benchmark charts
├── cmake/                      # CMake options, dependencies, compiler flags & packaging
├── cuda/
│   ├── model_backend.cu        # Thin ModelBackend entrypoint
│   └── modeling_rwkv7/         # Modular RWKV-7 runtime & CUDA kernels (forward/weights/state/linear/quantization/kernels/*)
├── quant/
│   ├── kernels/                # W8A16 & AsymA16 (SB6) quantized CUDA kernels
│   └── format/                 # .rwkvq quantized archive reader/writer
├── include/rwkv/               # Public C++ headers (runtime / inference / io / server)
├── src/
│   ├── inference/              # inference_engine / sampler / tokenizer / prefix cache
│   ├── io/                     # .pth archive I/O & SHA-256 fingerprinting
│   ├── miss/ & nora/           # MiSS / NoRA inference adapter kernels
│   ├── server/                 # OpenAI HTTP routes, state cache, model router
│   └── app/server_main.cpp     # OpenAI HTTP server entrypoint
├── tools/                      # cli_main (rwkv_cli), quantize (rwkv_quantize), bench & validation tools
├── test/                       # 19 inference & CUDA kernel unit tests
└── docs/                       # Benchmarks, HTTP API & continuous batching docs
```

### Integrating as a C++ Library

```cmake
add_subdirectory(path/to/RWKV-Infer4CUDA)
target_link_libraries(your_app PRIVATE rwkv::backend)
```

CMake options: `RWKV_BUILD_SERVER=ON|OFF`, `RWKV_BUILD_TOOLS=ON|OFF`, `RWKV_BUILD_TESTS=ON|OFF`, `CMAKE_CUDA_ARCHITECTURES="native"`. See [tools/cli_main.cpp](tools/cli_main.cpp) for a minimal integration example.

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## References & Acknowledgments

- [Alic-Li/rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda): This project extracts and refactors the pure-CUDA inference backend from `rwkv_lightning_cuda` (removing training, AMD HIP, and desktop launcher components) with further CUDA kernel and runtime optimizations for Ampere–Blackwell GPUs; benchmark methodology also follows its `docs/benchmark.md`.
- [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM): Thanks to the RWKV team for the RWKV-7 architecture and open weights.
