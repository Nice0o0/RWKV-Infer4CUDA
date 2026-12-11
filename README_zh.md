<div align="center">
  <h1>RWKV-Infer4CUDA</h1>
  <p><strong>面向 NVIDIA GPU（Turing <code>sm_75</code> ~ Blackwell <code>sm_120</code>）的独立高性能 RWKV-7 CUDA 推理引擎与 OpenAI 兼容服务</strong></p>

  ![CI](https://img.shields.io/badge/CI-passing-2EA44F?logo=githubactions&logoColor=white)
  ![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
  ![CUDA](https://img.shields.io/badge/CUDA-12.x%20%C2%B7%2013.x-76B900?logo=nvidia&logoColor=white)
  ![SM](https://img.shields.io/badge/SM-75%20%C2%B7%2080%20%C2%B7%2086%20%C2%B7%2089%20%C2%B7%2090%20%C2%B7%20100%20%C2%B7%20120-76B900?logo=nvidia&logoColor=white)
  [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
</div>

[English](README.md)

**RWKV-Infer4CUDA** 专注纯 CUDA 推理场景，提供从底层算子核函数（FP16 / W8A16 / SB6 4–6bit）、C++ 核心库（`rwkv::backend`）、流式 CLI 到 OpenAI 兼容 HTTP Server（支持 Continuous Batching、Prefix Cache、SQLite State Cache 与 MiSS/NoRA 推理适配器热加载）的完整轻量化部署方案。

---

## 快速开始

### 方式一：直接下载预编译包（推荐，免编译）

从 **[GitHub Releases](https://github.com/Nice0o0/RWKV-Infer4CUDA/releases)** 下载对应平台的压缩包（Windows `.zip` / Linux `.tar.gz`）——已内置 `rwkv_infer_server`、`rwkv_cli`、`rwkv_quantize`、词表文件（`rwkv_vocab_v20230424.txt`）以及全部 CUDA 与运行时动态库（覆盖 `sm_75`–`sm_120`，RTX 20 / 30 / 40 / 50 / A100 / H100 / B200）。解压后直接启动：

**Windows (PowerShell)：**

```powershell
$env:RWKV_CUDA_GRAPH = "1"
.\rwkv_infer_server.exe `
  --model-path C:\path\to\rwkv7-g1m-2.9b.pth `
  --vocab-path .\rwkv_vocab_v20230424.txt `
  --host 127.0.0.1 --port 8000
```

**Linux (Bash)：**

```bash
RWKV_CUDA_GRAPH=1 ./rwkv_infer_server \
  --model-path /path/to/rwkv7-g1m-2.9b.pth \
  --vocab-path ./rwkv_vocab_v20230424.txt \
  --host 127.0.0.1 --port 8000
```

### 方式二：从源码编译

- **基础工具**：CMake >= 3.24、C++17 编译器（MSVC 2022 / GCC / Clang）、CUDA Toolkit >= 12.x（支持 `sm_75+`，推荐 `sm_80+` 启用 Tensor Core 加速路径）
- **C++ 依赖**：`sqlite3`、`jsoncpp`、`openssl`、`zlib`，以及可选的 `drogon`（用于构建 OpenAI HTTP Server，Windows 下可通过根目录 `vcpkg.json` 自动拉取）

**Windows (Visual Studio 2022 + vcpkg)：**

```powershell
# 将 120 替换为你的显卡架构：RTX 20=75, RTX 30=86, RTX 40=89, RTX 50=120, A100=80, H100=90（或 "75;80;86;89;90;100;120"）
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE=G:/vcpkg/scripts/buildsystems/vcpkg.cmake `
  -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build build --config Release --parallel
```

**Linux (Ninja / Make)：**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="native"
cmake --build build -j
```

### 离线 W8A16 量化（可选）

```powershell
.\rwkv_quantize.exe model.pth model_w8.rwkvq
```

### 启动 OpenAI 兼容 HTTP Server

```powershell
$env:RWKV_CUDA_GRAPH = "1"
.\build\Release\rwkv_infer_server.exe `
  --model-path path\to\model_w8.rwkvq `
  --vocab-path assets\rwkv_vocab_v20230424.txt `
  --host 127.0.0.1 --port 8000 `
  --decode-batch-size 64 --chunk-size 128
```

通过 OpenAI 协议调用：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "用一句话介绍 RWKV-7 架构"}],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

更多接口文档见 [docs/http-api.zh-CN.md](docs/http-api.zh-CN.md) 与 [docs/continuous-batching.zh-CN.md](docs/continuous-batching.zh-CN.md)。

### 4. 命令行流式推理 & 压测

```powershell
# 命令行流式单次推理（省略 --prompt 进入多轮对话模式）
.\build\Release\rwkv_cli.exe `
  --model path\to\model_w8.rwkvq `
  --vocab assets\rwkv_vocab_v20230424.txt `
  --prompt "你好，请介绍一下你自己" --max-tokens 128

# 端到端 Decode / Prefill 压测
$env:RWKV_CUDA_GRAPH = "1"
.\build\Release\rwkv_model_bench.exe path\to\model_w8.rwkvq --batches 1,8,32,64 --prefill-tokens 128,512

# 运行全部 19 项单元测试
ctest --test-dir build -C Release --output-on-failure
```

---

## 性能评测与提升

在 **NVIDIA GeForce RTX 5070 Ti Laptop GPU（12 GB GDDR7, `sm_120`）** 上，按统一 HTTP 批处理评测协议（`RWKV_CUDA_GRAPH=1`、关闭前缀缓存、`max_tokens=64`、`/v1/batch/completions`），实测对比 **RWKV-Infer4CUDA** 与上游官方 **rwkv_lightning_cuda v1.8.16**：

- **RWKV-7 2.9B W8A16**：端到端吞吐最高提升 **+54.9%**（`bsz=32` 纯 Decode **3,513.1 tok/s**，较上游 **+65.4%**）；`bsz=1` 延迟降低 **23.9%**；`bsz=128` 端到端达 **3,801.3 tok/s**（纯 Decode **4,503.2 tok/s**）。
- **RWKV-7 7.2B W8A16**：`bsz=32` 端到端吞吐提升 **+36.7%**（纯 Decode **1,644.0 tok/s**，**+42.8%**）；12 GB 显存满载 `bsz=60` 端到端 **1,666.0 tok/s**（纯 Decode **2,025.8 tok/s**）。
- **RWKV-7 2.9B BF16/FP16**：全批大小端到端吞吐提升 **+6.1% ~ +33.1%**，`bsz=128` 达 **4,078.0 tok/s**（纯 Decode **4,860.8 tok/s**），`bsz=1` 流式 TTFT 降低 **41.5%**。

上述收益来自基于 Nsight Compute 瓶颈剖析的多轮底层 CUDA 优化：单核常驻状态 **Chunkwise DPLR Tensor Core WKV-7** Prefill 引擎（`C=16`，块中点中心化 TF32 `mma.m16n8k8` + FP16 `ldmatrix`/`mma.m16n8k16`，单核较标量核提速最高 **2.17×** 且相对 FP64 误差低 3×）、W8A16 零 Bank Conflict SMEM Swizzle、专用 `bm32_bn128` MMA 核消除 `M=32` 50% 行浪费、256 线程 3-stage `bm128` Prefill 流水线、WKV-7 `one_cp` 16B 状态向量化（寄存器压半）、95.5% Occupancy 的 `uint4` FP16 GEMV，以及单遍寄存器缓存 `LayerNorm + TokenShift`。

![Throughput comparison 2.9B W8A16](assets/throughput_2p9b_w8a16.png)
![E2E latency comparison 2.9B W8A16](assets/latency_2p9b_w8a16.png)
![Throughput comparison 7.2B W8A16](assets/throughput_7p2b_w8a16.png)

### 关键点位对比摘要（RWKV-Infer4CUDA / rwkv_lightning_cuda v1.8.16）

| 模型 / 精度 | Batch | 端到端延迟 (s) ↓ | 端到端吞吐 (tok/s) ↑ | 纯 Decode (tok/s) ↑ | 端到端吞吐提升 ↑ |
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

完整三模型逐批表格、TTFT 对比图、测试条件与原始数据见 **[docs/benchmark.zh-CN.md](docs/benchmark.zh-CN.md)** 与 [docs/benchmark_rtx5070ti.json](docs/benchmark_rtx5070ti.json)。

---

## 核心特性与 CUDA 算子优化

- **W8A16 Tensor Core GEMM & GEMV**（[quant/kernels/w8a16.cu](quant/kernels/w8a16.cu)）
  - 4-warp 跨 tile 寄存器双缓冲 `64×64×32` Prefill MMA 核（4-stage、`4 CTAs/SM`、L2 Group-M swizzle + 快速 `w8_dequant_raw`）与 `bm32_bn128` Decode 专用核；
  - Raw-KN 16B Zero-Bank-Conflict SMEM Swizzle + IEEE-754 位运算快速 INT8→FP16 反量化；
  - 锁无关自动调优缓存与 `split_k=1` 优化路径。
- **WKV-7 算子优化**（[cuda/modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.cu](cuda/modeling_rwkv7/kernels/wkv/rwkv7_wkv_fp16_v2.cu)）
  - **Chunkwise DPLR Tensor Core Prefill**（`wkv_fp16_chunk_dplr_kernel`，`sm_80+` 且 `T >= 16`，含 SM 占用率与块填充率自动路由）：单核常驻状态 4-Warp 列切分架构（静态 SMEM `45 KiB`、零 Local Stack 溢出、零额外 HBM Workspace、100% 兼容 CUDA Graph）；块内采用中点中心化 TF32 `mma.m16n8k8` + 4 步幂零倍增求逆 `(I-M)^{-1}` + FP16 `ldmatrix`/`mma.m16n8k16`，Tensor Core 活跃度达 **33.3%**，裸核较优化后标量 `seq_v2` 再提速 **1.47×–2.17×**（相对 CPU FP64 误差降低 3×）；
  - `wkv_fp16_seq_v2`（`T < 16` 或 `< sm_80` 回退路径）：双缓冲 `cp.async` 预取 `v_ptr`；
  - `wkv_fp16_one_cp`：保持 `[B, H, K, V]` 二进制状态兼容，利用 padded SMEM 实现 16B 合并异步读写，寄存器减半（`112 → 56`）。
- **模块化 RWKV-7 CUDA 算子**（[cuda/modeling_rwkv7/kernels/](cuda/modeling_rwkv7/kernels/)）
  - **线性与低秩投影**（`linear/projection.cu`）：多组融合 Tensor Core（`mma.m16n8k16`）低秩投影（`att_lowrank` 与融合 `tanh`/`sigmoid`/`vres_gate` 的 `att_lowrank_out`）、`exact`/`exact4` 16B `uint4` 向量化 GEMV 与 cuBLASLt 路径；
  - **归一化与混合**（`normalization/layer_norm.cu`、`mixing/sparse_ffn.cu`、`mixing/time_channel_mix.cu`）：`C=1024/2048/2560/4096` 单遍寄存器缓存 `LayerNorm + TokenShift`，以及面向 2.9B/7.2B 的 `C_TILE=2560` 专用稀疏 Cmix（`no-fc`）核与分层稀疏路由。
- **推理服务与 C++ 库能力**
  - OpenAI 兼容 HTTP 接口（`/v1/chat/completions`、`/v1/batch/completions`、`/v1/models`、`/state/*`）；
  - Continuous Batching、VRAM/RAM Prefix Cache、SQLite Session 状态持久化、动态模型切换与 MiSS/NoRA 推理适配器支持。

---

## 目录结构与 C++ 库集成

```text
RWKV-Infer4CUDA/
├── CMakeLists.txt              # 纯 CUDA CMake 根配置
├── LICENSE                     # MIT 许可证
├── VERSION                     # 项目版本号
├── vcpkg.json                  # 依赖清单 (drogon, sqlite3, jsoncpp, openssl, zlib)
├── assets/                     # RWKV 词表与评测对比图表
├── cmake/                      # CMake 选项、依赖、编译优化与打包模块
├── cuda/
│   ├── model_backend.cu        # 轻量 ModelBackend 入口封装
│   └── modeling_rwkv7/         # 按功能拆分的 RWKV-7 运行时与 CUDA 核函数 (forward/weights/state/linear/quantization/kernels/*)
├── quant/
│   ├── kernels/                # W8A16 & AsymA16 (SB6) 量化 CUDA 核函数
│   └── format/                 # .rwkvq 量化模型归档读写
├── include/rwkv/               # C++ 公共头文件 (runtime / inference / io / server)
├── src/
│   ├── inference/              # inference_engine / sampler / tokenizer / prefix cache
│   ├── io/                     # .pth 权重读写与 SHA-256 指纹
│   ├── miss/ & nora/           # MiSS / NoRA 推理适配器运行时核函数
│   ├── server/                 # OpenAI 兼容 HTTP 路由、State Cache、Model Router
│   └── app/server_main.cpp     # OpenAI HTTP Server 入口
├── tools/                      # cli_main (rwkv_cli), quantize (rwkv_quantize) 及压测/验证工具
├── test/                       # 推理引擎与 CUDA 算子单元测试 (19 项)
└── docs/                       # 评测报告、HTTP API 与 Continuous Batching 文档
```

### 作为 C++ 推理库集成

```cmake
add_subdirectory(path/to/RWKV-Infer4CUDA)
target_link_libraries(your_app PRIVATE rwkv::backend)
```

CMake 可选项：`RWKV_BUILD_SERVER=ON|OFF`、`RWKV_BUILD_TOOLS=ON|OFF`、`RWKV_BUILD_TESTS=ON|OFF`、`CMAKE_CUDA_ARCHITECTURES="native"`。最小调用示例见 [tools/cli_main.cpp](tools/cli_main.cpp)。

---

## 许可证

本项目基于 [MIT License](LICENSE) 开源发布。

---

## 参考与致谢

- [Alic-Li/rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda)：本项目基于其纯 CUDA 推理后端抽离重构，剥离了训练、AMD HIP 与桌面启动器模块，并针对现代 NVIDIA 架构（Ampere–Blackwell）完成了进一步的 CUDA 算子与运行时优化；评测方法亦参考其 `docs/benchmark.zh-CN.md`。
- [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM)：感谢 RWKV 团队开源的 RWKV-7 架构与权重。
