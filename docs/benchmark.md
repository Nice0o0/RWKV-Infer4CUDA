# Benchmark

[中文](benchmark.zh-CN.md)

This document compares end-to-end HTTP serving performance between **RWKV-Infer4CUDA** and upstream **rwkv_lightning_cuda v1.8.16** (official release binary containing native `sm_120.cubin`) on the exact same GPU and server configuration.

## Test Environment & Methodology

- **Hardware**: NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB GDDR7, `sm_120`, 46 SMs), Windows 11, Driver `581.80`, CUDA `13.0.88`
- **Protocol** (aligned with `rwkv_lightning_cuda`'s `benchmark_8060.py`):
  - Prompt: `"User: Please describe the history and development of artificial intelligence in brief.\nAssistant:"`
  - `max_tokens = 64`, `stop_tokens = [0]`
  - Identical server flags for both engines: `RWKV_CUDA_GRAPH=1`, `--chunk-size 128`, `--prefix-cache-capacity "vram:0G,ram:0G"` (prefix cache disabled to measure true prefill + first-token TTFT), and the exact same W8A16 tuning cache file
  - Warmup (`bsz=4`) followed by 2–3 measured rounds per batch size: best run by E2E throughput for non-streaming, best run by TTFT for streaming
- **Raw data**: [benchmark_rtx5070ti.json](benchmark_rtx5070ti.json)

| Metric | Definition |
| :--- | :--- |
| E2E Latency | Wall-clock time for a single non-streaming `/v1/batch/completions` request (64 tokens generated) |
| TTFT | Time until the first SSE chunk arrives for the same request sent with `stream=true, chunk_size=1` |
| E2E Throughput | Total generated tokens / wall-clock latency |
| Pure Decode | Pure decode-stage throughput reported by `/v1/server/status` |

---

## 1. RWKV-7 2.9B W8A16 (`g1m-2.9b-w8a16.rwkvq`, ~5.3 GB resident VRAM)

![Throughput comparison 2.9B W8A16](../assets/throughput_2p9b_w8a16.png)
![E2E latency comparison 2.9B W8A16](../assets/latency_2p9b_w8a16.png)
![TTFT comparison 2.9B W8A16](../assets/ttft_2p9b_w8a16.png)

| Batch | E2E Latency (s) ↓ Ours / Upstream | TTFT (ms) ↓ Ours / Upstream | E2E Throughput (tok/s) ↑ Ours / Upstream | Pure Decode (tok/s) ↑ Ours / Upstream | E2E Throughput Gain ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **0.333** / 0.437 | **15.2** / 15.7 | **192.5** / 146.5 | **201.7** / 152.1 | **+31.4%** |
| 8 | **0.513** / 0.794 | **48.4** / 49.7 | **997.2** / 644.6 | **1,098.4** / 687.0 | **+54.7%** |
| 16 | **0.610** / 0.774 | 77.3 / **71.1** | **1,678.9** / 1,323.3 | **1,922.7** / 1,457.3 | **+26.9%** |
| 32 | **0.698** / 1.082 | **117.5** / 121.6 | **2,932.9** / 1,893.4 | **3,513.1** / 2,123.5 | **+54.9%** |
| 64 | **1.173** / 1.326 | **181.5** / 199.5 | **3,493.3** / 3,089.1 | **4,105.1** / 3,573.8 | **+13.1%** |
| 128 | **2.155** / 2.368 | **358.2** / 376.0 | **3,801.3** / 3,459.2 | **4,503.2** / 4,086.1 | **+9.9%** |

*Highlight: At `bsz=32`, the dedicated `bm32_bn128` W8A16 MMA kernel eliminates 50% wasted Tensor-Core rows, boosting E2E throughput by **+54.9%** (pure decode jumps from `2,123.5` to **`3,513.1 tok/s`**, **+65.4%**). Single-request latency (`bsz=1`) drops by **23.9%**.*

---

## 2. RWKV-7 7.2B W8A16 (`rwkv7-g1l-7.2b-w8a16.rwkvq`, ~9.3 GB resident VRAM)

![Throughput comparison 7.2B W8A16](../assets/throughput_7p2b_w8a16.png)
![E2E latency comparison 7.2B W8A16](../assets/latency_7p2b_w8a16.png)

| Batch | E2E Latency (s) ↓ Ours / Upstream | TTFT (ms) ↓ Ours / Upstream | E2E Throughput (tok/s) ↑ Ours / Upstream | Pure Decode (tok/s) ↑ Ours / Upstream | E2E Throughput Gain ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **0.669** / 0.762 | **22.3** / 22.9 | **95.7** / 84.0 | **98.9** / 86.5 | **+13.9%** |
| 8 | **0.996** / 1.111 | 122.7 / **97.1** | **514.3** / 460.7 | **574.3** / 503.2 | **+11.6%** |
| 16 | **1.129** / 1.383 | **158.0** / 180.7 | **907.1** / 740.4 | **1,057.9** / 841.5 | **+22.5%** |
| 32 | **1.479** / 2.022 | **237.5** / 244.9 | **1,384.6** / 1,013.1 | **1,644.0** / 1,151.5 | **+36.7%** |
| 48 | 2.402 / **2.335** | 404.8 / **329.6** | 1,279.0 / **1,315.4** | **1,527.6** / 1,523.8 | -2.8% |
| 60 | **2.305** / 2.634 | — | **1,666.0** / 1,457.8 | **2,025.8** / 1,742.0 | **+14.3%** |

*Note: On a 12 GB GPU, 7.2B W8A16 leaves ~2.7 GB free VRAM, capping single-request admission at `Max bsz=62–63` (`bsz=64` is rejected with HTTP 400). At `bsz=60` (non-streaming peak), pure decode exceeds **2,025.8 tok/s**.*

---

## 3. RWKV-7 2.9B BF16/FP16 (`rwkv7-g1m-2.9b`, ~7.8 GB resident VRAM)

![Throughput comparison 2.9B FP16](../assets/throughput_2p9b_fp16.png)

| Batch | E2E Latency (s) ↓ Ours / Upstream | TTFT (ms) ↓ Ours / Upstream | E2E Throughput (tok/s) ↑ Ours / Upstream | Pure Decode (tok/s) ↑ Ours / Upstream | E2E Throughput Gain ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **0.531** / 0.615 | **19.3** / 33.0 | **120.4** / 104.1 | **128.4** / 107.5 | **+15.7%** |
| 8 | **0.717** / 0.954 | **35.7** / 48.4 | **713.9** / 536.5 | **749.9** / 557.4 | **+33.1%** |
| 16 | **0.886** / 1.019 | **54.3** / 54.6 | **1,156.3** / 1,005.3 | **1,229.4** / 1,058.6 | **+15.0%** |
| 32 | **0.998** / 1.102 | **88.7** / 89.7 | **2,051.6** / 1,858.8 | **2,278.0** / 2,016.5 | **+10.4%** |
| 64 | **1.197** / 1.306 | **168.8** / 169.7 | **3,421.8** / 3,135.7 | **3,969.1** / 3,609.6 | **+9.1%** |
| 128 | **2.009** / 2.131 | 338.5 / **329.6** | **4,078.0** / 3,844.2 | **4,860.8** / 4,530.0 | **+6.1%** |

*Highlight: Reaches **4,078.0 tok/s** E2E (**4,860.8 tok/s** pure decode) at `bsz=128`, while single-request streaming TTFT drops from `33.0 ms` to **`19.3 ms` (-41.5%)**.*

---

## 4. Long-Context Prefill & Chunkwise DPLR Tensor Core WKV-7 (`T = 128–1024`)

Single-kernel persistent-state **Chunkwise DPLR Tensor Core** (`wkv_fp16_chunk_dplr_kernel`, `RWKV_WKV_DPLR=1`) vs optimized scalar `wkv_fp16_seq_v2_kernel` (`RWKV_WKV_DPLR=0`) on RTX 5070 Ti Laptop (`sm_120`):

### Isolated WKV-7 Kernel Latency (`rwkv_wkv_dplr_test`)

| Shape | Scalar `seq_v2` (`us`) | **Chunkwise DPLR TC (`us`)** | Speedup | Accuracy vs CPU FP64 (`Y rel_l2` / `cos`) |
| :--- | ---: | ---: | ---: | :---: |
| `B=1, T=128, H=40` (2.9B) | 32.5 | **19.8** | **1.64× (-39.1%)** | `3.9e-4` / `1.000000` |
| `B=1, T=512, H=40` (2.9B) | 117.5 | **67.6** | **1.74× (-42.5%)** | `4.1e-4` / `1.000000` |
| `B=1, T=512, H=64` (7.2B) | 137.4 | **93.2** | **1.47× (-32.2%)** | `4.1e-4` / `1.000000` |
| `B=1, T=1024, H=64` (7.2B) | 408.2 | **194.7** *(NCU: 188.0)* | **2.10× (-52.3%)** | `4.1e-4` / `1.000000` |
| `B=8, T=128, H=40 / 64` | 103.5 / 175.6 | **89.6 / 160.2** | **-13.4% / -8.8%** | `4.0e-4` / `1.000000` |

### End-to-End Model Prefill (`rwkv_model_bench`, `B = 1`, `RWKV_CUDA_GRAPH=1`)

| Model | `T = 512` (`seq_v2` → **DPLR TC**) | `T = 1024` (`seq_v2` → **DPLR TC**) | Peak Prefill Throughput |
| :--- | ---: | ---: | ---: |
| **2.9B W8A16** | `76.30` → **`73.57 ms`** (-3.6%) | `149.21` → **`143.83 ms`** (-3.6%) | **7,119 tok/s** |
| **2.9B BF16/FP16** | `68.10` → **`66.55 ms`** (-2.3%) | `130.01` → **`127.88 ms`** (-1.6%) | **8,008 tok/s** |
| **7.2B W8A16** | `167.88` → **`166.52 ms`** (-0.8%) | `338.22` → **`325.78 ms`** (-3.7%) | **3,143 tok/s** |
