# RWKV-7 7.2B 原生 CUDA MTP 投机解码

[English](mtp.md) · [HTTP API](http-api.zh-CN.md) · [OpenMOSE 权重](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp/tree/main/RWKV7-G1l-7.2B-20261031) · [上游设计](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md)

MTP（Multi-Token Prediction）通过共享草稿块连续预测 `K` 个候选 token。主模型一次前向同时处理当前 token 与这 `K` 个候选，并保存每个时间步的隐状态与全词表 logits。原采样器仍逐 token 采样；只要采样结果命中下一候选，就直接提交对应前缀状态并复用已算好的 logits，省去一次主模型前向。

## 快速启动

通过 `--mtp-path` 在 `rwkv_infer_server` 中启用 MTP：

```bash
RWKV_CUDA_GRAPH=1 ./rwkv_infer_server \
  --model-path /path/to/rwkv7-g1l-7.2b.rwkvq \
  --vocab-path ./assets/rwkv_vocab_v20230424.txt \
  --mtp-path /path/to/mtp.safetensors \
  --mtp-max-batch-size 32 \
  --mtp-k 6 \
  --mtp-min-confidence 0.4 \
  --mtp-copy-match 4 \
  --mtp-stats
```

启动参数（`MtpOptions`，[include/rwkv/runtime/mtp_options.hpp](../include/rwkv/runtime/mtp_options.hpp)）：
- `--mtp-path <path>`：指定 OpenMOSE `.safetensors` 旁路权重启用 MTP（默认关闭；要求 FP16 WKV，不可与 `--wkv32` 同用）。
- `--mtp-max-batch-size <rows>`：允许启用 MTP 的连续批处理活动行数上限（含，范围 `1`–`128`，默认 `32`）；超出时自动回退至普通解码。
- `--mtp-k <depth>`：每轮投机草稿深度（范围 `1`–`8`，默认 `6`；多并发自动收紧到 `min(k, 3)` 且按 `effective_depth()` 分配缓冲）。
- `--mtp-min-confidence <p>`：单行解码时联合置信度低于 `p` 即提前停止草稿（范围 `[0, 1)`，默认 `0.4`，`0` 为关闭）。
- `--mtp-copy-match <n>`：单行解码时在上下文匹配连续 `n` 个 token 后直接复制后续最多 8 个 token 作为候选（`0` 或 `2`–`64`，默认 `4`，`0` 为关闭）。
- `--mtp-stats`：在 `stderr` 输出每段解码的命中统计（`sweeps`、`accepted`、`tokens`、`hits_by_depth`）。
- `RWKV_DECODE_STATS=1`：可选环境变量，打印 `[decode-request]` 与稳态 `[decode-window]` 吞吐统计。
- SM>=80 默认草稿优化：W8A16 草稿权重量化（`RWKV_MTP_W8=0` 关闭）、单路草稿 FFN 稀疏 down-projection（`RWKV_MTP_SPARSE=0` 关闭）以及单路草稿 CUDA Graph（`RWKV_MTP_DRAFT_GRAPHS=0` 关闭）。

## 1. 权重与张量布局

[配置](../cuda/modeling_rwkv7/include/mtp_config.hpp)面向 RWKV-7 7.2B 共同架构（`G1l` / `G1m` / `G1n`：32 层、`C=4096`、WKV 头宽 `64`、词表 `V=65536`）。运行时深度 `K` 为 `1`–`8`（默认 `6`），共享块参数并按深度索引 `dep` 偏置；公共自适应截断、历史复制、统计与 Decoder Lease 逻辑位于 [mtp_adaptive.hpp](../include/rwkv/runtime/mtp_adaptive.hpp)，专用 CUDA MTP 内核位于 [mtp/kernels.cu](../cuda/modeling_rwkv7/mtp/kernels.cu)。

[加载器](../cuda/modeling_rwkv7/mtp/weights.cu)通过 [mtp_sidecar.hpp](../include/rwkv/io/mtp_sidecar.hpp) 直接读取 safetensors，校验张量 dtype、形状、偏移和字节数，并在 GPU 上将 BF16 权重转为 FP16。

| 文件键名 | 形状 | 用途 |
| --- | --- | --- |
| `draft_vocab` | `[65536]` | 全词表 ID 排列，前 `16384` 项作为草稿候选表 |
| `lh`, `lf.0`, `lf.1`, `le`, `lhd`, `lo`, `blk.ln0/1/2` | 各 `[4096]` weight/bias | 特征、嵌入、递归输入、输出与块内 LayerNorm（`ε=1e-5`） |
| `fproj.weight`, `proj.weight`, `dep` | `[4096,12288]`, `[4096,8192]`, `[8,4096]` | 三路特征融合、嵌入融合与深度偏置 |
| `attn.{q,g,k,v,o}.weight` | Q/G `[2048,4096]`, K/V `[512,4096]`, O `[4096,2048]` | 分组查询注意力与逐元素门控 |
| `attn.{q_norm,k_norm}.weight` | 各 `[128]` | 逐头 RMSNorm 缩放参数 |
| `blk.ffn.x_k`, `blk.ffn.{key,value}.weight` | `[1,1,4096]`, `[16384,4096]`, `[4096,16384]` | ChannelMix 时间混合、升维与降维 |

草稿器复用基模经过 `ln0` 的 GPU embedding（`RWKV_GPU_EMBEDDING=1`，默认开启），加载时从主模型输出头抽取 `16384` 行构造 FP16 草稿头（`[16384, 4096]`，128 MiB）：
- **FP16**：直接按行拷贝。
- **W8A16**：按需还原打包布局并用逐行 FP16 scale 反量化选中行。
- **SB6 W4/W6**：通过 `rwkv7_asym_gather_rows_launch`（[quant/kernels/asym_a16.cu](../quant/kernels/asym_a16.cu)）直接反量化选中行。

主模型采样器仍保留完整 `65536` 词表。

## 2. 草稿、原生滑窗注意力与验证提交

- **草稿前向**（[cuda/modeling_rwkv7/mtp/drafter.cu](../cuda/modeling_rwkv7/mtp/drafter.cu)）：深度 0 融合主模型最终归一化输出以及第 9、19 层残差输出；后续深度由上一步草稿隐状态递推。
- **原生滑窗注意力**（[cuda/modeling_rwkv7/mtp/attention.cu](../cuda/modeling_rwkv7/mtp/attention.cu)）：16 个 Q 头分组共享 4 个 KV 头（`D=128`）、逐头 RMSNorm（`ε=1e-6`）、前 32 维部分 RoPE（基数 `1e6`）、环长 `512+8`，由两次步幅批量 cuBLAS GEMM（`rwkv7_batched_linear_f16_launch`）完成，零 LibTorch / PyTorch 依赖。
- **批量验证与 Delta 重放提交**（[cuda/modeling_rwkv7/mtp/speculative_decode.cu](../cuda/modeling_rwkv7/mtp/speculative_decode.cu)、[cuda/modeling_rwkv7/forward/forward.cu](../cuda/modeling_rwkv7/forward/forward.cu)）：FP16 WKV 序列内核在多位置验证时记录已舍入的五组向量（`w、k、v、b、Sa`，每位置仅 `1.25 MiB`；`K=3` 时每序列 `5 MiB`、`B=128` 共 `640 MiB`，较全量矩阵快照 `8 GiB` 大幅降低显存占用），提交时按相同 FP16 FMA 舍入顺序精确重放状态。CUDA Graph 缓存键包含特征、shift 与增量目标地址。草稿块将 KV 环、shift、隐藏状态、token、三路特征与验证前缀打包为单块对齐显存，并在重放结束后于同流复用前缀区作草稿临时空间。未命中的草稿后缀不写入活动槽，无需反向回滚。

在 `step_hybrid`（[src/inference/inference_engine.cpp](../src/inference/inference_engine.cpp)）的纯解码分支中，无 adapter 且活动行数 `<= --mtp-max-batch-size` 的组自动启用批量投机解码；组成员变动或混入 prefill 时自动丢弃旧草稿上下文。

## 3. 验证测试

```bash
# 注意力算子数值测试（对照 CPU 参考，绝对误差 < 0.002）：
ctest --test-dir build -C Release -R rwkv_mtp_attention_test --output-on-failure

# 接入真实 7.2B 权重运行单行（K=3 / K=6）与批量验证回归：
RWKV_TEST_MODEL_PATH=/path/to/rwkv7-7.2b.rwkvq \
RWKV_TEST_MTP_PATH=/path/to/mtp.safetensors \
ctest --test-dir build -C Release -R 'rwkv_mtp_(test|test_k6|batch_test)' --output-on-failure
```
