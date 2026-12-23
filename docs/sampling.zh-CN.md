# CUDA 采样一致性说明（Albatross 对齐）

[English](sampling.md) · [HTTP API](http-api.zh-CN.md#采样参数)

CUDA 采样器（[src/utils/sampling.cu](../src/utils/sampling.cu) 与 [src/inference/sampler.cpp](../src/inference/sampler.cpp)）为纯 CUDA 实现，不依赖 LibTorch，采样顺序与 FP16 惩罚历史完全对齐 BlinkDL/Albatross（`faster3a_2607/app4b.py` 中的 `sample_logits_batch_cuda` 与 `generate_batch_text`）。

## 采样顺序

1. 对每个 logit 先减去 `alpha_frequency × count`，再减去固定的 `presence` 惩罚，两次减法均按 FP16 舍入。提示词 token 不计入惩罚历史。
2. 选出惩罚后得分最高的 `K` 个 token，执行温度缩放与 softmax，再保留累计概率首次达到 `top_p` 的最短降序前缀；用随机抽样值乘以保留质量并返回首个累计概率达到该值的 token。
3. 更新 [FP16 历史](../include/rwkv/inference/sampling_history.hpp)（`TokenHistory { half presence; half count; }`）：将所有 `count` 乘以 `alpha_decay` 后舍入，再为本次选中的 token 加 `1` 并舍入；同时将该 token 的 `presence` 设为 `alpha_presence`。两项惩罚均从首次生成起生效，仅 `count` 随时间衰减。

非正 `temperature`、`top_k == 1` 或非正 `top_p` 均走贪心解码且不推进 RNG。正 `temperature` 下限为 `0.2`。`top_k` 默认 `500`（非正值使用全词表）。同分优先取更小的 token ID。

## 默认参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `temperature` | `1.0` | 非正值时贪心解码，正值最低按 `0.2` 计算 |
| `top_k` | `500` | 先选得分最高的 `K` 个 token 再计算 softmax；`<= 0` 使用全词表 |
| `top_p` | `0.5` | 核采样累计概率阈值；`<= 0` 贪心解码 |
| `alpha_presence` | `1.0` | 对本次解码已生成过的 token 施加固定惩罚，不衰减 |
| `alpha_frequency` | `0.1` | 乘以衰减后的 FP16 出现次数，从首次生成起生效（`alpha_presence = 0` 时也可单独使用） |
| `alpha_decay` | `0.99` | 每步采样后仅对频次计数乘以此衰减系数，再对选中 token 加一 |

## 校验方式

运行采样器与推理引擎单元测试：

```bash
ctest --test-dir build -C Release -R '^rwkv_(sampler|inference_engine)_test$' --output-on-failure
```

如需对照 Albatross PyTorch 进行长上下文逐 token 复现验证，可构建可选目标 `rwkv_sampler_trace`（[test/inference/sampler_trace.cu](../test/inference/sampler_trace.cu)）并运行 [test/inference/check_albatross.py](../test/inference/check_albatross.py)：

```bash
cmake --build build --config Release --target rwkv_sampler_trace
./build/test/Release/rwkv_sampler_trace /path/to/model.pth default trace_default.bin
python test/inference/check_albatross.py /path/to/app4b.py trace_default.bin
```
