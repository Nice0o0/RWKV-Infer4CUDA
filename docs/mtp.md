# Native CUDA MTP for RWKV-7 7.2B

[中文](mtp.zh-CN.md) · [HTTP API](http-api.md) · [OpenMOSE weights](https://huggingface.co/OpenMOSE/RWKV7-MTP-Exp/tree/main/RWKV7-G1l-7.2B-20261031) · [Upstream design](https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md)

A shared draft block predicts `K` candidates in sequence. The main model processes the current token and all `K` candidates in one pass, saving the state and full logits at each position. The original sampler still selects one token at a time. Whenever its selection matches the next candidate, the decoder reuses the saved result and skips a main forward pass.

## Quick Start

Enable MTP in `rwkv_infer_server` with `--mtp-path`:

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

Startup options (`MtpOptions`, [include/rwkv/runtime/mtp_options.hpp](../include/rwkv/runtime/mtp_options.hpp)):
- `--mtp-path <path>`: enable MTP using an OpenMOSE `.safetensors` sidecar (default: off; requires FP16 WKV, incompatible with `--wkv32`).
- `--mtp-max-batch-size <rows>`: maximum active continuous-batching rows eligible for MTP, inclusive (`1`–`128`, default `32`). Larger active batches fall back automatically to normal decode.
- `--mtp-k <depth>`: draft tokens per MTP sweep (`1`–`8`, default `6`; batched decoding automatically tightens to `min(k, 3)` and sizes buffers to `effective_depth()`).
- `--mtp-min-confidence <p>`: single-row early stopping when joint draft confidence drops below `p` (`[0, 1)`, default `0.4`, `0` disables).
- `--mtp-copy-match <n>`: single-row copy speculation proposing up to 8 tokens after an `n`-token match in the prompt or reply (`0` or `2`–`64`, default `4`, `0` disables).
- `--mtp-stats`: print per-segment acceptance statistics (`sweeps`, `accepted`, `tokens`, `hits_by_depth`) to `stderr`.
- `RWKV_DECODE_STATS=1`: optional environment variable to log `[decode-request]` and steady-state `[decode-window]` throughput stats.
- Default SM>=80 drafter optimizations: W8A16 quantized draft weights (`RWKV_MTP_W8=0` disables), single-row sparse FFN down-projection (`RWKV_MTP_SPARSE=0` disables), and single-row draft CUDA Graphs (`RWKV_MTP_DRAFT_GRAPHS=0` disables).

## 1. Weights and Tensor Layout

The [configuration](../cuda/modeling_rwkv7/include/mtp_config.hpp) targets the RWKV-7 7.2B architecture (`G1l` / `G1m` / `G1n`: 32 layers, `C=4096`, WKV head size `64`, vocabulary `V=65536`). Runtime depth `K` ranges from `1` to `8` (default `6`); all depths share block weights and index separate rows of `dep`. Shared adaptive stopping, copy-match, statistics, and decoder lease helpers live in [mtp_adaptive.hpp](../include/rwkv/runtime/mtp_adaptive.hpp), with dedicated CUDA MTP kernels in [mtp/kernels.cu](../cuda/modeling_rwkv7/mtp/kernels.cu).

The [loader](../cuda/modeling_rwkv7/mtp/weights.cu) reads `.safetensors` directly via [mtp_sidecar.hpp](../include/rwkv/io/mtp_sidecar.hpp), validating tensor dtype, shape, offsets, and byte count, and converts BF16 weights to FP16 on the GPU.

| File keys | Shape | Use |
| --- | --- | --- |
| `draft_vocab` | `[65536]` | Permutation of all token IDs; first `16384` form the shortlist |
| `lh`, `lf.0`, `lf.1`, `le`, `lhd`, `lo`, `blk.ln0/1/2` | `[4096]` each for weight and bias | LayerNorm for features, embeddings, recurrent input, output and block (`ε=1e-5`) |
| `fproj.weight`, `proj.weight`, `dep` | `[4096,12288]`, `[4096,8192]`, `[8,4096]` | Feature fusion, embedding fusion, and depth bias |
| `attn.{q,g,k,v,o}.weight` | Q/G `[2048,4096]`, K/V `[512,4096]`, O `[4096,2048]` | Grouped-query attention and elementwise gating |
| `attn.{q_norm,k_norm}.weight` | `[128]` each | Per-head RMSNorm scales |
| `blk.ffn.x_k`, `blk.ffn.{key,value}.weight` | `[1,1,4096]`, `[16384,4096]`, `[4096,16384]` | ChannelMix time mixing, expansion, and contraction |

The drafter shares the main model's GPU-resident embedding after `ln0` (`RWKV_GPU_EMBEDDING=1`, default on). At load time it gathers the `16384` shortlist rows from the main head into an FP16 draft head (`[16384, 4096]`, 128 MiB):
- **FP16**: copies selected rows directly.
- **W8A16**: reverses tile packing when packed and dequantizes selected rows using per-row FP16 scales.
- **SB6 W4/W6**: dequantizes selected rows via `rwkv7_asym_gather_rows_launch` ([quant/kernels/asym_a16.cu](../quant/kernels/asym_a16.cu)).

The main sampler retains full access to all `65536` tokens.

## 2. Drafting, Native Sliding-Window Attention, and Verification

- **Drafter** ([cuda/modeling_rwkv7/mtp/drafter.cu](../cuda/modeling_rwkv7/mtp/drafter.cu)): depth 0 fuses the final normalized output with layer 9 and layer 19 residual outputs; subsequent depths step autoregressively from the previous draft hidden state.
- **Native Attention** ([cuda/modeling_rwkv7/mtp/attention.cu](../cuda/modeling_rwkv7/mtp/attention.cu)): 16 query heads grouped across 4 KV heads (`D=128`), per-head RMSNorm (`ε=1e-6`), partial RoPE on the first 32 channels (base `1e6`), ring buffer length `512+8`, and two strided batched cuBLAS GEMMs (`rwkv7_batched_linear_f16_launch`). No LibTorch or PyTorch dependency.
- **Verification & Commit** ([cuda/modeling_rwkv7/mtp/speculative_decode.cu](../cuda/modeling_rwkv7/mtp/speculative_decode.cu), [cuda/modeling_rwkv7/forward/forward.cu](../cuda/modeling_rwkv7/forward/forward.cu)): the FP16 WKV sequence kernel records five rounded vectors (`w, k, v, b, Sa`) per head and position (`1.25 MiB` per position — `5 MiB` per sequence at `K=3`, or `640 MiB` total at `B=128` vs. `8 GiB` for full snapshots) and replays exact FP16 FMA deltas to reconstruct the committed prefix state. CUDA Graph keys include the destination addresses for features, shifts, and deltas. The drafter packs its KV ring, shifts, hidden state, tokens, feature taps, and prefix records into one aligned allocation and reuses the prefix region as draft scratch once replay finishes on the same stream. Rejected suffixes never touch the active slot, so rollback needs no inverse state update.

In `step_hybrid` ([src/inference/inference_engine.cpp](../src/inference/inference_engine.cpp)), pure-decode batches without active adapters and with `rows <= --mtp-max-batch-size` use batched speculative verification; membership changes or hybrid prefill automatically discard stale draft context.

## 3. Validation Tests

```bash
# Attention kernel numerical check (CPU reference, max abs error < 0.002):
ctest --test-dir build -C Release -R rwkv_mtp_attention_test --output-on-failure

# End-to-end single-row (K=3 and K=6) and batched verification against a real 7.2B model:
RWKV_TEST_MODEL_PATH=/path/to/rwkv7-7.2b.rwkvq \
RWKV_TEST_MTP_PATH=/path/to/mtp.safetensors \
ctest --test-dir build -C Release -R 'rwkv_mtp_(test|test_k6|batch_test)' --output-on-failure
```
