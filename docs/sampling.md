# CUDA Sampling Parity (Albatross)

[中文](sampling.zh-CN.md) · [HTTP API](http-api.md#sampling-parameters)

The CUDA sampler ([src/utils/sampling.cu](../src/utils/sampling.cu) and [src/inference/sampler.cpp](../src/inference/sampler.cpp)) is standalone with no LibTorch dependency. Its sampling order and FP16 penalty history follow BlinkDL/Albatross (`faster3a_2607/app4b.py`, `sample_logits_batch_cuda` and `generate_batch_text`).

## Sampling Order

1. Subtract `alpha_frequency × count` from each logit, then subtract the fixed presence penalty. Round each subtraction to FP16. Prompt tokens do not contribute to either history.
2. Select the top `K` adjusted logits, then apply temperature and softmax. Keep the shortest descending prefix whose cumulative probability reaches `top_p`. Multiply the random draw by the retained mass and return the first token whose cumulative probability reaches that value.
3. Update the [FP16 histories](../include/rwkv/inference/sampling_history.hpp) (`TokenHistory { half presence; half count; }`). Multiply all counts by `alpha_decay` and round, then increment the sampled count and round again. Set the sampled token's presence penalty to `alpha_presence`. Both penalties apply from the first occurrence; only `count` decays.

Nonpositive `temperature`, `top_k == 1`, or nonpositive `top_p` selects greedy decoding without advancing the RNG. Positive temperatures have a floor of `0.2`. `top_k` defaults to `500` (nonpositive `top_k` uses the full vocabulary). Ties favor the lower token ID.

## Defaults

| Parameter | Default | Notes |
| --- | --- | --- |
| `temperature` | `1.0` | Nonpositive values select greedy decoding; positive values have a floor of `0.2` |
| `top_k` | `500` | Apply softmax over top `K` tokens; `<= 0` uses full vocabulary |
| `top_p` | `0.5` | Nucleus cutoff; `<= 0` selects greedy decoding |
| `alpha_presence` | `1.0` | Fixed penalty for any token generated during this decode (never decays) |
| `alpha_frequency` | `0.1` | Multiplier for the decayed FP16 count, active from the first occurrence (even when `alpha_presence == 0`) |
| `alpha_decay` | `0.99` | Per-step decay applied to frequency counts before incrementing the sampled token |

## Verification

Run the sampler and inference engine unit tests:

```bash
ctest --test-dir build -C Release -R '^rwkv_(sampler|inference_engine)_test$' --output-on-failure
```

To reproduce long-context parity against Albatross PyTorch on a real model, build the opt-in `rwkv_sampler_trace` target ([test/inference/sampler_trace.cu](../test/inference/sampler_trace.cu)) and run [test/inference/check_albatross.py](../test/inference/check_albatross.py):

```bash
cmake --build build --config Release --target rwkv_sampler_trace
./build/test/Release/rwkv_sampler_trace /path/to/model.pth default trace_default.bin
python test/inference/check_albatross.py /path/to/app4b.py trace_default.bin
```
