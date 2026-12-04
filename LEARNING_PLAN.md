# Learning plan

Goal: explain, measure and improve LLM inference on Apple silicon.

Base: the [tiny-llm](https://github.com/skyzh/tiny-llm) course, plus my own experiments in this repo. Each phase ends with code, a measured number, and a short written explanation.

This plan is a draft. Dates are estimates. I change it when the evidence says I should.

## How I work

Weekly rhythm:

- Monday, 45 min, paper only. Write exact shapes, bytes and FLOPs by hand. No keyboard.
- Tuesday, 60 min, hands-on. Write the test first. Then implement. Then measure and commit.

Order for every topic: paper, then REPL, then any figure or tool. A figure never comes before a prediction.

Log template for each slice:

```
Prediction (before running):
Result:
Gap (prediction vs result):
Explanation, and what would prove it wrong:
Environment (chip, MLX version, commit):
Next:
```

Measurement rules:

- MLX is lazy. Call `mx.eval` on the inputs before timing. Warm up first.
- Keep every timing. Report median and p95, and say how many runs.
- Compare with a baseline (`mx.fast.*`, `mlx-lm`, or the course reference).
- Label each number as measured, modeled, or spec. Chip bandwidth from a data sheet is "spec".
- Claims stay as small as the evidence: "faster on this chip at this shape", not "faster".
- A failed prediction goes in the log with the same care as a correct one.

If a slice slips, I move everything after it. I never skip the log.

## Where I am

- Attention and multi-head attention pass the course tests.
- I measured fused and unfused scaled dot-product attention (peak memory and time) on this chip. The scripts will move into this repo.
- In progress: numerics. A hand-written softmax and `silu`, and the limits of float16.

## Phases

| Phase | Topic | Estimate |
| --- | --- | --- |
| 1 | Numerics: softmax, silu, dtype limits | 1-2 weeks |
| 2 | Attention memory: the score matrix, fused vs unfused | 2 weeks |
| 3 | Decode and memory bandwidth | 2 weeks |
| 4 | KV cache | 1-2 weeks |
| 5 | Quantization | 2 weeks |
| 6 | Custom kernels and FlashAttention | 3+ weeks |
| 7 | Serving: prefill, batching, paging | open |

### Phase 1: Numerics

Read: course `week1-01-attention` (softmax and scaling).

Build:

- `softmax(x, axis)` from raw `mlx.core` ops. It must work for any axis.
- `silu(x)` from raw ops.
- Tests first. Pick `rtol` and `atol` for float32 and float16 before the first run.
- A table of the values where `exp` overflows in float32 and in float16.

Predict first:

- For which inputs does a softmax without the max step fail in each dtype?
- What is the smallest `rtol` that accepts two values that differ by 0.5 near 100?
- Does `sum(exp(x))` stay finite when each `exp(x)` is finite?

Done when: tests pass for float32 and float16 on 1D and 2D input, including rows with very different scales. The overflow table is in the log.

### Phase 2: Attention memory

Read: course `week1-01-attention`, then `week2-04-flash-attention`.

Build:

- Move `sdpa_probe.py` here and fix its memory count (float32 temporaries inflate the peak).
- Sweep sequence length for fused and unfused attention. Record peak memory and time.

Predict first:

- Bytes of the score matrix for a new shape (for example batch 2, 8 heads, length 3000, float32), by hand.
- How peak memory changes when length doubles, for each path.
- The length where fusing starts to pay off.

Done when: a table of predicted versus measured values exists, with one written reason for each gap. I mark every projected number as projected.

### Phase 3: Decode and memory bandwidth

Read: Horace He, ["Making Deep Learning Go Brrrr From First Principles"](https://horace.io/brrr_intro.html). Then the roofline and inference chapters of ["How to Scale Your Model"](https://jax-ml.github.io/scaling-book).

Build:

- A generation benchmark: time to first token, time per token, tokens per second, peak memory.
- A small roofline script: weight bytes, KV bytes per token, and the decode speed limit from memory bandwidth.

Predict first:

- Is decode limited by compute or by memory bandwidth? What tokens per second does that imply for my model and chip?
- How far will the measurement sit from that limit, and why?

Done when: predicted and measured tokens per second are in one table with an explanation of the gap.

Write-up 1: "Where does my tokens per second go?" One page: question, hypothesis, method, result, explanation, caveats.

### Phase 4: KV cache

Read: course `week2-01-kv-cache`.

Build:

- KV cache in the course model.
- An equivalence check: same prompt, same seed, greedy decoding. Tokens with and without the cache must match.
- A sweep over context length with and without the cache.

Predict first:

- Will the tokens match in float16? If not, where does the first difference appear?
- Is each curve flat, linear or quadratic in context length?

Done when: the equivalence check is logged and one chart shows tokens per second against context length for both modes.

### Phase 5: Quantization

Read: course `week2-02-quantized-matmul`.

Build:

- Unpack 4-bit weights by hand and match `mx.dequantize`.
- A benchmark of three versions on a decode-shaped matrix multiply: float16, dequantize then multiply, and `mx.quantized_matmul`. Batch sizes 1, 8 and 64.

Predict first:

- Bytes for a 4096 by 4096 weight at 4 bits with group size 128, and the ratio to float16.
- The ranking of the three versions at batch size 1, and the batch size where the ranking changes.

Done when: a table of time and effective GB/s exists, with my explanation of the ranking.

Write-up 2: "Does dequantize-then-multiply lose, and when?"

### Phase 6: Custom kernels and FlashAttention

Read: course `week2-04-flash-attention` and the MLX docs on custom extensions.

Build:

- Build the course extension from a clean state and run its tests.
- A fused quantized matmul kernel in Metal.
- FlashAttention from the chapter.

Predict first:

- What in the build output proves the Metal file was compiled, and not only the C++?
- At what batch size does my fused kernel stop winning?

Done when: tests pass, my kernel is a fourth row in the quantization table, and the crossover is explained or my explanation is revised.

### Phase 7: Serving

Read: course `week2-06-prefill-and-batch` and the Week 3 paged attention chapters. Then the scheduler in vLLM.

Build: chunked prefill and a simple continuous-batching loop, with a throughput and latency measurement.

Done when: I can explain, with my own numbers, why batching raises throughput and what it costs in latency.

## Repo layout (planned)

```
numerics/     softmax, silu, dtype limits
attention/    SDPA probes and sweeps
decode/       generation benchmarks and roofline
quant/        quantization experiments
notes/        write-ups and the log
```

Folders appear when the first file for them exists.
