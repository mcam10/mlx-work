# mlx-work

My working notebook for learning how LLM inference works on Apple silicon with [MLX](https://github.com/ml-explore/mlx).

I am Bingi. I want to explain, measure and improve LLM inference, not only use it. This repo holds the small experiments I write on the way.

## Method

1. Predict first. I write the expected result before I run the code.
2. Change one thing at a time.
3. Measure with care. MLX is lazy, so I call `mx.eval` before I time anything, warm up, and keep every run.
4. Compare with a baseline, such as `mx.softmax` or `mx.fast.scaled_dot_product_attention`.
5. Report misses. A wrong prediction is the useful result.

## Environment

- Apple M2 Pro, 16 GB
- macOS 14.7
- MLX 0.32.0

Numbers in this repo are from this machine only. They are not general claims.

## Contents

| Path | What it does |
| --- | --- |
| `numerics/softmax_stability.py` | Checks a hand-written softmax (subtract the max, then `exp`, then normalize) against `mx.softmax` on large inputs in float32 and float16. |
| `notes/` | The written chain: SDPA, attention mechanisms, bottlenecks, KV cache, MQA and GQA. Start at `notes/README.md`. |

More experiments will move here from my scratch folders. See the plan below.

## Run

You need a Mac with Apple silicon and Python.

```
pip install mlx
python numerics/softmax_stability.py
```

## Plan

See [LEARNING_PLAN.md](LEARNING_PLAN.md).

## Credits

- Course: [tiny-llm](https://github.com/skyzh/tiny-llm) by skyzh.
- Framework: [MLX](https://github.com/ml-explore/mlx) by Apple.
