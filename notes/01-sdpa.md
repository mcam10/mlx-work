# 01 Scaled dot-product attention (SDPA)

## Big takeaway

SDPA lets each token build its output as a weighted average of value vectors. The weights come from how well its query matches every key. The formula is `softmax(Q K^T / sqrt(d_k) + mask) V`.

## Dig deeper

### 1. What Q, K and V are

- Query: what this token looks for. Key: what each token offers for matching. Value: what each token hands over once matched.
- Shapes: `Q (N, H, L, D)`, `K (N, H, S, D)`, `V (N, H, S, D)`. Scores `(N, H, L, S)`. Output `(N, H, L, D)`.
- Question: entry `[i, j]` of the scores is a number about which two tokens?
- In my words:
- Evidence: course `week1-01-attention`.

### 2. Why divide by `sqrt(d_k)`

- Each score is a sum of `d_k` products. If the entries have mean 0 and variance 1, the variance of the sum is about `d_k`, and the standard deviation is about `sqrt(d_k)`. Dividing by the standard deviation brings the variance back to about 1.
- Without it, the spread of the scores grows with `d_k`. Softmax then returns weights near one-hot (peaky). Near one-hot, the softmax gradient `p(1 - p)` is near 0, so little learning signal reaches the scores. This is vanishing gradients, not exploding.
- Measured on this machine (2026-12-16, MLX 0.32.0): with `d_k = 64` and standard normal entries, 10000 dot products gave variance 63.3 and standard deviation 7.95. After dividing by 8, the variance was 0.99.
- Question: why `sqrt(d_k)` and not `d_k`?
- In my words:
- Evidence: the REPL run above. A script for it does not exist yet (`attention/scale_probe.py`, planned).

### 3. What the mask does

- The mask is added to the scores before softmax. A `-inf` score gives `exp(-inf) = 0`, so that weight is exactly 0. A `0` mask changes nothing.
- Causal mask: token `i` may not see tokens after `i`. When `S > L`, the queries are the last `L` of the `S` keys, so the diagonal shifts by `S - L`.
- Question: why add `-inf` and not multiply the weights by 0 after softmax?
- In my words:
- Evidence: `causal_mask` in `tiny-llm/src/tiny_llm/attention.py`.

### 4. Why softmax subtracts the row max

- `softmax(x) = softmax(x - c)` for any constant `c`. Choosing `c = max(x)` keeps every `exp` input at or below 0, so nothing overflows.
- Scaling and stability have the same root: large score values. Scaling keeps them small in training, the max subtraction keeps `exp` finite at run time.
- Question: at what input does float16 `exp` overflow?
- In my words:
- Evidence: `numerics/softmax_stability.py`.

### 5. What it costs

- The score matrix has `L x S` entries per head and per batch item. Doubling `L` in prefill quadruples it.
- Modeled example for later: batch 2, 8 heads, `L = S = 3000`, float32 is `2 * 8 * 3000 * 3000 * 4` bytes. Work it out by hand before trusting this line.
- This cost leads to note 03.
- In my words:
- Evidence: Phase 2 in `LEARNING_PLAN.md` (fused versus unfused sweep).

## Recite check

Cold, notebook closed, one page:

- The formula, and the shape of every tensor in it.
- One sentence each for: the scale, the mask, the max subtraction.
- Which of these is about training stability and which is about run-time overflow.

## Open questions

- What is `p(1 - p)` at `p = 0.5` and at `p = 0.999`? What does that say about learning signal?
- What happens today when `scale=None` in `tiny-llm` `attention.py`, which calls `mx.rsqrt` on a Python int? Not run yet.
- How do the weights of one query look for `d_k = 64` with and without scaling, over many samples? One sample gave a max weight of 0.68 versus 0.29. Not enough.
