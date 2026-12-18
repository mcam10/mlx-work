"""
Interactive probe: watch how memory + time scale with sequence length.
Run with: python benchmarks/python/sdpa_probe.py
"""

import math
import mlx.core as mx
import numpy as np

B, H, D = 1, 32, 64  # batch, heads, head_dim


def mb(n_bytes):
    return n_bytes / 1024**2


def probe(qL, kL, mode="fused"):
    mx.reset_peak_memory()
    scale = 1.0 / math.sqrt(D)

    q = mx.random.normal([B, H, qL, D]).astype(mx.float16)
    k = mx.random.normal([B, H, kL, D]).astype(mx.float16)
    v = mx.random.normal([B, H, kL, D]).astype(mx.float16)
    mx.eval(q, k, v)

    before = mx.get_active_memory()

    if mode == "fused":
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    else:
        # unfused: materializes full score matrix [B, H, qL, kL]
        scores = (q * scale) @ mx.swapaxes(k, -1, -2)
        # causal mask
        qi = mx.arange(qL)[:, None]
        ki = mx.arange(kL)[None, :]
        scores = mx.where(qi >= ki, scores, -np.float32(np.inf))
        scores = mx.softmax(scores, axis=-1, precise=True)
        out = scores @ v

    mx.eval(out)

    after = mx.get_active_memory()
    peak = mx.get_peak_memory()
    # score matrix theoretical size
    score_bytes = B * H * qL * kL * 2  # float16

    print(
        f"  qL={qL:5d} kL={kL:5d} [{mode:6s}]  "
        f"delta={mb(after-before):7.1f}MB  "
        f"peak={mb(peak):7.1f}MB  "
        f"score_matrix_theory={mb(score_bytes):7.1f}MB"
    )
    return out


print(f"\nB={B} H={H} D={D} dtype=float16")
print(f"{'':>35}  {'delta':>9}  {'peak':>9}  {'score_matrix':>20}")

for qL in [256, 512, 1024, 2048, 4096]:
    probe(qL, qL, mode="unfused")
    probe(qL, qL, mode="fused")
    print()
