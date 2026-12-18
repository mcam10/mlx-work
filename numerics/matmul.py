import mlx.core as mx
import math

row_1 = mx.full((4,2), 2)
row_2 = mx.full((4,2), 2)

#how memory + time scales with sequence length

B,H,L,D = 1,32,256,64

q = mx.random.normal([B, H, L, D]).astype(mx.float16)
k = mx.random.normal([B, H, L, D]).astype(mx.float16)
v = mx.random.normal([B, H, L, D]).astype(mx.float16)
print(mx.eval(q, k, v))

scale = 1.0 / math.sqrt(D)

before = mx.get_active_memory()
print(f"memory before ops,{before / 1024**2:7.1f} MB")


scores = (q * scale) @ mx.swapaxes(k, -1, -2)
## add masking here - but before
out = scores @ v
mx.eval(out)
after = mx.get_active_memory()

peak = mx.get_peak_memory()
print(f"memory after ops,{after / 1024**2:7.1f} MB")
print(f"memory peak {peak / 1024**2:7.1f} MB")








