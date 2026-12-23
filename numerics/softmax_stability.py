import mlx.core as mx
import math


# ==========================================
# 00–10m: Test First (Naive Softmax)
# ==========================================
def naive_softmax(x, axis=-1):
    exp_x = mx.exp(x)
    return exp_x / mx.sum(exp_x,axis=axis,keepdims=True)

# ==========================================
# 10–45m: Implement Safe Softmax (Max-Subtraction)
# ==========================================

def safe_softmax(x, axis=-1):
    max_x = mx.max(x, axis=axis, keepdims=True)
    e_x = mx.exp( x - max_x)
    return e_x / mx.sum(e_x, axis=axis, keepdims=True)

row_1 = mx.full((4,), 5) 
row_2 = mx.full((4,), 9)

arr = mx.stack([row_1, row_2])
#arr = mx.stack([row_1, row_2])
print(naive_softmax(arr))
print(safe_softmax(arr))

for dtype in [mx.float32, mx.float16]:
    x_large = mx.array([1000.0, 1001.0], dtype=dtype)
    safe_out = mx.softmax(x_large)
    manual_out = safe_softmax(x_large)
    naive_out = naive_softmax(x_large)
    mx.eval(safe_out, manual_out)

    print(f"Dtype: {dtype}")
    print(f"safe: {safe_out.tolist()}")
    print(f"manual: {manual_out.tolist()}")
    print(f"naive: {naive_out.tolist()}")

# ==========================================
# 45–60m: Profile Latency & Unified Memory
# ==========================================
# Typical attention logit tensor shape: (B, H, L, L)


for dtype,boundary in [(mx.float16, [11.0, 12.0]), (mx.float32, [88.0, 89.0])]:
    print(f" --- {dtype} ---")
    print("Boundary:", naive_softmax(mx.array(boundary, dtype=dtype)))
    print("100, 101]:", naive_softmax(mx.array([100.0, 101.0], dtype=dtype)))
    print("Real softmax")
    print("Boundary:", safe_softmax(mx.array(boundary, dtype=dtype)))
    print("100, 101]:", safe_softmax(mx.array([100.0, 101.0], dtype=dtype)))
