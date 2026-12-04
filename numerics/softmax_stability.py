import mlx.core as mx
import math


def malik_softmax(x, axis=-1):
    max_x = mx.max(x)
    e_x = mx.exp( x - max_x)
    return e_x / mx.sum(e_x, axis=axis, keepdims=True)

row_1 = mx.full((4,), 5) 
row_2 = mx.full((4,), 9)

arr = mx.stack([row_1, row_2])
print(malik_softmax(arr))


for dtype in [mx.float32, mx.float16]:
    x_large = mx.array([1000.0, 1001.0], dtype=dtype)
    safe_out = mx.softmax(x_large)
    malik_out = malik_softmax(x_large)
    mx.eval(safe_out, malik_out)

    print(f"Dtype: {dtype}")
    print(f"safe: {safe_out.tolist()}")
    print(f"malik's: {malik_out.tolist()}")

