"""
Does padding the vocab make the lm_head matmul faster, and why?
Times the lm_head forward + backward, (B*T, C) @ (C, V), for several V on the GPU, in fp16.

Run (T4, Colab):  python 01_perf/lmhead_bench.py            -> appends to 01_perf/results/lmhead.csv

V values are chosen to separate two hypotheses (see notes.md, "FlashAttention and vocab padding", question 5):
  50257 = odd                      -> rows not 16-byte aligned in fp16
  50260 = 4 * 12565                -> 8-byte aligned only
  50264 = 8 * 6283                 -> 16-byte aligned (8 fp16), but not a multiple of 64/128
  50304 = 128 * 393                -> aligned AND a whole number of 128-wide tiles
All four need the same number of 128-wide tiles (393), so if 50264 is about as fast as 50304, the win is
alignment / kernel selection, not tile quantization.
"""
import argparse
import time

import torch

from mlsys.perf import append_csv, pick_device, run_info, sync


def bench(V: int, M: int, C: int, device: str, dtype, iters: int = 20) -> float:
    x = torch.randn(M, C, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(V, C, device=device, dtype=dtype, requires_grad=True)   # nn.Linear stores (out, in)
    g = torch.randn(M, V, device=device, dtype=dtype)

    def step():
        y = x @ w.t()                 # forward: (M, C) @ (C, V)
        y.backward(g)                 # backward: dX = g @ w (M, C), dW = g^T @ x (V, C)
        x.grad = None; w.grad = None
    for _ in range(3):
        step()
    sync(device); t0 = time.perf_counter()
    for _ in range(iters):
        step()
    sync(device)
    return (time.perf_counter() - t0) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--M", type=int, default=4 * 1024, help="B*T tokens")
    p.add_argument("--C", type=int, default=768)
    p.add_argument("--vocab", type=int, nargs="+", default=[50257, 50260, 50264, 50304])
    p.add_argument("--csv", default="01_perf/results/lmhead.csv")
    args = p.parse_args()
    device = pick_device()
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    info = run_info(device)
    base = None
    for V in args.vocab:
        s = bench(V, args.M, args.C, device, dtype)
        flops = 3 * 2 * args.M * args.C * V            # fwd + 2 bwd matmuls
        base = base or s
        print(f"V={V:6d} | {s*1e3:7.3f} ms | {flops/s/1e12:6.2f} TFLOP/s | {base/s:5.3f}x vs first")
        append_csv(args.csv, info | {"V": V, "M": args.M, "C": args.C, "dtype": str(dtype),
                                     "ms": round(s * 1e3, 4), "tflops": round(flops / s / 1e12, 3)})


if __name__ == "__main__":
    main()
