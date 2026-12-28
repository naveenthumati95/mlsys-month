"""
How fast does GPT-2 prefill and decode, and which limit sets the speed? (Week 4)

Three parts, one CSV each in 04_inference/results/:
  prefill   ms for one forward pass over a prompt of 64 ... 960 tokens (B = 1)            -> prefill.csv
  decode    ms per single-token step at B = 1 ... 32, starting from a 200-token cache     -> decode.csv
  generate  total time for 200 tokens after a 64-token prompt, with and without a cache   -> generate.csv

Two times are measured for every step:
  launch_ms  until the Python call returns: the CPU has only queued the kernels by then
  step_ms    until the GPU has finished them (torch.cuda.synchronize)
launch_ms close to step_ms means the GPU is waiting for the CPU (overhead-bound). decode.csv also has the bandwidth
bound, (weights + cache read) / bandwidth, and mbu = that bound / step_ms.

The weights are random: speed doesn't depend on their values, and nothing has to be downloaded.

Run from mlsys-month/ (Colab T4, a few minutes):
  python 04_inference/decode_bench.py
  python 04_inference/decode_bench.py --part decode --B 1 8
  python 04_inference/decode_bench.py --model gpt2-large
  python 04_inference/decode_bench.py --device cpu --model tiny        # dry run, numbers meaningless
"""
import argparse
import os
import time

import torch

from kvcache import KVCache, generate, generate_uncached
from mlsys.gpt import GPT, GPTConfig
from mlsys.perf import append_csv, pick_device, run_info, sync

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODELS = {
    "gpt2": dict(n_layer=12, n_head=12, n_embd=768),
    "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
    "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),
    "tiny": dict(n_layer=2, n_head=4, n_embd=64),
}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
DTYPES_SIZE = {torch.float32: 4, torch.float16: 2}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--part", nargs="+", default=["prefill", "decode", "generate"],
                   choices=["prefill", "decode", "generate"])
    p.add_argument("--model", default="gpt2", choices=list(MODELS))
    p.add_argument("--attn", default="sdpa", choices=["manual", "sdpa"])
    p.add_argument("--dtype", default=None, choices=list(DTYPES), help="default: fp16 on CUDA, fp32 elsewhere")
    p.add_argument("--device", default=None)
    p.add_argument("--T", type=int, nargs="+", default=[64, 128, 256, 512, 768, 960], help="prefill: prompt lengths")
    p.add_argument("--B", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32], help="decode: batch sizes")
    p.add_argument("--prompt", type=int, default=200, help="decode: tokens in the cache before the timed steps")
    p.add_argument("--steps", type=int, default=50, help="timed steps per measurement (after 10 warm-up steps)")
    p.add_argument("--bw", type=float, default=259, help="achieved memory bandwidth in GB/s (T4: Week 2 vector add)")
    p.add_argument("--out", default=RESULTS)
    return p.parse_args()


def median(xs):
    xs = sorted(xs)
    return (xs[(len(xs) - 1) // 2] + xs[len(xs) // 2]) / 2


def timed(device, fn):
    """(launch ms, total ms) of fn()."""
    sync(device)
    t0 = time.perf_counter()
    fn()
    t1 = time.perf_counter()
    sync(device)
    return (t1 - t0) * 1e3, (time.perf_counter() - t0) * 1e3


def tokens(model, B, T, device):
    return torch.randint(0, model.config.vocab_size, (B, T), device=device)


@torch.no_grad()
def bench_prefill(model, T, args, device, dtype):
    idx = tokens(model, 1, T, device)
    cache = KVCache(model.config, 1, T, device=device, dtype=dtype)
    launch, total = [], []
    for i in range(5 + max(5, args.steps // 3)):
        cache.reset()
        a, b = timed(device, lambda: model(idx, cache=cache))
        if i >= 5:
            launch.append(a); total.append(b)
    ms = median(total)
    row = dict(T=T, launch_ms=round(median(launch), 3), step_ms=round(ms, 3), us_per_token=round(ms * 1e3 / T, 2))
    print(f"prefill   T={T:4d}   launch {row['launch_ms']:7.2f} ms   step {ms:7.2f} ms   {row['us_per_token']:7.1f} µs/token")
    return row


@torch.no_grad()
def bench_decode(model, B, args, device, dtype):
    warmup = 10
    cache = KVCache(model.config, B, args.prompt + warmup + args.steps, device=device, dtype=dtype)
    model(tokens(model, B, args.prompt, device), cache=cache)
    nxt = tokens(model, B, 1, device)
    launch, total = [], []
    for i in range(warmup + args.steps):
        a, b = timed(device, lambda: model(nxt, cache=cache))
        if i >= warmup:
            launch.append(a); total.append(b)
    ms = median(total)
    size = DTYPES_SIZE[dtype]
    weights = sum(p.numel() for p in model.parameters()) * size
    mid_len = args.prompt + warmup + args.steps // 2
    kv = cache.nbytes() * mid_len / cache.max_len          # bytes actually read halfway through the timed steps
    bound = (weights + kv) / (args.bw * 1e9) * 1e3
    row = dict(B=B, cached=mid_len, launch_ms=round(median(launch), 3), step_ms=round(ms, 3),
               tok_s=round(B / ms * 1e3, 1), weights_mb=round(weights / 1e6, 1), kv_mb=round(kv / 1e6, 1),
               bound_ms=round(bound, 3), mbu=round(bound / ms, 3))
    print(f"decode    B={B:4d}   launch {row['launch_ms']:7.2f} ms   step {ms:7.2f} ms   {row['tok_s']:8.1f} tok/s   "
          f"bandwidth bound {bound:6.2f} ms   mbu {row['mbu']:.0%}")
    return row


def bench_generate(model, args, device, dtype):
    P, n = 64, 200
    if model.config.block_size < P + n:
        P, n = 8, model.config.block_size - 8
    idx = tokens(model, 1, P, device)
    cache = KVCache(model.config, 1, P + n, device=device, dtype=dtype)
    generate(model, idx, 5, cache); generate_uncached(model, idx, 5)   # warm-up
    cache.reset()
    _, cached = timed(device, lambda: generate(model, idx, n, cache))
    _, uncached = timed(device, lambda: generate_uncached(model, idx, n))
    row = dict(prompt=P, new=n, cached_ms=round(cached, 1), uncached_ms=round(uncached, 1),
               speedup=round(uncached / cached, 2))
    print(f"generate  {n} tokens after {P}:   cached {cached:8.1f} ms   uncached {uncached:8.1f} ms   {row['speedup']}x")
    return row


def main():
    args = get_args()
    device = pick_device(args.device)
    dtype = DTYPES[args.dtype or ("fp16" if device.startswith("cuda") else "fp32")]
    cfg = GPTConfig(attn_impl=args.attn, **MODELS[args.model])
    torch.manual_seed(0)
    with torch.device(device):
        model = GPT(cfg)
    model = model.to(dtype).eval()
    name = "fp16" if dtype == torch.float16 else "fp32"
    print(f"[decode_bench] {args.model}, {sum(p.numel() for p in model.parameters()):,} parameters, {name}, "
          f"{args.attn}, {device}")
    head = {**run_info(device), "model": args.model, "dtype": name, "attn": args.attn}
    for part in args.part:
        path = os.path.join(args.out, f"{part}.csv")
        if part == "prefill":
            rows = [bench_prefill(model, T, args, device, dtype) for T in args.T]
        elif part == "decode":
            rows = [bench_decode(model, B, args, device, dtype) for B in args.B]
        else:
            rows = [bench_generate(model, args, device, dtype)]
        for row in rows:
            append_csv(path, {**head, **row})


if __name__ == "__main__":
    main()
