"""
What continuous batching and paging buy on one GPU: the same requests, served one by one and by the engine. (Week 4)

All requests are waiting at the start. Output: one row per setup in results/engine.csv
  tok_s        output tokens per second over the whole run
  iterations   forward passes
  kv_used      share of the allocated KV slots that hold a real token (average over the iterations)
  kv_used_slab the same if every running request had one contiguous slab for 1,024 tokens instead of blocks
  preemptions  requests evicted and recomputed because the blocks ran out

The weights are random: speed doesn't depend on their values, and nothing has to be downloaded.

Run from mlsys-month/ (Colab T4, about a minute):
  python 04_inference/engine_demo.py
  python 04_inference/engine_demo.py --device cpu --model tiny --requests 8        # dry run, numbers meaningless
"""
import argparse
import os
import random
import time

import torch

from decode_bench import DTYPES, MODELS, RESULTS
from engine.engine import Engine
from engine.request import Request
from kvcache import KVCache, generate
from mlsys.gpt import GPT, GPTConfig
from mlsys.perf import append_csv, pick_device, run_info, sync


def make_requests(n, seed=0):
    """Prompts of 32-400 tokens, outputs of 32-128 tokens."""
    rng = random.Random(seed)
    return [Request(i, [rng.randrange(50257) for _ in range(rng.randint(32, 400))], rng.randint(32, 128))
            for i in range(n)]


def one_by_one(model, reqs, device, dtype):
    for r in reqs:
        cache = KVCache(model.config, 1, len(r.prompt) + r.max_new, device=device, dtype=dtype)
        out = generate(model, torch.tensor([r.prompt], device=device), r.max_new, cache)
        r.out = out[0, len(r.prompt):].tolist()
    return dict(setup="one by one", slots=1, blocks="", iterations=sum(r.max_new for r in reqs),
                kv_used="", kv_used_slab="", preemptions=0)


def with_engine(model, reqs, slots, blocks):
    engine = Engine(model, num_blocks=blocks, max_running=slots)
    engine.run(reqs)
    bs, ctx = engine.blocks.block_size, model.config.block_size
    used = [r["tokens_cached"] / (r["blocks_held"] * bs) for r in engine.log]
    slab = [r["tokens_cached"] / (r["running"] * ctx) for r in engine.log]
    return dict(setup="engine", slots=slots, blocks=blocks, iterations=len(engine.log),
                kv_used=round(sum(used) / len(used), 3), kv_used_slab=round(sum(slab) / len(slab), 3),
                preemptions=sum(r.n_preempted for r in reqs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2", choices=list(MODELS))
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None, choices=list(DTYPES))
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--out", default=RESULTS)
    args = p.parse_args()
    device = pick_device(args.device)
    name = args.dtype or ("fp16" if device.startswith("cuda") else "fp32")
    torch.manual_seed(0)
    with torch.device(device):
        model = GPT(GPTConfig(attn_impl="sdpa", **MODELS[args.model]))
    model = model.to(DTYPES[name]).eval()
    setups = [("one", 1, None), ("engine", 1, 600), ("engine", 4, 600), ("engine", 16, 600), ("engine", 16, 120)]
    one_by_one(model, make_requests(2, seed=1), device, DTYPES[name])          # warm-up
    with_engine(model, make_requests(4, seed=1), 4, 600)
    print(f"[engine_demo] {args.model}, {name}, {device}, {args.requests} requests")
    for kind, slots, blocks in setups:
        reqs = make_requests(args.requests)
        sync(device)
        t0 = time.perf_counter()
        row = one_by_one(model, reqs, device, DTYPES[name]) if kind == "one" else with_engine(model, reqs, slots, blocks)
        sync(device)
        seconds = time.perf_counter() - t0
        assert all(len(r.out) == r.max_new for r in reqs)
        tokens = sum(r.max_new for r in reqs)
        row = dict(**row, requests=len(reqs), out_tokens=tokens, seconds=round(seconds, 2),
                   tok_s=round(tokens / seconds, 1), ms_per_iter=round(seconds / row["iterations"] * 1e3, 2))
        kv = f"   KV used {row['kv_used']:.0%} (slabs {row['kv_used_slab']:.0%})" if kind == "engine" else ""
        print(f"{row['setup']:10s} slots={slots:2d} blocks={str(blocks or '-'):4s} {row['tok_s']:8.1f} tok/s  "
              f"{row['iterations']:5d} iterations  {row['ms_per_iter']:6.2f} ms each  "
              f"{row['preemptions']:3d} preemptions{kv}")
        append_csv(os.path.join(args.out, "engine.csv"), {**run_info(device), "model": args.model, "dtype": name, **row})


if __name__ == "__main__":
    main()
