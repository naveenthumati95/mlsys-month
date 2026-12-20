"""
Tiled FlashAttention forward in plain PyTorch (FA2 loop order), vs naive attention and SDPA.

Run from mlsys-month/:
  pytest -q tests/test_flash_fwd.py                 # correctness on the Mac CPU (small shapes, causal and not)
  python 02_kernels/flash_fwd.py --only correct     # on the T4: allclose vs SDPA at T = 1024
  python 02_kernels/flash_fwd.py                    # correctness + memory sweep + timing -> results/flash_mem.{csv,png}

q, k, v are (B, nh, T, d) fp32; every implementation returns softmax(q·kᵀ/√d [+ causal mask])·v.
- naive: builds the full (B, nh, T, T) score matrix, softmaxes it, then multiplies by v. Extra memory O(T²).
- tiled: FA2 loop order. The outer loop is over Q blocks and the inner loop over K/V blocks. Per Q block it
         keeps only m (running max), l (running sum) and o (un-normalized output), plus one (block_q, block_k)
         score tile. Extra memory O(T): the output, the logsumexp and a few tiles.
         The loops are Python loops of small PyTorch ops (batched over B and nh), so this version is
         launch-bound. It proves the algorithm and the memory claim, not the speed: the speed comes from
         running both loops inside one kernel (FA2 / Triton tutorial 06).
- sdpa:  torch.nn.functional.scaled_dot_product_attention (on a T4 in fp32 this is the memory-efficient kernel).
"""
import argparse
import sys

import torch
import torch.nn.functional as F


def attention_naive(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    T = q.shape[-2]
    s = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)        # (B, nh, T, T): the O(T²) tensor
    if causal:
        future = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
        s = s.masked_fill(future, float("-inf"))
    p = torch.softmax(s, dim=-1)                                  # a second (B, nh, T, T) tensor
    return p @ v


def attention_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def flash_attn_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False,
                   block_q: int = 128, block_k: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (out, lse): out (B, nh, T, d), and lse = m + log(l) per query row, (B, nh, T)."""
    B, nh, T, d = q.shape
    scale = d ** -0.5
    out = torch.empty_like(q)
    lse = torch.empty(B, nh, T, device=q.device, dtype=q.dtype)

    for q_start in range(0, T, block_q):            # OUTER loop: one Q block (in FA2, one program of the grid)
        q_end = min(q_start + block_q, T)
        bq = q_end - q_start
        qi = q[:, :, q_start:q_end]                  # (B, nh, bq, d): stays "on-chip" for the whole inner loop
        q_idx = torch.arange(q_start, q_end, device=q.device)   # absolute query positions (for the causal mask)

        # TODO(you): the running statistics of this Q block, shapes (B, nh, bq, 1), (B, nh, bq, 1), (B, nh, bq, d):
        #   m = -inf everywhere (so the first K/V block always wins the max), l = 0, o = 0.
        m = torch.full((B, nh, bq, 1), float('-inf'), device=q.device, dtype=q.dtype)
        l = torch.zeros(B, nh, bq, 1, device=q.device, dtype=q.dtype)
        o = torch.zeros(B, nh, bq, d, device=q.device, dtype=q.dtype)

        # TODO(you): where the inner loop stops. Non-causal: after all T keys. Causal: query i may only see keys
        #   0..i, so no key at index >= q_end is ever needed. Stopping there is what skips the K/V blocks that
        #   are entirely in the future (about half the work).
        kv_end = q_end if causal else T

        for k_start in range(0, kv_end, block_k):    # INNER loop over K/V blocks
            k_end = min(k_start + block_k, kv_end)
            kj, vj = k[:, :, k_start:k_end], v[:, :, k_start:k_end]    # (B, nh, bk, d)
            k_idx = torch.arange(k_start, k_end, device=q.device)
            s = (qi @ kj.transpose(-2, -1)) * scale  # (B, nh, bq, bk): one score tile

            # TODO(you): the causal mask, only on tiles that cross the diagonal, i.e. tiles where some key index
            #   is larger than some query index (k_end - 1 > q_start). There, set s to -inf where k_idx > q_idx
            #   (broadcast q_idx[:, None] against k_idx[None, :]). Tiles fully in the past need no mask.
            if causal and k_end - 1 > q_start:
                s = s.masked_fill(k_idx[None, :] > q_idx[:, None], float('-inf'))

            # TODO(you): the online-softmax update (your Week 1 online_softmax.py, now with (B, nh) in front):
            #   m_new = max(m, row max of s);  alpha = exp(m - m_new);  p = exp(s - m_new)
            #   l = alpha * l + row sum of p;  o = alpha * o + p @ vj;  m = m_new
            m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))   # (B, nh, bq, 1)
            alpha = torch.exp(m - m_new)                             # (B, nh, bq, 1)
            p = torch.exp(s - m_new)                                 # (B, nh, bq, bk)
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            o = alpha * o + p @ vj
            m = m_new

        # TODO(you): normalize once, at the end, and store the logsumexp (the one number per row that the
        #   backward pass keeps):  out = o / l  and  lse = m + log(l)  (drop the last dim of size 1).
        out[:, :, q_start:q_end] = o / l
        lse[:, :, q_start:q_end] = (m + torch.log(l)).squeeze(-1)

    return out, lse


def attention_tiled(q, k, v, causal=False):
    return flash_attn_fwd(q, k, v, causal=causal)[0]


IMPLS = {"naive": attention_naive, "tiled": attention_tiled, "sdpa": attention_sdpa}


def _qkv(T, B=1, nh=12, d=64, device="cuda", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn(B, nh, T, d, device=device, generator=g) for _ in range(3)]


def correctness(T: int = 1024) -> bool:
    ok = True
    q, k, v = _qkv(T)
    for causal in (False, True):
        ref = attention_sdpa(q, k, v, causal)
        for name in ("tiled", "naive"):
            diff = (IMPLS[name](q, k, v, causal) - ref).abs().max().item()
            good = diff < 1e-4
            ok &= good
            print(f"  {name:5s} vs sdpa, T = {T}, causal = {causal!s:5s}: max abs diff {diff:.2e}  {'ok' if good else 'FAIL'}")
    print("correctness:", "PASS" if ok else "FAIL (run pytest -q tests/test_flash_fwd.py on the Mac to find the bug)")
    return ok


def peak_extra_mb(fn) -> float | None:
    """Peak memory allocated during fn() above what was allocated before it (inputs excluded), in MiB."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    try:
        out = fn()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None
    peak = torch.cuda.max_memory_allocated()
    del out
    return (peak - base) / 2**20


def sweep(args):
    from mlsys.cuda_ext import bench_gpu_us
    from mlsys.perf import append_csv, run_info

    info = run_info("cuda")
    causal = True
    Ts = [1024, 2048, 4096, 8192, 16384]
    mem = {name: [] for name in IMPLS}
    print(f"\n{info['device']}: B = 1, nh = 12, d = 64, fp32, causal; peak extra memory (MiB) above the inputs")
    print(f"{'T':>6s} | " + " | ".join(f"{n:>9s}" for n in IMPLS))
    for T in Ts:
        q, k, v = _qkv(T)
        cells = []
        for name, fn in IMPLS.items():
            mb = peak_extra_mb(lambda: fn(q, k, v, causal))
            mem[name].append((T, mb))
            cells.append("OOM" if mb is None else f"{mb:9.1f}")
            append_csv(args.csv, info | {"kind": "mem", "impl": name, "T": T, "causal": causal,
                                         "extra_mib": "OOM" if mb is None else round(mb, 2), "ms": ""})
        print(f"{T:6d} | " + " | ".join(f"{c:>9s}" for c in cells))
        del q, k, v

    T = args.time_T
    q, k, v = _qkv(T)
    print(f"\ntime per forward at T = {T} (causal, GPU time, median):")
    for name, fn in IMPLS.items():
        ms = bench_gpu_us(lambda: fn(q, k, v, causal), warmup=50, rep=1000) / 1e3
        print(f"  {name:5s} {ms:8.2f} ms")
        append_csv(args.csv, info | {"kind": "time", "impl": name, "T": T, "causal": causal, "extra_mib": "",
                                     "ms": round(ms, 3)})
    plot(mem, info, args.plot)


def plot(mem, info, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, pts in mem.items():
        good = [(T, mb) for T, mb in pts if mb is not None]
        if good:
            ax.plot(*zip(*good), marker="o", label=name)
    for name, pts in mem.items():           # mark runs that ran out of memory at the top of the plot
        for T, mb in pts:
            if mb is None:
                ax.annotate(f"{name}: OOM", xy=(T, 1), xycoords=("data", "axes fraction"), xytext=(0, -14),
                            textcoords="offset points", ha="center", fontsize=8, color="red")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    Ts = [T for T, _ in next(iter(mem.values()))]
    ax.set_xticks(Ts)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("T (sequence length), B = 1, nh = 12, d = 64, fp32, causal")
    ax.set_ylabel("peak extra memory (MiB, log scale)")
    ax.set_title(f"Attention forward memory on {info['device']}: naive vs tiled vs SDPA")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"[plot] saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["correct"], default=None)
    p.add_argument("--time-T", type=int, default=4096)
    p.add_argument("--csv", default="02_kernels/results/flash_mem.csv")
    p.add_argument("--plot", default="02_kernels/results/flash_mem.png")
    args = p.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU; on the Mac run: pytest -q tests/test_flash_fwd.py")
    if not correctness():
        sys.exit("fix the TODO(you) lines in flash_attn_fwd before measuring anything")
    if args.only != "correct":
        sweep(args)


if __name__ == "__main__":
    main()
