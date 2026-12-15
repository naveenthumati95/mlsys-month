"""
Day 1: vector add and 2-D row-bias add, written in CUDA (02_kernels/csrc/vec_add.cu), vs PyTorch.

Run from mlsys-month/ on a CUDA GPU (Colab T4):
  python 02_kernels/vec_add_bench.py                  # everything: correctness, N sweep, block sweep, 2-D
  python 02_kernels/vec_add_bench.py --only nsweep    # one part: correct | nsweep | bsweep | bias

What each part answers (predictions: 02_kernels/notes.md, Day 1):
- correct: do the kernels match a + b and x + bias, including sizes that aren't a multiple of the block?
- nsweep:  time vs N from 2^10 to 2^28 at block 256. Where does the fixed per-launch cost stop mattering,
           and what fraction of the 320 GB/s peak does a large add reach?
- bsweep:  N = 2^26 with block sizes 32 … 1024. Which block sizes are slower, and why?
- bias:    the 2-D kernel at (8192, 8192) with 32 × 8 blocks, vs PyTorch's x + bias.

Bytes counted as the minimum DRAM traffic: vector add = 12 bytes per element (read a, read b, write c);
row-bias add = 8 bytes per element (read x, write y) + 4·N for the bias (read once, then cached).
Every row goes to results/vec_add.csv with both clocks (see mlsys/cuda_ext.py): gpu_us is the kernel's own
time, wall_us is the time per call including the CPU side.
"""
import argparse
import sys

import torch

from mlsys.cuda_ext import PEAK_BW, bench_gpu_us, bench_wall_us, gbps, load_cuda, resource_usage
from mlsys.perf import append_csv, run_info

CU = "02_kernels/csrc/vec_add.cu"


def pct(x, peak):
    return f"{100 * x / peak:5.1f}%" if peak else "  n/a"


def correctness(ext) -> bool:
    ok = True
    for n in [1, 1000, 257, (1 << 20) + 3]:
        a, b = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
        for bs in [32, 256, 1024]:
            err = (ext.vec_add(a, b, bs) - (a + b)).abs().max().item()
            good = err == 0.0
            ok &= good
            if not good:
                print(f"  vec_add      n={n:<8d} block={bs:<5d} max err {err:.3g}  FAIL")
    for M, N in [(1, 1), (1000, 1001), (37, 4099), (8192, 8192)]:
        x, bias = torch.randn(M, N, device="cuda"), torch.randn(N, device="cuda")
        for bx, by in [(32, 8), (16, 16)]:
            err = (ext.row_bias_add(x, bias, bx, by) - (x + bias)).abs().max().item()
            good = err == 0.0
            ok &= good
            if not good:
                print(f"  row_bias_add ({M}, {N}) block=({bx},{by}) max err {err:.3g}  FAIL")
    print("correctness:", "PASS (all sizes, all block shapes, exact match)" if ok else "FAIL (see rows above)")
    return ok


def row(info, part, impl, **kw):
    append_csv(ARGS.csv, info | {"part": part, "impl": impl, **kw})


def nsweep(ext, info, peak):
    print("\nN sweep (block 256). bytes = 12·N. gpu = kernel time (events); wall = per call incl. CPU side.")
    print(f"{'N':>12s} | {'mine gpu µs':>11s} {'wall µs':>8s} {'GB/s':>7s} {'%peak':>6s} | "
          f"{'torch gpu µs':>12s} {'wall µs':>8s} {'GB/s':>7s}")
    for e in range(10, 29, 2):
        n = 1 << e
        a, b = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
        nbytes = 12 * n
        g_m, w_m = bench_gpu_us(lambda: ext.vec_add(a, b, 256)), bench_wall_us(lambda: ext.vec_add(a, b, 256))
        g_t, w_t = bench_gpu_us(lambda: a + b), bench_wall_us(lambda: a + b)
        print(f"{'2^' + str(e):>12s} | {g_m:11.1f} {w_m:8.1f} {gbps(nbytes, g_m):7.1f} {pct(gbps(nbytes, g_m) * 1e9, peak)} | "
              f"{g_t:12.1f} {w_t:8.1f} {gbps(nbytes, g_t):7.1f}")
        for impl, g, w in [("mine", g_m, w_m), ("torch", g_t, w_t)]:
            row(info, "nsweep", impl, N=n, block=256 if impl == "mine" else "", gpu_us=round(g, 2),
                wall_us=round(w, 2), gbps=round(gbps(nbytes, g), 1))
        del a, b


def bsweep(ext, info, peak):
    n = 1 << 26
    a, b = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
    nbytes = 12 * n
    print(f"\nBlock-size sweep at N = 2^26 ({nbytes / 1e6:.0f} MB moved per call)")
    print(f"{'block':>6s} | {'gpu µs':>8s} {'GB/s':>7s} {'%peak':>6s}")
    for bs in [32, 64, 128, 256, 512, 1024]:
        g = bench_gpu_us(lambda: ext.vec_add(a, b, bs))
        print(f"{bs:6d} | {g:8.1f} {gbps(nbytes, g):7.1f} {pct(gbps(nbytes, g) * 1e9, peak)}")
        row(info, "bsweep", "mine", N=n, block=bs, gpu_us=round(g, 2), wall_us="", gbps=round(gbps(nbytes, g), 1))


def bias(ext, info, peak):
    M = N = 8192
    x, bvec = torch.randn(M, N, device="cuda"), torch.randn(N, device="cuda")
    nbytes = 8 * M * N + 4 * N
    print(f"\n2-D row-bias add, ({M}, {N}), {nbytes / 1e6:.0f} MB moved per call")
    print(f"{'impl':>14s} | {'gpu µs':>8s} {'GB/s':>7s} {'%peak':>6s}")
    for impl, fn in [("mine (32x8)", lambda: ext.row_bias_add(x, bvec, 32, 8)), ("torch x + b", lambda: x + bvec)]:
        g = bench_gpu_us(fn)
        print(f"{impl:>14s} | {g:8.1f} {gbps(nbytes, g):7.1f} {pct(gbps(nbytes, g) * 1e9, peak)}")
        row(info, "bias", impl, N=M * N, block="32x8" if impl.startswith("mine") else "", gpu_us=round(g, 2),
            wall_us="", gbps=round(gbps(nbytes, g), 1))


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["correct", "nsweep", "bsweep", "bias"], default=None)
    p.add_argument("--csv", default="02_kernels/results/vec_add.csv")
    p.add_argument("--verbose_build", action="store_true", help="print the full nvcc/ptxas log")
    ARGS = p.parse_args()

    ext = load_cuda("vec_add", CU, ["vec_add", "row_bias_add"], verbose=ARGS.verbose_build)
    for k, v in resource_usage(ext).items():
        print(f"[ptxas] {k}: {v['regs']} registers/thread, {v['smem']} B static shared memory/block")
    info = run_info("cuda")
    peak = PEAK_BW.get(info["device"])
    print(f"{info['device']}: peak DRAM bandwidth {peak / 1e9:.0f} GB/s" if peak else info["device"])

    if not correctness(ext):
        sys.exit("fix the TODO(you) lines in 02_kernels/csrc/vec_add.cu before timing anything")
    parts = [ARGS.only] if ARGS.only else ["nsweep", "bsweep", "bias"]
    for part in parts:
        if part != "correct":
            globals()[part](ext, info, peak)


if __name__ == "__main__":
    main()
