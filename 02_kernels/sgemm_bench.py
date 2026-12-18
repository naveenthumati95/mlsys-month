"""
SGEMM kernels (02_kernels/csrc/sgemm.cu) vs cuBLAS (torch.mm in fp32), on square sizes.

Run from mlsys-month/ on a CUDA GPU (Colab T4):
  python 02_kernels/sgemm_bench.py                         # kernels 1,2 + cuBLAS at 1024, 2048, 4096
  python 02_kernels/sgemm_bench.py --only correct          # build + registers + correctness only
  python 02_kernels/sgemm_bench.py --kernels 1,2,3 --plot   # Day 3: all kernels + results/sgemm.png
  python 02_kernels/sgemm_bench.py --kernels 1,2,3,4,5 --csv 02_kernels/results/sgemm_k45.csv \
      --plot 02_kernels/results/sgemm_k45.png               # extra: register-blocked kernels 4-5 too

FLOPs = 2·M·N·K (one multiply + one add per term of each dot product). GFLOP/s = FLOPs / GPU time.
GPU time: CUDA events, L2 flushed before each call, median (mlsys/cuda_ext.py). Every row goes to
results/sgemm.csv with the kernel's registers per thread and static shared memory per block. The [ptxas]
lines also print the resulting blocks per SM (occupancy), computed from the GPU's per-SM limits.
On the T4 there is no TF32, so torch.mm in fp32 runs true fp32 FMAs: a fair baseline.
"""
import argparse
import sys

import torch

from mlsys.cuda_ext import PEAK_FP32, bench_gpu_us, gflops, load_cuda, resource_usage
from mlsys.perf import append_csv, run_info

CU = "02_kernels/csrc/sgemm.cu"
KERNEL_NAMES = {1: "sgemm_k1_naive", 2: "sgemm_k2_coalesced", 3: "sgemm_k3_smem",
                4: "sgemm_k4_blocktile1d", 5: "sgemm_k5_blocktile2d"}
THREADS = {1: 1024, 2: 1024, 3: 1024, 4: 512, 5: 256}  # threads per block, as launched in sgemm.cu
MAX_BLOCKS_PER_SM = {(7, 5): 16, (8, 0): 32, (8, 6): 16, (8, 9): 24, (9, 0): 32}


def occupancy(threads: int, regs: int, smem: int) -> tuple[int, int, str]:
    """
    Resident blocks per SM for a kernel, and which limit binds: threads, registers, shared memory or blocks.
    Registers are allocated per warp in chunks of 256 (so regs/thread is effectively rounded up to a
    multiple of 8). Returns (blocks per SM, resident warps per SM, binding limit).
    """
    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    max_threads = getattr(props, "max_threads_per_multi_processor", 1024)
    max_regs = getattr(props, "regs_per_multiprocessor", 65536)
    max_smem = getattr(props, "shared_memory_per_multiprocessor", 65536)
    regs_per_warp = -(-regs * 32 // 256) * 256
    warps = threads // 32
    limits = {
        "threads": max_threads // threads,
        "registers": (max_regs // regs_per_warp) // warps if regs else 99,
        "shared memory": max_smem // smem if smem else 99,
        "blocks": MAX_BLOCKS_PER_SM.get(cc, 16),
    }
    binding = min(limits, key=limits.get)
    return limits[binding], limits[binding] * warps, binding


def correctness(ext, kernels) -> bool:
    ok = True
    # square, non-multiples of 32 in every dimension, and thin shapes
    for M, K, N in [(1024, 1024, 1024), (100, 70, 130), (513, 257, 1025), (1, 4096, 33), (77, 1, 5)]:
        A = torch.randn(M, K, device="cuda")
        B = torch.randn(K, N, device="cuda")
        ref = A @ B
        # Keep every output of this shape alive until the next shape: C comes from torch::empty, and the
        # caching allocator could otherwise hand a kernel the freed buffer that still holds an earlier
        # kernel's correct result, so a kernel that writes nothing would pass.
        outs = []
        for k in kernels:
            out = ext.sgemm(A, B, k)
            outs.append(out)
            err = (out - ref).abs().max().item()
            good = torch.allclose(out, ref, rtol=1e-3, atol=1e-3)
            ok &= good
            if not good:
                print(f"  kernel {k}  (M,K,N)=({M},{K},{N})  max abs err {err:.3g}  FAIL")
    print("correctness:", "PASS (all shapes, all kernels)" if ok else "FAIL (see rows above)")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kernels", default="1,2", help="comma-separated kernel ids from sgemm.cu")
    p.add_argument("--sizes", default="1024,2048,4096")
    p.add_argument("--only", choices=["correct"], default=None)
    p.add_argument("--csv", default="02_kernels/results/sgemm.csv")
    p.add_argument("--verbose_build", action="store_true")
    p.add_argument("--plot", default=None, nargs="?", const="02_kernels/results/sgemm.png",
                   help="save GFLOP/s vs size for this run (default path results/sgemm.png)")
    args = p.parse_args()
    kernels = [int(k) for k in args.kernels.split(",")]
    sizes = [int(s) for s in args.sizes.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = False  # no-op on the T4; keeps the baseline fp32 elsewhere

    ext = load_cuda("sgemm", CU, ["sgemm"], verbose=args.verbose_build)
    usage = resource_usage(ext)
    for k in kernels:
        u = usage.get(KERNEL_NAMES[k], {})
        line = (f"[ptxas] kernel {k} ({KERNEL_NAMES[k]}): {THREADS[k]} threads/block, "
                f"{u.get('regs', '?')} registers/thread, {u.get('smem', '?')} B static shared memory/block")
        if u:
            blocks, warps, binding = occupancy(THREADS[k], u["regs"], u["smem"])
            line += f" → {blocks} block(s)/SM = {warps} warps (limited by {binding})"
        print(line)
    info = run_info("cuda")
    peak = PEAK_FP32.get(info["device"])
    if not correctness(ext, kernels):
        sys.exit("fix the TODO(you) lines in 02_kernels/csrc/sgemm.cu before timing anything")
    if args.only == "correct":
        return

    print(f"\n{info['device']}: fp32 peak {peak / 1e12:.1f} TFLOP/s" if peak else info["device"])
    results = {}  # impl name -> [(n, GFLOP/s)]
    print(f"{'size':>6s} | {'impl':>22s} | {'gpu ms':>9s} {'GFLOP/s':>9s} {'% cuBLAS':>9s} {'% peak':>7s}")
    for n in sizes:
        A, B = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
        flops = 2 * n**3
        rows = [("cuBLAS (torch.mm)", 0, lambda: A @ B)] + [
            (f"{k}: {KERNEL_NAMES[k]}", k, (lambda k=k: ext.sgemm(A, B, k))) for k in kernels
        ]
        cublas_gf = None
        for name, k, fn in rows:
            us = bench_gpu_us(fn, warmup=25, rep=200)
            gf = gflops(flops, us)
            cublas_gf = cublas_gf or gf
            u = usage.get(KERNEL_NAMES.get(k, ""), {})
            print(f"{n:6d} | {name:>22s} | {us / 1e3:9.2f} {gf:9.1f} {100 * gf / cublas_gf:8.1f}% "
                  f"{(100 * gf * 1e9 / peak) if peak else float('nan'):6.1f}%")
            results.setdefault(name, []).append((n, gf))
            append_csv(args.csv, info | {
                "kernel": k, "impl": name, "M": n, "N": n, "K": n, "gpu_us": round(us, 1),
                "gflops": round(gf, 1), "pct_cublas": round(100 * gf / cublas_gf, 1),
                "regs": u.get("regs", ""), "smem": u.get("smem", ""),
            })
        del A, B
    if args.plot:
        plot(results, info, peak, args.plot)


def plot(results, info, peak, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, pts in results.items():
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", label=name)
    if peak:
        ax.axhline(peak / 1e9, color="gray", ls="--", lw=1, label=f"fp32 peak {peak / 1e12:.1f} TFLOP/s")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([n for n, _ in next(iter(results.values()))])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("M = N = K")
    ax.set_ylabel("GFLOP/s (log)")
    ax.set_title(f"SGEMM on {info['device']}: hand-written kernels vs cuBLAS")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"[plot] saved {path}")


if __name__ == "__main__":
    main()
