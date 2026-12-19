"""
Row-wise softmax as one fused Triton kernel, vs three PyTorch baselines.

Run from mlsys-month/ on a CUDA GPU (Colab T4):
  python 02_kernels/softmax_triton.py --only correct     # correctness only (several N, incl. non-powers of 2)
  python 02_kernels/softmax_triton.py                    # correctness + N sweep + results/softmax.csv + softmax.png

The four implementations (x is (M, N) fp32, softmax over each row):
- triton:   one program per row; the row is loaded once into registers, max / exp / sum / divide happen
            there, and the result is written once.
- naive:    the same math written as separate PyTorch ops (max, subtract, exp, sum, divide). Each op is
            its own kernel that reads its input from DRAM and writes its output back.
- torch:    torch.softmax, PyTorch's own hand-written fused CUDA kernel (already one kernel).
- compiled: torch.compile(naive): Inductor fuses the naive ops into a generated Triton kernel.

GB/s is "effective bandwidth": the minimum bytes any softmax must move (read x once, write y once:
2·M·N·4 bytes) divided by the measured time. A kernel that moves extra bytes shows up as lower GB/s.
"""
import argparse
import sys

import torch
import triton
import triton.language as tl

from mlsys.cuda_ext import PEAK_BW, bench_gpu_us
from mlsys.perf import append_csv, run_info


@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    # One program instance handles one whole row. BLOCK_SIZE is the next power of 2 >= n_cols
    # (tl.arange needs a power of 2), so the last BLOCK_SIZE - n_cols lanes are past the end of the row.
    row = tl.program_id(0)
    row_in = in_ptr + row * in_row_stride    # pointer to this row's first element
    row_out = out_ptr + row * out_row_stride

    offs = tl.arange(0, BLOCK_SIZE)          # column offsets 0 .. BLOCK_SIZE-1 within the row
    # TODO(you): mask that is True for the offsets that are real columns of the row.
    mask = offs < n_cols
    # TODO(you): masked load of the row (tl.load with mask= and other=); masked-out lanes get -inf.
    x = tl.load(row_in + offs, mask=mask, other=-float('inf'))
    # TODO(you): numerically stable softmax of x: subtract the row max (tl.max), exp (tl.exp),
    # sum (tl.sum), divide.
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    # TODO(you): masked store of y to row_out + offs (the mask above).
    tl.store(row_out + offs, y, mask=mask)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.dim() == 2 and x.stride(1) == 1
    M, N = x.shape
    y = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(N)
    # More warps for longer rows, so each thread holds fewer elements (Triton tutorial 02's heuristic).
    num_warps = 4 if BLOCK_SIZE < 2048 else (8 if BLOCK_SIZE < 4096 else 16)
    softmax_kernel[(M,)](y, x, x.stride(0), y.stride(0), N, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
    return y


def softmax_naive(x: torch.Tensor) -> torch.Tensor:
    x_max = x.max(dim=1, keepdim=True).values
    z = x - x_max
    num = torch.exp(z)
    den = num.sum(dim=1, keepdim=True)
    return num / den


softmax_compiled = torch.compile(softmax_naive, dynamic=False)


def correctness() -> bool:
    ok = True
    for M, N in [(1, 1), (7, 5), (128, 1000), (64, 1823), (4096, 256), (1000, 4099), (32, 16384)]:
        x = torch.randn(M, N, device="cuda") * 5
        ref = torch.softmax(x, dim=1)
        y = softmax_triton(x)
        good = torch.allclose(y, ref, rtol=1e-5, atol=1e-6)
        ok &= good
        if not good:
            print(f"  ({M}, {N})  max abs err {(y - ref).abs().max().item():.3g}  FAIL")
    # stability: huge values must not overflow exp
    x = torch.tensor([[1000.0, 1001.0, 1002.0]], device="cuda")
    good = torch.allclose(softmax_triton(x), torch.softmax(x, 1))
    ok &= good
    if not good:
        print("  large inputs (1000, 1001, 1002): FAIL (subtract the row max before exp)")
    print("correctness:", "PASS (all shapes, incl. non-powers of 2 and large inputs)" if ok else "FAIL (see rows above)")
    return ok


def sweep(args):
    info = run_info("cuda")
    peak = PEAK_BW.get(info["device"])
    M = args.rows
    impls = {"triton": softmax_triton, "naive": softmax_naive, "torch": lambda x: torch.softmax(x, dim=1),
             "compiled": softmax_compiled}
    results = {k: [] for k in impls}
    print(f"\n{info['device']}: M = {M} rows, fp32; GB/s = 2·M·N·4 / time" + (f" (peak {peak / 1e9:.0f})" if peak else ""))
    print(f"{'N':>6s} | " + " | ".join(f"{k:>16s}" for k in impls))
    for N in [256, 512, 1024, 2048, 4096, 8192, 16384]:
        x = torch.randn(M, N, device="cuda")
        nbytes = 2 * M * N * 4
        cells = []
        for name, fn in impls.items():
            fn(x)  # compile / warm up outside the timing
            us = bench_gpu_us(lambda: fn(x))
            gbps = nbytes / (us * 1e-6) / 1e9
            results[name].append((N, gbps))
            cells.append(f"{us:7.1f} µs {gbps:5.0f}")
            append_csv(args.csv, info | {"impl": name, "M": M, "N": N, "gpu_us": round(us, 2), "gbps": round(gbps, 1)})
        print(f"{N:6d} | " + " | ".join(f"{c:>16s}" for c in cells))
        del x
    plot(results, info, peak, M, args.plot)


def plot(results, info, peak, M, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, pts in results.items():
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", label=name)
    if peak:
        ax.axhline(peak / 1e9, color="gray", ls="--", lw=1, label=f"DRAM peak {peak / 1e9:.0f} GB/s")
    ax.set_xscale("log", base=2)
    ax.set_xticks([n for n, _ in next(iter(results.values()))])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(f"N (row length), M = {M} rows, fp32")
    ax.set_ylabel("effective GB/s (2·M·N·4 B / time)")
    ax.set_title(f"Row softmax on {info['device']}: fused Triton vs PyTorch")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"[plot] saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["correct"], default=None)
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--csv", default="02_kernels/results/softmax.csv")
    p.add_argument("--plot", default="02_kernels/results/softmax.png")
    args = p.parse_args()
    if not correctness():
        sys.exit("fix the TODO(you) lines in softmax_kernel before timing anything")
    if args.only != "correct":
        sweep(args)


if __name__ == "__main__":
    main()
