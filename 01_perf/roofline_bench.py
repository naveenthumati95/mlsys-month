"""
Day 2: checkpoint 2 on real hardware. A big matmul vs GELU on the SAME tensor:
which one is compute-bound and which is memory-bound?

Run from mlsys-month/ (T4 is the real target; the Mac works too, for comparison):
  python 01_perf/roofline_bench.py                    # n=4096, fp16 on CUDA / fp32 on MPS
  python 01_perf/roofline_bench.py --n 2048 --dtype fp32

Do notes.md §2 CLOSED BOOK before running this. Then compare your paper numbers with the table.

For each op, report: time, achieved TFLOP/s, achieved GB/s, and % of the device's peak for each.
Then: AI = FLOPs / bytes. Is AI above or below the ridge point (peak FLOP/s ÷ peak bytes/s)?
"""
import argparse
import time

import torch
import torch.nn.functional as F

from mlsys.perf import append_csv, pick_device, run_info, sync

# (peak FLOP/s for this dtype, peak memory bandwidth B/s). Fill MPS from Day 1; T4 given.
PEAKS = {
    ("Tesla T4", torch.float16): (65e12, 320e9),     # tensor-core fp16 dense, GDDR6
    ("Tesla T4", torch.float32): (8.1e12, 320e9),    # no tensor cores for fp32 on Turing
    ("mps", torch.float32): (4.3e12, 120e9),         # MacBook Air M4, 10-core GPU
    ("mps", torch.float16): (4.3e12, 120e9),         # no big low-precision boost on Apple GPUs
}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def time_op(fn, device: str, warmup: int = 5, iters: int = 20) -> float:
    """
    Mean seconds per call of fn().
    TODO:
      - call fn() `warmup` times (first calls pick kernels / allocate)
      - sync, start clock, call fn() `iters` times back to back, sync, stop clock
      - return elapsed / iters
    Q: why time `iters` calls in one window instead of syncing around each call like StepTimer?
       (hint: how long does ONE GELU on a 4096² tensor take vs. the cost of a sync?)
    """
    raise NotImplementedError


def matmul_cost(n: int, bytes_per_el: int) -> tuple[float, float]:
    """
    (FLOPs, bytes moved) for C = A @ B with A, B, C all (n, n).
    TODO: FLOPs = ?   bytes = read A + read B + write C (assume each touched exactly once: the ideal case)
    """
    raise NotImplementedError


def gelu_cost(n: int, bytes_per_el: int) -> tuple[float, float]:
    """
    (FLOPs, bytes moved) for y = gelu_tanh(x) with x, y (n, n).
    TODO: bytes = read x + write y. FLOPs per element: count the ops in
          0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))  (call tanh ~ a handful; any honest estimate
          in the 10–20 range is fine; the conclusion doesn't depend on it, check that it doesn't)
    """
    raise NotImplementedError


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--dtype", choices=list(DTYPES), default=None, help="default: fp16 on CUDA, fp32 elsewhere")
    p.add_argument("--device", default=None)
    p.add_argument("--csv", default="01_perf/results/roofline.csv")
    args = p.parse_args()

    device = pick_device(args.device)
    dtype = DTYPES[args.dtype] if args.dtype else (torch.float16 if device.startswith("cuda") else torch.float32)
    info = run_info(device)
    peak_flops, peak_bw = PEAKS.get((info["device"], dtype), (None, None))
    n, bpe = args.n, torch.tensor([], dtype=dtype).element_size()

    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)

    cases = {
        "matmul": (lambda: a @ b, matmul_cost(n, bpe)),
        "gelu": (lambda: F.gelu(a, approximate="tanh"), gelu_cost(n, bpe)),
    }
    if peak_flops:
        print(f"{info['device']} {dtype}: peak {peak_flops/1e12:.1f} TFLOP/s, {peak_bw/1e9:.0f} GB/s "
              f"-> ridge point {peak_flops/peak_bw:.0f} FLOP/byte")
    for name, (fn, (flops, nbytes)) in cases.items():
        s = time_op(fn, device)
        # TODO: compute achieved TFLOP/s, GB/s, arithmetic intensity, and (if peaks known) % of each peak.
        #       Print one line per op, then append a CSV row:
        #       append_csv(args.csv, info | {"op": name, "n": n, "dtype": str(dtype), "ms": ..., "tflops": ...,
        #                                    "gbps": ..., "ai": ..., "pct_peak_flops": ..., "pct_peak_bw": ...})
        raise NotImplementedError

    # ✅ check yourself: the matmul should report a big % of peak FLOP/s and a small % of bandwidth;
    #    GELU the opposite. If GELU shows >100% of bandwidth, your bytes or your timing is wrong.


if __name__ == "__main__":
    main()
