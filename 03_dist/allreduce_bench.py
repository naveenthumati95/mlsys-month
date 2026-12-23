"""
Collectives on two T4s, measured and fitted with the α–β model (Week 3 Day 3).

Ring all-reduce over p ranks of an n-byte buffer:   T(n) = 2(p - 1)·α + 2(p - 1)/p · n·β
  α = fixed latency per ring step (µs), β = seconds per byte (1 / link bandwidth).
All-gather and reduce-scatter are one half of it:    T(n) = (p - 1)·α + (p - 1)/p · n·β   (n = the full buffer)

What it does (all ranks take part, rank 0 prints and writes):
  1. sweeps all_reduce over fp32 buffers from 4 KiB to 512 MiB and times each size with your time_collective
  2. times all_gather and reduce_scatter at a few sizes
  3. times your ring_all_reduce against NCCL's all_reduce at a few sizes
  4. fits α and β to the all_reduce sweep with your fit_alpha_beta, prints the fit and the crossover size,
     and compares every measured point with your ring_time
  -> results/allreduce.csv (one row per op and size) and results/allreduce.png

Run from mlsys-month/:
  torchrun --standalone --nproc_per_node=2 03_dist/allreduce_bench.py                 # Kaggle 2×T4 (NCCL)
  NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 03_dist/allreduce_bench.py --tag p2p_off
  torchrun --standalone --nproc_per_node=2 03_dist/allreduce_bench.py --quick         # Mac/CPU dry run (gloo)
Tests: pytest -q tests/test_alphabeta.py
"""
import argparse
import csv
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, HERE)


# ----------------------------------------------------------------------------- your part

def time_collective(fn, *, warmup: int = 5, iters: int = 20) -> float:

    for _ in range(warmup):
        fn()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    dist.barrier()

    times = []

    for _ in range(iters):
        dist.barrier()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        fn()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        dist.barrier()

        end = time.perf_counter()

        # Local elapsed time
        elapsed = end - start

        # Use a device compatible with the process group
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl"
            else torch.device("cpu")
        )

        t = torch.tensor(elapsed, dtype=torch.float64, device=device)

        # Get the slowest rank's elapsed time
        dist.all_reduce(t, op=dist.ReduceOp.MAX)

        times.append(t.item())

    return sum(times) / len(times) * 1e6


def fit_alpha_beta(sizes: list[int], times_us: list[float], p: int) -> tuple[float, float, float]:
    """TODO(you)
    What: the least-squares fit of the ring all-reduce model T(n) = 2(p - 1)·α + 2(p - 1)/p · n·β to measured
          all-reduce times, in relative error (a 10% miss at 4 KiB counts as much as a 10% miss at 512 MiB).
    Takes: sizes     buffer sizes in bytes
           times_us  the measured time for each size, in µs
           p         number of ranks
    Returns: (alpha_us, beta_s_per_byte, busbw_GBps), where busbw_GBps = 1 / β in GB/s (1 GB = 1e9 bytes).
    Least squares in relative error: the model T = a·α + b·n·β is linear in (α, β), so each size gives one row
    [a, b·n] · [α, β] ≈ T. Dividing the row and its target by T turns "minimize the µs error" (ruled by the
    512 MiB points, where 5% noise is thousands of µs) into "minimize the % error" (every size counts equally).
    """
    t = torch.tensor(times_us, dtype=torch.float64)                       # measured µs
    n = torch.tensor(sizes, dtype=torch.float64)                          # bytes
    a = 2 * (p - 1)                                                       # ring steps: α is paid once per step
    b = 2 * (p - 1) / p                                                   # bytes each rank sends, per buffer byte
    A = torch.stack([torch.full_like(n, a), b * n * 1e6], dim=1)          # columns for α (µs) and β (s/byte → µs)
    target = torch.ones_like(t)                                           # T / T = 1 for every row
    sol = torch.linalg.lstsq(A / t[:, None], target[:, None]).solution.squeeze(1)
    alpha_us, beta = sol[0].item(), sol[1].item()
    return alpha_us, beta, 1 / beta / 1e9


def ring_time(n_bytes: float, p: int, alpha_us: float, beta_s_per_byte: float, op: str = "all_reduce") -> float:
    """TODO(you)
    What: the α–β prediction, in µs, for one ring collective over p ranks on an n_bytes buffer.
    Takes: op  "all_reduce", "all_gather" or "reduce_scatter". For all_gather n_bytes is the gathered output,
               for reduce_scatter the full input (both p times one rank's slice).
    Returns: µs.
    Done when: pytest -q tests/test_alphabeta.py -k ring_time
    """
    t_allreduce = 2 * (p-1) * alpha_us + (2 * ((p-1) / p) * n_bytes * beta_s_per_byte) * 1e6
    if(op == "all_reduce"):
        return t_allreduce
    else:
        return t_allreduce / 2


# ----------------------------------------------------------------------------- plumbing

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--min_kib", type=int, default=4)
    p.add_argument("--max_mib", type=int, default=512)
    p.add_argument("--quick", action="store_true", help="CPU/gloo dry run: up to 4 MiB, few iterations")
    p.add_argument("--tag", default="", help="free text stored in the CSV, e.g. p2p_off")
    p.add_argument("--csv", default=os.path.join(RESULTS, "allreduce.csv"))
    p.add_argument("--plot", default=os.path.join(RESULTS, "allreduce.png"))
    return p.parse_args()


def iters_for(n_bytes: int, quick: bool) -> tuple[int, int]:
    """(warmup, iters): many calls for small buffers (noisy), few for big ones (slow)."""
    if quick:
        return 2, 5
    iters = int(min(200, max(10, 2e9 / max(n_bytes, 1) / 20)))
    return 5, iters


def sizes_bytes(args) -> list[int]:
    lo, hi = args.min_kib * 1024, (4 if args.quick else args.max_mib) * 2**20
    out, n = [], lo
    while n <= hi:
        out.append(n)
        n *= 2
    return out


def main():
    from mlsys.dist import cleanup, print0, reduce_scatter, setup

    args = get_args()
    rank, p, device = setup()
    on_gpu = device.startswith("cuda")
    info = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "device": torch.cuda.get_device_name() if on_gpu else "cpu",
        "backend": dist.get_backend(), "p": p, "torch": torch.__version__,
        "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE", ""), "tag": args.tag,
    }
    print0(f"[allreduce_bench] p = {p}, backend {info['backend']}, device {info['device']}, "
           f"NCCL_P2P_DISABLE={info['nccl_p2p_disable'] or 'unset'}")
    rows = []

    def record(op, n, us):
        algbw = n / (us * 1e-6) / 1e9
        factor = {"all_reduce": 2 * (p - 1) / p}.get(op.split(":")[0], (p - 1) / p)
        rows.append({**info, "op": op, "bytes": n, "us": round(us, 2),
                     "algbw_GBps": round(algbw, 3), "busbw_GBps": round(algbw * factor, 3)})
        print0(f"  {op:22s} {n / 2**20:10.3f} MiB  {us:11.1f} µs  algbw {algbw:7.2f}  busbw {algbw * factor:7.2f} GB/s")

    # 1. all_reduce sweep
    print0("all_reduce sweep:")
    for n in sizes_bytes(args):
        x = torch.ones(n // 4, device=device)
        w, it = iters_for(n, args.quick)
        record("all_reduce", n, time_collective(lambda: dist.all_reduce(x), warmup=w, iters=it))
        del x

    # 2. all_gather and reduce_scatter at a few sizes (n = full buffer)
    print0("all_gather / reduce_scatter:")
    for n in ([2**20] if args.quick else [2**20, 16 * 2**20, 128 * 2**20]):
        full = torch.ones(n // 4, device=device)
        shard = torch.ones(n // 4 // p, device=device)
        w, it = iters_for(n, args.quick)
        record("all_gather", n, time_collective(lambda: dist.all_gather_into_tensor(full, shard), warmup=w, iters=it))
        record("reduce_scatter", n, time_collective(lambda: reduce_scatter(shard, full), warmup=w, iters=it))
        del full, shard

    # 3. your ring vs NCCL
    print0("ring_all_reduce (yours) vs dist.all_reduce:")
    from ring_allreduce import ring_all_reduce
    for n in ([2**16, 2**20] if args.quick else [2**16, 2**20, 16 * 2**20, 128 * 2**20]):
        x = torch.ones(n // 4, device=device)
        w, it = iters_for(n, args.quick)
        record("ring_all_reduce:yours", n, time_collective(lambda: ring_all_reduce(x), warmup=w, iters=it))
        record("all_reduce:same_size", n, time_collective(lambda: dist.all_reduce(x), warmup=w, iters=it))
        del x

    # 4. fit and compare
    sweep = [r for r in rows if r["op"] == "all_reduce"]
    fit = None
    try:
        a_us, beta, bus = fit_alpha_beta([r["bytes"] for r in sweep], [r["us"] for r in sweep], p)
        fit = (a_us, beta)
        cross = a_us * 1e-6 * p / beta  # 2(p-1)α = 2(p-1)/p · n · β  ->  n = p·α/β
        print0(f"\nfit: α = {a_us:.2f} µs per step, β = {beta:.3e} s/byte -> busbw {bus:.2f} GB/s; "
               f"latency = bandwidth term at n ≈ {cross / 2**10:.0f} KiB")
        for r in rows:
            op = r["op"].split(":")[0].replace("ring_all_reduce", "all_reduce")
            r["model_us"] = round(ring_time(r["bytes"], p, a_us, beta, op), 2)
            r["fit_alpha_us"], r["fit_busbw_GBps"] = round(a_us, 3), round(bus, 3)
        print0(f"{'op':22s} {'MiB':>10s} {'measured µs':>12s} {'model µs':>10s} {'err':>7s}")
        for r in rows:
            print0(f"{r['op']:22s} {r['bytes'] / 2**20:10.3f} {r['us']:12.1f} {r['model_us']:10.1f} "
                   f"{100 * (r['us'] - r['model_us']) / r['model_us']:+6.0f}%")
    except NotImplementedError:
        print0("[allreduce_bench] fit_alpha_beta / ring_time are still TODOs: no fit, no model column.")

    if rank == 0:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        cols = list(dict.fromkeys(k for r in rows for k in r))
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols, restval="")
            if new:
                wr.writeheader()
            wr.writerows(rows)
        print0(f"[allreduce_bench] {len(rows)} rows appended to {args.csv}")
        if on_gpu:
            plot(args.csv, args.plot)
    cleanup()


def plot(csv_path: str, out: str):
    """All all_reduce sweeps in the CSV (one line per tag), with each sweep's fitted model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(csv_path) as f:
        rows = [r for r in csv.DictReader(f) if r["op"] == "all_reduce" and r["device"] != "cpu"]
    groups = {}
    for r in rows:
        groups.setdefault((r["date"], r["tag"] or "default"), []).append(r)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for (date, tag), rs in groups.items():
        xs = [int(r["bytes"]) for r in rs]
        line, = ax1.loglog(xs, [float(r["us"]) for r in rs], "o", ms=4, label=f"{tag} ({date})")
        if rs[0].get("model_us"):
            ax1.loglog(xs, [float(r["model_us"]) for r in rs], "-", color=line.get_color(), alpha=0.7,
                       label=f"fit: α={float(rs[0]['fit_alpha_us']):.1f} µs, busbw={float(rs[0]['fit_busbw_GBps']):.1f} GB/s")
        ax2.semilogx(xs, [float(r["busbw_GBps"]) for r in rs], "o-", ms=4, color=line.get_color(), label=tag)
    ax1.set_xlabel("bytes per rank"); ax1.set_ylabel("µs per all_reduce"); ax1.set_title("all_reduce time (2 ranks)")
    ax2.set_xlabel("bytes per rank"); ax2.set_ylabel("GB/s"); ax2.set_title("bus bandwidth")
    for ax in (ax1, ax2):
        ax.grid(True, which="both", alpha=0.3); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"[allreduce_bench] plot: {out}")


if __name__ == "__main__":
    main()
