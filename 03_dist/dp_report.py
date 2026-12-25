"""
Day 4 report, from the files dp_train.py wrote (no GPU needed, no Perfetto SQL needed):
  1. results/bucket_sweep.png: DDP step time vs bucket_cap_mb, with single / naive / bucketed as reference lines
  2. for each trace in results/traces/dp_<mode>.json: how much of the all-reduce (NCCL kernel) time ran while a
     compute kernel was running at the same time (overlapped), and how much ran alone (exposed)

Run from mlsys-month/:   python 03_dist/dp_report.py
"""
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


# ----------------------------------------------------------------------------- 1. bucket sweep plot

def latest(rows, **match):
    rs = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    return rs[-1] if rs else None


def plot_sweep(csv_path: str, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(csv_path) as f:
        rows = [r for r in csv.DictReader(f) if r["device"] != "cpu"]
    sweep = {}
    for r in rows:                                   # the latest DDP run for each cap
        if r["mode"] == "ddp":
            sweep[float(r["bucket_mb"])] = r
    if not sweep:
        print("[dp_report] no DDP rows in the CSV yet: no sweep plot")
        return
    caps = sorted(sweep)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogx(caps, [float(sweep[c]["ms_per_step"]) for c in caps], "o-", label="DDP")
    for c in caps:
        ax.annotate(f"{sweep[c]['n_buckets']} buckets", (c, float(sweep[c]["ms_per_step"])),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    for mode, style in (("single", ":"), ("naive", "--"), ("bucketed", "-.")):
        r = latest(rows, mode=mode)
        if r:
            ax.axhline(float(r["ms_per_step"]), ls=style, color="gray",
                       label=f"{mode}" + (f" ({float(r['bucket_mb']):g} MiB)" if r["bucket_mb"] else "") +
                       f": {float(r['ms_per_step']):.0f} ms")
    ax.set_xlabel("bucket_cap_mb (MiB)"); ax.set_ylabel("ms per step (2×T4, B = 4 per GPU)")
    ax.set_title("DDP bucket size sweep, GPT-2 small")
    ax.grid(True, which="both", alpha=0.3); ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(out, dpi=130)
    print(f"[dp_report] plot: {out}")


# ----------------------------------------------------------------------------- 2. overlap from a trace

def union(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def overlap_stats(path: str) -> dict | None:
    with open(path) as f:
        ev = json.load(f)["traceEvents"]
    kernels = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]
    if not kernels:
        return None
    # one CPU-side annotation per profiled step (the GPU-side copies, cat "gpu_user_annotation", would count twice)
    steps = [e for e in ev if e.get("cat") == "user_annotation" and e.get("name", "").startswith("ProfilerStep#")]
    n_steps = max(1, len(steps))
    nccl = [(e["ts"], e["ts"] + e["dur"]) for e in kernels if "nccl" in e["name"].lower()]
    comp = [(e["ts"], e["ts"] + e["dur"]) for e in kernels if "nccl" not in e["name"].lower()]
    comm_u, comp_u = union(nccl), union(comp)
    both = intersect(comm_u, comp_u)
    step_ms = sum(e["dur"] for e in steps) / n_steps / 1e3 if steps else float("nan")
    return {
        "steps": n_steps, "step_ms": step_ms, "nccl_kernels_per_step": len(nccl) / n_steps,
        "comm_ms": length(comm_u) / n_steps / 1e3, "overlapped_ms": length(both) / n_steps / 1e3,
        "exposed_ms": (length(comm_u) - length(both)) / n_steps / 1e3, "compute_ms": length(comp_u) / n_steps / 1e3,
    }


def main():
    csv_path = os.path.join(RESULTS, "dp.csv")
    if os.path.exists(csv_path):
        plot_sweep(csv_path, os.path.join(RESULTS, "bucket_sweep.png"))
    else:
        print(f"[dp_report] {csv_path} not found: run dp_train.py first")
    traces = sorted(glob.glob(os.path.join(RESULTS, "traces", "dp_*.json")))
    if not traces:
        print("[dp_report] no traces (run dp_train.py with --trace)")
        return
    print(f"\n{'trace':12s} {'step ms':>8s} {'NCCL kernels':>13s} {'comm ms':>8s} {'overlapped':>11s} {'exposed':>8s} {'compute ms':>11s}")
    for t in traces:
        name = os.path.basename(t)[3:-5]
        s = overlap_stats(t)
        if s is None:
            print(f"{name:12s} no GPU kernels in this trace (a CPU run)")
            continue
        pct = 100 * s["overlapped_ms"] / s["comm_ms"] if s["comm_ms"] else 0.0
        print(f"{name:12s} {s['step_ms']:8.1f} {s['nccl_kernels_per_step']:13.1f} {s['comm_ms']:8.1f} "
              f"{s['overlapped_ms']:7.1f} ({pct:3.0f}%) {s['exposed_ms']:8.1f} {s['compute_ms']:11.1f}")
    print("(per step, averaged over the traced steps; comm = time any NCCL kernel was running, overlapped = the part"
          " of it with a compute kernel running too, exposed = the rest)")


if __name__ == "__main__":
    main()
