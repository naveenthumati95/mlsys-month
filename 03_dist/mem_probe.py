"""
Where training memory goes, phase by phase (Week 3 Day 1).

Runs a few real training steps of GPT-2 (fp32, AdamW) and records torch.cuda.memory_allocated() after
every phase, next to the prediction from mlsys/memcalc.py:

  phase            what is alive (static part)                    prediction
  init             weights + buffers                              weights + buffers
  forward          + activations + logits + loss                  (no prediction until Day 2)
  backward         + grads (activations freed)                    weights + buffers + grads
  step             + AdamW state (created at the first step)      weights + buffers + grads + optim
  zero_grad        grads freed (set_to_none=True)                 weights + buffers + optim

It also records memory_reserved() (the caching allocator), the peak of each step (max_memory_allocated)
and, at the end, the device-wide used memory from cudaMemGetInfo, which is what nvidia-smi shows.

Run from mlsys-month/ (Colab T4):
  python 03_dist/mem_probe.py                     # fp32, manual attention, B=4, T=1024, 2 steps
  python 03_dist/mem_probe.py --attn sdpa         # same with SDPA (activations differ, static doesn't)
Output: results/mem_probe.csv (one row per phase) and results/mem_snapshot.pickle.
Open the snapshot by dragging it onto https://pytorch.org/memory_viz ("Active Memory Timeline").

The batch is random token ids: memory doesn't depend on the data, and it saves loading tiktoken.
x and y are (B, T) int64 = 2 * 32 KiB at B=4, T=1024, which shows up in every row (too small to matter).
"""
import argparse
import csv
import os
import sys

import torch

from mlsys.gpt import GPT, GPTConfig
from mlsys.memcalc import mib, static_memory
from mlsys.perf import run_info

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--vocab", type=int, default=50304)
    p.add_argument("--attn", choices=["manual", "sdpa"], default="manual")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--snapshot", default=os.path.join(RESULTS, "mem_snapshot.pickle"),
                   help="'' to skip the memory_viz snapshot")
    p.add_argument("--csv", default=os.path.join(RESULTS, "mem_probe.csv"))
    p.add_argument("--device", default=None, help="default: cuda. 'cpu' only checks that the script runs")
    return p.parse_args()


class Probe:
    """memory_allocated / memory_reserved in bytes, or zeros off CUDA (so the script can be dry-run on CPU)."""

    def __init__(self, device: str):
        self.cuda = device.startswith("cuda")

    def allocated(self) -> int:
        return torch.cuda.memory_allocated() if self.cuda else 0

    def reserved(self) -> int:
        return torch.cuda.memory_reserved() if self.cuda else 0

    def peak(self) -> int:
        return torch.cuda.max_memory_allocated() if self.cuda else 0

    def reset_peak(self) -> None:
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()

    def device_used(self) -> int:
        if not self.cuda:
            return 0
        free, total = torch.cuda.mem_get_info()
        return total - free

    def sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()


def predictions(cfg: GPTConfig) -> dict[str, float | None]:
    """Predicted allocated MiB per phase from your static_memory (None until it's implemented)."""
    try:
        s = static_memory(cfg)  # fp32 weights, fp32 grads, fp32 AdamW (m, v): this script's recipe
    except NotImplementedError:
        print("[mem_probe] static_memory() is still a TODO: the 'predicted' column stays empty.")
        return {}
    base = s["weights"] + s["buffers"]
    return {
        "init": mib(base),
        "backward": mib(base + s["grads"]),
        "step@1": mib(base + s["grads"] + s["optim"]),
        "step": mib(base + s["grads"] + s["optim"]),
        "zero_grad": mib(base + s["optim"]),
    }


def main():
    args = get_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not device.startswith("cuda"):
        print(f"[mem_probe] running on {device}: memory columns will be 0 (dry run only)")
    cfg = GPTConfig(vocab_size=args.vocab, attn_impl=args.attn)
    if device == "cpu" and args.T > 128:
        # dry run: tiny shapes so it finishes in seconds
        args.B, args.T = 2, 64
        cfg = GPTConfig(vocab_size=args.vocab, attn_impl=args.attn, n_layer=2)
    probe = Probe(device)
    pred = predictions(cfg)
    info = run_info(device)
    rows = []

    def record(phase: str, step: int):
        probe.sync()
        p = pred.get("step@1" if (phase == "step" and step == 1) else phase)
        row = {**info, "B": args.B, "T": args.T, "vocab": args.vocab, "attn": args.attn,
               "step": step, "phase": phase,
               "allocated_mib": round(mib(probe.allocated()), 1),
               "reserved_mib": round(mib(probe.reserved()), 1),
               "predicted_mib": round(p, 1) if p is not None else "",
               "step_peak_mib": "", "device_used_mib": ""}
        rows.append(row)
        return row

    if args.snapshot and probe.cuda:
        torch.cuda.memory._record_memory_history(max_entries=200_000)

    torch.manual_seed(0)
    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    record("init", 0)

    g = torch.Generator().manual_seed(0)
    for step in range(1, args.steps + 1):
        x = torch.randint(0, args.vocab, (args.B, args.T), generator=g).to(device)
        y = torch.randint(0, args.vocab, (args.B, args.T), generator=g).to(device)
        probe.reset_peak()
        logits, loss = model(x, y)
        record("forward", step)
        del logits                     # don't let a variable keep the (B, T, V) logits alive into backward and beyond
        loss.backward()
        del loss                       # the loss scalar holds nothing big, but drop it so the rows are clean
        record("backward", step)
        optimizer.step()
        record("step", step)
        optimizer.zero_grad(set_to_none=True)
        last = record("zero_grad", step)
        last["step_peak_mib"] = round(mib(probe.peak()), 1)
    rows[-1]["device_used_mib"] = round(mib(probe.device_used()), 1)

    # ---- print: measured vs predicted, then the three numbers of P3
    print(f"\nGPT-2 vocab={args.vocab} attn={args.attn} B={args.B} T={args.T}, fp32 + AdamW, device {info['device']}")
    print(f"{'step':>4} {'phase':10s} {'allocated':>10s} {'predicted':>10s} {'diff':>8s} {'reserved':>10s}   (MiB)")
    for r in rows:
        pr = r["predicted_mib"]
        diff = f"{r['allocated_mib'] - pr:+8.1f}" if pr != "" else f"{'':8s}"
        prs = f"{pr:10.1f}" if pr != "" else f"{'—':>10s}"
        print(f"{r['step']:>4} {r['phase']:10s} {r['allocated_mib']:10.1f} {prs} {diff} {r['reserved_mib']:10.1f}")
    for r in rows:
        if r["step_peak_mib"] != "":
            print(f"step {r['step']} peak allocated: {r['step_peak_mib']:.1f} MiB")
    last = rows[-1]
    print(f"\nend of step {args.steps}: allocated {last['allocated_mib']:.1f} | reserved {last['reserved_mib']:.1f} | "
          f"device used (≈ nvidia-smi) {last['device_used_mib']:.1f} MiB")

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    new = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"[mem_probe] {len(rows)} rows appended to {args.csv}")

    if args.snapshot and probe.cuda:
        os.makedirs(os.path.dirname(args.snapshot), exist_ok=True)
        torch.cuda.memory._dump_snapshot(args.snapshot)
        torch.cuda.memory._record_memory_history(enabled=None)
        print(f"[mem_probe] snapshot: {args.snapshot} -> drag onto https://pytorch.org/memory_viz")


if __name__ == "__main__":
    sys.exit(main())
