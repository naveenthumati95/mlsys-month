"""
Activation recomputation on GPT-2 (Week 3 Day 2): what it saves in memory and what it costs in time.

For every act_ckpt in {none, attn, full} and attention in {manual, sdpa} it runs a few real fp32 AdamW training
steps (B = 4, T = 1024 by default) and records, from step 2 on (so the Adam state already exists):
  fwd_end_mib   memory_allocated right after forward, with the logits dropped: static memory + what autograd saved
  saved_mib     fwd_end - the static memory before forward = the measured activations
  peak_mib      max_memory_allocated during the step (backward included)
  ms_step       median wall time per step
next to your activation_memory() prediction ("pred_saved_mib"; empty until it's implemented).

Run from mlsys-month/ (Colab T4, ~3 min):
  python 03_dist/ckpt_bench.py                       # all 6 configs -> results/ckpt.csv, results/ckpt.png
  python 03_dist/ckpt_bench.py --attn manual --ckpt none attn full
  python 03_dist/ckpt_bench.py --device cpu          # dry run with a tiny model (numbers meaningless)
"""
import argparse
import csv
import os

import torch

from mlsys.gpt import GPT, GPTConfig
from mlsys.memcalc import activation_memory, mib
from mlsys.perf import StepTimer, run_info

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--vocab", type=int, default=50304)
    p.add_argument("--attn", nargs="+", default=["manual", "sdpa"])
    p.add_argument("--ckpt", nargs="+", default=["none", "attn", "full"])
    p.add_argument("--steps", type=int, default=6, help="total steps; the first one is warmup and not measured")
    p.add_argument("--csv", default=os.path.join(RESULTS, "ckpt.csv"))
    p.add_argument("--plot", default=os.path.join(RESULTS, "ckpt.png"))
    p.add_argument("--device", default=None)
    return p.parse_args()


def predicted_saved(cfg, B, T, attn, ckpt):
    try:
        return activation_memory(cfg, B, T, act_bytes=4, attn=attn, ckpt=ckpt)
    except NotImplementedError:
        return None


def run_one(args, device, attn, ckpt):
    cuda = device.startswith("cuda")
    cfg = GPTConfig(vocab_size=args.vocab, attn_impl=attn, act_ckpt=ckpt)
    B, T = args.B, args.T
    if not cuda:  # dry run: tiny shapes
        cfg = GPTConfig(vocab_size=args.vocab, attn_impl=attn, act_ckpt=ckpt, n_layer=2, block_size=64)
        B, T = 2, 64
    torch.manual_seed(0)
    model = GPT(cfg).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    timer = StepTimer(device)
    g = torch.Generator().manual_seed(0)
    fwd_end, saved, peaks = [], [], []
    for step in range(args.steps):
        x = torch.randint(0, cfg.vocab_size, (B, T), generator=g).to(device)
        y = torch.randint(0, cfg.vocab_size, (B, T), generator=g).to(device)
        timer.start()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        logits, loss = model(x, y)
        del logits  # nothing saves the logits for backward; drop the caller's reference so they're freed
        if cuda:
            after = torch.cuda.memory_allocated()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        timer.stop()
        if cuda and step >= 1:
            fwd_end.append(after)
            saved.append(after - before)
            peaks.append(torch.cuda.max_memory_allocated())
        del loss
    pred = predicted_saved(cfg, B, T, attn, ckpt)
    row = {
        "attn": attn, "ckpt": ckpt, "B": B, "T": T, "vocab": cfg.vocab_size,
        "ms_step": round(timer.median_ms(skip=1), 1),
        "fwd_end_mib": round(mib(max(fwd_end)), 1) if fwd_end else 0,
        "saved_mib": round(mib(max(saved)), 1) if saved else 0,
        "pred_saved_mib": round(mib(pred["total"]), 1) if pred else "",
        "pred_recompute_mib": round(mib(pred["recompute"]), 1) if pred else "",
        "peak_mib": round(mib(max(peaks)), 1) if peaks else 0,
    }
    del model, opt
    if cuda:
        torch.cuda.empty_cache()
    return row


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attns = list(dict.fromkeys(r["attn"] for r in rows))
    ckpts = list(dict.fromkeys(r["ckpt"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.8 / len(attns)
    for i, a in enumerate(attns):
        rs = {r["ckpt"]: r for r in rows if r["attn"] == a}
        xs = [j + i * w for j in range(len(ckpts))]
        axes[0].bar(xs, [rs[c]["peak_mib"] / 1024 for c in ckpts], w, label=f"{a}: peak")
        axes[0].bar(xs, [rs[c]["saved_mib"] / 1024 for c in ckpts], w * 0.5, color="black", alpha=0.35,
                    label="saved activations" if i == 0 else None)
        axes[1].bar(xs, [rs[c]["ms_step"] for c in ckpts], w, label=a)
    for ax, title, unit in ((axes[0], "memory per step", "GiB"), (axes[1], "time per step", "ms")):
        ax.set_xticks([j + w * (len(attns) - 1) / 2 for j in range(len(ckpts))], [f"act_ckpt={c}" for c in ckpts])
        ax.set_title(title); ax.set_ylabel(unit); ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3)
    r0 = rows[0]
    fig.suptitle(f"GPT-2 small, fp32 AdamW, B={r0['B']} T={r0['T']}: activation recomputation")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"[ckpt_bench] plot: {path}")


def main():
    args = get_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    info = run_info(device)
    rows = []
    for attn in args.attn:
        for ckpt in args.ckpt:
            r = run_one(args, device, attn, ckpt)
            rows.append(r)
            print(f"{attn:6s} act_ckpt={ckpt:4s}  {r['ms_step']:8.1f} ms/step  saved {r['saved_mib']:8.1f} MiB "
                  f"(pred {r['pred_saved_mib'] or '—'})  peak {r['peak_mib']:8.1f} MiB")
    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    new = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(info) + list(rows[0]))
        if new:
            w.writeheader()
        w.writerows({**info, **r} for r in rows)
    print(f"[ckpt_bench] {len(rows)} rows appended to {args.csv}")
    if device.startswith("cuda"):
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
