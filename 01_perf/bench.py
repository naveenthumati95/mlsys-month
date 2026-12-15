"""
Speedup-ladder harness for GPT-2 124M. One run = warmup steps (untimed) + timed steps -> ONE CSV row.

Run from mlsys-month/:
  # one rung (same B/T for the whole ladder on a device)
  python 01_perf/bench.py --rung 2 --B 4 --T 1024
  # any rung with one flag overridden (e.g. R3 without compile)
  python 01_perf/bench.py --rung 3 --no-compile --tag "R3 minus compile"
  # Mac batch sweep (MPS, rung 0)
  for B in 1 2 4 8; do python 01_perf/bench.py --rung 0 --B $B --T 256 --csv 01_perf/results/mps_batch_sweep.csv; done
  # the whole ladder + drift check + traces: 01_perf/run_ladder.sh

Rungs are cumulative (see RUNGS). Model-side changes go through GPTConfig (attn_impl, vocab_size);
everything else (precision, compile, optimizer) wraps the model here, so gpt.py's defaults and the HF
parity test never change.

Every rung runs a real GPT-2 training step from mlsys/train.py: AdamW with decay groups (weight decay
0.1 on matrices only, betas 0.9/0.95), warmup + cosine LR, global-norm clipping at 1.0, and optional
gradient accumulation (--grad_accum k: k micro-batches of B per optimizer step). R6 changes only
--fused_adam. Gradient-accumulation check: the "norm" printed at step 0 must match between
  python 01_perf/bench.py --rung 0 --B 4 --grad_accum 1 --warmup 0 --steps 1 --csv /tmp/accum.csv
  python 01_perf/bench.py --rung 0 --B 1 --grad_accum 4 --warmup 0 --steps 1 --csv /tmp/accum.csv
"""
import argparse
import contextlib
import os

import torch

from mlsys.data import DataLoaderLite
from mlsys.gpt import GPT, GPTConfig
from mlsys.perf import (MemTracker, StepTimer, append_csv, flops_per_token, mfu, peak_flops_for,
                        pick_device, run_info)
from mlsys.train import configure_optimizers, forward_backward, get_lr

# Cumulative: rung k = rung k-1 + these overrides.
RUNGS = {
    0: dict(),                   # fp32 eager, hand-written attention, vocab 50257, foreach AdamW
    1: dict(tf32=True),          # TF32 matmuls (a null rung on the T4: Turing has no TF32)
    2: dict(amp="auto"),         # bf16 autocast on Ampere+, fp16 + GradScaler on the T4
    3: dict(compile=True),       # torch.compile
    4: dict(attn="sdpa"),        # F.scaled_dot_product_attention (flash on sm80+, memory-efficient on the T4)
    5: dict(vocab=50304),        # vocab padded to 128 x 393
    6: dict(fused_adam=True),    # fused AdamW
}
DEFAULTS = dict(tf32=False, amp="none", compile=False, attn="manual", vocab=50257, fused_adam=False)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rung", type=int, default=0, choices=sorted(RUNGS))
    # per-rung flags: default None = "take it from the rung preset"
    p.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--amp", choices=["none", "fp16", "bf16", "auto"], default=None)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--attn", choices=["manual", "sdpa"], default=None)
    p.add_argument("--vocab", type=int, default=None)
    p.add_argument("--fused_adam", action=argparse.BooleanOptionalAction, default=None)
    # model / batch
    p.add_argument("--n_layer", type=int, default=12)
    p.add_argument("--n_head", type=int, default=12)
    p.add_argument("--n_embd", type=int, default=768)
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--T", type=int, default=1024)
    # optimizer / step: the same for every rung, so only --fused_adam differs at R6
    p.add_argument("--lr", type=float, default=6e-4, help="max LR (GPT-3 small); min LR = 10%% of it")
    p.add_argument("--lr_warmup", type=int, default=10, help="LR warmup steps (linear), then cosine to the end of the run")
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0, help="global-norm clip; 0 = off (norm not computed)")
    p.add_argument("--grad_accum", type=int, default=1, help="micro-batches of B per optimizer step")
    # measurement
    p.add_argument("--warmup", type=int, default=10, help="untimed steps (compile + allocator warmup)")
    p.add_argument("--steps", type=int, default=20, help="timed steps")
    p.add_argument("--csv", default="01_perf/results/ladder.csv")
    p.add_argument("--tag", default="", help="free-text note in the CSV row")
    p.add_argument("--trace", default=None, help="write a Chrome trace of 3 timed steps to this path")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    # resolve rung presets (cumulative), then explicit flags win
    cfg = dict(DEFAULTS)
    for r in range(args.rung + 1):
        cfg.update(RUNGS[r])
    for k in DEFAULTS:
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    for k, v in cfg.items():
        setattr(args, k, v)
    return args


def resolve_amp(amp: str, device: str) -> tuple[torch.dtype | None, bool]:
    """
    -> (autocast dtype or None, use_grad_scaler)
      'none' -> (None, False)
      'auto' -> bf16 on Ampere+ (sm80+), else fp16 + GradScaler
      'fp16' -> (torch.float16, True)    fp16 has 5 exponent bits: small gradients underflow without loss scaling
      'bf16' -> (torch.bfloat16, False)  bf16 has fp32's 8 exponent bits: no scaler needed
    """
    if amp == "none":
        return None, False
    elif amp == "auto":
        # Real bf16 hardware = Ampere+ (sm80). Don't use torch.cuda.is_bf16_supported(): newer torch
        # returns True on a T4 too (emulated bf16, slow), which would skip fp16 + GradScaler.
        if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0):
            return torch.bfloat16, False
        return torch.float16, True
    elif amp == "fp16":
        return torch.float16, True
    elif amp == "bf16":
        return torch.bfloat16, False


def make_profiler(trace_path: str | None, device: str, skip_first: int = 0):
    """
    A torch.profiler context for the timed steps, or a do-nothing context if no --trace.
    - The profiler adds overhead: a --trace run's ms/step is not a ladder number (use --csv /tmp/trace.csv).
    - Open the .json in https://ui.perfetto.dev. Regions are labelled forward / backward / optimizer.
    - Keep traces in 01_perf/traces/ (gitignored); they can be 100+ MB.
    """
    if trace_path is None:
        return contextlib.nullcontext(None)
    from torch.profiler import ProfilerActivity, profile, schedule
    activities = [ProfilerActivity.CPU]                     # CPU side: Python -> aten ops -> cudaLaunchKernel
    if device.startswith("cuda"):
        activities.append(ProfilerActivity.CUDA)            # GPU side: the kernels themselves (CUPTI)
    os.makedirs(os.path.dirname(trace_path) or ".", exist_ok=True)
    return profile(
        activities=activities,
        # skip the untimed warmup steps (compile, allocator growth), wait 1, 1 profiler-warmup step,
        # then record 3 steps -> needs --steps >= 5.
        # (wait=0 silently records nothing in torch 2.14/2.15, hence wait=1; repeat=1 = one cycle, so the table keeps its events)
        schedule=schedule(skip_first=skip_first, wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=lambda p: p.export_chrome_trace(trace_path),
        record_shapes=True,                                  # tensor shapes per op
    )


def main():
    args = get_args()
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    print(f"device {device} | rung {args.rung} | tf32={args.tf32} amp={args.amp} compile={args.compile} "
          f"attn={args.attn} vocab={args.vocab} fused_adam={args.fused_adam} | B={args.B} T={args.T}")

    # ---- precision knobs ----
    if args.tf32:
        torch.set_float32_matmul_precision("high")   # "high" = TF32 tensor cores for fp32 matmuls
    amp_dtype, use_scaler = resolve_amp(args.amp, device)

    # ---- model: scratch init (the ladder measures speed, not quality) ----
    model = GPT(GPTConfig(block_size=max(1024, args.T), vocab_size=args.vocab, n_layer=args.n_layer,
                          n_head=args.n_head, n_embd=args.n_embd, attn_impl=args.attn))
    model.to(device)
    model.train()
    raw_model = model  # the un-compiled module (config, parameters); compile returns a wrapper
    if args.compile:
        model = torch.compile(model)  # the first step compiles (~1 min on a T4): that's what --warmup absorbs

    # ---- data + optimizer ----
    train_loader = DataLoaderLite(args.B, args.T, "train")
    # Built from raw_model: the same tensors as the compiled one.
    optimizer = configure_optimizers(raw_model, weight_decay=args.weight_decay, lr=args.lr, fused=args.fused_adam)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    timer, mem = StepTimer(device), MemTracker(device)
    total = args.warmup + args.steps

    # ---- loop ----
    # The profiler is a no-op context unless --trace is given.
    with make_profiler(args.trace, device, skip_first=args.warmup) as prof:
        for step in range(total):
            if step == args.warmup: mem.start()   # peak memory over the timed steps only
            timer.start()
            optimizer.zero_grad(set_to_none=True)
            # grad_accum micro-batches -> summed gradients (the "forward"/"backward" labels are inside)
            loss = forward_backward(model, train_loader, args.grad_accum, device, amp_dtype, scaler)
            mem.sample()
            with torch.profiler.record_function("optimizer"):
                if scaler is not None:
                    scaler.unscale_(optimizer)        # clip the true gradients, not the loss-scaled ones
                norm = (torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                        if args.grad_clip > 0 else None)
                lr = get_lr(step, args.lr, 0.1 * args.lr, args.lr_warmup, total)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                if scaler is not None:
                    scaler.step(optimizer)            # skips the step if the gradients contain inf/NaN
                    scaler.update()
                else:
                    optimizer.step()
            ms = timer.stop()                         # loss.item() below syncs, so it goes after the timer
            suffix = " (warmup)" if step < args.warmup else ""
            norm_s = f" | norm {norm.item():.6f}" if norm is not None else ""
            print(f"step {step:3d} | loss {loss.item():.4f} | lr {lr:.2e}{norm_s} | {ms:.0f} ms{suffix}")
            if prof is not None:
                prof.step()                           # tells the profiler schedule one step has finished
    if prof is not None:
        sort_key = "cuda_time_total" if device.startswith("cuda") else "cpu_time_total"
        print(prof.key_averages().table(sort_by=sort_key, row_limit=20))
        print(f"[trace] wrote {args.trace}  -> drag it into https://ui.perfetto.dev")

    # ---- results row ----
    ms = timer.median_ms(skip=args.warmup)
    tok_s = args.B * args.T * args.grad_accum / (ms / 1e3)   # tokens per optimizer step / time
    fpt = flops_per_token(raw_model.config.n_layer, raw_model.config.n_embd, raw_model.config.vocab_size, args.T)
    peak = mem.peak()
    util = mfu(tok_s, fpt, peak_flops_for(device))
    row = run_info(device) | {
        "rung": args.rung, "tag": (args.tag + (f" accum={args.grad_accum}" if args.grad_accum > 1 else "")).strip(),
        "B": args.B, "T": args.T,
        "tf32": args.tf32, "amp": args.amp, "compile": args.compile, "attn": args.attn,
        "vocab": args.vocab, "fused_adam": args.fused_adam, "steps": args.steps,
        "ms_step": round(ms, 1), "tok_s": round(tok_s), "peak_mem_gb": round(peak / 1e9, 2) if peak else "",
        "mfu": round(util, 4) if util is not None else "", "final_loss": round(loss.item(), 4),
        "mflops_tok": round(fpt / 1e6, 1),
    }
    print(" | ".join(f"{k}={v}" for k, v in row.items()))
    append_csv(args.csv, row)


if __name__ == "__main__":
    main()
