"""
Week 1 speedup-ladder harness. One run = warmup steps (untimed) + timed steps -> ONE CSV row.

Run from mlsys-month/:
  # Day 1 (Mac): rung 0 + the batch sweep for the open question
  for B in 1 2 4 8; do python 01_perf/bench.py --rung 0 --B $B --T 256 --csv 01_perf/results/mps_batch_sweep.csv; done
  # Day 2+ (T4 / A100): one rung at a time, same B/T for the whole ladder on a device
  python 01_perf/bench.py --rung 2 --B 4 --T 1024
  # any rung, but override one flag (e.g. R3 without compile = R2 + nothing):
  python 01_perf/bench.py --rung 3 --no-compile --tag "R3 minus compile"

Rungs are cumulative (see RUNGS). Model-side changes go through GPTConfig (attn_impl, vocab_size);
everything else (precision, compile, optimizer) wraps the model here, so gpt.py's defaults and the HF
parity test never change.

Day 1: only the rung-0 path (the TODO(Day 1) blocks). The other TODOs carry the day they're for.

Day 5: every rung now runs a real GPT-2 training step from mlsys/train.py: AdamW with decay groups
(weight decay 0.1 on matrices only, betas 0.9/0.95), warmup + cosine LR, global-norm clipping at 1.0,
and optional gradient accumulation (--grad_accum k: k micro-batches of B per optimizer step).
R6 changes only one thing: --fused_adam. Rows from before Day 5 used plain AdamW without clipping,
so compare R5 vs R6 from the same run_ladder.sh session, not against older rows.
  # gradient accumulation check (Measure 2): the "norm" printed at step 0 must match between these two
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

# Cumulative: rung k = rung k-1 + these overrides.  (given: bookkeeping, not a learning target)
RUNGS = {
    0: dict(),                                  # fp32 eager, hand-written attention, vocab 50257, plain AdamW
    1: dict(tf32=True),                         # Day 2: TF32 matmuls (null rung on T4: Turing has no TF32)
    2: dict(amp="auto"),                        # Day 2: bf16 autocast on Ampere+, fp16 + GradScaler on T4
    3: dict(compile=True),                      # Day 3
    4: dict(attn="sdpa"),                       # Day 4
    5: dict(vocab=50304),                       # Day 4
    6: dict(fused_adam=True),                   # Day 5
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
    # optimizer / step (Day 5). Same for every rung, so only --fused_adam differs at R6.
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
    p.add_argument("--trace", default=None, help="Day 3: write a Chrome trace to this path")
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
    TODO (Day 2):
      'none' -> (None, False)
      'auto' -> bf16 if torch.cuda.is_bf16_supported() (Ampere+), else fp16
      'fp16' -> (torch.float16, True)   Q: why does fp16 need a GradScaler and bf16 doesn't?
      'bf16' -> (torch.bfloat16, False)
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
    Day 3: a torch.profiler context for the TIMED steps, or a do-nothing context if no --trace.
    (Written for you after the Dec 11 theory-first switch. Read it against Lecture 1; the original sketch:)

      if trace_path is None: return contextlib.nullcontext(None)
      activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.startswith("cuda") else [])
      return torch.profiler.profile(
          activities=activities,
          schedule=torch.profiler.schedule(wait=1, warmup=2, active=3),   # skip 1, warm 2, record 3 steps
          on_trace_ready=lambda p: p.export_chrome_trace(trace_path),
          record_shapes=True, with_stack=False,
      )
    Then in main():
      - wrap the loop:  with make_profiler(args.trace, device) as prof:
      - at the END of each step:  if prof is not None: prof.step()
      - after the loop, if prof is not None: print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    Notes:
      - the profiler adds overhead: a --trace run's ms/step is NOT a ladder number. Use --csv /tmp/trace.csv for it.
      - open the .json in https://ui.perfetto.dev (drag & drop). Look at the GPU stream: kernel names, gaps, how many
        kernels per step. Wrap regions with torch.profiler.record_function("forward") etc. to label them.
      - keep traces in 01_perf/traces/ (gitignored); they can be 100+ MB.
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
        # skip the untimed warmup steps (compile, allocator growth), wait 1, 1 profiler-warmup step
        # (profiler start-up cost lands here), then RECORD 3 steps -> needs --steps >= 5.
        # (wait=0 silently records nothing in torch 2.14/2.15, hence wait=1; repeat=1 = one cycle, so the table keeps its events)
        schedule=schedule(skip_first=skip_first, wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=lambda p: p.export_chrome_trace(trace_path),   # the .json you open in Perfetto
        record_shapes=True,                                  # tensor shapes per op: lets you spot the big ones
    )


def main():
    args = get_args()
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    print(f"device {device} | rung {args.rung} | tf32={args.tf32} amp={args.amp} compile={args.compile} "
          f"attn={args.attn} vocab={args.vocab} fused_adam={args.fused_adam} | B={args.B} T={args.T}")

    # ---- precision knobs ----
    if args.tf32:
        # TODO (Day 2): one line. Q: what does "high" mean vs "highest"/"medium"?
        torch.set_float32_matmul_precision("high")
    amp_dtype, use_scaler = resolve_amp(args.amp, device)

    # ---- model ----
    # TODO (Day 1): build a SCRATCH-init GPT (no HF download; the ladder measures speed, not quality):
    #   GPTConfig(block_size=max(1024, args.T), vocab_size=args.vocab, n_layer=..., n_head=..., n_embd=...)
    #   (Day 4 adds attn_impl=args.attn to GPTConfig; until then assert args.attn == "manual")
    #   model.to(device); model.train()
    model = GPT(GPTConfig(block_size=max(1024,args.T), vocab_size=args.vocab, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                          attn_impl=args.attn))   # Day 4: R4 switches to "sdpa"; R5 sets vocab 50304
    model.to(device)
    model.train()
    raw_model = model  # keep a handle to the un-compiled module (Day 3: compile returns a wrapper)
    if args.compile:
        # TODO (Day 3): model = torch.compile(model)
        #   - the first 1-2 steps compile (can take ~1 min on a T4): that's why --warmup exists. Print warmup ms.
        #   - Q: why compile AFTER .to(device)? Why does raw_model still matter (config, state_dict)?
        model = torch.compile(model)

    # ---- data + optimizer ----
    train_loader = DataLoaderLite(args.B, args.T, "train")
    # Day 5: decay groups + fused switch (mlsys/train.py). Built from raw_model: same tensors as the compiled one.
    optimizer = configure_optimizers(raw_model, weight_decay=args.weight_decay, lr=args.lr, fused=args.fused_adam)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None  # TODO (Day 2): torch.amp.GradScaler("cuda") if use_scaler

    timer, mem = StepTimer(device), MemTracker(device)
    total = args.warmup + args.steps

    # ---- loop ----
    # TODO (Day 1), per step:
    #   if step == args.warmup: mem.start()          (peak memory over timed steps only)
    #   timer.start()
    #   x, y = next batch -> device
    #   forward under the autocast context (Day 1: contextlib.nullcontext();
    #       Day 2: torch.autocast(device_type=..., dtype=amp_dtype) when amp_dtype is not None)
    #   mem.sample()                                  (MPS has no peak counter, see MemTracker)
    #   zero_grad(set_to_none=True); backward; optimizer.step()   (Day 2: through the scaler if any)
    #   ms = timer.stop()
    #   print every step: f"step {step:3d} | loss {loss.item():.4f} | {ms:.0f} ms"  + " (warmup)" if step < warmup
    #   Q: loss.item() forces a sync. Where in the step is it safe to call without distorting timing?
    # Day 3: the profiler wraps the whole loop; it's a no-op context unless --trace is given.
    # A traced run is slower (profiler overhead), so its CSV row is NOT a ladder number: use --csv /tmp/trace.csv.
    with make_profiler(args.trace, device, skip_first=args.warmup) as prof:
        for step in range(total):
            if step == args.warmup: mem.start()
            timer.start()
            optimizer.zero_grad(set_to_none=True)
            # Day 5: grad_accum micro-batches -> summed gradients (labels "forward"/"backward" are inside)
            loss = forward_backward(model, train_loader, args.grad_accum, device, amp_dtype, scaler)
            mem.sample()
            with torch.profiler.record_function("optimizer"):
                if scaler is not None:
                    scaler.unscale_(optimizer)        # clip the TRUE gradients, not the loss-scaled ones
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
            ms = timer.stop()
            suffix = " (warmup)" if step < args.warmup else ""
            norm_s = f" | norm {norm.item():.6f}" if norm is not None else ""
            print(f"step {step:3d} | loss {loss.item():.4f} | lr {lr:.2e}{norm_s} | {ms:.0f} ms{suffix}")
            if prof is not None:
                prof.step()                       # tells the profiler schedule one step has finished
    if prof is not None:
        sort_key = "cuda_time_total" if device.startswith("cuda") else "cpu_time_total"
        print(prof.key_averages().table(sort_by=sort_key, row_limit=20))
        print(f"[trace] wrote {args.trace}  -> drag it into https://ui.perfetto.dev")

    # ---- results row (given once the loop works) ----
    ms = timer.median_ms(skip=args.warmup)
    tok_s = args.B * args.T * args.grad_accum / (ms / 1e3)   # tokens per optimizer step / time
    fpt = flops_per_token(raw_model.config.n_layer, raw_model.config.n_embd, raw_model.config.vocab_size, args.T)
    peak = mem.peak()
    util = mfu(tok_s, fpt, peak_flops_for(device))
    row = run_info(device) | {
        "rung": args.rung, "tag": (args.tag + (f" accum={args.grad_accum}" if args.grad_accum > 1 else "")).strip(), "B": args.B, "T": args.T,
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
