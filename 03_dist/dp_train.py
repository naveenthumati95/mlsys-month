"""
Data parallelism on two T4s: no DP, naive DP, your bucketed + overlapped DP, and PyTorch's DDP (Week 3 Day 4).

Every rank holds the whole GPT-2 and trains on its own slice of the global batch (rank r takes rows
r·B ... (r+1)·B - 1 of a p·B batch), then the gradients are averaged so every rank takes the same step:
  single    one process, no communication: the baseline step time
  naive     backward, then allreduce_grads(model): every gradient averaged after backward (nothing overlaps)
  bucketed  your BucketedDP: hooks fill buckets during backward and launch async all-reduces; finish() waits
  ddp       torch.nn.parallel.DistributedDataParallel with bucket_cap_mb = --bucket_mb

The step: fp16 autocast + GradScaler on GPU (fp32 on CPU), SDPA, vocab 50304, AdamW (fused on GPU), clip 1.0,
constant LR. Tokens are random (the timing doesn't depend on the text), drawn from a seed per step, so every
mode sees exactly the same global batches.
  -> one row per run in results/dp.csv; with --trace a profiler trace per mode in results/traces/ (rank 0)

Run from mlsys-month/:
  torchrun --standalone --nproc_per_node=1 03_dist/dp_train.py --mode single
  torchrun --standalone --nproc_per_node=2 03_dist/dp_train.py --mode naive
  torchrun --standalone --nproc_per_node=2 03_dist/dp_train.py --mode bucketed --bucket_mb 25
  torchrun --standalone --nproc_per_node=2 03_dist/dp_train.py --mode ddp --bucket_mb 25
  torchrun --standalone --nproc_per_node=2 03_dist/dp_train.py --mode bucketed --tiny   # Mac/CPU dry run (gloo)
Then: python 03_dist/dp_report.py   (bucket-sweep plot + how much of the all-reduce time overlapped compute)
Tests: pytest -q tests/test_dp.py
"""
import argparse
import contextlib
import os
import sys
import time

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, os.path.dirname(HERE))


# ----------------------------------------------------------------------------- your part

def allreduce_grads(model: torch.nn.Module) -> None:
    """TODO(you)
    What: naive data parallelism. Called after backward on every rank: replace every parameter's .grad with
          its average over all ranks.
    Takes: model  whose parameters all have a .grad (the same parameters, in the same order, on every rank)
    Returns: nothing; the .grad tensors are changed in place.
    Done when: pytest -q tests/test_dp.py -k naive
    """
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)


class BucketedDP:
    """TODO(you)
    What: bucketed data parallelism that overlaps communication with backward, like DDP.
      __init__(model, bucket_mb)
          Splits the parameters into buckets, walking them in REVERSE order of model.parameters(). A bucket is
          closed when adding the next parameter would take it over bucket_mb MiB of gradient bytes; a single
          parameter bigger than the cap gets a bucket of its own. Stores them as self.buckets (a list of lists of
          parameters, in that order), and registers whatever hooks it needs.
      During backward (no call needed from the training loop)
          As soon as every gradient of a bucket is ready, that bucket's all-reduce is launched asynchronously,
          while backward goes on.
      finish()
          Called after backward: waits for every bucket's all-reduce and leaves each .grad holding the average
          over ranks, exactly what allreduce_grads would leave. The next step's backward must work the same way.
    Must: every rank builds the same buckets in the same order; nothing is all-reduced inside finish() itself;
          every all-reduce is launched with async_op=True.
    Done when: pytest -q tests/test_dp.py -k bucketed
    """

    def __init__(self, model: torch.nn.Module, bucket_mb: float = 25.0):
        self.world = dist.get_world_size()
        cap = bucket_mb * 2**20                                  # MiB -> bytes

        # 1. The buckets. Reverse order of model.parameters() is roughly the order backward finishes the
        #    gradients (last layer first), so the first bucket fills, and can be sent, as early as possible.
        #    Every rank runs this same loop over the same model, so every rank gets the same buckets.
        params = [p for p in model.parameters() if p.requires_grad]
        self.buckets: list[list[torch.nn.Parameter]] = []
        current, current_bytes = [], 0
        for p in reversed(params):
            nbytes = p.numel() * p.element_size()
            if current and current_bytes + nbytes > cap:     # p doesn't fit any more: close this bucket
                self.buckets.append(current)
                current, current_bytes = [], 0
            current.append(p)                                # a tensor bigger than the cap ends up alone
            current_bytes += nbytes
        if current:
            self.buckets.append(current)

        # 2. The bookkeeping. One flat buffer per bucket (one all-reduce per bucket instead of one per
        #    tensor), and for each parameter: which bucket it is in and where its slice of the buffer starts.
        self.buffers: list[torch.Tensor] = []
        self.slot: dict[torch.nn.Parameter, tuple[int, int]] = {}    # param -> (bucket index, offset)
        for b, bucket in enumerate(self.buckets):
            numel = sum(p.numel() for p in bucket)
            self.buffers.append(torch.zeros(numel, dtype=bucket[0].dtype, device=bucket[0].device))
            offset = 0
            for p in bucket:
                self.slot[p] = (b, offset)
                offset += p.numel()
                # fires once per backward, after p.grad holds its final value for this step (for the tied
                # wte / lm_head tensor: after BOTH uses have been added in, i.e. at the very end of backward)
                p.register_post_accumulate_grad_hook(self._on_grad_ready)

        self.missing = [len(bucket) for bucket in self.buckets]     # gradients still to arrive, per bucket
        self.pending: list[tuple[int, dist.Work]] = []              # (bucket index, handle), in launch order

    def _on_grad_ready(self, p: torch.nn.Parameter) -> None:
        """Hook: copy p.grad into its slot; when it was the bucket's last one, start that bucket's all-reduce."""
        b, offset = self.slot[p]
        self.buffers[b][offset:offset + p.numel()].copy_(p.grad.view(-1))
        self.missing[b] -= 1
        if self.missing[b] == 0:
            # async: returns at once with a handle; the reduction runs on NCCL's stream while backward
            # keeps computing the earlier layers' gradients on the default stream
            handle = dist.all_reduce(self.buffers[b], op=dist.ReduceOp.SUM, async_op=True)
            self.pending.append((b, handle))

    def finish(self) -> None:
        """After backward: wait for every bucket, average, and put the results back into .grad."""
        for b, handle in self.pending:
            handle.wait()                     # on GPU: makes the default stream wait for NCCL, no CPU stall
            buf = self.buffers[b].div_(self.world)                    # sum over ranks -> average
            for p in self.buckets[b]:
                _, offset = self.slot[p]
                p.grad.copy_(buf[offset:offset + p.numel()].view_as(p))
        # ready for the next step's backward
        self.pending = []
        self.missing = [len(bucket) for bucket in self.buckets]


# ----------------------------------------------------------------------------- plumbing

def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["single", "naive", "bucketed", "ddp"], required=True)
    p.add_argument("--bucket_mb", type=float, default=25.0, help="bucketed and ddp: bucket cap in MiB")
    p.add_argument("--B", type=int, default=4, help="sequences per GPU per step")
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--steps", type=int, default=20, help="timed steps")
    p.add_argument("--warmup", type=int, default=5, help="untimed steps first")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--tiny", action="store_true", help="2 layers, C=64, vocab 512, T=64, 3 steps: CPU dry run")
    p.add_argument("--trace", action="store_true", help="profile 2 steps on rank 0 -> results/traces/dp_<mode>.json")
    p.add_argument("--tag", default="", help="free text stored in the CSV, e.g. sweep")
    p.add_argument("--csv", default=os.path.join(RESULTS, "dp.csv"))
    return p.parse_args(argv)


def make_model(tiny: bool, device: str):
    from mlsys.gpt import GPT, GPTConfig
    cfg = (GPTConfig(block_size=64, vocab_size=512, n_layer=2, n_head=4, n_embd=64, attn_impl="sdpa") if tiny
           else GPTConfig(vocab_size=50304, attn_impl="sdpa"))
    torch.manual_seed(1337)  # the same init on every rank (DDP would broadcast rank 0's anyway)
    return GPT(cfg).to(device), cfg


def global_batch(step: int, world: int, B: int, T: int, vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The whole step's batch, (world·B, T) inputs and targets, identical on every rank and in every mode."""
    g = torch.Generator().manual_seed(10_000 + step)
    buf = torch.randint(0, vocab, (world * B, T + 1), generator=g)
    return buf[:, :-1].contiguous(), buf[:, 1:].contiguous()


def rank_slice(t: torch.Tensor, rank: int, B: int) -> torch.Tensor:
    return t[rank * B:(rank + 1) * B]


def n_buckets_of(mode: str, wrapped, model) -> int | str:
    if mode == "bucketed":
        return len(wrapped.buckets)
    if mode == "ddp":
        ps = list(reversed([p for p in model.parameters() if p.requires_grad]))
        idx, _ = dist._compute_bucket_assignment_by_size(
            ps, [dist._DEFAULT_FIRST_BUCKET_BYTES, int(wrapped.bucket_bytes_cap)], [False] * len(ps))
        return len(idx)
    return ""


def ranks_in_sync(model) -> float:
    """max over parameters of (largest - smallest) per-parameter sum across ranks: 0 means every rank holds the same model."""
    v = torch.stack([p.detach().float().sum() for p in model.parameters()])
    hi, lo = v.clone(), v.clone()
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    return (hi - lo).abs().max().item()


def main(argv=None):
    from mlsys.dist import cleanup, print0, setup
    from mlsys.perf import StepTimer, append_csv, run_info
    from mlsys.train import configure_optimizers

    args = get_args(argv)
    if args.tiny:
        args.T, args.steps, args.warmup = 64, 3, 1
    rank, world, device = setup()
    on_gpu = device.startswith("cuda")
    if args.mode == "single":
        assert world == 1, "--mode single runs with --nproc_per_node=1"
    else:
        assert world > 1, f"--mode {args.mode} needs at least 2 processes"

    model, cfg = make_model(args.tiny, device)
    wrapped, dp = model, None
    if args.mode == "bucketed":
        dp = BucketedDP(model, args.bucket_mb)
    elif args.mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        wrapped = DDP(model, device_ids=[torch.cuda.current_device()] if on_gpu else None,
                      bucket_cap_mb=args.bucket_mb)
    opt = configure_optimizers(model, weight_decay=0.1, lr=args.lr, fused=on_gpu, verbose=False)
    scaler = torch.amp.GradScaler("cuda", enabled=on_gpu)
    amp = dict(device_type="cuda", dtype=torch.float16) if on_gpu else dict(device_type="cpu", enabled=False)
    print0(f"[dp_train] mode {args.mode}, {world} process(es), {device}, B = {args.B} per GPU, T = {args.T}, "
           f"global batch {world * args.B} x {args.T}" + (f", bucket cap {args.bucket_mb:g} MiB" if dp or args.mode == "ddp" else ""))

    def step(i: int) -> float:
        x, y = global_batch(i, world, args.B, args.T, cfg.vocab_size)
        x, y = rank_slice(x, rank, args.B).to(device), rank_slice(y, rank, args.B).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.profiler.record_function("forward"), torch.autocast(**amp):
            _, loss = wrapped(x, y)
        with torch.profiler.record_function("backward"):
            scaler.scale(loss).backward()
        with torch.profiler.record_function("grad_sync"):
            if args.mode == "naive":
                allreduce_grads(model)
            elif args.mode == "bucketed":
                dp.finish()
        with torch.profiler.record_function("optimizer"):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        return loss.item()

    timer = StepTimer(device)
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    loss = float("nan")
    for i in range(args.warmup + args.steps):
        timer.start()
        loss = step(i)
        ms = timer.stop()
        if i < 3 or i == args.warmup + args.steps - 1:
            print0(f"  step {i:3d}  loss {loss:.4f}  {ms:7.1f} ms")
    ms = timer.median_ms(skip=args.warmup)
    # the slowest rank's median is the step time of the group
    t = torch.tensor(ms, device=device)
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    ms = t.item()
    drift = ranks_in_sync(model) if world > 1 else 0.0
    peak = torch.cuda.max_memory_allocated() / 2**20 if on_gpu else float("nan")
    nb = n_buckets_of(args.mode, wrapped if args.mode == "ddp" else dp, model)
    tok_s = world * args.B * args.T / (ms / 1e3)
    print0(f"[dp_train] {args.mode}: {ms:.1f} ms/step (median of {args.steps}), {tok_s:,.0f} tok/s, "
           f"peak {peak:,.0f} MiB" + (f", {nb} buckets" if nb != "" else "") +
           (f"; ranks in sync: max |Δ param sum| = {drift:.2e}" if world > 1 else ""))

    if args.trace:
        os.makedirs(os.path.join(RESULTS, "traces"), exist_ok=True)
        out = os.path.join(RESULTS, "traces", f"dp_{args.mode}.json")
        acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if on_gpu else [])
        prof = torch.profiler.profile(
            activities=acts, schedule=torch.profiler.schedule(wait=0, warmup=1, active=2, repeat=1),
            on_trace_ready=(lambda pr: pr.export_chrome_trace(out)) if rank == 0 else None)
        with prof:
            for j in range(3):
                step(args.warmup + args.steps + j)
                prof.step()
        print0(f"[dp_train] trace (2 steps, rank 0): {out}")

    if rank == 0 and not args.tiny:
        append_csv(args.csv, {**run_info(device), "mode": args.mode, "world": world, "B": args.B, "T": args.T,
                              "bucket_mb": args.bucket_mb if args.mode in ("bucketed", "ddp") else "",
                              "n_buckets": nb, "ms_per_step": round(ms, 1), "tok_per_s": round(tok_s),
                              "peak_MiB": round(peak), "final_loss": round(loss, 4), "tag": args.tag})
    cleanup()


if __name__ == "__main__":
    main()
