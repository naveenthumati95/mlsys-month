"""
ZeRO stage 1 from scratch: each rank keeps AdamW state for only its 1/p slice of the parameters (Week 3 Day 5).

One step with ZeRO-1, after a plain backward on every rank:
  reduce-scatter the gradients  -> this rank holds the averaged gradient of its slice only
  AdamW on the slice            -> m and v exist only for this slice (1/p of the optimizer memory)
  all-gather the slices         -> every rank has the full, updated weights again
Same communication volume as DDP's all-reduce (reduce-scatter + all-gather), but none of it overlaps backward.

The launcher compares it with DDP on the same GPT-2 step: fp32 weights, grads and AdamW (one group, weight decay
0.1), SDPA, vocab 50304, B = 4 per GPU, T = 1024, random tokens. It reports each rank's memory_allocated after
step 2's zero_grad (weights + optimizer state + whatever the method keeps between steps) and the time per step.
  -> results/zero1.csv

Run from mlsys-month/:
  torchrun --standalone --nproc_per_node=2 03_dist/zero1.py --mode ddp
  torchrun --standalone --nproc_per_node=2 03_dist/zero1.py --mode zero1
  torchrun --standalone --nproc_per_node=2 03_dist/zero1.py --mode zero1 --tiny     # Mac/CPU dry run (gloo)
Tests: pytest -q tests/test_zero1.py
"""
import argparse
import os
import sys

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from mlsys.dist import all_gather, reduce_scatter  # noqa: E402  (both work on NCCL and on gloo)


# ----------------------------------------------------------------------------- your part

class ZeRO1:
    """TODO(you)
    What: ZeRO stage 1 for a list of fp32 parameters (the same list, in the same order, on every rank).
      __init__(params, lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
          Lays all the parameters out, in order, in one flat fp32 buffer padded to a multiple of p, and makes every
          parameter's .data a view into it (so changing the buffer changes the model: FSDP's FlatParameter idea).
          This rank owns the contiguous slice [rank·n, (rank + 1)·n) of the buffer, n = padded length / p.
          Stores self.optimizer: a torch.optim.AdamW (one group, the hyperparameters above) over this rank's slice
          only.
      step()
          Called after backward, when every parameter's .grad holds this rank's local gradient. Leaves every rank's
          parameters equal to what plain AdamW would give with the gradient averaged over all ranks.
    Must: the optimizer state covers only this rank's slice (exp_avg and exp_avg_sq of n numbers each); every rank
          ends the step with identical parameters; use reduce_scatter and all_gather from mlsys.dist (imported
          above), which also run on gloo.
    Done when: pytest -q tests/test_zero1.py
    """

    def __init__(self, params, lr: float, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.0):
        self.params = list(params)
        self.weight_decay = weight_decay
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.sizes = [p.numel() for p in self.params]
        self.numels = sum(self.sizes)

        self.n = (self.numels + self.world_size - 1) // self.world_size
        self.padded_numel = self.n * self.world_size

        device = self.params[0].device
        self.flat = torch.zeros(
            self.padded_numel,
            dtype=torch.float32,
            device=device,
        )

        with torch.no_grad():
            offset = 0
            for p, size in zip(self.params, self.sizes):
                self.flat[offset:offset+size].copy_(p.data.reshape(-1))
                p.data = self.flat[offset:offset + size].view_as(p)
                offset += size

        start = self.rank * self.n
        end = start + self.n

        self.local_params = self.flat[start:end]

        self.optimizer = torch.optim.AdamW(
            [self.local_params],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )

    def step(self) -> None:
        grad_flat = torch.zeros_like(self.flat)

        offset = 0
        with torch.no_grad():
            for p, size in zip(self.params, self.sizes):
                if p.grad is not None:
                    grad_flat[offset:offset + size].copy_(
                        p.grad.detach().reshape(-1)
                    )
                offset += size

        local_grad = torch.empty_like(self.local_params)

        input_chunks = list(
            grad_flat.chunk(self.world_size)
        )

        dist.reduce_scatter(
            local_grad,
            input_chunks,
            op=dist.ReduceOp.SUM,
        )
        local_grad.div_(self.world_size)

        self.optimizer.zero_grad(set_to_none=True)

        self.local_params.grad = local_grad

        self.optimizer.step()

        output_chunks = [
            torch.empty_like(self.local_params)
            for _ in range(self.world_size)
        ]

        dist.all_gather(
            output_chunks,
            self.local_params,
        )

        with torch.no_grad():
            self.flat.copy_(
                torch.cat(output_chunks)
            )

        for p in self.params:
            p.grad = None


# ----------------------------------------------------------------------------- plumbing

def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["ddp", "zero1"], required=True)
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--tiny", action="store_true", help="2 layers, C=64, vocab 512, T=64: CPU dry run")
    p.add_argument("--csv", default=os.path.join(RESULTS, "zero1.csv"))
    return p.parse_args(argv)


def main(argv=None):
    from dp_train import global_batch, make_model, rank_slice
    from mlsys.dist import cleanup, print0, setup
    from mlsys.perf import StepTimer, append_csv, run_info

    args = get_args(argv)
    if args.tiny:
        args.T, args.steps, args.warmup = 64, 3, 2
    rank, world, device = setup()
    on_gpu = device.startswith("cuda")
    assert world > 1, "run with --nproc_per_node=2 (or more)"
    mib = lambda: torch.cuda.memory_allocated() / 2**20 if on_gpu else float("nan")  # noqa: E731

    model, cfg = make_model(args.tiny, device)
    hp = dict(lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    if args.mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        wrapped = DDP(model, device_ids=[torch.cuda.current_device()] if on_gpu else None)
        opt = torch.optim.AdamW(model.parameters(), **hp)
    else:
        wrapped = model
        opt = ZeRO1(list(model.parameters()), **hp)
    print0(f"[zero1] mode {args.mode}, {world} processes, {device}, fp32, B = {args.B} per GPU, T = {args.T}")

    def step(i: int) -> float:
        x, y = global_batch(i, world, args.B, args.T, cfg.vocab_size)
        x, y = rank_slice(x, rank, args.B).to(device), rank_slice(y, rank, args.B).to(device)
        _, loss = wrapped(x, y)
        loss.backward()
        opt.step()
        model.zero_grad(set_to_none=True)
        return loss.item()

    timer = StepTimer(device)
    mem_after_step2 = float("nan")
    loss = float("nan")
    for i in range(args.warmup + args.steps):
        timer.start()
        loss = step(i)
        ms = timer.stop()
        if i == 1:                     # after step 2's zero_grad: what the method keeps between steps
            mem_after_step2 = mib()
        if i < 3 or i == args.warmup + args.steps - 1:
            print0(f"  step {i:3d}  loss {loss:.4f}  {ms:7.1f} ms")
    ms = timer.median_ms(skip=args.warmup)
    stats = torch.tensor([ms, mem_after_step2,
                          torch.cuda.max_memory_allocated() / 2**20 if on_gpu else float("nan")], device=device)
    every = [torch.zeros_like(stats) for _ in range(world)]
    dist.all_gather(every, stats)
    v = torch.stack([p.detach().float().sum() for p in model.parameters()])
    hi, lo = v.clone(), v.clone()
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    drift = (hi - lo).abs().max().item()
    ms = max(e[0].item() for e in every)
    for r, e in enumerate(every):
        print0(f"  rank {r}: {e[1].item():8.1f} MiB allocated after step 2, peak {e[2].item():8.1f} MiB")
    print0(f"[zero1] {args.mode}: {ms:.1f} ms/step (median of {args.steps}, slowest rank); "
           f"ranks in sync: max |Δ param sum| = {drift:.2e}")
    if rank == 0 and not args.tiny:
        append_csv(args.csv, {**run_info(device), "mode": args.mode, "world": world, "B": args.B, "T": args.T,
                              "ms_per_step": round(ms, 1), "MiB_after_step2_rank0": round(every[0][1].item(), 1),
                              "MiB_after_step2_rank1": round(every[1][1].item(), 1),
                              "peak_MiB_rank0": round(every[0][2].item(), 1), "final_loss": round(loss, 4)})
    cleanup()


if __name__ == "__main__":
    main()
