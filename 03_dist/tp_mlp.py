"""
Tensor parallelism for GPT-2's MLP, Megatron style (Week 3 Day 5).

The unsplit MLP is  y = c_proj(GELU(c_fc(x))),  c_fc: C -> 4C, c_proj: 4C -> C.  Split over p ranks:
  f            identity in forward, all-reduce of the gradient in backward
  c_fc         column-parallel: each rank computes 4C/p of the hidden features (GELU then runs locally)
  c_proj       row-parallel: each rank multiplies its 4C/p features by its slice of the weight -> a partial sum
  g            all-reduce in forward (sum the partial outputs), identity in backward
So: one all-reduce of a (B, T, C) tensor in forward (g) and one in backward (f), and each rank holds 1/p of the weights.

The launcher (2 GPUs) times the TP MLP's forward + backward against the unsplit MLP on one GPU, and times the
two (B, T, C) all-reduces on their own.  -> results/tp_mlp.csv
Run from mlsys-month/:
  torchrun --standalone --nproc_per_node=2 03_dist/tp_mlp.py
  torchrun --standalone --nproc_per_node=2 03_dist/tp_mlp.py --tiny      # Mac/CPU dry run (gloo)
Tests: pytest -q tests/test_tp_mlp.py
"""
import argparse
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, os.path.dirname(HERE))


# ----------------------------------------------------------------------------- the TP layers

class _CopyToTP(torch.autograd.Function):
    """f. Forward: the input unchanged. Backward: the incoming gradient summed over all ranks.

    Every rank feeds the same x into its own slice of c_fc, so x's true gradient is the sum of the
    gradients each rank's slice sends back. f is where that sum happens.
    """

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)  # a new tensor object, so autograd records this op

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous().clone()  # all_reduce works in place: don't overwrite a tensor autograd still uses
        dist.all_reduce(grad)  # SUM
        return grad


class _ReduceFromTP(torch.autograd.Function):
    """g. Forward: the input summed over all ranks. Backward: the incoming gradient unchanged.

    Each rank's c_proj returns a partial product; the layer's output is their sum. The sum's gradient with
    respect to each term is the identity, so backward passes the gradient through untouched.
    """

    @staticmethod
    def forward(ctx, x):
        x = x.contiguous().clone()
        dist.all_reduce(x)  # SUM
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad


class ColumnParallelLinear(nn.Module):
    """This rank's share of a Linear split by output features.

    full is the unsplit nn.Linear(in, out), identical on every rank, out divisible by p.
    PyTorch stores the weight as (out, in), so "split by output columns of the math" = rows of the tensor:
    rank r keeps weight rows r*out/p ... (r+1)*out/p and the matching bias slice.
    forward(x): (..., in) -> (..., out/p), this rank's output features; no communication.
    """

    def __init__(self, full: nn.Linear):
        super().__init__()
        p, r = dist.get_world_size(), dist.get_rank()
        self.weight = nn.Parameter(full.weight.detach().chunk(p, dim=0)[r].clone())  # (out/p, in)
        self.bias = nn.Parameter(full.bias.detach().chunk(p, dim=0)[r].clone())  # (out/p,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """This rank's share of a Linear split by input features.

    full is the unsplit nn.Linear(in, out), identical on every rank, in divisible by p.
    Rank r keeps weight columns r*in/p ... (r+1)*in/p, which multiply exactly the in/p features the
    column-parallel layer before it produced on this rank. The bias is kept whole: added once after the sum
    (in TPMLP), not once per rank.
    forward(x): (..., in/p) -> (..., out), this rank's partial product without the bias.
    """

    def __init__(self, full: nn.Linear):
        super().__init__()
        p, r = dist.get_world_size(), dist.get_rank()
        self.weight = nn.Parameter(full.weight.detach().chunk(p, dim=1)[r].clone())  # (out, in/p)
        self.bias = nn.Parameter(full.bias.detach().clone())  # (out,), whole

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)  # no bias here: p ranks would add it p times


class TPMLP(nn.Module):
    """The tensor-parallel version of an mlsys.gpt.MLP: f -> column -> GELU -> row -> g -> + bias.

    GELU is applied locally because each rank holds whole hidden features (column split); splitting c_fc by
    rows instead would need a sum before the nonlinearity, i.e. one more all-reduce.
    Output and x's gradient equal the unsplit MLP's on every rank; each weight's .grad is the matching block
    of the unsplit gradient, and the c_proj bias's .grad is the whole one (g's backward is the identity, so
    every rank sees the full output gradient).
    """

    def __init__(self, mlp: nn.Module):
        super().__init__()
        self.c_fc = ColumnParallelLinear(mlp.c_fc)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = RowParallelLinear(mlp.c_proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _CopyToTP.apply(x)  # f: all-reduce in backward
        h = self.gelu(self.c_fc(x))  # (B, T, 4C/p), local
        y = _ReduceFromTP.apply(self.c_proj(h))  # g: all-reduce in forward
        return y + self.c_proj.bias


# ----------------------------------------------------------------------------- plumbing

def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--C", type=int, default=768)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--tiny", action="store_true", help="C = 64, T = 64: CPU dry run")
    p.add_argument("--csv", default=os.path.join(RESULTS, "tp_mlp.csv"))
    return p.parse_args(argv)


def timed(fn, device: str, iters: int, warmup: int = 3) -> float:
    """median ms of fn() with the device synced on both ends of every call"""
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(iters):
        sync(); t0 = time.perf_counter(); fn(); sync()
        out.append((time.perf_counter() - t0) * 1e3)
    return sorted(out)[len(out) // 2]


def main(argv=None):
    from mlsys.dist import cleanup, print0, setup
    from mlsys.gpt import MLP, GPTConfig
    from mlsys.perf import append_csv, run_info

    args = get_args(argv)
    if args.tiny:
        args.C, args.T, args.iters = 64, 64, 5
    rank, world, device = setup()
    assert world > 1, "run with --nproc_per_node=2"
    torch.manual_seed(0)
    mlp = MLP(GPTConfig(n_embd=args.C)).to(device)                    # identical on every rank (same seed)
    tp = TPMLP(mlp).to(device)
    x = torch.randn(args.B, args.T, args.C, device=device, requires_grad=True)
    dy = torch.randn(args.B, args.T, args.C, device=device)

    def fwd_bwd(m):
        x.grad = None
        m.zero_grad(set_to_none=True)
        m(x).backward(dy)

    # correctness on the real sizes: output and input gradient vs the unsplit MLP
    ref_out = mlp(x); ref_out.backward(dy); ref_dx = x.grad.clone(); x.grad = None
    out = tp(x); out.backward(dy)
    err = max((out - ref_out).abs().max().item(), (x.grad - ref_dx).abs().max().item())
    print0(f"[tp_mlp] p = {world}, x = ({args.B}, {args.T}, {args.C}) fp32; max |TP - unsplit| over output and "
           f"input grad: {err:.2e}")

    ms_tp = timed(lambda: fwd_bwd(tp), device, args.iters)
    t = torch.tensor(ms_tp, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    ms_tp = t.item()
    buf = torch.randn(args.B, args.T, args.C, device=device)
    ms_comm = timed(lambda: (dist.all_reduce(buf), dist.all_reduce(buf)), device, args.iters)
    ms_one = float("nan")
    if rank == 0:                                   # the unsplit MLP on one GPU, nobody else involved
        ms_one = timed(lambda: fwd_bwd(mlp), device, args.iters)
    dist.barrier()
    w_full = sum(p.numel() * p.element_size() for p in mlp.parameters()) / 2**20
    w_tp = sum(p.numel() * p.element_size() for p in tp.parameters()) / 2**20
    nbytes = args.B * args.T * args.C * 4
    print0(f"  unsplit MLP, 1 GPU:     {ms_one:8.2f} ms fwd+bwd, weights {w_full:6.1f} MiB")
    print0(f"  TP MLP, {world} GPUs:       {ms_tp:8.2f} ms fwd+bwd, weights {w_tp:6.1f} MiB per GPU")
    print0(f"  2 all-reduces of {nbytes / 1e6:.2f} MB: {ms_comm:6.2f} ms (the TP MLP's communication)")
    if rank == 0 and not args.tiny:
        append_csv(args.csv, {**run_info(device), "world": world, "B": args.B, "T": args.T, "C": args.C,
                              "ms_unsplit_1gpu": round(ms_one, 3), "ms_tp": round(ms_tp, 3),
                              "ms_2_allreduces": round(ms_comm, 3), "allreduce_MB": round(nbytes / 1e6, 2),
                              "weights_MiB_unsplit": round(w_full, 1), "weights_MiB_per_gpu_tp": round(w_tp, 1),
                              "max_err": f"{err:.2e}"})
    cleanup()


if __name__ == "__main__":
    main()
