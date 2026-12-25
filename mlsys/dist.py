"""
Small torch.distributed helpers for Week 3. The same code runs:
  - under torchrun on GPUs (Kaggle 2×T4): backend NCCL, one GPU per process
  - under torchrun on the Mac or in tests: backend gloo, CPU tensors, 2–4 processes

  rank, world, device = setup()      # reads RANK / WORLD_SIZE / LOCAL_RANK set by torchrun
  print0("only rank 0 prints this")
  reduce_scatter(out, inp)           # NCCL's real op, or all-reduce + slice on gloo (same result)
  all_gather(out, inp)               # out = every rank's inp, concatenated in rank order (inp may be a view of out)
  cleanup()

  run_workers(fn, world, *args)      # tests: start `world` gloo processes on this machine and run fn(rank, world, *args)
"""
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def setup(backend: str | None = None) -> tuple[int, int, str]:
    """Init the default process group from torchrun's env vars. Returns (rank, world_size, device)."""
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cpu"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world,
                                device_id=torch.device(device) if backend == "nccl" else None)
    return rank, world, device


def cleanup() -> None:
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def print0(*args, **kwargs) -> None:
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, **kwargs, flush=True)


def reduce_scatter(output: torch.Tensor, input: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """
    output (n,) on every rank = op over ranks of input[rank*n : (rank+1)*n], where input is (world*n,).
    NCCL: dist.reduce_scatter_tensor. gloo has no reduce-scatter, so it all-reduces a copy and keeps this
    rank's slice: same result, twice the traffic (fine for CPU tests, never used for timing).
    """
    world, rank = dist.get_world_size(), dist.get_rank()
    assert input.numel() == world * output.numel(), (input.shape, output.shape, world)
    if dist.get_backend() == "nccl":
        dist.reduce_scatter_tensor(output, input, op=op)
    else:
        tmp = input.clone()
        dist.all_reduce(tmp, op=op)
        output.copy_(tmp.view(world, -1)[rank].view_as(output))
    return output


def all_gather(output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    """
    output (world*n,) on every rank = concat over ranks of input (n,), in rank order. input may be this rank's own
    slice of output (an in-place all-gather, what ZeRO and FSDP do). NCCL: dist.all_gather_into_tensor.
    gloo: dist.all_gather into separate tensors, then one copy (older gloo builds lack all_gather_into_tensor).
    """
    world = dist.get_world_size()
    assert output.numel() == world * input.numel(), (output.shape, input.shape, world)
    if dist.get_backend() == "nccl":
        dist.all_gather_into_tensor(output, input)
    else:
        parts = [torch.empty_like(input) for _ in range(world)]
        dist.all_gather(parts, input.contiguous())
        output.copy_(torch.cat(parts).view_as(output))
    return output


# ----------------------------------------------------------------------------- local multi-process runs (tests)

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, port: int, fn, args) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                      LOCAL_RANK=str(rank))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        fn(rank, world, *args)
    finally:
        dist.destroy_process_group()


def run_workers(fn, world: int, *args) -> None:
    """
    Run fn(rank, world, *args) in `world` fresh processes connected by gloo on 127.0.0.1, and wait for all of them.
    fn must be a module-level function (spawned processes import it by name). An exception (e.g. a failed
    assert) in any process makes this raise.
    """
    mp.spawn(_worker, args=(world, _free_port(), fn, args), nprocs=world, join=True)
