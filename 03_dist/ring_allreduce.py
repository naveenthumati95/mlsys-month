"""
Ring all-reduce from point-to-point sends and receives (Week 3 Day 2).

Every rank holds a tensor t; afterwards every rank holds the elementwise sum over all ranks, exactly like
dist.all_reduce(t). Two phases of p - 1 steps each (reduce-scatter, then all-gather), each step moving one
chunk of about N/p elements to the right neighbour and receiving one from the left.

Run from mlsys-month/:
  pytest -q tests/test_ring.py                                       # Mac / CPU: 2 and 4 gloo processes
  torchrun --standalone --nproc_per_node=4 03_dist/ring_allreduce.py # CPU check by hand (gloo)
  torchrun --standalone --nproc_per_node=2 03_dist/ring_allreduce.py # Kaggle 2×T4 (NCCL), used on Day 3
"""
import torch
import torch.distributed as dist

def cdiv(a, b):
    return (a + b - 1) // b


def ring_all_reduce(t: torch.Tensor) -> torch.Tensor:
    """TODO(you)
    What: sum t across all ranks, in place, using only dist.isend / dist.irecv between ring neighbours
          (rank r sends to (r + 1) % p and receives from (r - 1) % p).
    Takes: t  any 1-D float tensor, same length on every rank; the length need not be divisible by p
              (and may even be smaller than p).
    Returns: t itself, now holding the sum.
    Must: no dist.all_reduce or any other collective inside.
    Done when: pytest -q tests/test_ring.py
    """
    r = dist.get_rank()
    p = dist.get_world_size()
    N = t.shape[0]
    blk = cdiv(N, p)
    right = (r + 1) % p
    left = (r + p - 1) % p

    def chunk_bounds(idx):
        start = min(N, idx * blk)
        end = min(N, start + blk)
        return start, end

    for i in range(p-1):
        # Chunk to send
        send_idx = (r - i) % p
        # Chunk to receive and accumulate
        recv_idx = (r - i - 1) % p
        ss, se = chunk_bounds(send_idx)
        rs, re = chunk_bounds(recv_idx)
        send_buf = t[ss:se]
        recv_buf = torch.empty(
            re - rs,
            dtype=t.dtype,
            device=t.device
        )
        # send and recv posted as one group: separate NCCL p2p ops run one after another and deadlock
        reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, send_buf, right),
                                       dist.P2POp(dist.irecv, recv_buf, left)])
        for req in reqs:
            req.wait()
        # Accumulate received chunk
        t[rs:re] += recv_buf

    for i in range(p - 1):
        # Chunk to forward
        send_idx = (r + 1 - i) % p
        # Chunk received from left neighbour
        recv_idx = (r - i) % p
        ss, se = chunk_bounds(send_idx)
        rs, re = chunk_bounds(recv_idx)
        send_buf = t[ss:se]
        recv_buf = torch.empty(
            re - rs,
            dtype=t.dtype,
            device=t.device
        )
        # send and recv posted as one group: separate NCCL p2p ops run one after another and deadlock
        reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, send_buf, right),
                                       dist.P2POp(dist.irecv, recv_buf, left)])
        for req in reqs:
            req.wait()
        # Store the received completed chunk
        t[rs:re].copy_(recv_buf)

    return t
    


def _check_and_time():
    """torchrun entry point: compare with dist.all_reduce at a few sizes, then time both (Day 3 uses this)."""
    import time

    from mlsys.dist import cleanup, print0, setup

    rank, world, device = setup()
    for n in (1, world - 1, 1000, 1027, 1 << 20):
        n = max(n, 1)
        g = torch.Generator().manual_seed(rank)
        x = torch.randn(n, generator=g).to(device)
        ref = x.clone()
        dist.all_reduce(ref)
        ring_all_reduce(x)
        err = (x - ref).abs().max().item()
        print0(f"n = {n:>8}: max |ring - all_reduce| = {err:.2e}  {'ok' if err < 1e-4 else 'FAIL'}")
    for name, fn in (("ring", ring_all_reduce), ("all_reduce", dist.all_reduce)):
        x = torch.randn(1 << 22, device=device)  # 16 MiB fp32
        for _ in range(3):
            fn(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(10):
            fn(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        print0(f"{name:10s} 16 MiB: {(time.perf_counter() - t0) / 10 * 1e3:.2f} ms (rank 0 wall time)")
    cleanup()


if __name__ == "__main__":
    _check_and_time()
