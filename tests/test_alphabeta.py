"""
The α–β pieces of 03_dist/allreduce_bench.py: the fit, the model, and the collective timer.
CPU only (the timer runs 2 gloo processes), ~10 s.   Run:  pytest -q tests/test_alphabeta.py
"""
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_dist"))
from allreduce_bench import fit_alpha_beta, ring_time  # noqa: E402
from mlsys.dist import run_workers  # noqa: E402

SIZES = [2**k for k in range(12, 30)]  # 4 KiB -> 512 MiB


def _model_all_reduce(n, p, alpha_us, beta):
    return 2 * (p - 1) * alpha_us + 2 * (p - 1) / p * n * beta * 1e6


# ----------------------------------------------------------------------------- ring_time

@pytest.mark.parametrize("p", [2, 4, 8])
def test_ring_time_all_reduce(p):
    a, b = 12.0, 1 / 9e9
    for n in (0, 4096, 2**27):
        assert ring_time(n, p, a, b, "all_reduce") == pytest.approx(_model_all_reduce(n, p, a, b))


@pytest.mark.parametrize("p", [2, 4, 8])
def test_ring_time_halves(p):
    """all_reduce = reduce_scatter + all_gather, and the two halves cost the same."""
    a, b = 7.0, 1 / 20e9
    for n in (4096, 2**20, 2**28):
        rs, ag = ring_time(n, p, a, b, "reduce_scatter"), ring_time(n, p, a, b, "all_gather")
        assert rs == pytest.approx(ag)
        assert rs + ag == pytest.approx(ring_time(n, p, a, b, "all_reduce"))


# ----------------------------------------------------------------------------- fit_alpha_beta

@pytest.mark.parametrize("p", [2, 4])
def test_fit_recovers_exact_model(p):
    alpha_us, beta = 15.0, 1 / 6e9  # 6 GB/s
    times = [_model_all_reduce(n, p, alpha_us, beta) for n in SIZES]
    a, b, bus = fit_alpha_beta(SIZES, times, p)
    assert a == pytest.approx(alpha_us, rel=1e-3), f"alpha {a}"
    assert b == pytest.approx(beta, rel=1e-3), f"beta {b}"
    assert bus == pytest.approx(6.0, rel=1e-3), f"busbw {bus} GB/s"


def test_fit_with_noise():
    """±5% multiplicative noise: alpha within 25%, bandwidth within 5%."""
    g = torch.Generator().manual_seed(0)
    alpha_us, beta = 20.0, 1 / 10e9
    times = [_model_all_reduce(n, 2, alpha_us, beta) * (1 + 0.05 * (2 * torch.rand(1, generator=g).item() - 1))
             for n in SIZES]
    a, b, bus = fit_alpha_beta(SIZES, times, 2)
    assert a == pytest.approx(alpha_us, rel=0.25), f"alpha {a}: a plain least squares lets the big sizes drown the small ones"
    assert bus == pytest.approx(10.0, rel=0.05), f"busbw {bus}"


# ----------------------------------------------------------------------------- time_collective

def _timer_worker(rank: int, world: int) -> None:
    from allreduce_bench import time_collective

    # 1. rank 1 is 3 ms late on every call: the group's time must show it on every rank
    def slow_on_one():
        if rank == 1:
            time.sleep(0.003)

    us = time_collective(slow_on_one, warmup=1, iters=5)
    assert 2500 < us < 50_000, f"rank {rank}: {us:.0f} µs for a call where rank 1 sleeps 3 ms"

    # 2. a real all_reduce: positive, and every rank reports the same number
    x = torch.ones(1 << 16)
    us = time_collective(lambda: dist.all_reduce(x), warmup=2, iters=5)
    assert us > 0
    got = torch.tensor([us], dtype=torch.float64)
    everyone = [torch.zeros(1, dtype=torch.float64) for _ in range(world)]
    dist.all_gather(everyone, got)
    assert all(e.item() == pytest.approx(us) for e in everyone), \
        f"ranks report different times: {[e.item() for e in everyone]}"


def test_time_collective_gloo():
    run_workers(_timer_worker, 2)
