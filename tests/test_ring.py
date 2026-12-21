"""
Your ring all-reduce (03_dist/ring_allreduce.py) must give exactly what dist.all_reduce gives, for any number of
processes and any length, without calling a collective. CPU, gloo, 2 and 4 local processes, ~10 s.
Run:  pytest -q tests/test_ring.py
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_dist"))
from mlsys.dist import run_workers  # noqa: E402

LENGTHS = [1, 3, 8, 1000, 1027]  # shorter than p, not divisible by p, divisible, large and odd


def _no_collectives(*args, **kwargs):
    raise AssertionError("ring_all_reduce must use only isend/irecv, not a collective")


def _check(rank: int, world: int) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_dist"))
    from ring_allreduce import ring_all_reduce

    for n in LENGTHS:
        # every rank can rebuild every other rank's input, so the expected sum is computed locally
        inputs = [torch.randn(n, generator=torch.Generator().manual_seed(1000 * r + n)) for r in range(world)]
        expected = torch.stack(inputs).sum(0)
        t = inputs[rank].clone()
        saved = {name: getattr(dist, name) for name in
                 ("all_reduce", "reduce", "broadcast", "all_gather", "all_gather_into_tensor",
                  "reduce_scatter", "reduce_scatter_tensor")}
        for name in saved:
            setattr(dist, name, _no_collectives)
        try:
            out = ring_all_reduce(t)
        finally:
            for name, fn in saved.items():
                setattr(dist, name, fn)
        assert out is t, "ring_all_reduce must work in place and return t"
        err = (t - expected).abs().max().item()
        assert err < 1e-5, f"rank {rank}, world {world}, n = {n}: max abs error {err:.2e}"


@pytest.mark.parametrize("world", [2, 4])
def test_ring_matches_sum(world):
    run_workers(_check, world)
