"""
Your data parallelism in 03_dist/dp_train.py: allreduce_grads (naive) and BucketedDP (bucketed + overlapped).
Every check runs 2 gloo processes on the CPU with a tiny GPT (2 layers, C = 32, vocab 64, T = 16), ~20 s.
The reference is one process training on the whole global batch: data parallelism must give exactly that.
Run:  pytest -q tests/test_dp.py
"""
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_dist"))
from mlsys.dist import run_workers  # noqa: E402

B, T, VOCAB = 2, 16, 64
CAPS_MB = [0.005, 0.02, 0.1, 1000.0]   # ~5 KiB (most tensors alone) ... one bucket for everything


def _model():
    from mlsys.gpt import GPT, GPTConfig
    torch.manual_seed(0)
    return GPT(GPTConfig(block_size=T, vocab_size=VOCAB, n_layer=2, n_head=2, n_embd=32, attn_impl="sdpa"))


def _batch(step, world):
    g = torch.Generator().manual_seed(100 + step)
    buf = torch.randint(0, VOCAB, (world * B, T + 1), generator=g)
    return buf[:, :-1].contiguous(), buf[:, 1:].contiguous()


def _reference_grads(step, world):
    """Gradients of one model on the whole global batch: what every rank must end up with."""
    m = _model()
    x, y = _batch(step, world)
    m(x, y)[1].backward()
    return [p.grad.clone() for p in m.parameters()]


def _local_backward(model, step, rank, world):
    x, y = _batch(step, world)
    model(x[rank * B:(rank + 1) * B], y[rank * B:(rank + 1) * B])[1].backward()


def _assert_grads(model, ref, what):
    for i, (p, g) in enumerate(zip(model.parameters(), ref)):
        assert p.grad is not None, f"{what}: parameter {i} has no .grad"
        torch.testing.assert_close(p.grad, g, rtol=1e-5, atol=1e-6, msg=lambda m: f"{what}, parameter {i}: {m}")


# ----------------------------------------------------------------------------- naive

def _naive(rank, world):
    from dp_train import allreduce_grads
    model = _model()
    _local_backward(model, 0, rank, world)
    allreduce_grads(model)
    _assert_grads(model, _reference_grads(0, world), "after allreduce_grads")


def test_naive_matches_global_batch():
    run_workers(_naive, 2)


# ----------------------------------------------------------------------------- bucketed: the buckets

def _buckets(rank, world):
    from dp_train import BucketedDP
    for cap in CAPS_MB:
        model = _model()
        params = list(model.parameters())
        dp = BucketedDP(model, cap)
        bs = dp.buckets
        flat = [p for b in bs for p in b]
        assert all(len(b) > 0 for b in bs), f"cap {cap}: empty bucket"
        assert len(flat) == len(params) and all(a is b for a, b in zip(flat, reversed(params))), \
            f"cap {cap}: the buckets, read in order, must list every parameter exactly once, in reverse order"
        size = [sum(p.numel() * p.element_size() for p in b) for b in bs]
        limit = cap * 2**20
        for i, b in enumerate(bs):
            assert size[i] <= limit or len(b) == 1, f"cap {cap}: bucket {i} is over the cap with {len(b)} parameters"
            if i + 1 < len(bs):
                nxt = bs[i + 1][0]
                assert size[i] + nxt.numel() * nxt.element_size() > limit, \
                    f"cap {cap}: bucket {i} was closed although the next parameter still fit"
        if cap == 1000.0:
            assert len(bs) == 1, "a cap bigger than the model must give one bucket"
        # every rank must hold the same buckets
        pos = {id(p): i for i, p in enumerate(params)}
        mine = [[pos[id(p)] for p in b] for b in bs]
        everyone = [None] * world
        dist.all_gather_object(everyone, mine)
        assert all(e == mine for e in everyone), f"cap {cap}: ranks built different buckets"


def test_bucketed_buckets():
    run_workers(_buckets, 2)


# ----------------------------------------------------------------------------- bucketed: overlap and correctness

def _overlap(rank, world):
    from dp_train import BucketedDP
    model = _model()
    dp = BucketedDP(model, 0.02)
    assert len(dp.buckets) >= 3, "test setup: expected several buckets at 0.02 MiB"
    calls, phase = [], ["backward"]
    real = dist.all_reduce

    def spy(tensor, *args, **kwargs):
        calls.append((phase[0], kwargs.get("async_op", args[2] if len(args) > 2 else False)))
        return real(tensor, *args, **kwargs)

    dist.all_reduce = spy
    try:
        for step in range(2):   # the second step checks that the counters were reset
            calls.clear()
            phase[0] = "backward"
            model.zero_grad(set_to_none=True)
            _local_backward(model, step, rank, world)
            phase[0] = "finish"
            dp.finish()
            assert len(calls) == len(dp.buckets), \
                f"step {step}: expected one all-reduce per bucket ({len(dp.buckets)}), got {len(calls)}"
            assert all(ph == "backward" for ph, _ in calls), \
                f"step {step}: every all-reduce must be launched during backward (from a hook), not in finish()"
            assert all(a for _, a in calls), f"step {step}: launch the all-reduces with async_op=True"
            _assert_grads(model, _reference_grads(step, world), f"step {step}, after finish()")
    finally:
        dist.all_reduce = real


def test_bucketed_overlaps_and_matches():
    run_workers(_overlap, 2)


def _train(rank, world):
    """3 optimizer steps with BucketedDP == 3 steps of one process on the global batch."""
    from dp_train import BucketedDP
    model, ref = _model(), _model()
    dp = BucketedDP(model, 0.02)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    opt_ref = torch.optim.SGD(ref.parameters(), lr=0.5)
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        _local_backward(model, step, rank, world)
        dp.finish()
        opt.step()
        opt_ref.zero_grad(set_to_none=True)
        x, y = _batch(step, world)
        ref(x, y)[1].backward()
        opt_ref.step()
    for i, (p, q) in enumerate(zip(model.parameters(), ref.parameters())):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6, msg=lambda m: f"after 3 steps, parameter {i}: {m}")


def test_bucketed_trains_like_one_process():
    run_workers(_train, 2)
