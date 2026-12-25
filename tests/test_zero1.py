"""
Your ZeRO-1 in 03_dist/zero1.py: 3 AdamW steps sharded over 2 (and 3) ranks must give exactly what plain AdamW gives on one
process with the gradient averaged over the ranks, and each rank's optimizer state must cover only its slice.
2 and 3 gloo processes on the CPU, tiny GPT (2 layers, C = 32, vocab 65, T = 16), ~10 s.   Run:  pytest -q tests/test_zero1.py
"""
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_dist"))
from mlsys.dist import run_workers  # noqa: E402

B, T, VOCAB = 2, 16, 65          # vocab 65: 28,064 parameters, not a multiple of 3, so 3 ranks need padding
# eps = 1e-2, not 1e-8: Adam divides by sqrt(v), which makes it blind to the scale of the gradient (a SUM over ranks
# instead of the average would step the same); a large eps makes the step depend on the scale, so that gets caught.
HP = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-2, weight_decay=0.1)


def _model():
    from mlsys.gpt import GPT, GPTConfig
    torch.manual_seed(0)
    return GPT(GPTConfig(block_size=T, vocab_size=VOCAB, n_layer=2, n_head=2, n_embd=32, attn_impl="sdpa"))


def _batch(step, world):
    g = torch.Generator().manual_seed(200 + step)
    buf = torch.randint(0, VOCAB, (world * B, T + 1), generator=g)
    return buf[:, :-1].contiguous(), buf[:, 1:].contiguous()


def _check(rank, world):
    from zero1 import ZeRO1
    model, ref = _model(), _model()
    params = list(model.parameters())
    total = sum(p.numel() for p in params)
    zero = ZeRO1(params, **HP)
    opt_ref = torch.optim.AdamW(ref.parameters(), **HP)
    for step in range(3):
        x, y = _batch(step, world)
        model(x[rank * B:(rank + 1) * B], y[rank * B:(rank + 1) * B])[1].backward()
        zero.step()
        model.zero_grad(set_to_none=True)
        ref(x, y)[1].backward()          # the global batch on one process = the gradient averaged over the ranks
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)
        for i, (p, q) in enumerate(zip(model.parameters(), ref.parameters())):
            torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-5,
                                       msg=lambda m: f"step {step}, parameter {i}: {m}")
    # the state covers only this rank's slice
    n = -(-total // world)
    state = [t for s in zero.optimizer.state.values() for k, t in s.items() if k in ("exp_avg", "exp_avg_sq")]
    assert len(state) == 2, f"expected exp_avg and exp_avg_sq for ONE flat slice, got {len(state)} tensors"
    assert all(t.numel() == n for t in state), \
        f"each Adam state tensor must hold this rank's slice ({n} numbers), got {[t.numel() for t in state]}"
    # every rank holds the same model
    v = torch.stack([p.detach().sum() for p in model.parameters()])
    hi, lo = v.clone(), v.clone()
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    assert torch.equal(hi, lo), "ranks ended with different parameters"


def test_zero1_matches_adamw_2_ranks():
    run_workers(_check, 2)


def test_zero1_matches_adamw_3_ranks():
    """3 ranks: the flat length is not a multiple of 3, so the padding matters."""
    run_workers(_check, 3)
