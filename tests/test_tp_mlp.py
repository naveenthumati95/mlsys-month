"""
Your tensor-parallel MLP in 03_dist/tp_mlp.py must compute exactly what the unsplit mlsys.gpt.MLP computes: the same
output and input gradient on every rank, and on each rank the matching block of every weight and bias gradient.
2 and 4 gloo processes on the CPU, C = 32 (hidden 128), B = 2, T = 8, ~10 s.   Run:  pytest -q tests/test_tp_mlp.py
"""
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_dist"))
from mlsys.dist import run_workers  # noqa: E402

B, T, C = 2, 8, 32


def _check(rank, world):
    from mlsys.gpt import MLP, GPTConfig
    from tp_mlp import TPMLP
    torch.manual_seed(0)
    mlp = MLP(GPTConfig(n_embd=C))
    with torch.no_grad():                       # non-zero biases, so a bias added twice (or never) shows
        mlp.c_fc.bias.normal_(); mlp.c_proj.bias.normal_()
    x = torch.randn(B, T, C)
    dy = torch.randn(B, T, C)

    xr = x.clone().requires_grad_()
    ref = copy.deepcopy(mlp)
    ref(xr).backward(dy)

    tp = TPMLP(mlp)
    assert tp.c_fc.weight.shape == (4 * C // world, C), f"c_fc.weight should be ({4 * C // world}, {C}), is {tuple(tp.c_fc.weight.shape)}"
    assert tp.c_fc.bias.shape == (4 * C // world,), f"c_fc.bias should be ({4 * C // world},), is {tuple(tp.c_fc.bias.shape)}"
    assert tp.c_proj.weight.shape == (C, 4 * C // world), f"c_proj.weight should be ({C}, {4 * C // world}), is {tuple(tp.c_proj.weight.shape)}"
    assert tp.c_proj.bias.shape == (C,), f"c_proj.bias should be the whole ({C},), is {tuple(tp.c_proj.bias.shape)}"
    xt = x.clone().requires_grad_()
    out = tp(xt)
    torch.testing.assert_close(out, ref(x), msg=lambda m: f"rank {rank}: forward output differs: {m}")
    out.backward(dy)
    torch.testing.assert_close(xt.grad, xr.grad, msg=lambda m: f"rank {rank}: input gradient differs (f's backward?): {m}")
    want = {
        "c_fc.weight": ref.c_fc.weight.grad.chunk(world, 0)[rank],
        "c_fc.bias": ref.c_fc.bias.grad.chunk(world, 0)[rank],
        "c_proj.weight": ref.c_proj.weight.grad.chunk(world, 1)[rank],
        "c_proj.bias": ref.c_proj.bias.grad,
    }
    for name, g in want.items():
        got = dict(tp.named_parameters())[name].grad
        assert got is not None, f"rank {rank}: {name} has no gradient"
        torch.testing.assert_close(got, g, msg=lambda m: f"rank {rank}: {name}.grad differs: {m}")
    for name, p in tp.named_parameters():       # the TP layer must hold copies, not views of the full MLP
        for q in mlp.parameters():
            assert p.untyped_storage().data_ptr() != q.untyped_storage().data_ptr(), \
                f"{name} shares memory with the unsplit MLP: keep a copy of the slice (.clone())"


def test_tp_mlp_2_ranks():
    run_workers(_check, 2)


def test_tp_mlp_4_ranks():
    run_workers(_check, 4)
