"""
mlsys/memcalc.py must agree with the real model and the real optimizer. CPU only, a few seconds.
Run:  pytest -q tests/test_memcalc.py          (or -k count / -k static for one function)

The full-size GPT-2 is built on the "meta" device: shapes and dtypes are real, but no memory is allocated
and nothing is initialized, so it costs nothing.
"""
import pytest
import torch

from mlsys.gpt import GPT, GPTConfig
from mlsys.memcalc import count_params, static_memory

CONFIGS = {
    "gpt2_50304": GPTConfig(vocab_size=50304),
    "gpt2_50257": GPTConfig(),
    "tiny": GPTConfig(block_size=32, vocab_size=101, n_layer=3, n_head=4, n_embd=64),
}


def _meta_model(cfg: GPTConfig) -> GPT:
    with torch.device("meta"):
        return GPT(cfg)


def _nbytes(tensors) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


# ----------------------------------------------------------------------------- count_params

@pytest.mark.parametrize("name", CONFIGS)
def test_count_params_total(name):
    cfg = CONFIGS[name]
    m = _meta_model(cfg)
    real = sum(p.numel() for p in m.parameters())        # parameters() lists the tied tensor once
    got = count_params(cfg)
    assert got["total"] == real, f"total {got['total']:,} vs real {real:,} (diff {got['total'] - real:+,})"


@pytest.mark.parametrize("name", CONFIGS)
def test_count_params_parts(name):
    cfg = CONFIGS[name]
    m = _meta_model(cfg)
    t = m.transformer
    real = {
        "wte": t.wte.weight.numel(),
        "wpe": t.wpe.weight.numel(),
        "blocks": sum(p.numel() for p in t.h.parameters()),
        "ln_f": sum(p.numel() for p in t.ln_f.parameters()),
    }
    got = count_params(cfg)
    for k, v in real.items():
        assert got[k] == v, f"{k}: {got[k]:,} vs real {v:,}"
    assert got["total"] == sum(real.values()), "total must be the sum of the parts"


# ----------------------------------------------------------------------------- static_memory

@pytest.mark.parametrize("name", CONFIGS)
def test_static_fp32_adamw_vs_model(name):
    """fp32 weights, fp32 grads, fp32 AdamW: weights and buffers measured on the model itself."""
    cfg = CONFIGS[name]
    m = _meta_model(cfg)
    d = static_memory(cfg)
    w = _nbytes(m.parameters())
    assert d["weights"] == w, f"weights {d['weights']:,} vs {w:,}"
    assert d["grads"] == w, "fp32 grads are the same size as fp32 weights"
    assert d["optim"] == 2 * w, "AdamW keeps m and v, each the size of the weights"
    assert d["master"] == 0
    assert d["buffers"] == _nbytes(m.buffers()), f"buffers {d['buffers']:,} vs {_nbytes(m.buffers()):,}"
    assert d["total"] == d["weights"] + d["grads"] + d["optim"] + d["master"] + d["buffers"]


def test_static_mixed_precision_recipe():
    """bf16 weights and grads + fp32 master + fp32 AdamW = 2 + 2 + 4 + 8 = 16 bytes per parameter."""
    cfg = CONFIGS["gpt2_50304"]
    N = sum(p.numel() for p in _meta_model(cfg).parameters())
    d = static_memory(cfg, param_bytes=2, grad_bytes=2, optim_states=2, optim_bytes=4, master_bytes=4)
    assert (d["weights"], d["grads"], d["master"], d["optim"]) == (2 * N, 2 * N, 4 * N, 8 * N)
    buffers_bf16 = cfg.n_layer * cfg.block_size**2 * 2
    assert d["buffers"] == buffers_bf16, "buffers are stored in the weights' dtype (bf16 here)"
    assert d["total"] == 16 * N + buffers_bf16


def test_static_optim_vs_real_adamw():
    """After one real AdamW step on CPU, the optimizer's state tensors take exactly d['optim'] bytes."""
    cfg = CONFIGS["tiny"]
    torch.manual_seed(0)
    m = GPT(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    _, loss = m(x, x)
    loss.backward()
    opt.step()
    # Each parameter's state is {"step": scalar, "exp_avg": like p, "exp_avg_sq": like p}. Skip the scalar.
    states = [v for s in opt.state.values() for k, v in s.items() if k != "step"]
    assert static_memory(cfg)["optim"] == _nbytes(states)
