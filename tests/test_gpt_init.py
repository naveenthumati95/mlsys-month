"""
Day 3: weight tying + GPT-2 init. Fast (no download).
Run:  pytest -q -s tests/test_gpt_init.py      (then re-run test_hf_parity.py: it must still pass)
"""
import math

import pytest
import torch

from mlsys.gpt import GPT, GPTConfig

SMALL = GPTConfig(block_size=64, vocab_size=1000, n_layer=4, n_head=4, n_embd=128)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(SMALL)


def test_weight_tying(model):
    assert model.lm_head.weight is model.transformer.wte.weight, "wte and lm_head must be the SAME tensor"
    # parameters() de-dups shared tensors, state_dict() does not
    n_params = sum(p.numel() for p in model.parameters())
    n_sd = sum(v.numel() for v in model.state_dict().values())
    assert n_sd - n_params == SMALL.vocab_size * SMALL.n_embd


def _std(t):
    return t.float().std().item()


def test_linear_and_embedding_std(model):
    blk = model.transformer.h[0]
    for name, w in [("wte", model.transformer.wte.weight), ("wpe", model.transformer.wpe.weight),
                    ("c_attn", blk.attn.c_attn.weight), ("c_fc", blk.mlp.c_fc.weight)]:
        assert abs(_std(w) - 0.02) < 0.002, f"{name} std {_std(w):.4f}, expected 0.02"


def test_residual_projection_scaled(model):
    expected = 0.02 * (2 * SMALL.n_layer) ** -0.5
    blk = model.transformer.h[0]
    for name, w in [("attn.c_proj", blk.attn.c_proj.weight), ("mlp.c_proj", blk.mlp.c_proj.weight)]:
        assert abs(_std(w) - expected) < 0.1 * expected, f"{name} std {_std(w):.5f}, expected {expected:.5f}"


def test_biases_zero(model):
    for n, p in model.named_parameters():
        if n.endswith(".bias") and ".ln_" not in n and "ln_f" not in n:
            assert torch.count_nonzero(p) == 0, f"{n} not zero-initialized"


def test_loss_at_init_near_uniform():
    """Fresh GPT-2-vocab model should predict ~uniform: loss ≈ ln(50257) ≈ 10.82."""
    torch.manual_seed(0)
    cfg = GPTConfig(block_size=64, vocab_size=50257, n_layer=2, n_head=4, n_embd=128)
    m = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (4, 32))
    targets = torch.randint(0, cfg.vocab_size, (4, 32))  # independent of idx (see note below)
    _, loss = m(idx, targets)
    # Note: using targets=idx here gives ~9.8, not 10.8. With tied embeddings the residual stream
    # still contains the input token's own embedding, and lm_head IS wte, so logit[input token]
    # = x . e_token is large and positive -> the "predict yourself" task is easy even at init.
    print(f"\n  init loss {loss.item():.3f} vs ln(V) {math.log(cfg.vocab_size):.3f}")
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.5
