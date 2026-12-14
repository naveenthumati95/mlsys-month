"""
Week 1 Day 4: the SDPA attention path (rung R4) must compute the same function as the hand-written one.
Fast, CPU, fp32, no download.   Run:  pytest -q -s tests/test_attn_sdpa.py

Same weights in both models (load_state_dict), only GPTConfig.attn_impl differs. If this passes, any
speed or memory change at R4 comes from HOW attention is computed, not WHAT is computed.
"""
import pytest
import torch

from mlsys.gpt import GPT, GPTConfig


def _pair(**kw):
    torch.manual_seed(0)
    cfg = dict(block_size=128, vocab_size=512, n_layer=2, n_head=4, n_embd=64) | kw
    manual = GPT(GPTConfig(attn_impl="manual", **cfg)).eval()
    sdpa = GPT(GPTConfig(attn_impl="sdpa", **cfg)).eval()
    sdpa.load_state_dict(manual.state_dict())     # identical weights; the mask buffer isn't in state_dict
    return manual, sdpa


@pytest.mark.parametrize("B,T", [(2, 16), (1, 128)])
def test_forward_matches(B, T):
    manual, sdpa = _pair()
    idx = torch.randint(0, 512, (B, T))
    with torch.no_grad():
        a, b = manual(idx)[0], sdpa(idx)[0]
    diff = (a - b).abs().max().item()
    print(f"\n  B={B} T={T} max abs logit diff {diff:.2e}")
    assert torch.allclose(a, b, atol=1e-5), diff


def test_causal():
    """Changing a FUTURE token must not change earlier logits (both paths)."""
    manual, sdpa = _pair()
    idx = torch.randint(0, 512, (1, 32))
    idx2 = idx.clone(); idx2[0, -1] = (idx2[0, -1] + 1) % 512
    for m in (manual, sdpa):
        with torch.no_grad():
            a, b = m(idx)[0], m(idx2)[0]
        assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)


def test_gradients_match():
    """Backward through SDPA (recompute-based in tiled kernels) gives the same grads as storing att."""
    manual, sdpa = _pair()
    manual.train(); sdpa.train()
    idx = torch.randint(0, 512, (2, 64))
    for m in (manual, sdpa):
        m.zero_grad()
        m(idx, idx)[1].backward()
    for (n, p1), (_, p2) in zip(manual.named_parameters(), sdpa.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), n


def test_default_is_manual():
    """HF parity relies on the default staying the hand-written path."""
    assert GPTConfig().attn_impl == "manual"
