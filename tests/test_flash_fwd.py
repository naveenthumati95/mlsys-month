"""
The tiled FlashAttention forward (02_kernels/flash_fwd.py) must compute exactly the same thing as plain attention.
CPU, fp32, small shapes, a few seconds.   Run:  pytest -q tests/test_flash_fwd.py

Shapes are chosen so that T is not a multiple of the block sizes and block_q != block_k, which is where
the loop bounds, the causal skip and the diagonal mask usually go wrong.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_kernels"))
from flash_fwd import attention_naive, flash_attn_fwd  # noqa: E402


def _qkv(B=2, nh=3, T=64, d=16, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(B, nh, T, d, generator=g) * scale for _ in range(3)]


def _scores(q, k, causal):
    T = q.shape[-2]
    s = q @ k.transpose(-2, -1) * q.shape[-1] ** -0.5
    if causal:
        s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    return s


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("T,bq,bk", [(64, 16, 16), (100, 32, 32), (100, 32, 16), (77, 16, 64), (128, 128, 128), (5, 16, 16)])
def test_matches_sdpa(causal, T, bq, bk):
    q, k, v = _qkv(T=T)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    out, _ = flash_attn_fwd(q, k, v, causal=causal, block_q=bq, block_k=bk)
    diff = (out - ref).abs().max().item()
    assert diff < 1e-5, f"T={T} block_q={bq} block_k={bk} causal={causal}: max abs diff {diff:.2e}"


@pytest.mark.parametrize("causal", [False, True])
def test_naive_reference_matches_sdpa(causal):
    q, k, v = _qkv(T=50)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert torch.allclose(attention_naive(q, k, v, causal), ref, atol=1e-5)


@pytest.mark.parametrize("causal", [False, True])
def test_logsumexp(causal):
    q, k, v = _qkv(T=90)
    _, lse = flash_attn_fwd(q, k, v, causal=causal, block_q=32, block_k=16)
    ref = torch.logsumexp(_scores(q, k, causal), dim=-1)
    assert lse.shape == ref.shape
    assert torch.allclose(lse, ref, atol=1e-5), f"max abs diff {(lse - ref).abs().max().item():.2e}"


def test_block_size_does_not_matter():
    q, k, v = _qkv(T=96)
    a, _ = flash_attn_fwd(q, k, v, causal=True, block_q=8, block_k=8)
    b, _ = flash_attn_fwd(q, k, v, causal=True, block_q=96, block_k=96)
    assert torch.allclose(a, b, atol=1e-5)


def test_large_scores_stay_finite():
    q, k, v = _qkv(T=64, scale=30.0)        # scores in the thousands: exp() overflows without the running max
    out, lse = flash_attn_fwd(q, k, v, causal=True, block_q=16, block_k=16)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-4)
