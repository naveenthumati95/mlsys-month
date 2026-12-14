"""
Week 1 Day 4 exercise: online softmax (the heart of FlashAttention), in plain PyTorch.
Run:  python 01_perf/online_softmax.py

*** Written by Claude on Dec 14 at Mate's request: NOT a closed-book attempt. ***
Redo it yourself later: delete the body of `online_attention`, keep the setup, and rewrite it from the
derivation in notes.md (Day 4, check 1).

Task: compute  softmax(q @ k.T / sqrt(d)) @ v  for one query block without ever building the full
(256, 1024) score matrix. Walk over k, v in blocks of 128 rows and keep only, per query row:
    m  (256, 1)   the largest score seen so far
    l  (256, 1)   sum over seen keys of exp(score - m)
    o  (256, 64)  sum over seen keys of exp(score - m) * v_row     (un-normalized output)
"""
import torch


def online_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block: int = 128) -> torch.Tensor:
    Nq, d = q.shape
    scale = d ** -0.5
    m = torch.full((Nq, 1), float("-inf"))   # running max: starts at -inf so the first block always wins
    l = torch.zeros(Nq, 1)                   # running denominator
    o = torch.zeros(Nq, v.shape[1])          # running un-normalized numerator
    for j in range(0, k.shape[0], block):
        kj, vj = k[j:j + block], v[j:j + block]            # (block, d): the only K/V rows "in SRAM" now
        s = q @ kj.T * scale                               # (Nq, block): scores for THIS block only
        m_new = torch.maximum(m, s.max(dim=-1, keepdim=True).values)
        alpha = torch.exp(m - m_new)                       # rescale factor for everything accumulated so far
        p = torch.exp(s - m_new)                           # this block's exponentials, relative to the new max
        l = alpha * l + p.sum(dim=-1, keepdim=True)
        o = alpha * o + p @ vj
        m = m_new
    return o / l                                           # normalize once, at the very end


if __name__ == "__main__":
    torch.manual_seed(0)
    q, k, v = torch.randn(256, 64), torch.randn(1024, 64), torch.randn(1024, 64)
    ref = torch.softmax(q @ k.T / 64 ** 0.5, dim=-1) @ v
    out = online_attention(q, k, v)
    print("max abs diff:", (out - ref).abs().max().item())
    assert torch.allclose(out, ref, atol=1e-5)
    # ✅ extra checks: block size must not matter, and huge scores must not overflow (that's what m is for)
    for b in (1, 37, 1024):
        assert torch.allclose(online_attention(q, k, v, b), ref, atol=1e-5), b
    big = q * 100
    ref_big = torch.softmax(big @ k.T / 8, dim=-1) @ v
    assert torch.allclose(online_attention(big, k, v), ref_big, atol=1e-4)
    print("online softmax OK (any block size, numerically stable)")
