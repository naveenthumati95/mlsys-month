"""
Week 1 Day 1: perf utils. Fast, CPU only, no download.
Run:  pytest -q -s tests/test_perf.py

The FLOPs test is the verification for checkpoint 1: your hand-derived flops_per_token must agree
with what PyTorch itself counts on a real forward+backward.
"""
import math
import time

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from mlsys.gpt import GPT, GPTConfig
from mlsys.perf import StepTimer, flops_per_token, mfu

# Small enough to run in a second on CPU, big enough that biases/LayerNorm/wpe are a small share of N.
CFG = GPTConfig(block_size=256, vocab_size=4096, n_layer=4, n_head=4, n_embd=256)
B, T = 2, 256


def measured_flops_per_token(cfg: GPTConfig, B: int, T: int) -> float:
    """
    What PyTorch counts for one fwd+bwd. FlopCounterMode counts matmul-like ops only
    (mm/addmm/bmm/sdpa), not softmax/layernorm/GELU/embedding gathers. That's the convention
    MFU uses too: pointwise ops are memory-bound and ~free in FLOP terms.
    """
    torch.manual_seed(0)
    m = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (B, T))
    counter = FlopCounterMode(display=False)
    with counter:
        _, loss = m(idx, idx)
        loss.backward()
    return counter.get_total_flops() / (B * T)


def test_flops_per_token_matches_flop_counter():
    measured = measured_flops_per_token(CFG, B, T)
    mine = flops_per_token(CFG.n_layer, CFG.n_embd, CFG.vocab_size, T)
    rel = abs(mine - measured) / measured
    print(f"\n  measured {measured/1e6:.2f} MFLOP/tok | yours {mine/1e6:.2f} | rel err {rel:.2%}")
    assert rel < 0.03, "off by >3%: check the attention term, the lm_head, and the x3 for backward"


def test_attention_term_scales_with_T():
    """Doubling T must raise FLOPs/token (attention), but by less than 2x (the 6N part doesn't move)."""
    f1 = flops_per_token(12, 768, 50257, 512)
    f2 = flops_per_token(12, 768, 50257, 1024)
    assert f1 < f2 < 2 * f1


def test_124M_sanity():
    """6N is the floor-ish rule of thumb; your number at T=1024 should be within ~25% above it."""
    n = 124_439_808
    f = flops_per_token(12, 768, 50257, 1024)
    print(f"\n  124M @ T=1024: {f/1e6:.1f} MFLOP/tok vs 6N = {6*n/1e6:.1f}")
    assert 6 * n * 0.95 < f < 6 * n * 1.25


def test_mfu():
    assert mfu(1.0, 1.0, None) is None
    assert math.isclose(mfu(1000, 1e9, 1e12), 1.0)
    assert math.isclose(mfu(500, 1e9, 1e12), 0.5)


def test_step_timer_cpu():
    t = StepTimer("cpu")
    for _ in range(5):
        t.start(); time.sleep(0.01); t.stop()
    assert len(t.times_ms) == 5
    assert 9 < t.median_ms() < 30
    assert 9 < t.median_ms(skip=2) < 30
