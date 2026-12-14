"""
Day 5: the training-step plumbing in mlsys/train.py. CPU only, tiny model, runs in seconds (Mac is fine).
Run:  pytest -q -s tests/test_train.py
The first and last tests check YOUR two lines (the decay split and the loss division).
"""
import math

import torch

from mlsys.gpt import GPT, GPTConfig
from mlsys.train import configure_optimizers, forward_backward, get_lr

TINY = GPTConfig(block_size=64, vocab_size=512, n_layer=2, n_head=4, n_embd=64)


def test_decay_split():
    """Matrices (matmul + embedding weights) decay; biases and LayerNorm params don't."""
    torch.manual_seed(0)
    model = GPT(TINY)
    opt = configure_optimizers(model, weight_decay=0.1, lr=1e-3)
    decay, nodecay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and nodecay["weight_decay"] == 0.0
    names = {id(p): n for n, p in model.named_parameters()}
    assert all(p.dim() >= 2 for p in decay["params"]), [names[id(p)] for p in decay["params"] if p.dim() < 2]
    assert all(p.dim() < 2 for p in nodecay["params"]), [names[id(p)] for p in nodecay["params"] if p.dim() >= 2]
    # per layer: c_attn, attn.c_proj, c_fc, mlp.c_proj weights decay (4); ln_1, ln_2 weight+bias and the
    # 4 Linear biases don't (8). Plus wte (tied with lm_head, counted once) + wpe, and ln_f weight + bias.
    L = TINY.n_layer
    assert len(decay["params"]) == 4 * L + 2, len(decay["params"])
    assert len(nodecay["params"]) == 8 * L + 2, len(nodecay["params"])
    # the tied wte / lm_head tensor appears exactly once
    assert sum(p is model.lm_head.weight for p in decay["params"]) == 1


def test_lr_schedule():
    max_lr, min_lr, warm, total = 6e-4, 6e-5, 10, 100
    lrs = [get_lr(i, max_lr, min_lr, warm, total) for i in range(total + 5)]
    assert lrs[0] > 0, "the first step must not have lr = 0 (a wasted step)"
    assert math.isclose(lrs[warm - 1], max_lr) and math.isclose(lrs[warm], max_lr)
    assert all(a < b for a, b in zip(lrs[:warm - 1], lrs[1:warm])), "warmup must increase"
    assert all(a >= b for a, b in zip(lrs[warm:total], lrs[warm + 1:total + 1])), "cosine part must decrease"
    assert math.isclose(lrs[total], min_lr) and math.isclose(lrs[-1], min_lr)
    mid = warm + (total - warm) // 2
    assert math.isclose(lrs[mid], (max_lr + min_lr) / 2, rel_tol=1e-6), "halfway through the cosine = the average"


class FixedLoader:
    """Same contiguous stream as DataLoaderLite: B=4 once gives the same 4 sequences as B=1 four times."""
    def __init__(self, tokens, B, T):
        self.tokens, self.B, self.T, self.pos = tokens, B, T, 0

    def next_batch(self):
        buf = self.tokens[self.pos: self.pos + self.B * self.T + 1]
        self.pos += self.B * self.T
        return buf[:-1].view(self.B, self.T), buf[1:].view(self.B, self.T)


def _grads(B, accum, tokens, T=32):
    torch.manual_seed(0)
    model = GPT(TINY)
    loss = forward_backward(model, FixedLoader(tokens, B, T), grad_accum=accum, device="cpu")
    grads = [p.grad.detach().clone() for p in model.parameters()]
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads])).item()
    return loss.item(), grads, norm


def test_grad_accum_matches_big_batch():
    """✅ Measure check 2 on CPU: 4 micro-batches of B=1 == one batch of B=4 (same data, same init)."""
    tokens = torch.randint(0, TINY.vocab_size, (4 * 32 + 1,), generator=torch.Generator().manual_seed(1))
    loss_big, g_big, n_big = _grads(B=4, accum=1, tokens=tokens)
    loss_acc, g_acc, n_acc = _grads(B=1, accum=4, tokens=tokens)
    ratio = n_acc / n_big
    print(f"\n[grad accum] grad norm B=4 x1: {n_big:.6f} | B=1 x4: {n_acc:.6f} | ratio {ratio:.6f} "
          f"| loss {loss_big:.6f} vs {loss_acc:.6f}")
    assert abs(ratio - 4) > 0.01, "ratio is 4: the loss is not divided by grad_accum (see the TODO in forward_backward)"
    assert abs(ratio - 1) < 1e-5, f"grad norms differ by {ratio:.6f}x, expected 1"
    assert math.isclose(loss_acc, loss_big, rel_tol=1e-5), "the returned loss should be the mean over micro-batches"
    for a, b in zip(g_acc, g_big):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
