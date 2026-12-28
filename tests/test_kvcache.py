"""
The KV cache must change how much work a forward pass does, never its result.
CPU, fp32, a tiny GPT, a few seconds. No downloads.   Run:  pytest -q tests/test_kvcache.py

cache     KVCache on its own: shapes, contents, one fixed allocation, overflow, reset, size in bytes
logits    model(idx, cache=cache) gives the uncached logits, however the prompt is cut into pieces
causal    a later token never changes an earlier token's keys, values or output
generate  same tokens as re-running the whole sequence, in exactly n forward passes
"""
import os
import sys

import pytest
import torch

from mlsys.gpt import GPT, GPTConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_inference"))
from kvcache import KVCache, generate, generate_uncached  # noqa: E402

B, T, V = 2, 24, 101
ATOL = 1e-5


def _model(attn: str) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(block_size=64, vocab_size=V, n_layer=3, n_head=4, n_embd=64, attn_impl=attn)).eval()


def _idx(t: int = T, b: int = B) -> torch.Tensor:
    return torch.randint(0, V, (b, t), generator=torch.Generator().manual_seed(1))


def _kv(cfg: GPTConfig, t: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    shape = (B, cfg.n_head, t, cfg.n_embd // cfg.n_head)
    return torch.randn(shape, generator=g), torch.randn(shape, generator=g)


# ------------------------------------------------------------------ cache

def test_cache_returns_everything_so_far():
    cfg = _model("sdpa").config
    cache = KVCache(cfg, B, max_len=16)
    assert cache.length == 0 and cache.max_len == 16
    ks, vs = [[] for _ in range(cfg.n_layer)], [[] for _ in range(cfg.n_layer)]
    for step, t in enumerate((5, 1, 3)):
        before = cache.length
        for layer in range(cfg.n_layer):
            k, v = _kv(cfg, t, seed=100 * step + layer)
            ks[layer].append(k); vs[layer].append(v)
            K, V_ = cache.update(layer, k, v)
            assert torch.equal(K, torch.cat(ks[layer], dim=2)), f"layer {layer}: wrong keys"
            assert torch.equal(V_, torch.cat(vs[layer], dim=2)), f"layer {layer}: wrong values"
            assert cache.length == before, "update() must not change length: other layers still have to write"
        cache.advance(t)
        assert cache.length == before + t


def test_cache_never_reallocates():
    cfg = _model("sdpa").config
    cache = KVCache(cfg, B, max_len=16)
    pointers = set()
    for _ in range(4):
        K, _v = cache.update(0, *_kv(cfg, 2, seed=0))
        pointers.add(K.untyped_storage().data_ptr())
        cache.advance(2)
    assert len(pointers) == 1, "K moved to a new allocation between steps"


def test_cache_overflow_and_exact_fit():
    cfg = _model("sdpa").config
    cache = KVCache(cfg, B, max_len=8)
    cache.update(0, *_kv(cfg, 8, seed=0))  # exactly full is fine
    cache.advance(8)
    with pytest.raises(AssertionError):
        cache.update(0, *_kv(cfg, 1, seed=0))


@pytest.mark.parametrize("dtype,size", [(torch.float32, 4), (torch.float16, 2)])
def test_cache_nbytes(dtype, size):
    cfg = _model("sdpa").config
    cache = KVCache(cfg, B, max_len=16, dtype=dtype)
    values = 1
    for n in (2, cfg.n_layer, B, cfg.n_head, 16, cfg.n_embd // cfg.n_head):  # K and V, layers, batch, heads, tokens, hs
        values *= n
    assert cache.nbytes() == values * size


# ------------------------------------------------------------------ logits

@pytest.mark.parametrize("attn", ["manual", "sdpa"])
@pytest.mark.parametrize("pieces", [(24,), (23, 1), (1,) * 24, (5, 1, 7, 3, 8), (8, 8, 8)],
                         ids=["whole", "prefill+1", "one-by-one", "uneven", "chunks"])
def test_logits_match_uncached(attn, pieces):
    model, idx = _model(attn), _idx()
    cache = KVCache(model.config, B, max_len=T)
    pos = 0
    with torch.no_grad():
        full = model(idx)[0]
        for t in pieces:
            logits, loss = model(idx[:, pos:pos + t], cache=cache)
            pos += t
            assert loss is None and logits.shape == (B, 1, V), logits.shape
            assert cache.length == pos
            diff = (logits[:, 0] - full[:, pos - 1]).abs().max().item()
            assert diff < ATOL, f"after {pos} tokens (last piece {t}): max abs diff {diff:.2e}"


def test_logits_after_reset():
    model, a, b = _model("sdpa"), _idx(12), _idx(24)[:, 12:]
    cache = KVCache(model.config, B, max_len=T)
    with torch.no_grad():
        model(a, cache=cache)
        cache.reset()
        assert cache.length == 0
        logits, _ = model(b, cache=cache)
        assert torch.allclose(logits[:, 0], model(b)[0][:, -1], atol=ATOL)


# ------------------------------------------------------------------ causal

@pytest.mark.parametrize("attn", ["manual", "sdpa"])
def test_causal_inside_a_chunk(attn):
    """Attention over 4 new tokens on top of 6 cached ones: changing the last new token leaves the first 3 alone."""
    model = _model(attn)
    cfg, layer0 = model.config, model.transformer["h"][0].attn

    def run(last_seed):
        cache = KVCache(cfg, B, max_len=10)
        cache.update(0, *_kv(cfg, 6, seed=0))
        cache.advance(6)
        q, _ = _kv(cfg, 4, seed=1)
        k, v = _kv(cfg, 4, seed=2)
        k2, v2 = _kv(cfg, 1, seed=last_seed)
        k, v = torch.cat([k[:, :, :3], k2], dim=2), torch.cat([v[:, :, :3], v2], dim=2)
        return layer0._attn_cached(q, k, v, cache, 0)

    with torch.no_grad():
        y1, y2 = run(3), run(4)
    assert y1.shape == (B, cfg.n_head, 4, cfg.n_embd // cfg.n_head)
    assert torch.allclose(y1[:, :, :3], y2[:, :, :3], atol=1e-6), "an earlier token saw a later one"
    assert not torch.allclose(y1[:, :, 3], y2[:, :, 3], atol=1e-3), "the last token must see itself"


# ------------------------------------------------------------------ generate

@pytest.mark.parametrize("attn", ["manual", "sdpa"])
@pytest.mark.parametrize("n", [1, 2, 20])
def test_generate_matches_uncached(attn, n):
    model, prompt = _model(attn), _idx(9)
    cache = KVCache(model.config, B, max_len=9 + n)
    out = generate(model, prompt, n, cache)
    assert out.shape == (B, 9 + n)
    assert torch.equal(out, generate_uncached(model, prompt, n))


def test_generate_forward_passes():
    model, prompt = _model("sdpa"), _idx(9)
    seen = []
    hook = model.transformer["wte"].register_forward_pre_hook(lambda m, a: seen.append(a[0].shape[1]))
    generate(model, prompt, 6, KVCache(model.config, B, max_len=15))
    hook.remove()
    assert seen == [9, 1, 1, 1, 1, 1], f"tokens per forward pass: {seen}"
