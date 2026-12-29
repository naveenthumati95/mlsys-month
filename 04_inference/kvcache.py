"""
KV cache and greedy generation for mlsys.gpt.GPT.

How the pieces fit together: generate() calls model(idx, cache=cache). GPT._forward_cached runs the blocks, each
block's attention calls cache.update(layer, k, v) once, and after the last block the model calls cache.advance(T).

Quick check without any download (a tiny random model, CPU):   python 04_inference/kvcache.py
Tests:                                                         pytest -q tests/test_kvcache.py
"""
import torch

from mlsys.gpt import GPT, GPTConfig


class KVCache:
    """
    The keys and values of every token seen so far, for every layer.

    Memory is allocated once, for max_len tokens, so a step only writes the new tokens into their slots. Growing with
    torch.cat would copy the whole cache at every step.

    length: tokens currently stored, the same for all layers.
    """

    def __init__(self, cfg: GPTConfig, B: int, max_len: int, *, device="cpu", dtype=torch.float32):
        shape = (cfg.n_layer, B, cfg.n_head, max_len, cfg.n_embd // cfg.n_head)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.length = 0

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Store this layer's k, v, each (B, nh, T, hs), after the tokens already there.
        Returns (K, V) for all tokens so far, each (B, nh, length + T, hs): views into the cache, not copies.
        length stays the same, because the other layers still have to write at the same position (see advance).
        """
        start, end = self.length, self.length + k.shape[2]
        assert end <= self.max_len, f"{end} tokens don't fit in a cache for {self.max_len}"
        self.k[layer, :, :, start:end] = k
        self.v[layer, :, :, start:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, T: int) -> None:
        """Count T more tokens as stored. Called once per forward pass, after every layer has updated."""
        self.length += T

    def reset(self) -> None:
        """Empty the cache without allocating: old values are never read again, only overwritten."""
        self.length = 0

    def nbytes(self) -> int:
        """Bytes allocated for K and V over all layers."""
        return self.k.nbytes + self.v.nbytes


@torch.no_grad()
def generate(model: GPT, idx: torch.Tensor, n: int, cache: KVCache) -> torch.Tensor:
    """
    Greedy decoding (argmax) of n new tokens: (B, P) prompt ids -> (B, P + n) ids. The cache must be empty.

    n forward passes: one prefill over the prompt, which already gives the first new token, then n - 1 single-token
    steps. The last token is never fed back, so the cache ends up holding P + n - 1 tokens.
    """
    assert n >= 1 and cache.length == 0
    out = [idx]
    x = idx
    for _ in range(n):
        logits, _ = model(x, cache=cache)
        x = logits[:, -1:].argmax(-1)
        out.append(x)
    return torch.cat(out, dim=1)


@torch.no_grad()
def generate_uncached(model: GPT, idx: torch.Tensor, n: int) -> torch.Tensor:
    """The reference: greedy decoding that re-runs the whole sequence for every new token."""
    for _ in range(n):
        logits, _ = model(idx)
        idx = torch.cat([idx, logits[:, -1:].argmax(-1)], dim=1)
    return idx


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = GPTConfig(block_size=64, vocab_size=101, n_layer=2, n_head=4, n_embd=32)
    model = GPT(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 8))
    cache = KVCache(cfg, B=2, max_len=24)
    out = generate(model, prompt, 16, cache)
    assert torch.equal(out, generate_uncached(model, prompt, 16)), "cached and uncached tokens differ"
    print(f"OK: 16 tokens match the uncached model; the cache holds {cache.length} tokens in {cache.nbytes():,} bytes")
