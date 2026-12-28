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
    TODO(you)
    What: the keys and values of every token seen so far, for every layer. Memory is allocated once, for max_len
          tokens, and never grows or moves.
    Attributes used elsewhere: length (tokens currently stored, the same for all layers), max_len.
    Done when: pytest -q tests/test_kvcache.py -k test_cache
    """

    def __init__(self, cfg: GPTConfig, B: int, max_len: int, *, device="cpu", dtype=torch.float32):
        """Takes: the model config, the batch size and the number of tokens to make room for. Starts empty."""
        raise NotImplementedError

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        What: store this layer's K and V for the T new tokens, right after the tokens already stored.
        Takes: k, v, each (B, nh, T, hs).
        Returns: (K, V) for all tokens so far, new ones included, each (B, nh, length + T, hs).
        Must: leave length unchanged, because the other layers still have to write at the same position.
              Raise an AssertionError if the new tokens don't fit in max_len.
        """
        raise NotImplementedError

    def advance(self, T: int) -> None:
        """What: count T more tokens as stored. Called once per forward pass, after every layer has updated."""
        raise NotImplementedError

    def reset(self) -> None:
        """What: make the cache empty again without allocating anything."""
        raise NotImplementedError

    def nbytes(self) -> int:
        """Returns: the bytes allocated for K and V over all layers."""
        raise NotImplementedError


@torch.no_grad()
def generate(model: GPT, idx: torch.Tensor, n: int, cache: KVCache) -> torch.Tensor:
    """
    TODO(you)
    What: greedy decoding (argmax) of n new tokens with a KV cache.
    Takes: idx, (B, P) prompt ids; n >= 1; an empty cache with room for the run.
    Returns: (B, P + n) ids, the prompt followed by the n new tokens.
    Must: use exactly n forward passes, one over the whole prompt and n - 1 over a single token.
    Done when: pytest -q tests/test_kvcache.py -k generate
    """
    raise NotImplementedError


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
