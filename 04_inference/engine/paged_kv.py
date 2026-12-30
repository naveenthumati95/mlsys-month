"""
The KV pool: one fixed allocation per layer, cut into blocks. Requests find their tokens through their block tables.

Shapes: B requests, N tokens, nh heads, hs head size, bs = block_size.
"""
import torch

from mlsys.gpt import GPTConfig


class PagedKV:
    def __init__(self, cfg: GPTConfig, num_blocks: int, block_size: int, *, device="cpu", dtype=torch.float32):
        shape = (cfg.n_layer, num_blocks, block_size, cfg.n_head, cfg.n_embd // cfg.n_head)
        self.block_size = block_size
        self.k = torch.zeros(shape, device=device, dtype=dtype)  # k[layer, block, offset] = one token's keys (nh, hs)
        self.v = torch.zeros(shape, device=device, dtype=dtype)

    def locate(self, table: list[int], start: int, stop: int) -> tuple[list[int], list[int]]:
        """
        TODO(you)
        What: the address translation. Where do this request's tokens start ... stop - 1 live in the pool?
        Takes: the request's block table; a range of token positions within the request.
        Returns: (blocks, offsets), one physical block id and one offset inside it per token.
        Done when: pytest -q tests/test_blocks.py -k test_locate
        """
        raise NotImplementedError

    def write(self, layer: int, blocks: torch.Tensor, offsets: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """
        TODO(you)
        What: store the K and V of N new tokens. The tokens may belong to different requests.
        Takes: blocks, offsets, each (N,) int64, from locate(); k, v, each (N, nh, hs).
        Done when: pytest -q tests/test_blocks.py -k pool
        """
        raise NotImplementedError

    def gather(self, layer: int, tables: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        TODO(you)
        What: collect the K and V of B requests into one batch that attention can use.
        Takes: tables, (B, n) int64: n physical block ids per request, in logical order. Shorter requests are padded
               with any valid block id, and the caller masks those positions out.
        Returns: (K, V), each (B, nh, n * bs, hs), with each request's tokens in order.
        Must: index the pool once per tensor. No Python loop over requests or blocks.
        Done when: pytest -q tests/test_blocks.py -k pool
        """
        raise NotImplementedError
