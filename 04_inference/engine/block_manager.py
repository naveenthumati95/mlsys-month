"""
Which physical block holds which part of which request. Pure bookkeeping: no tensors here (those are in paged_kv.py).

The KV pool is cut into num_blocks blocks of block_size tokens each. A request's block table lists its physical
blocks in order: entry i holds the request's tokens i * block_size ... (i + 1) * block_size - 1.
"""

from collections import deque

class BlockManager:
    """
    TODO(you)
    What: hands out blocks on demand and takes them back.
    Attributes used elsewhere: num_blocks, block_size, tables (dict: request id -> list of physical block ids).
    Must: a block is in at most one table at a time, and every block is either free or in a table.
    Done when: pytest -q tests/test_blocks.py -k manager
    """

    def __init__(self, num_blocks: int, block_size: int):
        """Starts with every block free and no tables."""
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.free_block_ids = deque(range(num_blocks))
        self.tables = dict()

    @property
    def n_free(self) -> int:
        """Returns: the number of free blocks."""
        return len(self.free_block_ids)

    def _helper(self, n_tokens: int, rid: int) -> int:
        req = (n_tokens + self.block_size - 1) // self.block_size
        prev = 0
        if rid in self.tables:
            prev = len(self.tables[rid])
        return req-prev

    def can_allocate(self, rid: int, n_tokens: int) -> bool:
        """
        Takes: a request id (with or without a table) and the total number of tokens it needs room for.
        Returns: whether the free blocks are enough to get there. Changes nothing.
        """
        alloc = self._helper(n_tokens, rid)
        return 0 <= alloc <= len(self.free_block_ids)

    def allocate(self, rid: int, n_tokens: int) -> None:
        """
        What: grow the request's table until it has room for n_tokens tokens in total, and no further.
              The same call admits a new request and makes room for one more token of a running one.
        Must: keep the blocks it already has, in order. Raise an AssertionError if there are not enough free blocks.
        """
        assert self.can_allocate(rid, n_tokens)
        if rid not in self.tables:
            self.tables[rid] = []
        alloc = self._helper(n_tokens, rid)
        while alloc > 0:
            id = self.free_block_ids.popleft()
            self.tables[rid].append(id)
            alloc -= 1


    def free(self, rid: int) -> None:
        """What: give all of the request's blocks back and forget its table."""
        if rid not in self.tables:
            return

        blocks = self.tables.pop(rid)
        self.free_block_ids.extend(blocks)
