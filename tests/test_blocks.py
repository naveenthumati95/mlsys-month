"""
Blocks, block tables and the KV pool. CPU, a second or two.   Run:  pytest -q tests/test_blocks.py

manager   BlockManager: on-demand allocation, no sharing, no leaks
locate    token position -> (physical block, offset)
pool      write() then gather() returns every request's tokens in order, wherever its blocks are
"""
import os
import random
import sys

import pytest
import torch

from mlsys.gpt import GPTConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_inference"))
from engine.block_manager import BlockManager  # noqa: E402
from engine.paged_kv import PagedKV  # noqa: E402

CFG = GPTConfig(block_size=64, vocab_size=101, n_layer=2, n_head=4, n_embd=32)


def _check(bm: BlockManager):
    used = [b for t in bm.tables.values() for b in t]
    assert len(used) == len(set(used)), "a block is in two tables (or twice in one)"
    assert all(0 <= b < bm.num_blocks for b in used)
    assert bm.n_free + len(used) == bm.num_blocks, "blocks leaked or were created"


# ------------------------------------------------------------------ manager

def test_manager_allocates_on_demand():
    bm = BlockManager(num_blocks=10, block_size=4)
    assert (bm.num_blocks, bm.block_size, bm.n_free, bm.tables) == (10, 4, 10, {})
    for n_tokens, n_blocks in ((1, 1), (4, 1), (5, 2), (8, 2), (9, 3), (9, 3), (16, 4)):
        assert bm.can_allocate(7, n_tokens)
        bm.allocate(7, n_tokens)
        assert len(bm.tables[7]) == n_blocks, f"{n_tokens} tokens need {n_blocks} blocks of 4"
        _check(bm)


def test_manager_keeps_existing_blocks():
    bm = BlockManager(num_blocks=10, block_size=4)
    bm.allocate(0, 6)
    before = list(bm.tables[0])
    bm.allocate(1, 9)
    bm.allocate(0, 13)
    assert bm.tables[0][:2] == before, "the tokens in the old blocks would be lost"
    assert len(bm.tables[0]) == 4
    _check(bm)


def test_manager_limits():
    bm = BlockManager(num_blocks=4, block_size=4)
    bm.allocate(0, 10)                                  # 3 blocks, 1 left
    assert bm.can_allocate(1, 4) and not bm.can_allocate(1, 5)
    assert bm.can_allocate(0, 16), "request 0 already has 3 of the 4 blocks it needs"
    assert not bm.can_allocate(0, 17)
    assert bm.n_free == 1 and 1 not in bm.tables, "can_allocate must not change anything"
    with pytest.raises(AssertionError):
        bm.allocate(1, 5)
    _check(bm)


def test_manager_free():
    bm = BlockManager(num_blocks=4, block_size=4)
    bm.allocate(0, 8); bm.allocate(1, 8)
    assert bm.n_free == 0
    bm.free(0)
    assert bm.n_free == 2 and 0 not in bm.tables
    bm.allocate(2, 5)
    _check(bm)


def test_manager_random_workload():
    rng, bm, size = random.Random(0), BlockManager(num_blocks=40, block_size=16), {}
    for step in range(3000):
        rid = rng.randrange(12)
        if rid in size and rng.random() < 0.1:
            bm.free(rid); del size[rid]
        else:
            want = size.get(rid, 0) + rng.choice([1, 1, 1, 30, 100])
            if bm.can_allocate(rid, want):
                bm.allocate(rid, want); size[rid] = want
        _check(bm)
        assert {r: len(t) for r, t in bm.tables.items()} == {r: -(-n // 16) for r, n in size.items()}


# ------------------------------------------------------------------ locate

@pytest.mark.parametrize("start,stop,blocks,offsets", [
    (0, 3, [9, 9, 9], [0, 1, 2]),
    (3, 6, [9, 2, 2], [3, 0, 1]),
    (8, 9, [5], [0]),
    (7, 12, [2, 5, 5, 5, 5], [3, 0, 1, 2, 3]),
])
def test_locate(start, stop, blocks, offsets):
    kv = PagedKV(CFG, num_blocks=10, block_size=4)
    b, o = kv.locate([9, 2, 5], start, stop)
    assert (list(b), list(o)) == (blocks, offsets)


# ------------------------------------------------------------------ pool

def _rand(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 4, 8, generator=g), torch.randn(n, 4, 8, generator=g)


def test_pool_round_trip():
    """Two requests with interleaved, out-of-order blocks, written in pieces, with both requests in the same write."""
    kv = PagedKV(CFG, num_blocks=8, block_size=4)
    tables, lengths = {0: [6, 1, 3], 1: [2, 7]}, {0: 10, 1: 5}
    data = {(r, layer): _rand(n, seed=10 * r + layer) for r, n in lengths.items() for layer in range(2)}
    pieces = [(0, 0, 7), (1, 0, 4), [(0, 7, 8), (1, 4, 5)], (0, 8, 10)]
    for layer in range(2):
        for piece in pieces:
            piece = piece if isinstance(piece, list) else [piece]
            blocks, offsets, ks, vs = [], [], [], []
            for r, a, b in piece:
                bl, of = kv.locate(tables[r], a, b)
                blocks += list(bl); offsets += list(of)
                ks.append(data[r, layer][0][a:b]); vs.append(data[r, layer][1][a:b])
            kv.write(layer, torch.tensor(blocks), torch.tensor(offsets), torch.cat(ks), torch.cat(vs))
    for layer in range(2):
        K, V = kv.gather(layer, torch.tensor([[6, 1, 3], [2, 7, 0]]))   # request 1 is padded with block 0
        assert K.shape == V.shape == (2, 4, 12, 8), K.shape
        for r, n in lengths.items():
            k, v = data[r, layer]
            assert torch.equal(K[r, :, :n], k.transpose(0, 1)), f"layer {layer}, request {r}: wrong keys"
            assert torch.equal(V[r, :, :n], v.transpose(0, 1)), f"layer {layer}, request {r}: wrong values"


def test_pool_stays_in_place():
    kv = PagedKV(CFG, num_blocks=8, block_size=4)
    before = (kv.k.data_ptr(), kv.v.data_ptr())
    kv.write(1, torch.tensor([3, 3]), torch.tensor([0, 1]), *_rand(2, seed=0))
    assert (kv.k.data_ptr(), kv.v.data_ptr()) == before
    assert kv.k[0].abs().sum() == 0, "write() touched another layer"
