"""
The engine must give every request exactly the tokens it would get alone. CPU, fp32, a tiny GPT, a few seconds.
Run:  pytest -q tests/test_engine.py
"""
import os
import random
import sys

import pytest
import torch

from mlsys.gpt import GPT, GPTConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_inference"))
from engine.engine import Engine  # noqa: E402
from engine.request import Request  # noqa: E402
from kvcache import generate_uncached  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(block_size=128, vocab_size=101, n_layer=3, n_head=4, n_embd=64, attn_impl="sdpa")).eval()


def _requests(n, seed=0):
    rng = random.Random(seed)
    return [Request(i, [rng.randrange(101) for _ in range(rng.randint(1, 60))], rng.randint(1, 40)) for i in range(n)]


def _alone(model, r):
    return generate_uncached(model, torch.tensor([r.prompt]), r.max_new)[0, len(r.prompt):].tolist()


@pytest.mark.parametrize("num_blocks,block_size,max_running", [(200, 16, 8), (200, 16, 1), (60, 4, 8), (14, 8, 8)],
                         ids=["roomy", "one-slot", "small-blocks", "preempting"])
def test_same_tokens_as_alone(model, num_blocks, block_size, max_running):
    reqs = _requests(12)
    engine = Engine(model, num_blocks=num_blocks, block_size=block_size, max_running=max_running)
    engine.run(reqs)
    for r in reqs:
        assert r.out == _alone(model, r), f"request {r.id} (prompt {len(r.prompt)}, {r.n_preempted} preemptions)"
    assert engine.blocks.n_free == num_blocks
    if num_blocks == 14:
        assert sum(r.n_preempted for r in reqs) > 0, "this setup is meant to run out of blocks"


def test_requests_that_arrive_later(model):
    reqs = _requests(6, seed=1)
    engine = Engine(model, num_blocks=200)
    for r in reqs:
        engine.add(r)
        engine.step(); engine.step()
    while engine.scheduler.has_work:
        engine.step()
    for r in reqs:
        assert r.out == _alone(model, r), f"request {r.id}"


def test_batching_saves_iterations(model):
    one, many = Engine(model, num_blocks=200, max_running=1), Engine(model, num_blocks=200, max_running=8)
    one.run(_requests(12)); many.run(_requests(12))
    assert len(many.log) < len(one.log) / 3
