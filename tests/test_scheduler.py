"""
Continuous batching without a model: tokens are counted, not computed. CPU, under a second.
Run:  pytest -q tests/test_scheduler.py
"""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_inference"))
from engine.block_manager import BlockManager  # noqa: E402
from engine.request import Request  # noqa: E402
from engine.scheduler import Scheduler  # noqa: E402


def _sched(num_blocks=100, block_size=4, max_running=4):
    return Scheduler(BlockManager(num_blocks, block_size), max_running)


def _req(i, prompt=4, new=5):
    return Request(id=i, prompt=[0] * prompt, max_new=new)


def _run(s: Scheduler, batch):
    """What the engine does after a forward pass. Checks the batch on the way."""
    assert batch and len({r.id for r, _ in batch}) == len(batch)
    for r, n in batch:
        assert r in s.running and r not in s.waiting
        assert n == r.n_pending, "every request runs all of its pending tokens"
        assert len(s.blocks.tables[r.id]) * s.blocks.block_size >= r.n_cached + n, "no room for the new tokens"
    kinds = {r.n_cached == 0 for r, _ in batch}
    assert len(kinds) == 1, "a pass is either all prefill or all decode"
    for r, n in batch:
        r.n_cached += n
        r.out.append(0)
        if r.finished:
            s.finish(r)
    assert len(s.running) <= s.max_running
    return kinds.pop()


def test_admits_in_order_up_to_the_slots():
    s = _sched(max_running=2)
    reqs = [_req(i) for i in range(3)]
    for r in reqs:
        s.add(r)
    batch = s.schedule()
    assert batch == [(reqs[0], 4), (reqs[1], 4)] and list(s.waiting) == [reqs[2]]
    _run(s, batch)
    batch = s.schedule()
    assert batch == [(reqs[0], 1), (reqs[1], 1)], "no free slot: decode everything that is running"


def test_freed_slot_is_refilled_at_once():
    s = _sched(max_running=2)
    short, long, late = _req(0, new=2), _req(1, new=9), _req(2)
    for r in (short, long, late):
        s.add(r)
    _run(s, s.schedule())                       # prefill 0, 1
    _run(s, s.schedule())                       # decode: request 0 is done
    assert s.schedule() == [(late, 4)], "the waiting request should join right after a slot is free"


def test_new_arrival_is_prefilled_before_the_next_decode():
    s = _sched()
    s.add(_req(0)); _run(s, s.schedule()); _run(s, s.schedule())
    late = _req(1, prompt=7)
    s.add(late)
    assert s.schedule() == [(late, 7)]


def test_nobody_jumps_the_queue():
    s = _sched(num_blocks=4, block_size=4)
    first, big, small = _req(0, prompt=8, new=3), _req(1, prompt=12, new=2), _req(2, prompt=4, new=2)
    for r in (first, big, small):
        s.add(r)
    assert s.schedule() == [(first, 8)], "2 blocks are left, big needs 3, and small must wait behind it"
    assert list(s.waiting) == [big, small]


def test_preempt_evicts_the_newest():
    s = _sched()
    a, b, c = _req(0), _req(1), _req(2)
    for r in (a, b):                            # both were prefilled and have decoded one token
        r.out, r.n_cached = [0, 0], 5
        s.blocks.allocate(r.id, 5)
        s.running.append(r)
    s.waiting.append(c)
    out = list(b.out)
    assert s.preempt() is b
    assert s.running == [a] and list(s.waiting) == [b, c]
    assert b.n_cached == 0 and b.id not in s.blocks.tables and b.n_preempted == 1
    assert b.out == out and b.n_pending == 4 + len(out), "generated tokens are kept and recomputed with the prompt"


def test_preempt_when_blocks_run_out():
    s = _sched(num_blocks=4, block_size=4)
    a, b = _req(0, prompt=8, new=8), _req(1, prompt=8, new=4)
    s.add(a); s.add(b)
    _run(s, s.schedule())                       # both prefilled: all 4 blocks are full
    assert s.schedule() == [(a, 1)], "a needs a third block, so b has to go"
    assert list(s.waiting) == [b] and b.n_preempted == 1 and a.n_preempted == 0


def test_the_one_asking_can_be_the_one_evicted():
    s = _sched(num_blocks=5, block_size=4)
    a, b = _req(0, prompt=10, new=6), _req(1, prompt=8, new=4)
    s.add(a); s.add(b)
    _run(s, s.schedule())                       # a: 3 blocks with room, b: 2 full blocks
    assert s.schedule() == [(a, 1)]
    assert list(s.waiting) == [b]


@pytest.mark.parametrize("num_blocks", [16, 24, 400])
def test_random_workload_finishes(num_blocks):
    rng = random.Random(0)
    s = _sched(num_blocks=num_blocks, block_size=8, max_running=6)
    reqs = [_req(i, rng.randint(1, 60), rng.randint(1, 60)) for i in range(40)]
    todo, passes, prefills = list(reqs), 0, 0
    while todo or s.has_work:
        while todo and rng.random() < 0.3:
            s.add(todo.pop(0))
        if not s.has_work:
            continue
        prefills += _run(s, s.schedule())
        passes += 1
        assert passes < 20_000, "no progress: requests keep evicting each other"
    assert all(len(r.out) == r.max_new for r in reqs)
    assert s.blocks.n_free == num_blocks and not s.blocks.tables, "blocks leaked"
    preempted = sum(r.n_preempted for r in reqs)
    assert (preempted == 0) if num_blocks == 400 else (preempted > 0)
