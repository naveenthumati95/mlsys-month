"""
Which requests run in the next forward pass, and with how many tokens each.

The engine calls schedule() before every forward pass, runs what it returns, then updates each request (n_cached, out)
and calls finish() for the ones that are done.
"""
from collections import deque

from .block_manager import BlockManager
from .request import Request


class Scheduler:
    def __init__(self, blocks: BlockManager, max_running: int):
        self.blocks = blocks
        self.max_running = max_running       # slots: the most requests that can be running at once
        self.waiting: deque[Request] = deque()  # arrival order; preempted requests go back to the front
        self.running: list[Request] = []        # admission order: the last one was admitted most recently

    def add(self, req: Request) -> None:
        need = -(-(len(req.prompt) + req.max_new) // self.blocks.block_size)
        assert need <= self.blocks.num_blocks, "this request could never finish: it needs more blocks than exist"
        self.waiting.append(req)

    def finish(self, req: Request) -> None:
        self.blocks.free(req.id)
        self.running.remove(req)

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def preempt(self) -> Request:
        """
        TODO(you)
        What: evict the most recently admitted running request, to be recomputed later.
        Returns: that request, now first in the waiting queue, with no blocks and nothing cached. The tokens it has
                 generated so far are kept. Adds 1 to its n_preempted.
        Done when: pytest -q tests/test_scheduler.py -k evicts_the_newest
        """
        evict = self.running.pop()
        self.blocks.free(evict.id)
        evict.n_cached = 0
        evict.n_preempted += 1
        self.waiting.appendleft(evict)

        return evict


    def schedule(self) -> list[tuple[Request, int]]:
        """
        TODO(you)
        What: continuous batching, prefill first. If any waiting request can be admitted, this pass prefills all the
              admissible ones and nothing else. Otherwise it decodes one token for every running request.
        Returns: [(request, number of its pending tokens to run now)], with the blocks for those tokens allocated.
        Rules:
          - Admit in queue order while there is a free slot and there are enough free blocks. Stop at the first
            request that doesn't fit: nobody jumps the queue.
          - When a running request needs a block and none is free, preempt until it fits. The oldest go first, so the
            request that gets evicted can be the one asking.
        Must: return at least one entry whenever has_work is True.
        Done when: pytest -q tests/test_scheduler.py
        """
        scheduled = []
        while self.waiting and len(self.running) < self.max_running:
            req = self.waiting[0]
            if not self.blocks.can_allocate(req.id, req.n_tokens):
                break
            self.waiting.popleft()
            self.blocks.allocate(req.id, req.n_tokens)
            self.running.append(req)
            scheduled.append((req, req.n_pending))

        if scheduled:
            return scheduled

        for req in self.running.copy():
            while (req in self.running and
               not self.blocks.can_allocate(req.id, req.n_tokens)):
                self.preempt()

            if req not in self.running:
                continue
            pending = req.n_pending
            self.blocks.allocate(req.id, req.n_tokens)
            scheduled.append((req, pending))

        if not scheduled and self.has_work:
            return self.schedule()

        return scheduled
