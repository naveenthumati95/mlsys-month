"""
The engine: schedule -> one forward pass over everything scheduled -> update the requests. Greedy decoding.

forward_batch() is selective batching. Every layer that works on one token at a time (embeddings, LayerNorm, the linear
layers, the MLP) runs once over the tokens of all requests, packed into one (N, C) tensor. Attention can't do that,
because every request has its own keys and its own length, so it runs per group:
  - all requests with one new token (decodes) form one group, padded to the longest, with a mask;
  - every request with several new tokens (a prompt, or a chunk of one) is a group of its own.

One known cost: gather() copies the K and V of a group out of the pool in every layer. Real engines avoid the copy with
an attention kernel that reads through the block table.
"""
import torch
from torch.nn import functional as F

from mlsys.gpt import GPT

from .block_manager import BlockManager
from .paged_kv import PagedKV
from .request import Request
from .scheduler import Scheduler


class Engine:
    def __init__(self, model: GPT, *, num_blocks: int, block_size: int = 16, max_running: int = 16):
        self.model = model.eval()
        p = next(model.parameters())
        self.device = p.device
        self.blocks = BlockManager(num_blocks, block_size)
        self.kv = PagedKV(model.config, num_blocks, block_size, device=p.device, dtype=p.dtype)
        self.scheduler = Scheduler(self.blocks, max_running)
        self.log: list[dict] = []  # one row per iteration

    def add(self, req: Request) -> None:
        assert len(req.prompt) + req.max_new <= self.model.config.block_size, "longer than the model's context"
        self.scheduler.add(req)

    def step(self) -> list[Request]:
        """One iteration. Returns the requests that finished in it."""
        batch = self.scheduler.schedule()
        assert batch, "schedule() returned nothing although there is work"
        next_tokens = self.forward_batch(batch)
        held = sum(len(t) for t in self.blocks.tables.values())
        finished = []
        for (req, n), token in zip(batch, next_tokens):
            req.n_cached += n
            if req.n_pending == 0:  # its last known token has been processed, so the prediction after it is new
                req.out.append(token)
        self.log.append(dict(
            prefill_tokens=sum(n for _, n in batch if n > 1), decode_tokens=sum(1 for _, n in batch if n == 1),
            running=len(self.scheduler.running), blocks_held=held,
            tokens_cached=sum(r.n_cached for r in self.scheduler.running)))
        for req, _ in batch:
            if req.finished:
                self.scheduler.finish(req)
                finished.append(req)
        return finished

    def run(self, requests: list[Request]) -> list[Request]:
        """All requests are waiting at the start. Runs until every one of them is finished."""
        for r in requests:
            self.add(r)
        while self.scheduler.has_work:
            self.step()
        return requests

    # ------------------------------------------------------------------ the mixed forward pass

    def _tensor(self, x) -> torch.Tensor:
        return torch.tensor(x, dtype=torch.long, device=self.device)

    def _groups(self, batch):
        """Block tables, masks and token ranges for every attention group. Built once and reused by all layers."""
        bs = self.blocks.block_size
        groups, decodes, i = [], [], 0
        for req, n in batch:
            if n == 1:
                decodes.append((req, i))
            else:
                past, S = req.n_cached, req.n_cached + n
                nb = -(-S // bs)
                table = self._tensor([self.blocks.tables[req.id][:nb]])
                mask = torch.ones(n, nb * bs, dtype=torch.bool, device=self.device).tril(diagonal=past)
                groups.append((self._tensor(range(i, i + n)), table, mask[None, None], (1, n)))
            i += n
        if decodes:
            lengths = [req.n_cached + 1 for req, _ in decodes]
            nb = -(-max(lengths) // bs)
            tables = [self.blocks.tables[req.id][:nb] for req, _ in decodes]
            table = self._tensor([t + [0] * (nb - len(t)) for t in tables])
            mask = torch.arange(nb * bs, device=self.device)[None] < self._tensor(lengths)[:, None]
            groups.append((self._tensor([j for _, j in decodes]), table, mask[:, None, None], (len(decodes), 1)))
        return groups

    @torch.no_grad()
    def forward_batch(self, batch: list[tuple[Request, int]]) -> list[int]:
        """Runs n pending tokens of every (request, n). Returns the greedy token after each request's last one."""
        cfg, tr = self.model.config, self.model.transformer
        nh, hs = cfg.n_head, cfg.n_embd // cfg.n_head
        ids, pos, blocks, offsets, last = [], [], [], [], []
        for req, n in batch:
            start, stop = req.n_cached, req.n_cached + n
            ids += req.tokens[start:stop]
            pos += range(start, stop)
            b, o = self.kv.locate(self.blocks.tables[req.id], start, stop)
            blocks += b
            offsets += o
            last.append(len(ids) - 1)
        N = len(ids)
        blocks, offsets, groups = self._tensor(blocks), self._tensor(offsets), self._groups(batch)
        x = tr['wte'](self._tensor(ids)) + tr['wpe'](self._tensor(pos))      # (N, C): the tokens of all requests
        for layer, block in enumerate(tr['h']):
            q, k, v = block.attn.c_attn(block.ln_1(x)).view(N, 3, nh, hs).unbind(1)
            self.kv.write(layer, blocks, offsets, k, v)
            y = torch.empty_like(q)
            for rows, table, mask, (B, T) in groups:
                K, V = self.kv.gather(layer, table)                          # (B, nh, S, hs)
                Q = q[rows].view(B, T, nh, hs).transpose(1, 2)               # (B, nh, T, hs)
                out = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask)
                y[rows] = out.transpose(1, 2).reshape(B * T, nh, hs)
            x = x + block.attn.c_proj(y.reshape(N, nh * hs))
            x = x + block.mlp(block.ln_2(x))
        logits = self.model.lm_head(tr['ln_f'](x[self._tensor(last)]))       # one position per request
        return logits.argmax(-1).tolist()                                    # waits for the GPU
