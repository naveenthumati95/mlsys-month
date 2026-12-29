"""
GPT-2 (124M) in one file.

Defaults reproduce GPT-2 exactly (hand-written attention, vocab 50257), so the HF parity test holds.
Speedup-ladder switches live in GPTConfig: attn_impl="sdpa" (rung R4) and vocab_size=50304 (rung R5).
Week 3: act_ckpt="attn" (recompute only the attention core in backward) or "full" (recompute every block).
Week 4: model(idx, cache=cache) runs only the new tokens and reuses the keys and values of earlier ones
(04_inference/kvcache.py). Without a cache, nothing changes.
Precision, torch.compile and the optimizer are applied by the harness (01_perf/bench.py), not here.

Module names deliberately match HuggingFace's GPT2LMHeadModel state_dict keys
(transformer.h.0.attn.c_attn.weight, ...) so from_pretrained is a straight copy.

Shape legend: B batch, T time, C n_embd, nh n_head, hs = C // nh, V vocab.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 1024   # max context length (HF: n_positions)
    vocab_size: int = 50257  # 50,000 BPE merges + 256 byte tokens + 1 <|endoftext|>
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    attn_impl: str = "manual"  # "manual" = hand-written attention; "sdpa" = F.scaled_dot_product_attention (R4)
    act_ckpt: str = "none"     # activation recomputation: "none" | "attn" (attention core only) | "full" (whole blocks)


class CausalSelfAttention(nn.Module):
    """All heads at once: one fused qkv projection, batched over heads."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)  # q, k, v for all heads in one matmul
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)      # output projection
        self.c_proj.SCALE_INIT = 1                                 # residual-scaled init (see _init_weights)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        assert config.attn_impl in ("manual", "sdpa"), config.attn_impl
        self.attn_impl = config.attn_impl
        assert config.act_ckpt in ("none", "attn", "full"), config.act_ckpt
        self.act_ckpt = config.act_ckpt
        # Causal mask, (block_size, block_size), broadcast over (B, nh, T, T). persistent=False keeps it
        # out of state_dict(), so the keys line up with HF's parameter keys.
        self.register_buffer('causal_mask', torch.tril(torch.ones(config.block_size, config.block_size)), persistent=False)

    def forward(self, x: torch.Tensor, cache=None, layer: int | None = None) -> torch.Tensor:
        """
        x: (B, T, C) -> (B, T, C). With a cache, T counts only the new tokens and `layer` is this block's index.
          1. qkv = c_attn(x)                               -> (B, T, 3C)
          2. split into q, k, v along the last dim          -> each (B, T, C)
          3. each: view to (B, T, nh, hs), transpose(1, 2)  -> (B, nh, T, hs)
          4. scores = q @ k^T * hs**-0.5                    -> (B, nh, T, T)
          5. mask future with -inf, softmax over the last dim
          6. y = att @ v                                    -> (B, nh, T, hs)
          7. transpose back + .contiguous().view            -> (B, T, C)
          8. c_proj
        """
        B, T, C = x.shape
        nh = self.n_head
        hs = C // nh
        qkv = self.c_attn(x)
        assert qkv.shape == (B, T, 3 * C), qkv.shape
        q, k, v = qkv.split(C, dim=2)
        assert q.shape == k.shape == v.shape == (B, T, C), q.shape
        q = q.view(B, T, nh, hs).transpose(1, 2)
        k = k.view(B, T, nh, hs).transpose(1, 2)
        v = v.view(B, T, nh, hs).transpose(1, 2)
        assert q.shape == k.shape == v.shape == (B, nh, T, hs), q.shape
        # act_ckpt == "attn": the attention core runs under activation checkpointing, so the tensors it creates
        #   are not kept for backward but recomputed during it (tests/test_act_ckpt.py).
        if cache is not None:
            y = self._attn_cached(q, k, v, cache, layer)
        elif self.act_ckpt == "attn":
            y = torch.utils.checkpoint.checkpoint(self._attn_core, q, k, v, use_reentrant = False)
        else:
            y = self._attn_core(q, k, v)
        assert y.shape == (B, nh, T, hs), y.shape          # both branches return heads on dim 1
        y = y.transpose(1, 2).contiguous().view(B, T, C)   # re-assemble heads: (B, T, nh, hs) -> (B, T, C)
        assert y.shape == (B, T, C), y.shape
        y = self.c_proj(y)
        assert y.shape == (B, T, C), y.shape
        return y

    def _attn_core(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        The attention core: (B, nh, T, hs) q, k, v -> y (B, nh, T, hs). Everything in here that depends on T²
        (scores, mask, softmax) lives only inside this function, which is what act_ckpt="attn" recomputes.
        """
        B, nh, T, hs = q.shape
        if self.attn_impl == "sdpa":
            # R4: one fused, tiled kernel (flash on sm80+, memory-efficient on the T4, math fallback elsewhere).
            # Same math as the manual branch: default scale is hs**-0.5 and is_causal applies the causal mask,
            # but the (B, nh, T, T) score/probability tensors are never written to HBM.
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = q @ k.transpose(-2, -1) * hs**-0.5
            assert att.shape == (B, nh, T, T), att.shape
            mask = self.causal_mask[:T, :T]
            assert mask.shape == (T, T), mask.shape
            att = att.masked_fill(mask == 0, float('-inf'))
            att = att.softmax(dim=-1)
            y = att @ v
        return y

    def _attn_cached(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cache, layer: int) -> torch.Tensor:
        """
        Attention for T new tokens on top of the tokens already in the cache.
        q, k, v: the new tokens only, each (B, nh, T, hs) -> y (B, nh, T, hs). Causal for any T and any cache length.
        """
        B, nh, T, hs = q.shape
        past = cache.length
        K, V = cache.update(layer, k, v)                   # keys and values of all S = past + T tokens
        S = past + T
        assert K.shape == V.shape == (B, nh, S, hs), K.shape
        # New token i may attend to every cached token and to new tokens 0..i, so the mask is (T, S), not square:
        # row i is True up to column past + i. is_causal=True would align the triangle to column 0 instead and hide
        # most of the cache. A single new token may see everything, so decode steps need no mask.
        mask = None
        if T > 1:
            mask = torch.ones(T, S, dtype=torch.bool, device=q.device).tril(diagonal=past)
        if self.attn_impl == "sdpa":
            return F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        att = q @ K.transpose(-2, -1) * hs**-0.5
        assert att.shape == (B, nh, T, S), att.shape
        if mask is not None:
            att = att.masked_fill(~mask, float('-inf'))
        return att.softmax(dim=-1) @ V

class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        C = config.n_embd
        self.c_fc = nn.Linear(C, 4 * C)
        self.gelu = nn.GELU(approximate='tanh')  # HF "gelu_new"
        self.c_proj = nn.Linear(4 * C, C)
        self.c_proj.SCALE_INIT = 1               # residual-scaled init

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, C) -> (B, T, 4C) -> GELU -> (B, T, C)"""
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    """Pre-LN transformer block. Attribute names must be ln_1, attn, ln_2, mlp."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, cache=None, layer: int | None = None) -> torch.Tensor:
        """x + attn(ln_1(x)), then x + mlp(ln_2(x))"""
        x = x + self.attn(self.ln_1(x), cache, layer)
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        C = config.n_embd
        V = config.vocab_size
        T = config.block_size
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(V, C),                                       # token embedding
            wpe = nn.Embedding(T, C),                                       # position embedding
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(C),
        ))
        self.lm_head = nn.Linear(C, V, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying: one (V, C) tensor
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """
        GPT-2 init, applied to every submodule via self.apply(...):
          - nn.Linear:    weight ~ N(0, 0.02); if the module has the SCALE_INIT marker,
                          std *= (2 * n_layer) ** -0.5.  bias -> zeros.
          - nn.Embedding: weight ~ N(0, 0.02)
          - LayerNorm:    PyTorch defaults (weight 1, bias 0)
        2 * n_layer because every block adds into the residual stream twice (attention and MLP),
        so the scaling keeps the residual stream's variance from growing with depth.
        With tying, lm_head and wte are the same tensor, so it gets initialized twice. Fine.
        """
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, cache=None):
        """
        idx: (B, T) token ids, assert T <= block_size
        targets: (B, T) or None
        cache: a KVCache or None. With a cache, idx holds only the new tokens.
        Returns (logits (B, T, V), loss scalar or None). With a cache: (logits (B, 1, V), None).
        """
        if cache is not None:
            assert targets is None, "the KV cache is for inference only"
            return self._forward_cached(idx, cache), None
        B, T = idx.shape
        assert T <= self.config.block_size
        tok_emb = self.transformer['wte'](idx)
        pos_emb = self.transformer['wpe'](torch.arange(T, device=idx.device))
        x = pos_emb + tok_emb
        for block in self.transformer['h']:
            # act_ckpt == "full": each block runs under activation checkpointing, so only the block's
            #   input is kept for backward and everything inside it is recomputed during backward.
            if self.config.act_ckpt == "full":
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant = False)
            else:
                x = block(x)
        x = self.transformer['ln_f'](x)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    def _forward_cached(self, idx: torch.Tensor, cache) -> torch.Tensor:
        """
        One inference pass over the new tokens only: (B, T) ids -> logits of the last position, (B, 1, V).
        The same call does prefill (T = prompt length, empty cache), decode (T = 1) and one chunk of a prompt.
        """
        B, T = idx.shape
        past = cache.length
        assert past + T <= self.config.block_size
        pos = torch.arange(past, past + T, device=idx.device)  # positions continue where the cache ends
        x = self.transformer['wte'](idx) + self.transformer['wpe'](pos)
        for layer, block in enumerate(self.transformer['h']):
            x = block(x, cache, layer)
        cache.advance(T)  # once per pass: every layer has to write at the same position first
        # Only the last position predicts a new token, so the (C, V) matmul runs on one position instead of T.
        return self.lm_head(self.transformer['ln_f'](x[:, -1:]))

    @classmethod
    def from_pretrained(cls, model_type: str = "gpt2") -> "GPT":
        """
        Build a GPT with HF's config and copy in HF's pretrained weights:
          1. config from the table below -> model = cls(GPTConfig(**cfg))
          2. sd = model.state_dict(); keys = list(sd.keys())
          3. hf = GPT2LMHeadModel.from_pretrained(model_type); sd_hf = hf.state_dict()
             keys_hf = [k for k in sd_hf if not k.endswith(('.attn.bias', '.attn.masked_bias'))]
             (those are HF's causal-mask buffers; may or may not exist depending on transformers version)
          4. assert set(keys) == set(keys_hf), print the symmetric difference if not
          5. with torch.no_grad(): for each k in keys_hf:
               - if k ends with one of `transposed` -> assert sd_hf[k].shape[::-1] == sd[k].shape, copy .t()
               - else -> assert shapes equal, plain copy_
             Decide by NAME, not by shape: attn.c_proj is 768x768 so a shape check can't catch it.
          6. return model
        """
        from transformers import GPT2LMHeadModel  # local import: only needed here

        cfg = {
            "gpt2":        dict(n_layer=12, n_head=12, n_embd=768),   # 124M
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M
            "gpt2-large":  dict(n_layer=36, n_head=20, n_embd=1280),  # 774M
            "gpt2-xl":     dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M
        }[model_type]
        # HF stores these as Conv1D with weight (in, out); nn.Linear wants (out, in).
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")

        model = cls(GPTConfig(**cfg))
        sd = model.state_dict()
        keys = list(sd.keys())
        hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = hf.state_dict()
        keys_hf = [k for k in sd_hf if not k.endswith(('.attn.bias', '.attn.masked_bias'))]
        assert set(keys) == set(keys_hf), (
            f"Missing in HF: {set(keys) - set(keys_hf)}\n"
            f"Missing in model: {set(keys_hf) - set(keys)}"
        )
        with torch.no_grad():
            for k in keys_hf:
                if k.endswith(transposed):
                    assert sd_hf[k].shape[::-1] == sd[k].shape, k
                    sd[k].copy_(sd_hf[k].t())
                else:
                    assert sd_hf[k].shape == sd[k].shape, k
                    sd[k].copy_(sd_hf[k])
        return model


if __name__ == "__main__":
    # smoke test (no download): python -m mlsys.gpt
    cfg = GPTConfig(block_size=64, vocab_size=100, n_layer=2, n_head=4, n_embd=32)
    m = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = m(idx, idx)
    assert logits.shape == (2, 8, cfg.vocab_size), logits.shape
    assert loss.ndim == 0
    assert m(idx)[1] is None
    assert not any("mask" in k for k in m.state_dict()), "mask buffer leaked into state_dict"
    print("smoke test OK, loss", round(loss.item(), 3))
