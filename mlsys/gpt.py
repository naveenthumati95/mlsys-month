"""
GPT-2 (124M) in one file. Day 2 of the Bridge.

Rules for this week: attention written by hand (no F.scaled_dot_product_attention),
fp32, no torch.compile, vocab stays 50257, no dropout. Those are Week 1 ladder steps.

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


class CausalSelfAttention(nn.Module):
    """All heads at once: one fused qkv projection, batched over heads."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # TODO: self.c_attn = Linear(C -> 3C)   (q, k, v for ALL heads in one matmul, with bias)
        # TODO: self.c_proj = Linear(C -> C)    (output projection, with bias)
        # TODO: store n_head and n_embd
        # TODO: causal mask buffer of shape (1, 1, block_size, block_size) so it broadcasts over (B, nh, T, T).
        #       Name it e.g. 'causal_mask' (NOT 'bias') and pass persistent=False so it never
        #       appears in state_dict() -> your keys line up with HF's parameter keys.
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, C) -> (B, T, C)
        Steps (write the shape on every line):
          1. qkv = c_attn(x)                               -> (B, T, 3C)
          2. split into q, k, v along the last dim          -> each (B, T, C)
          3. each: view to (B, T, nh, hs), transpose(1, 2)  -> (B, nh, T, hs)
          4. scores = q @ k^T * hs**-0.5                    -> (B, nh, T, T)
          5. mask future with -inf, softmax over the last dim
          6. y = att @ v                                    -> (B, nh, T, hs)
          7. transpose back + .contiguous().view            -> (B, T, C)
          8. c_proj
        """
        raise NotImplementedError


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        # TODO: self.c_fc = Linear(C -> 4C), self.gelu = GELU with approximate='tanh' (HF "gelu_new"),
        #       self.c_proj = Linear(4C -> C). All with bias.
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, C) -> (B, T, 4C) -> GELU -> (B, T, C)"""
        raise NotImplementedError


class Block(nn.Module):
    """Pre-LN transformer block. Attribute names must be ln_1, attn, ln_2, mlp."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        # TODO: ln_1, attn, ln_2, mlp
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x + attn(ln_1(x)), then x + mlp(ln_2(x))"""
        raise NotImplementedError


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        # TODO: self.transformer = nn.ModuleDict(dict(
        #           wte  = token embedding (V, C),
        #           wpe  = position embedding (block_size, C),
        #           h    = nn.ModuleList of n_layer Blocks,
        #           ln_f = final LayerNorm,
        #       ))
        # TODO: self.lm_head = Linear(C -> V, bias=False)
        # (Weight tying + custom init are Day 3. Leave them out today.)
        raise NotImplementedError

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """
        idx: (B, T) token ids, assert T <= block_size
        targets: (B, T) or None
        Returns (logits (B, T, V), loss scalar or None).
        Positions: torch.arange(T, device=idx.device). Don't forget ln_f before lm_head.
        """
        raise NotImplementedError

    @classmethod
    def from_pretrained(cls, model_type: str = "gpt2") -> "GPT":
        """
        Build a GPT with HF's config and copy in HF's pretrained weights.

        Steps:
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

        # TODO: steps 1-6
        raise NotImplementedError


if __name__ == "__main__":
    # ✅ smoke test (no download): python -m mlsys.gpt
    cfg = GPTConfig(block_size=64, vocab_size=100, n_layer=2, n_head=4, n_embd=32)
    m = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = m(idx, idx)
    assert logits.shape == (2, 8, cfg.vocab_size), logits.shape
    assert loss.ndim == 0
    assert m(idx)[1] is None
    assert not any("mask" in k for k in m.state_dict()), "mask buffer leaked into state_dict"
    print("smoke test OK, loss", round(loss.item(), 3))
