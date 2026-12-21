"""
Training-memory calculator for GPT (Week 3). Pure arithmetic on a GPTConfig: no model is built, nothing
touches a GPU, so the same functions answer questions about models you can't run (7B, 70B, ZeRO on 8 GPUs).

Day 1: count_params, static_memory   (what stays in memory for the whole run)
Day 2: activation_memory             (what autograd saves for backward)

All sizes are in bytes. 1 MiB = 2**20 bytes; use mib() to print.
Tests: pytest -q tests/test_memcalc.py
"""
from mlsys.gpt import GPTConfig

MiB = 2**20


def mib(n_bytes: float) -> float:
    return n_bytes / MiB


def count_params(cfg: GPTConfig) -> dict[str, int]:
    """TODO(you)
    What: the number of trainable parameters of GPT(cfg), computed from the config alone
          (never build a model), split by part.
    Returns: {"wte", "wpe", "blocks", "ln_f", "total"}, where "blocks" is all n_layer blocks together.
             lm_head is tied to wte, so it adds nothing.
    Done when: pytest -q tests/test_memcalc.py -k count
    """
    wte = cfg.vocab_size * cfg.n_embd # (V, C) embedding
    wpe = cfg.block_size * cfg.n_embd # (T, C) embedding
    blocks = cfg.n_layer * (2 * cfg.n_embd + (4 * cfg.n_embd ** 2 + 4 * cfg.n_embd) + 2 * cfg.n_embd + (8 * cfg.n_embd ** 2 + 5 * cfg.n_embd)) # ln_1 + attn ((C,3C) and (C,C) proj) + ln_2 + mlp ((C,4C) and (4C,C))
    ln_f = 2 * cfg.n_embd
    total = wte + wpe + blocks + ln_f
    return {"wte" : wte, "wpe" : wpe, "blocks" : blocks, "ln_f" : ln_f, "total" : total} 


def static_memory(cfg: GPTConfig, *, param_bytes: int = 4, grad_bytes: int = 4,
                  optim_states: int = 2, optim_bytes: int = 4, master_bytes: int = 0) -> dict[str, int]:
    """TODO(you)
    What: the bytes that stay in memory for the whole run (everything except activations) when training
          GPT(cfg), for a precision recipe given by the arguments.
    Takes: param_bytes   bytes per weight as stored in the model (4 = fp32, 2 = bf16/fp16)
           grad_bytes    bytes per gradient element
           optim_states  tensors the optimizer keeps per parameter (AdamW: 2, m and v; SGD without momentum: 0)
           optim_bytes   bytes per element of each optimizer state
           master_bytes  bytes per parameter of an extra master copy of the weights (0 if the weights are
                         already fp32; 4 for the "bf16 weights + fp32 master" recipe)
    Returns: {"weights", "grads", "optim", "master", "buffers", "total"} in bytes. "buffers" are the
             non-parameter tensors the model registers (one causal mask per attention layer), stored in the
             weights' dtype.
    Done when: pytest -q tests/test_memcalc.py -k static
    """
    cnt = count_params(cfg)
    weights = cnt["total"] * param_bytes
    grads = cnt["total"] * grad_bytes
    optim = cnt["total"] * optim_states * optim_bytes
    master = cnt["total"] * master_bytes
    buffers = cfg.n_layer * cfg.block_size * cfg.block_size * param_bytes
    total = weights + grads + optim + buffers + master
    return {"weights" : weights, "grads" : grads, "optim" : optim, "master" : master, "buffers" : buffers, "total" : total}


def activation_memory(cfg: GPTConfig, B: int, T: int, *, act_bytes: int = 4,
                      attn: str = "manual", ckpt: str = "none") -> dict[str, int]:
    """TODO(you)
    What: the bytes autograd keeps for backward at the end of one forward pass of GPT(cfg) on a (B, T) batch
          with targets (so the cross-entropy is included).
    Takes: act_bytes  bytes per element of every saved float tensor (4 = fp32)
           attn       "manual" (hand-written attention) or "sdpa" (F.scaled_dot_product_attention)
           ckpt       "none", "attn" (attention core recomputed) or "full" (whole blocks recomputed), as in GPTConfig.act_ckpt
    Returns: {"per_block", "blocks", "lm_head", "recompute", "total"} in bytes:
             per_block  kept for one block;  blocks = n_layer x per_block
             lm_head    kept for everything after the last block (ln_f, lm_head, cross-entropy)
             recompute  extra bytes alive in backward while one recomputed piece (one attention core, or one
                        whole block) is being rebuilt; 0 when nothing is recomputed
             total      blocks + lm_head
             Count float tensors only, and ignore tensors with one number per row (LayerNorm's mean and rstd,
             SDPA's logsumexp): they are tiny.
    Done when: pytest -q tests/test_memcalc.py -k activation
    """
    if attn not in ("manual", "sdpa"):
        raise ValueError(f"Unknown attention mode: {attn}")
    if ckpt not in ("none", "attn", "full"):
        raise ValueError(f"Unknown checkpoint mode: {ckpt}")

    C = cfg.n_embd
    nh = cfg.n_head
    T = cfg.block_size
    L = cfg.n_layer

    BTC = B * T * C * act_bytes
    qkv = BTC * 3
    mlp = BTC * 4
    attn_matrix = B * nh * T * T * act_bytes

    block_linear = 16 * BTC

    block_full = block_linear
    if attn == "manual":
        block_full += attn_matrix

    if ckpt == "none":
        per_block = block_full
        recompute = 0
    elif ckpt == "attn":
        per_block = block_linear
        recompute = attn_matrix if attn == "manual" else 0
    else:
        per_block = BTC
        recompute = block_full

    lm_head = BTC + BTC + B * T * cfg.vocab_size * act_bytes
    blocks = per_block * L
    total = blocks + lm_head
    return {
        "per_block": per_block,
        "blocks": blocks,
        "lm_head": lm_head,
        "recompute": recompute,
        "total": total,
    }


def report(d: dict[str, int], title: str = "") -> str:
    """One line per entry in MiB, e.g. report(static_memory(cfg), 'fp32 AdamW')."""
    lines = [title] if title else []
    lines += [f"  {k:8s} {mib(v):10.1f} MiB" for k, v in d.items()]
    return "\n".join(lines)


if __name__ == "__main__":
    cfg = GPTConfig(vocab_size=50304)
    print(count_params(cfg))
    print(report(static_memory(cfg), "GPT-2 small, fp32 weights + fp32 AdamW"))
    print(report(static_memory(cfg, param_bytes=2, grad_bytes=2, master_bytes=4), "bf16 weights + fp32 master + fp32 AdamW"))
