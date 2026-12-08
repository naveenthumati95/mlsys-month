# Bridge checkpoint notes

Closed book first, then verify. GPT-2 124M: V = 50257, T_max = 1024 (block_size), C = 768, L = 12, nh = 12, hs = 64.

---

## B. Shapes through one attention block ✅ (verified Dec 8)

Symbols: B, T (≤ 1024), C = 768, nh = 12, hs = C / nh = 64

### Activations, block input → residual add

| Step | Tensor | Shape |
|---|---|---|
| block input | `x` | (B, T, C) |
| after `ln_1` | `ln_1(x)` | (B, T, C) |
| after `c_attn` | `qkv` | (B, T, 3C) |
| split along last dim | `q`, `k`, `v` | (B, T, C) each |
| `.view(B, T, nh, hs)` | `q`, `k`, `v` | (B, T, nh, hs) |
| `.transpose(1, 2)` | `q`, `k`, `v` | (B, nh, T, hs) |
| `q @ k.transpose(-2, -1) * hs**-0.5` | `att` | (B, nh, T, T) |
| mask slice | `causal_mask[:T, :T]` | (T, T) |
| `masked_fill(-inf)` + `softmax(dim=-1)` | `att` | (B, nh, T, T) |
| `att @ v` | `y` | (B, nh, T, hs) |
| `.transpose(1, 2)` | `y` | (B, T, nh, hs) |
| `.contiguous().view(B, T, C)` | `y` | (B, T, C) |
| after `c_proj` | `y` | (B, T, C) |
| residual add | `x + y` | (B, T, C) |

### Weights / buffers

| Param | Shape (`nn.Linear` stores **(out, in)**) |
|---|---|
| `attn.c_attn.weight` | (3C, C) = (2304, 768) |
| `attn.c_attn.bias` | (3C,) = (2304,) |
| `attn.c_proj.weight` | (C, C) = (768, 768) |
| `attn.c_proj.bias` | (C,) = (768,) |
| `causal_mask` buffer | (T_max, T_max) = (1024, 1024), lower-triangular ones, `persistent=False` |

**How the mask broadcasts:** the slice `causal_mask[:T, :T]` is (T, T). Against `att` (B, nh, T, T), broadcasting right-aligns the shapes and stretches it over the two leading dims (B and nh), so every batch element and every head gets the same causal mask. (HF's Conv1D stores `c_attn` as (C, 3C), the transpose of ours; that's why `from_pretrained` transposes it.)

### One-liners
1. **Why heads on dim 1?** `@` treats every dim except the last two as batch dims. With (B, nh, T, hs), (B, nh) become batch dims and each head does its own (T, hs) @ (hs, T) matmul: all 12 heads in one batched kernel, with no Python loop.
2. **Why `.contiguous()` before `.view`?** `transpose` doesn't move data, it only swaps strides. After transposing (B, nh, T, hs) → (B, T, nh, hs), the nh × hs values for one token are no longer adjacent in memory, so `view` can't merge them into C without a copy and raises an error. `.contiguous()` makes that copy in the new row-major order (`.reshape` does the same automatically).
3. **Attention-matrix memory at B=8, T=1024, fp32:** `att` is (B, nh, T, T) = 8 × 12 × 1024 × 1024 = 100,663,296 elements × 4 B = **≈ 403 MB (384 MiB) per layer**, **≈ 4.8 GB (4.5 GiB) across 12 layers**. It grows as **T²**, and in training autograd keeps several (B, nh, T, T) tensors per layer for backward (pre- and post-softmax), so the real cost is a multiple of this. That's the problem FlashAttention removes (Week 1 ladder, Week 2 kernel).

### Verification
Shape asserts added after every step in `CausalSelfAttention.forward`; `python -m mlsys.gpt` and `pytest -q tests/` pass.

---

## C. 124M parameter count ✅ (verified Dec 8)

### Per component

| Component | Formula | Count |
|---|---|---|
| `wte` | V·C | 38,597,376 |
| `wpe` | T_max·C | 786,432 |
| `ln_1` (W + b) | 2C | 1,536 |
| `attn.c_attn` (W + b) | 3C² + 3C | 1,771,776 |
| `attn.c_proj` (W + b) | C² + C | 590,592 |
| `ln_2` (W + b) | 2C | 1,536 |
| `mlp.c_fc` (W + b) | 4C² + 4C | 2,362,368 |
| `mlp.c_proj` (W + b) | 4C² + C | 2,360,064 |
| **one block** | **12C² + 13C** | **7,087,872** |
| **× L blocks** | L(12C² + 13C) | 85,054,464 |
| `ln_f` (W + b) | 2C | 1,536 |
| `lm_head` | V·C, but **tied to `wte`**, so adds 0 | 0 |

Per block: weights 3C² + C² + 4C² + 4C² = 12C²; Linear biases 3C + C + 4C + C = 9C; LayerNorm 2 × 2C = 4C → 13C.

### Closed form

**Total (tied) = (V + T_max + 2)·C + L·(12C² + 13C)**
= 51,283 × 768 + 12 × 7,087,872 = 39,385,344 + 85,054,464 = **124,439,808 (124.44M)**

**Total (untied)** = (2V + T_max + 2)·C + L·(12C² + 13C) = **163,037,184 (163.04M)**, i.e. tying saves V·C = 38.6M params (24% of the untied model).

### Verification
- `sum(p.numel() for p in model.parameters())` = **124,439,808** ✓ exact
- Per-component breakdown from `named_parameters()` matches every row above (summed over the 12 blocks, e.g. `c_attn.weight` 21,233,664 = 12 × 768 × 2304) ✓
- `sum(v.numel() for v in model.state_dict().values())` = **163,037,184**: `state_dict()` lists `transformer.wte.weight` **and** `lm_head.weight` as separate keys even though they are one tensor; `parameters()` de-duplicates shared tensors. So state_dict count = untied count. (No buffers add to it: the causal mask is `persistent=False`.)

### Extras
- **Non-embedding params** = L(12C² + 13C) + 2C = 85,056,000 ≈ **12·L·C²** = 84,934,656. The approximation drops the 13LC + 2C bias/LayerNorm terms (~0.14%). This 12LC² is the "N" in Week 1's 6N FLOPs/token.
- **Embeddings are ~32% of the model** (wte + wpe = 39.4M of 124.4M). Large for small models, negligible for big ones (C² terms dominate as C grows).
- **Bias + LayerNorm-bias params** = (11L + 1)·C = 102,144 (per block: 9C Linear biases + 2C LN biases; plus `ln_f.bias`).
- **nanoGPT `bias=False` variant** = 124,439,808 − 102,144 = **124,337,664**, matches `transformer_sizing.ipynb` ✓
