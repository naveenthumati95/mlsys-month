# 00 · Bridge (Dec 5–7)

**Goal:** `mlsys/gpt.py` builds GPT-2, loads HF 124M weights, matches HF logits (~1e-4), samples, trains.

## How to run
```bash
jupyter: 00_bridge/gpt_char.ipynb     # Day 1: char GPT on tinyshakespeare
jupyter: 00_bridge/explore_hf.ipynb   # Day 2: explore HF state_dict
python -m mlsys.gpt                   # Day 2: smoke test (no download)
pytest -q -s tests/test_hf_parity.py  # Day 2: parity
python 00_bridge/sample_gpt2.py       # Day 2: sampling
python -m mlsys.data                  # Day 3: data loader smoke test
pytest -q -s tests/test_gpt_init.py   # Day 3: tying + init
python 00_bridge/train_gpt2.py --help  # Day 3: training (see docstring for the 3 runs)
```

## Results
| Date | Commit | Device | Config | Metric |
|---|---|---|---|---|
| 2026-12-06 | day 1 | MacBook MPS | char GPT, 4L/4H/256C, block 128, B=32, lr 3e-4, dropout 0.1, 3000 iters (3.22M params) | train 1.425 / **val 1.628**, 301 s wall (incl. evals) |
| 2026-12-06 | day 2 | CPU fp32 | GPT-2 124M `from_pretrained` vs HF `GPT2LMHeadModel` (transformers 5.24.1) | max abs diff 1.07e-4 (B=2,T=16), 1.37e-4 (B=1,T=1000), ≈1e-6 relative; greedy 20 tokens match ✓; 5/5 tests pass |

## From-memory misses (Day 1)
- Stored heads/blocks in plain Python lists → not registered: `.to(device)` skipped them, `parameters()` showed 0.07M instead of 3.22M. Use `nn.ModuleList`.
- Masked with `torch.tril(wei)` (zeros, and exp(0)=1 still leaks the future) instead of `masked_fill(tril == 0, -inf)` with a registered buffer.
- Scores as `k @ q^T` + `softmax(dim=1)` → should be `q @ k^T` + `softmax(dim=-1)` (row = query, normalize over keys).
- Forgot attention dropout; misnamed `self.drop` vs `self.dropout`.
- Overwrote `logits` with the (B*T, V) view, so forward returned the wrong shape.
- `get_batch` didn't move tensors to device; first version only handled `'train'`.
- `estimate_loss` skipped `model.eval()` / `model.train()` and accumulated MPS tensors instead of `.item()`.

## Gotchas hit
- Day 2: `Block.forward` called `self.attn` twice instead of `self.mlp`. Silent: keys, shapes and smoke test all pass; only the parity test catches it.
- Day 2: `.view(B, T, C)` right after `.transpose(1, 2)` crashes (non-contiguous). Needs `.contiguous()` first (or `.reshape`).
- Day 2: HF download hung with no progress bar in the notebook (no ipywidgets). `HF_HUB_DISABLE_XET=1 hf download gpt2 ...` from the terminal is the fallback.
- Day 2: max abs diff ≈1.1e-4 is fp32 noise on ±100 logits (relative ≈1e-6); passes allclose via rtol. HF likely uses SDPA, different op order.
