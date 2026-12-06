# 00 · Bridge (Dec 5–7)

**Goal:** `mlsys/gpt.py` builds GPT-2, loads HF 124M weights, matches HF logits (~1e-4), samples, trains.

## How to run
```bash
jupyter: 00_bridge/gpt_char.ipynb     # Day 1: char GPT on tinyshakespeare
jupyter: 00_bridge/explore_hf.ipynb   # Day 2: explore HF state_dict
python -m mlsys.gpt                   # Day 2: smoke test (no download)
pytest -q -s tests/test_hf_parity.py  # Day 2: parity
python 00_bridge/sample_gpt2.py       # Day 2: sampling
python 00_bridge/train_gpt2.py        # Day 3: training
```

## Results
| Date | Commit | Device | Config | Metric |
|---|---|---|---|---|
| 2026-12-06 | day-1 commit | MacBook MPS | char GPT, 4L/4H/256C, block 128, B=32, lr 3e-4, dropout 0.1, 3000 iters (3.22M params) | train 1.425 / **val 1.628**, 301 s wall (incl. evals) |

## From-memory misses (Day 1)
- Stored heads/blocks in plain Python lists → not registered: `.to(device)` skipped them, `parameters()` showed 0.07M instead of 3.22M. Use `nn.ModuleList`.
- Masked with `torch.tril(wei)` (zeros, and exp(0)=1 still leaks the future) instead of `masked_fill(tril == 0, -inf)` with a registered buffer.
- Scores as `k @ q^T` + `softmax(dim=1)` → should be `q @ k^T` + `softmax(dim=-1)` (row = query, normalize over keys).
- Forgot attention dropout; misnamed `self.drop` vs `self.dropout`.
- Overwrote `logits` with the (B*T, V) view, so forward returned the wrong shape.
- `get_batch` didn't move tensors to device; first version only handled `'train'`.
- `estimate_loss` skipped `model.eval()` / `model.train()` and accumulated MPS tensors instead of `.item()`.

## Gotchas hit
-
