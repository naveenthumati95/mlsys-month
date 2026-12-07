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
| 2026-12-07 | day 3 | MacBook MPS | GPT-2 124M from scratch, overfit 1 batch, B=8 T=256, 200 steps | loss 10.8 → 0.0056 ✓ ; 2,217 tok/s steady |
| 2026-12-07 | day 3 | MacBook MPS | 6L/6H/384C from scratch, B=8 T=256, 2000 steps, lr 3e-4 | val best **5.03 @ step 1200**, final 5.36 (train ~3.2 → overfitting, ~13 epochs of 300k tokens) ; 5,527 tok/s |
| 2026-12-07 | day 3 | MacBook MPS | GPT-2 124M fine-tune (`--init gpt2`), B=4 T=256, 300 steps, lr 1e-4 | **val 3.22** ; **812 tok/s ← Week 1 baseline** |

## From-memory misses (Day 1)
- Stored heads/blocks in plain Python lists → not registered: `.to(device)` skipped them, `parameters()` showed 0.07M instead of 3.22M. Use `nn.ModuleList`.
- Masked with `torch.tril(wei)` (zeros, and exp(0)=1 still leaks the future) instead of `masked_fill(tril == 0, -inf)` with a registered buffer.
- Scores as `k @ q^T` + `softmax(dim=1)` → should be `q @ k^T` + `softmax(dim=-1)` (row = query, normalize over keys).
- Forgot attention dropout; misnamed `self.drop` vs `self.dropout`.
- Overwrote `logits` with the (B*T, V) view, so forward returned the wrong shape.
- `get_batch` didn't move tensors to device; first version only handled `'train'`.
- `estimate_loss` skipped `model.eval()` / `model.train()` and accumulated MPS tensors instead of `.item()`.

## Open questions for Week 1
- Same 124M model: 2,217 tok/s at B=8 but 812 tok/s at B=4. 2× batch → 2.7× throughput. Overhead-bound at small batch? Memory pressure on MPS? Profile it.

## Gotchas hit
- Day 2: `Block.forward` called `self.attn` twice instead of `self.mlp`. Silent: keys, shapes and smoke test all pass; only the parity test catches it.
- Day 2: `.view(B, T, C)` right after `.transpose(1, 2)` crashes (non-contiguous). Needs `.contiguous()` first (or `.reshape`).
- Day 2: HF download hung with no progress bar in the notebook (no ipywidgets). `HF_HUB_DISABLE_XET=1 hf download gpt2 ...` from the terminal is the fallback.
- Day 2: max abs diff ≈1.1e-4 is fp32 noise on ±100 logits (relative ≈1e-6); passes allclose via rtol. HF likely uses SDPA, different op order.
- Day 3: init-loss test with `targets = idx` gave 9.8, not 10.8. With tied embeddings the residual stream carries the input token's own embedding and lm_head IS wte, so the logit for the input token is ≈ |e|² > 0: "predict yourself" is easy at init. Test fixed to use independent targets.
- Day 3: tinyshakespeare is ~300k train tokens; 2000 steps × 2048 tok ≈ 13 epochs → val bottoms out (~step 1200) then rises. Expected, not a bug.
- Day 3: saving `state_dict()` directly keeps tied wte/lm_head as one storage; `.cpu()`-copying each key would save the embedding twice.
