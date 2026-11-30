# 00 · Bridge (Dec 1–3)

**Goal:** `mlsys/gpt.py` builds GPT-2, loads HF 124M weights, matches HF logits (~1e-4), samples, trains.

## How to run
```bash
python 00_bridge/gpt_char.py          # Day 1: char GPT on tinyshakespeare
pytest -q tests/test_hf_parity.py     # Day 2: parity
python 00_bridge/sample_gpt2.py       # Day 2: sampling
python 00_bridge/train_gpt2.py        # Day 3: training
```

## Results
| Date | Commit | Device | Config | Metric |
|---|---|---|---|---|
| | | | | |

## From-memory misses (Day 1)
-

## Gotchas hit
-
