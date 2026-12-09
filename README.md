# mlsys-month

Dec 2026 ML systems push: make GPT-2 fast on 1 GPU → write the kernels → split it across GPUs → serve it efficiently.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip freeze | grep -iE '^(torch|numpy|tiktoken|transformers|pytest)==' > requirements.txt   # pin
pip install -e .          # makes `from mlsys.gpt import GPT` work from anywhere
pytest -q                 # HF parity test
```
Data: `data/input.txt` (tinyshakespeare, gitignored). HF weights live in `~/.cache/huggingface`.

## Layout
- `mlsys/` — shared library (model, data loader, later utils). Reusable code goes here.
- `NN_<week>/` — per-week scripts + README (results table) + notes.md (checkpoint answers).
- `tests/` — anything that must match a reference.
- `data/`, `checkpoints/<week>/` — gitignored.

## Progress
| Week | Folder | Status | Headline number |
|---|---|---|---|
| Bridge (Dec 5–8) | [00_bridge](00_bridge/) | done ✅ (`bridge-done`) | HF logits max abs diff 1.1e-4; GPT-2 fine-tune val 3.22 |
| 1: where the time goes | [01_perf](01_perf/) | Day 1 done (Dec 9) | MPS R0: ~2,100 tok/s at B=4 T=256, MFU 37%; t ≈ 105 ms + 95 ms·B |
| 2: kernels | 02_kernels | – | – |
| 3: distributed | 03_distributed | – | – |
| 4: inference | 04_inference | – | – |

## Environment log
| Date | Machine | torch | Notes |
|---|---|---|---|
| 2026-12-09 | MacBook Air M4 (10-core GPU, 16 GB) | 2.15.0 | MPS fp32 peak ≈ 4.3 TF, ~120 GB/s |
