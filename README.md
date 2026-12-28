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
- `NN_<week>/` — per-week scripts + README (results table) + notes.md (derivations and analysis).
- `tests/` — anything that must match a reference.
- `data/`, `checkpoints/<week>/` — gitignored.

## Progress
| Week | Folder | Status | Headline number |
|---|---|---|---|
| Bridge (Dec 5–8) | [00_bridge](00_bridge/) | done ✅ (`bridge-done`) | HF logits max abs diff 1.1e-4; GPT-2 fine-tune val 3.22 |
| 1: where the time goes | [01_perf](01_perf/) | done ✅ (`week1-done`) | GPT-2 124M speedup ladder: **A100 11.8× (1,002 → 85 ms/step, 193k tok/s, MFU 53%)**, T4 4.9× (1,199 → 243 ms); every rung predicted before measuring |
| 2: kernels | [02_kernels](02_kernels/) | done ✅ (`week2-done`) | Tiled FlashAttention forward: **224× less memory than naive at T = 8k** (28 MiB vs 6.1 GiB), runs at 16k where naive OOMs; SGEMM from scratch **63% of cuBLAS** (2,633 GFLOP/s, T4); Triton fused softmax 3.9× the unfused ops |
| 3: distributed | [03_dist](03_dist/) | done ✅ (`week3-done`) | GPT-2 on 2×T4: hand-written **bucketed DP hides 68% of the all-reduce** (307.7 ms vs DDP 320.0); **ZeRO-1 from scratch −37% memory per GPU** (1,982 → 1,256 MiB); TP MLP 1.56× on 2 GPUs; activation memory predicted to 0.3%; link α 55.6 µs / 4.03 GB/s |
| 4: inference | [04_inference](04_inference/) | in progress | – |

## Environment log
| Date | Machine | torch | Notes |
|---|---|---|---|
| 2026-12-09 | MacBook Air M4 (10-core GPU, 16 GB) | 2.15.0 | MPS fp32 peak ≈ 4.3 TF, ~120 GB/s |
| 2026-12-10 → 14 | Colab Tesla T4 (sm75, 15 GB) | 2.14.1+cu130 | fp16 65 TF, 320 GB/s; sessions vary by up to 13% |
| 2026-12-15 | RunPod A100-SXM4-80GB (Secure Cloud, $2.19/h) | 2.8.0+cu129 | bf16 312 TF, 2.0 TB/s; full ladder + traces for $0.42 |
