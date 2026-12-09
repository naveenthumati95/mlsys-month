# 01 · Where the time goes (Dec 8–13)

**Goal:** explain any training step as compute-, memory- or overhead-bound; FLOPs, MFU, profiler traces; know *why* each nanoGPT speedup works.

## How to run
```bash
python -m mlsys.perf                          # Day 1: utils smoke test
pytest -q -s tests/test_perf.py               # Day 1: FLOPs/token vs torch FlopCounterMode
python 01_perf/bench.py --rung 0 --B 4 --T 256 --steps 20     # one row -> results/ladder.csv
for B in 1 2 4 8; do python 01_perf/bench.py --rung 0 --B $B --T 256 --csv 01_perf/results/mps_batch_sweep.csv; done
```
Rungs are cumulative: R0 fp32 eager → R1 TF32 → R2 autocast (bf16, or fp16+GradScaler on T4) → R3 compile → R4 SDPA → R5 vocab 50304 → R6 fused AdamW.

## Results

### MPS batch sweep (open question), T=256, rung 0
| B | ms/step (up / down) | tok/s | peak mem (approx) | MFU |
|---|---|---|---|---|
| 1 | 199.5 / 200.5 | 1,283 / 1,277 | ~3.5 GB | 23% |
| 2 | 298.2 / 293.9 | 1,717 / 1,742 | ~3.3 GB | 31% |
| 4 | 477.4 / 487.6 | 2,145 / 2,100 | ~4.9 GB | 38% |
| 8 | 881.9 / 846.5 | 2,322 / 2,419 | ~6.6 GB | 42% |
Fit: `t ≈ a + b·B` with **a ≈ 105 ms** (fixed per step: optimizer + weight traffic + launch overhead), **b ≈ 95 ms per sequence** (≈ 2.1 TFLOP/s ≈ 48% of 4.3 TF). Ceiling ≈ T/b ≈ 2,700 tok/s. The Bridge's 812 tok/s at B=4 is off this line (see notes §4). MacBook Air M4 10-core GPU, torch 2.15, commit faf0718 + uncommitted Week 1 files.

### Ladder: T4 (B=?, T=1024)
| Rung | change | ms/step | tok/s | peak mem | MFU (vs 65 TF) | final loss |
|---|---|---|---|---|---|---|
| R0 | fp32 eager | | | | | |

MPS baseline (B=4, T=256, R0, Dec 9): 492.8 ms/step, 2,078 tok/s, ~4.6 GB, MFU 37% vs 4.3 TF fp32.

### Ladder: A100 80GB (B=16, T=1024)
| Rung | change | ms/step | tok/s | peak mem | MFU (vs 312 TF) | final loss |
|---|---|---|---|---|---|---|
| R0 | fp32 eager | | | | | |

## Traces
- `traces/` (gitignored). Eager vs compiled comparison: kernels/step, % GEMM time, GPU idle gaps → write the numbers here on Day 3.

## Day log
- **Day 1 (Dec 8–9, Mac):** `mlsys/perf.py` (StepTimer, flops_per_token, mfu, MemTracker), `tests/test_perf.py`, `bench.py` rung 0, MPS B sweep. Checkpoint 1 (FLOPs/token) closed book ✅, checkpoint 4 (B=4 vs B=8) explained + verified ✅. **Real MPS baseline: ~2,100 tok/s at B=4, T=256 (not 812).**

## Gotchas hit
- Day 1: the Bridge's "812 tok/s at B=4" was two training jobs running at once on one GPU. Alone it's ~2,150 tok/s. Never benchmark with anything else on the GPU; one process at a time.
- Day 1: a bigger batch can never make a *step* faster (t = a + b·B). If it looks like it did, the runs differ in something else. Always convert tok/s → ms/step before comparing.
- Day 1: `torch.optim.AdamW(lr=...)` without `model.parameters()` → TypeError. Easy to drop when rewriting from memory.
- Day 1: MPS "peak memory" is driver memory incl. allocator cache: ±0.3 GB noise (B=1 showed more than B=2). Use it for trends only.
- Day 1: fixed per-step cost on MPS ≈ 105 ms (AdamW + weight traffic + launch overhead) → small batches waste up to half the step. Ceiling ≈ 2,700 tok/s at T=256.
