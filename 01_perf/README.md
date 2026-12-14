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

### Ladder: T4 (B=4, T=1024), Colab, torch 2.14.1
B=4 is the max for R0: 9.7 GB peak, and B=8 would need ~19 GB.
| Rung | change | ms/step | tok/s | peak mem | MFU (vs 65 TF) | speedup vs R0 | final loss |
|---|---|---|---|---|---|---|---|
| R0 | fp32 eager | 1,145 | 3,576 | 9.74 GB | 4.7% | 1.00× | 6.5045 |
| R1 | + TF32 (null on T4) | 1,189 | 3,446 | 9.74 GB | 4.5% | 0.96× | 6.5045 |
| R2 | + fp16 autocast + GradScaler | **479** | **8,551** | 9.43 GB | 11.2% | **2.39×** | 6.5045 |
| R0 again | drift check | 1,245 | 3,289 | 9.74 GB | 4.3% | — | 6.5045 |
| R3 | + torch.compile (Dec 12) | **301** | **13,606** | 6.96 GB | 17.9% | **3.80×** | 6.5045 |
| R2 again | drift check (Dec 12) | 461 | 8,885 | 9.43 GB | 11.7% | 2.48× | 6.5045 |
| R4 | + SDPA (memory-efficient kernel on T4, Dec 14) | **282** | **14,542** | **4.54 GB** | 19.1% | **4.06×** | 6.5045 |
| R5 | + vocab 50304 (Dec 14) | **266** | **15,390** | 4.55 GB | 20.2% | **4.30×** | 6.5843 |
| R3 again | drift check (Dec 14, ran last) | 340 | 12,038 | 6.96 GB | 15.8% | 3.37× | 6.5045 |

Dec 14 notes. The R3 drift check came out 13% slower than R3 on Dec 12 (340 ms vs 301 ms), on a different Colab machine and as the last of three back-to-back runs, so Colab T4s vary by at least that much between sessions. That makes the R4 gain uncertain: SDPA saved between 6% of step time (compared with Dec 12's R3) and 17% (compared with today's R3). The memory result is solid either way, because peak memory does not drift: SDPA removed exactly 2.42 GB, which is 24 fp16 (4, 12, 1024, 1024) attention tensors (two per layer). R5's final loss differs only because the padded vocabulary changes the shape of the embedding, so the random initialisation draws different numbers; R0 to R4 all match to 4 decimals, which shows those rungs compute the same function.
Drift: the second R0 run was 8.7% slower (T4 power/thermal limits or shared host) → trust ratios more than absolute numbers. R2/R0 = 2.4–2.6×. R3/R2 = 1.53× (vs the same-session R2 at 461 ms; 1.59× vs Day 2's 479).

### Roofline: 4096² matmul vs tanh-GELU
| device | dtype | matmul TFLOP/s (% peak) | GELU GB/s (% BW) | GELU TFLOP/s |
|---|---|---|---|---|
| M4 Air (MPS) | fp32 | 2.95 (69% of 4.3) | 92 (77% of 120) | 0.13 |
| T4 | fp16 | 25.8 (40% of 65) | 242 (75% of 320) | 0.66 |
| T4 | fp32 | 4.34 (54% of 8.1) | 236 (74% of 320) | 0.32 |

MPS baseline (B=4, T=256, R0, Dec 9): 492.8 ms/step, 2,078 tok/s, ~4.6 GB, MFU 37% vs 4.3 TF fp32.

### Ladder: A100 80GB (B=16, T=1024)
| Rung | change | ms/step | tok/s | peak mem | MFU (vs 312 TF) | final loss |
|---|---|---|---|---|---|---|
| R0 | fp32 eager | | | | | |

## Traces
- `traces/` (gitignored). Day 3 traces are in `~/Downloads/day3 (1)/` (`t4_r2_eager.json`, `t4_r3_compiled.json`).

| T4, B=4, T=1024 | kernels/step | GEMM % of GPU time | GEMM ms/step | non-GEMM ms/step | GPU idle % |
|---|---|---|---|---|---|
| R2 eager | 945 | 34.2% | ~154 | ~297 | 1.1% |
| R3 compiled | 722 (485 Triton) | 51.5% | ~153 | ~144 | 1.6% |

Compile leaves the GEMMs alone and halves everything else through fusion. The GPU is never idle, so this is about bytes, not launch overhead (details in notes §3a).

## Day log
- **Day 4 (Dec 12–14):** FlashAttention §1–3.1 + Theorem 2 read; online softmax and tile/wave quantization worked through in the notes. `GPTConfig.attn_impl` ("manual" default, "sdpa" for R4), `tests/test_attn_sdpa.py` (same weights → logits and grads match), `01_perf/online_softmax.py` (exact blockwise softmax, matches to ~2e-7), `lmhead_bench.py`, `sdpa_backend_check.py`. Predictions + checks 1–6 + checkpoint 3b in notes (written by Claude, not closed book). **T4 results (Dec 14): R4 SDPA = 282 ms and 4.54 GB peak (−2.42 GB, exactly 24 fp16 T×T tensors), R5 vocab 50304 = 266 ms (5.5% faster, 4.30× over R0).** lm_head micro-bench: 80.2 ms at 50257 vs 51.9 ms at 50304 (1.55×), with 50264 within 4% of 50304, so alignment is what matters. SDPA backend check (D4-d): flash fails on sm 7.5 (it needs sm80 or newer), and the default call runs `fmha_cutlassF_f16_aligned_64x64_rf_sm75`, which is the memory-efficient CUTLASS kernel with 64×64 tiles.
- **Day 3 (Dec 11–12, Colab T4):** profiler wired into `bench.py`, `torch.compile` + `record_function` labels, R2 vs R3 traces. **R3 compile = 1.53× over R2 (301 ms, 3.8× over R0)**. GEMM time unchanged, non-GEMM time halved, GPU idle ≈ 1%.
- **Day 2 (Dec 9–10, Mac + Colab T4):** roofline bench (checkpoint 2 verified), precision rungs R0–R2 on T4. **fp16 autocast = 2.4× on T4**; TF32 is a null rung there.
- **Day 1 (Dec 8–9, Mac):** `mlsys/perf.py` (StepTimer, flops_per_token, mfu, MemTracker), `tests/test_perf.py`, `bench.py` rung 0, MPS B sweep. Checkpoint 1 (FLOPs/token) closed book ✅, checkpoint 4 (B=4 vs B=8) explained + verified ✅. **Real MPS baseline: ~2,100 tok/s at B=4, T=256 (not 812).**

## Gotchas hit
- Day 4: `F.scaled_dot_product_attention` returns **(B, nh, T, hs)**, the same layout as `att @ v`, so the `transpose(1, 2).contiguous().view(B, T, C)` that re-assembles the heads is still needed after it. Dropping it trips the `(B, T, C)` shape assert.
- Day 4: Colab T4s differ by 10% or more between sessions (R3 was 301 ms on Dec 12 and 340 ms on Dec 14), so only compare rungs measured in the same session, and run a drift check. Peak memory doesn't drift, so memory comparisons across days are safe.
- Day 4: replacing the hand-written attention outright would break HF parity and the Bridge baseline. Ladder switches go behind a `GPTConfig` flag (`attn_impl`) whose default reproduces GPT-2 exactly; `tests/test_attn_sdpa.py` proves the two paths compute the same function (logits and gradients) with the same weights.
- Day 3: count kernels only from trace events with `cat == "kernel"`. Counting every slice on the GPU-side rows (or CPU ops) gives numbers 3–6× too big.
- Day 3: at B=4, T=1024 eager R2 is **not** overhead-bound (GPU idle ~1%), so compile's win comes from fusion cutting HBM traffic, not from fewer launch gaps. AdamW's `multi_tensor_apply` (~46 ms/step) is untouched by compile (Day 5 target).
- Day 3: profiler `schedule(wait=0, ...)` silently records nothing in torch 2.14/2.15; use wait=1. A `--trace` run's step times stayed within ~1% of untraced ones here, but still keep trace rows out of the ladder.
- Day 2: `torch.autocast(device_type, dtype=None)` does **not** disable autocast. It enables it with the default dtype (fp16 on CUDA and MPS), so "fp32" R0 would really be fp16. Use `enabled=amp_dtype is not None`.
- Day 2: `torch.cuda.is_bf16_supported()` returns **True on a T4** (it counts slow emulated bf16). Pick bf16 by compute capability ≥ (8, 0) instead, otherwise the T4 runs emulated bf16 with no GradScaler.
- Day 2: TF32 (R1) does nothing on a T4: Turing has no TF32 tensor cores, and fp32 matmuls stay on the plain fp32 units (8.1 TF peak). R1 ≈ R0 is the expected result.
- Day 2: fp16 autocast barely cut peak memory (9.74 → 9.43 GB). Master weights + Adam states stay fp32, autocast runs softmax and cross-entropy in fp32, so the big (B,nh,T,T) attention tensors and the (B·T, V) logits are still fp32-sized.
- Day 2: GELU takes ~2× longer in fp32 than fp16 at the *same* GB/s (236 vs 242) → its time tracks bytes, not FLOPs = memory-bound. The matmul jumps 6× from fp32 → fp16 = compute-bound (tensor cores).
- Day 1: the Bridge's "812 tok/s at B=4" was two training jobs running at once on one GPU. Alone it's ~2,150 tok/s. Never benchmark with anything else on the GPU; one process at a time.
- Day 1: a bigger batch can never make a *step* faster (t = a + b·B). If it looks like it did, the runs differ in something else. Always convert tok/s → ms/step before comparing.
- Day 1: `torch.optim.AdamW(lr=...)` without `model.parameters()` → TypeError. Easy to drop when rewriting from memory.
- Day 1: MPS "peak memory" is driver memory incl. allocator cache: ±0.3 GB noise (B=1 showed more than B=2). Use it for trends only.
- Day 1: fixed per-step cost on MPS ≈ 105 ms (AdamW + weight traffic + launch overhead) → small batches waste up to half the step. Ceiling ≈ 2,700 tok/s at T=256.
