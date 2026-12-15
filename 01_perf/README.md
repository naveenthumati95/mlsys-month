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

### Ladder: T4 (B=4, T=1024), Day 5 dress rehearsal (Dec 14): the reference T4 ladder
All rungs in **one session on one machine**, run by `run_ladder.sh` with no manual steps. Every rung uses the Day 5 training step (AdamW with decay groups, warmup + cosine LR, clipping at 1.0), so only the rung's own change differs between rows. The R5 drift check at the end came out within 1.5% of the first R5, so this session was stable and the ratios can be trusted.

| Rung | change | ms/step | tok/s | peak mem | MFU (vs 65 TF) | speedup vs R0 | gain over previous rung | final loss |
|---|---|---|---|---|---|---|---|---|
| R0 | fp32 eager | 1,199 | 3,416 | 9.74 GB | 4.5% | 1.00× | — | 6.536 |
| R1 | + TF32 (null on T4) | 1,260 | 3,250 | 9.74 GB | 4.3% | 0.95× | 0.95× (noise: Turing has no TF32) | 6.536 |
| R2 | + fp16 autocast + GradScaler | 492 | 8,324 | 9.31 GB | 10.9% | 2.44× | **2.56×** | 6.536 |
| R3 | + torch.compile | 334 | 12,281 | 6.94 GB | 16.1% | 3.60× | **1.48×** | 6.539 |
| R4 | + SDPA (memory-efficient kernel) | 284 | 14,430 | 4.52 GB | 19.0% | 4.22× | **1.17×** | 6.540 |
| R5 | + vocab 50304 | 264 | 15,494 | 4.45 GB | 20.4% | 4.54× | **1.07×** | 6.509 |
| R6 | + fused AdamW | **243** | **16,872** | 4.45 GB | **22.2%** | **4.94×** | **1.09×** | 6.490 |
| R5 again | drift check (after R6) | 268 | 15,260 | 4.45 GB | 20.1% | 4.47× | — | 6.508 |

How to read it:
- **Precision (R2) is the biggest single step**, 2.56×, because fp16 moves the matmuls onto the T4's tensor cores (65 TFLOP/s instead of 8.1).
- **Compile (R3), SDPA (R4) and fused AdamW (R6) all attack memory traffic.** Compile fuses elementwise kernels so intermediates aren't written to HBM and read back. SDPA never stores the T×T attention matrices (peak memory −2.4 GB). Fused AdamW updates each parameter in one pass instead of about eight. Together they give 1.48 × 1.17 × 1.09 ≈ 1.89×.
- **Vocab 50304 (R5) is about alignment.** It gives the lm_head matmul 16-byte-aligned rows, so cuBLAS picks a faster kernel. That makes the lm_head 1.55× faster in isolation and the whole step 1.07× faster.
- **This session settles the Day 4 R4 question.** With R3 and R4 measured back to back on the same machine, SDPA is worth 1.17×. That falls inside the 1.07–1.21× range that the two Day 4 comparisons allowed.
- MFU goes from 4.5% to 22%. The other 78% is mostly the non-matmul work, which is limited by memory bandwidth: on this GPU, layernorm, GELU, softmax, the optimizer and the residual adds are memory-bound at any batch size.

### Ladder: T4, earlier rows (Days 2–4, different sessions, plain AdamW without clipping)
Kept for history. Don't compare these with the table above: they were taken on different Colab machines (up to 13% apart) and used the pre-Day-5 optimizer.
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

### Ladder: A100 SXM4 80 GB (B=16, T=1024), RunPod, torch 2.8.0, Dec 15
One session, run by `run_ladder.sh` (R5 drift check 88.9 vs 88.7 ms: stable). Cost: $0.42.

| Rung | change | ms/step | tok/s | peak mem | MFU (vs 312 TF) | speedup vs R0 | gain over previous rung | final loss |
|---|---|---|---|---|---|---|---|---|
| R0 | fp32 eager | 1,002 | 16,353 | 34.19 GB | 4.5% | 1.00× | — | 5.949 |
| R1 | + TF32 | 336 | 48,761 | 34.19 GB | 13.4% | 2.98× | **2.98×** | 5.953 |
| R2 | + bf16 autocast | 293 | 55,889 | 31.73 GB | 15.3% | 3.42× | 1.15× | 5.948 |
| R3 | + torch.compile | 126 | 130,247 | 23.66 GB | 35.7% | 7.96× | **2.33×** | 5.945 |
| R4 | + SDPA (flash) | 91.6 | 178,877 | **13.99 GB** | 49.0% | 10.94× | **1.37×** | 5.971 |
| R5 | + vocab 50304 | 88.7 | 184,757 | 12.37 GB | 50.6% | 11.30× | 1.03× | 5.947 |
| R6 | + fused AdamW | **85.0** | **192,842** | 12.37 GB | **52.8%** | **11.79×** | 1.04× | 5.952 |
| R5 again | drift check (after R6) | 88.9 | 184,200 | 12.37 GB | 50.5% | — | — | 5.953 |

### Week 1 synthesis: T4 vs A100, predicted vs measured
Gains are "this rung's ms ÷ previous rung's ms" in each GPU's single-session ladder (T4: Day 5 rehearsal, B=4; A100: Day 6, B=16). A100 predictions are from notes, Day 6 predictions (written before renting).

| Rung | regime it attacks | T4 gain | A100 gain | A100 predicted ms | A100 measured ms | Karpathy (video) |
|---|---|---|---|---|---|---|
| R0 fp32 | baseline | — | — | 1,130 | 1,002 | ~1,000 |
| R1 TF32 | compute: tensor cores for fp32 matmuls | 0.95× (no TF32 on Turing) | **2.98×** | 380 | 336 | ~333 |
| R2 bf16/fp16 | compute (and half the activation bytes) | **2.56×** | 1.15× | 235 | 293 | ~300 |
| R3 compile | memory traffic: fusion (and, on A100, lm_head padding) | 1.48× | **2.33×** | 146 | 126 | ~130 |
| R4 SDPA | memory traffic: no T×T tensors in HBM | 1.17× | **1.37×** | 120 | 91.6 | ~96 |
| R5 vocab 50304 | tile efficiency / alignment | 1.07× | 1.03× | 118 | 88.7 | ~93 |
| R6 fused AdamW | memory traffic + launches in the optimizer | 1.09× | 1.04× | 114 | 85.0 | ~90 |
| **R0 → R6** | | **4.94×** (MFU 22%) | **11.8×** (MFU 53%) | | | |

How to read it:
- **The two GPUs get their speed from different rungs.** On the T4, precision is everything (fp16 tensor cores are 8× its fp32 cores), and the memory rungs add 1.9× on top. On the A100, TF32 already gets the matmuls onto tensor cores, so bf16 adds little by itself, and the big wins are the memory rungs: compile 2.33× and flash 1.37×. That's because once matmuls run at 300 TFLOP/s, the memory-bound work is most of the step.
- **Gaps over 20% (paragraphs in notes, Day 6):** R2 was 25% slower than predicted because cuBLAS ran the odd-sized lm_head on a slow fallback kernel (48.6 ms) and autocast's fp32 softmax and cast copies moved more bytes than the T4 suggested. R4 to R6 were about 25% faster because compile removed those same costs (non-matmul time 168 → 43 ms) and padded the lm_head inside the graph. The R5 and R6 *differences* were predicted within 1 ms.
- **The peak-memory drops are exact counts:** −9.67 GB at R4 is 24 bf16 attention matrices (403 MB each), and −1.62 GB at R5 is one padded copy of the logits.
- The final ladder lands within 6% of Karpathy's numbers on every rung, on a newer torch.


## Traces
- `traces/` (gitignored). Day 3 traces are in `~/Downloads/day3 (1)/` (`t4_r2_eager.json`, `t4_r3_compiled.json`).

| T4, B=4, T=1024 | kernels/step | GEMM % of GPU time | GEMM ms/step | non-GEMM ms/step | GPU idle % |
|---|---|---|---|---|---|
| R2 eager | 945 | 34.2% | ~154 | ~297 | 1.1% |
| R3 compiled | 722 (485 Triton) | 51.5% | ~153 | ~144 | 1.6% |

Compile leaves the GEMMs alone and halves everything else through fusion. The GPU is never idle, so this is about bytes, not launch overhead (details in notes §3a).

**Day 5 rehearsal traces** (`t4_r2_eager.json`, `t4_r3_compiled.json`, same session as the reference ladder, with clipping on). Per training step:

| T4, B=4, T=1024 | kernels/step | GPU kernel time | GEMM ms (% of kernel time) | non-GEMM ms | optimizer region (unscale + clip + AdamW) | GPU idle % |
|---|---|---|---|---|---|---|
| R2 eager | 967 | 464 ms | 176 (37.9%) | 288 | 51.9 ms, 32 kernels | 5.1% |
| R3 compiled | 744 | 329 ms | 178 (54.2%) | 151 | 51.7 ms, 32 kernels | 2.4% |

The Day 3 story holds on a different machine: compile leaves the GEMMs alone (176 vs 178 ms) and roughly halves the rest (288 → 151 ms). The optimizer is identical in both traces, because compile doesn't touch `optimizer.step()`: 52 ms is about 12 full passes over all the parameters, which is what R6's fused AdamW removes (notes, Day 5 predictions).

**A100 traces** (`a100_r2_eager.json`, `a100_r3_compiled.json`, B=16, T=1024). Per training step:

| A100, B=16, T=1024 | kernels/step | GPU kernel time | GEMM ms (% of kernel time) | non-GEMM ms | foreach optimizer kernels | GPU idle % |
|---|---|---|---|---|---|---|
| R2 eager | 1,063 | 281 ms | 106 (37.8%), of which lm_head 48.6 on a `cutlass_75 … align1` fallback | 175 (54 of it dtype-cast copies) | 7.4 ms | 4.7% |
| R3 compiled | 785 | 123 ms | 73 (59.4%), lm_head on Ampere `s16816gemm` | 50 | 7.4 ms | 2.2% |

On the A100, compile also speeds up the GEMMs (106 → 73 ms), unlike on the T4, because Inductor pads the odd-sized lm_head so cuBLAS can use its fast aligned kernels.

## Day log
- **Day 6 (Dec 15, RunPod A100 SXM4 80 GB, $0.42):** predictions written before renting (notes); `setup_cloud.sh` + `run_ladder.sh` ran hands-off. **R6 = 85.0 ms, 192,842 tok/s, MFU 52.8%, 11.8× over R0**, within 6% of Karpathy on every rung. Biggest misses: R2 +25% (odd-vocab lm_head on a fallback kernel, fp32 softmax and cast copies), R4 −24% (compile and flash removed more traffic than predicted). Final T4 vs A100 table above.
- **Day 5 (Dec 14, Colab T4):** `mlsys/train.py` (configure_optimizers with the decay split, warmup + cosine LR, `forward_backward` with gradient accumulation; Mate wrote the split rule and the loss division), `tests/test_train.py`, `run_ladder.sh`, `setup_cloud.sh`. **The dress rehearsal ran R0–R6, the drift check and both traces hands-off in under 10 minutes: R6 fused AdamW = 243 ms, 4.94× over R0, saving 23.6 ms per step against the ~27 ms predicted.** The optimizer region in the traces is 52 ms in 32 foreach kernels, about 100 bytes moved per parameter.
- **Day 4 (Dec 12–14):** FlashAttention §1–3.1 + Theorem 2 read; online softmax and tile/wave quantization worked through in the notes. `GPTConfig.attn_impl` ("manual" default, "sdpa" for R4), `tests/test_attn_sdpa.py` (same weights → logits and grads match), `01_perf/online_softmax.py` (exact blockwise softmax, matches to ~2e-7), `lmhead_bench.py`, `sdpa_backend_check.py`. Predictions + checks 1–6 + checkpoint 3b in notes (written by Claude, not closed book). **T4 results (Dec 14): R4 SDPA = 282 ms and 4.54 GB peak (−2.42 GB, exactly 24 fp16 T×T tensors), R5 vocab 50304 = 266 ms (5.5% faster, 4.30× over R0).** lm_head micro-bench: 80.2 ms at 50257 vs 51.9 ms at 50304 (1.55×), with 50264 within 4% of 50304, so alignment is what matters. SDPA backend check (D4-d): flash fails on sm 7.5 (it needs sm80 or newer), and the default call runs `fmha_cutlassF_f16_aligned_64x64_rf_sm75`, which is the memory-efficient CUTLASS kernel with 64×64 tiles.
- **Day 3 (Dec 11–12, Colab T4):** profiler wired into `bench.py`, `torch.compile` + `record_function` labels, R2 vs R3 traces. **R3 compile = 1.53× over R2 (301 ms, 3.8× over R0)**. GEMM time unchanged, non-GEMM time halved, GPU idle ≈ 1%.
- **Day 2 (Dec 9–10, Mac + Colab T4):** roofline bench (checkpoint 2 verified), precision rungs R0–R2 on T4. **fp16 autocast = 2.4× on T4**; TF32 is a null rung there.
- **Day 1 (Dec 8–9, Mac):** `mlsys/perf.py` (StepTimer, flops_per_token, mfu, MemTracker), `tests/test_perf.py`, `bench.py` rung 0, MPS B sweep. Checkpoint 1 (FLOPs/token) closed book ✅, checkpoint 4 (B=4 vs B=8) explained + verified ✅. **Real MPS baseline: ~2,100 tok/s at B=4, T=256 (not 812).**

## Gotchas hit
- Day 6: an odd-sized matmul can be much worse on a newer GPU: on the A100 eager, cuBLAS ran V = 50,257 on a Turing-era `cutlass_75 … align1` kernel (48.6 ms for three matmuls). Look at kernel names in the trace, not just times.
- Day 6: on a rented pod, start long runs with `nohup … &` and watch with `tail -f`, so a dropped browser tab can't kill the run. Ctrl+C on `tail` only stops the watching.
- Day 5: with GradScaler, call `scaler.unscale_(optimizer)` before `clip_grad_norm_`, or you clip the loss-scaled gradients (65,536 times too big) and every step gets clipped.
- Day 5: once a run has compiled a model, the next run in the same session reuses Inductor's cache: R4 spent 36 s compiling at step 0, while R6 and the R5 drift check spent only 6–7 s. Budget compile time once per model shape on the A100, not once per rung.
- Day 5: in a Chrome trace every `ProfilerStep#N` appears twice (once on the CPU side and once as a GPU annotation). Count steps by unique names, or every "per step" number comes out halved.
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
