# Week 1 checkpoints (closed book first, then verify; write the verification result under each)

## 1. FLOPs per training token (124M)
*Closed book:* per-layer forward matmul FLOPs (c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj), attention FLOPs (QKᵀ, AV), lm_head, embeddings, ×? for fwd+bwd. Formula in L, C, V, T:

**Per layer, forward** (a `(m, k) @ (k, n)` matmul = 2·m·k·n FLOPs; m = B·T tokens):

| op | shapes | FLOPs |
|---|---|---|
| attn.c_attn | (B,T,C) @ (C,3C) | 6·BT·C² |
| attn.c_proj | (B,T,C) @ (C,C) | 2·BT·C² |
| mlp.c_fc | (B,T,C) @ (C,4C) | 8·BT·C² |
| mlp.c_proj | (B,T,4C) @ (4C,C) | 8·BT·C² |
| QKᵀ | (B,nh,T,hs) @ (B,nh,hs,T) | 2·B·nh·T²·hs = 2·BT²·C |
| AV | (B,nh,T,T) @ (B,nh,T,hs) | 2·BT²·C |
| **per layer** | | **24·BT·C² + 4·BT²·C** |

**Once:** lm_head (B,T,C) @ (C,V) = 2·BT·CV. Embeddings (wte, wpe) = 0: they're lookups (gathers), not matmuls.

**fwd + bwd = 3 × fwd** (backward = grad wrt inputs + grad wrt weights, each ≈ one forward).

Total per step = 3·[L·(24BTC² + 4BT²C) + 2BTCV] = L·(72BTC² + 12BT²C) + 6BTCV

**FLOPs/token = L·(72C² + 12TC) + 6CV** (divide by B·T)

| | T=256 | T=1024 |
|---|---|---|
| FLOPs/token | 769.50 M | 854.44 M |
| attention term 12·L·T·C | 28.3 M | 113.2 M |
| attention vs 6N (746.64 M) | +3.8% | +15.2% |

The weight part, 72LC² + 6CV = 741.19 M, is a bit *below* 6N = 746.64 M. See the next question.

**Which params does 6N count that cost no matmul?** wpe (1024·768 = 786,432) plus all biases and LayerNorm params (121,344), so 907,776 params, or 6 × 907,776 ≈ 5.4 MFLOPs/token of "phantom" FLOPs. wte is *not* one of them: it's tied to lm_head, and lm_head is a real matmul (the 6CV term), so wte's params do their work there, counted once.

**What does 6N miss?** Attention scores, QKᵀ and AV (12·L·T·C), because they multiply activations by activations, so no parameters are involved. This term grows with T: 3.8% at T=256, 15% at T=1024.

*Aside:* this counts the full T×T even though the causal mask throws away half of it. That's what our hand-written attention (and the FLOP counter) actually computes. Flash attention skips the masked blocks.

*Verify:* `pytest -q -s tests/test_perf.py` → measured 28.31 MFLOP/tok vs mine 28.31 MFLOP/tok (rel err 0.00%).

*Predicted vs measured (Day 1 on MPS, Day 6 on A100):*
| device | rung | B×T | predicted ms/step at 100% peak | measured ms/step | MFU | why the gap |
|---|---|---|---|---|---|---|
| MPS (M4 10c, 4.3 TF fp32) | R0 | 4×256 | 769.5M × 1024 / 4.3e12 = **183 ms** | **493 ms** | **37%** | ~105 ms/step is fixed cost (optimizer + weight traffic + launch overhead, see §4); even the part that grows with B only reaches ~48% of peak (fp32 matmuls through MPS) |
| A100 | R0 | 16×1024 | | | | |
| A100 | R6 | 16×1024 | | | | |

## 2. Arithmetic intensity: 4096² matmul vs GELU (bf16)
*Closed book:* FLOPs, bytes moved, AI for each. A100 ridge point = peak / bandwidth = … Which is memory-bound and why?

- For matmul : FLOPs = 137.44 BFLOPs, bytes moved = 100.66 MB, AI = 1365.3.

- For GELU : FLOPs = 117.44 MFLOPs, bytes moved = 67.11 MB, AI = 1.75.

A100 ridge point = 153.

GELU is memory-bound because it's AI < ridge point, intuitively we are not using each loaded byte much.

Matmul: AI = 1365 ≫ 153 → **compute-bound**. A matmul's AI grows with n (≈ n/3 at 2 bytes/element) because every loaded element gets reused n times; GELU's AI is constant (a few FLOPs per 4 bytes) whatever the size. T4 ridge point = 65e12 / 320e9 ≈ 203, same verdict.

*Verify (Day 2, `roofline_bench.py`):*
- T4 fp16: matmul **25.8 TFLOP/s (40% of 65)**, 5.9% of bandwidth → compute-bound ✅. GELU **242 GB/s (75% of 320)** at 0.66 TFLOP/s (1% of peak) → memory-bound ✅.
- T4 fp32: matmul 4.34 TF (54% of 8.1, no tensor cores). GELU 236 GB/s: same bandwidth, ~2× the time of fp16 → GELU's time tracks bytes, not FLOPs.
- Mac (M4, fp32): matmul 2.95 TF (69% of 4.3), GELU 92 GB/s (77% of 120). Same picture.
- Why the T4 matmul reaches only ~40% of its peak: the 65 TF is a spec-sheet number at boost clock, and the 70 W T4 lowers its clocks under sustained tensor-core load.

## 3a. Why torch.compile speeds things up (2 sentences)
*(Written by Claude on Dec 12, so this is **not closed book**. Re-explain it from memory on Day 6.)*

torch.compile fuses chains of memory-bound elementwise ops into single Triton kernels, so intermediates stay in registers instead of making round trips to HBM. That cuts the bytes moved, while matmuls stay on cuBLAS unchanged. In this run it took non-GEMM time from 297 to 144 ms/step (1.53× overall); it also cuts launch overhead, which matters more at small batch.


*Verify (Day 3 traces):* kernels/step eager … → compiled …; fused kernels seen: …; R2→R3: … ms → … ms.

**Day 3 measurements (T4, B=4 T=1024)**: computed by Claude from `t4_r2_eager.json` / `t4_r3_compiled.json` (3 recorded steps each, GPU events = kernel + memcpy + memset, GEMM = kernel names with gemm/cutlass/xmma). ms/step comes from the untraced Day 3 rows in `results/ladder.csv`.

| run | kernels/step | GEMM % of GPU time | GPU idle % | ms/step |
|---|---|---|---|---|
| R2 eager | 945 | 34.2% (≈154 ms) | 1.1% | **461** (drift re-run; Day 2: 479) |
| R3 compiled | 722 (485 of them Triton) | 51.5% (≈153 ms) | 1.6% | **301** |
| R2 → R3 | 1.3× fewer | GEMM time unchanged | both ≈ 0 | **1.53× faster** |

- GEMM time stays at ~154 ms/step, so compile didn't touch the matmuls (they still run on cuBLAS/CUTLASS). All the gain is in non-GEMM GPU time: **297 → 144 ms/step**. That's fusion: fewer HBM round trips, e.g. `triton_per_fused__softmax_..._masked_fill_mul` = scale + mask + softmax in one kernel.
- GPU idle is ~1% in both runs, so at B=4, T=1024 the T4 is **not overhead-bound**. Compile wins by moving fewer bytes, not by hiding launch gaps.
- AdamW (`multi_tensor_apply_kernel`) takes ~46 ms/step in both runs, because compile doesn't touch `optimizer.step()`. That's the Day 5 fused-Adam target.
- Peak memory went from 9.43 to 6.96 GB, since fused kernels don't save the intermediate tensors.
- Trace step times (456–461 ms and 300–304 ms) are close to the untraced ones, so profiler overhead is small here.
- The earlier kernels/step count of 5,428 / 1,543 didn't match the kernel events in the traces (it was probably counting another event type), so it's been replaced.

## Day 3 theory notes: understanding checks
*(Written by Claude on Dec 12, so these are **not closed book**. Cover each answer, try it yourself, then peek. Q7 = checkpoint 3a above.)*

**1. Why doesn't an elementwise op's runtime depend on its FLOPs?** It does ~1 FLOP per element but has to move every element through HBM. A T4 can do ~65 TFLOP/s in fp16 but only moves ~320 GB/s, so the op waits on memory, not math. Runtime ≈ bytes / bandwidth (see §2: GELU at the same GB/s in fp32 and fp16).

**2. Tanh-GELU: kernels and bytes, eager vs fused.** Written out by hand, `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))` is ~8 kernels (pow, mul, add, mul, tanh, add, mul, mul). Each one reads and writes the full tensor in HBM. A (4, 1024, 3072) fp16 tensor = 12.6M elements × 2 B ≈ **25 MB**. ~8 kernels × ~2–3 tensor passes each ≈ **400–600 MB**. Fused, it's 1 kernel that reads 25 MB and writes 25 MB = **~50 MB**, about 10× fewer bytes for the same FLOPs.
- *Footnote (our model):* `gpt.py` uses `nn.GELU(approximate='tanh')`, which is already one native kernel in eager. So in our trace, compile's big fusions are elsewhere: the top Triton kernels are the attention chain (scale + mask + softmax + cast, `triton_per_fused__softmax_..._masked_fill_mul`) in forward and backward.

**3. Why doesn't compile speed up the matmuls?** Inductor hands matmuls to cuBLAS/CUTLASS, which are already compute-bound and near their practical peak. There's nothing to fuse away. *Data:* GEMM time ≈ 154 ms/step in both R2 and R3.

**4. What's a graph break, and why does it cost?** Dynamo hits Python it can't trace (a print, `.item()`, data-dependent control flow, an unsupported library call), so it splits the graph and runs that part in eager. There's no fusion across the break, launches go up, and tensors get written to HBM at the boundary. Plus Python overhead comes back between graphs.

**5. Why is the first compiled step slow, and what causes recompiles?** Step 1 does Dynamo capture, AOTAutograd tracing (for the backward too) and Inductor codegen, and it compiles the Triton kernels, which takes tens of seconds. Compiled code is guarded on shapes, dtypes and some Python values. A new shape (a different B or T, or a short last batch) or a failed guard triggers a recompile.

**6. Is eager R2 at B=4, T=1024 overhead-bound? What about B=1, T=64?** **No.** The trace shows the GPU idle only ~1% of the time, so kernels are long enough to hide launch cost. At B=1, T=64 each kernel runs for only a few µs, shorter than the ~5–20 µs it takes to launch one. The GPU row would be **mostly white gaps** with thin slivers, and ms/step would barely change as B grows (pure fixed cost `a`, like the MPS fit in §4).

**7.** See checkpoint 3a above.

## Day 4 predictions (R4 memory, R5 speed)
*(Written by Claude on Dec 14 at Mate's request, so this is **not closed book**. The "Measured" lines get filled after the T4 run, cells D4-b and D4-c.)*

**Predict 1: how much peak memory will R4 (SDPA) save?**
The hand-written attention creates (B, nh, T, T) tensors in every layer, and autograd keeps some of them alive until the backward pass. At R3 the scale, mask and softmax already run as one fused Triton kernel, so the plan assumes two such tensors survive per layer: the scores and the probabilities. SDPA keeps neither of them, because its kernel works on tiles in on-chip memory and only saves a small (B, nh, T) log-sum-exp vector for the backward pass.

- One (B, nh, T, T) tensor at B = 4, nh = 12, T = 1024 has 4 × 12 × 1024 × 1024 = 50,331,648 elements.
- In fp16 (2 bytes per element) that is 100.7 MB. In fp32 (4 bytes) it is 201.3 MB. Under autocast the matmul output is fp16 but softmax runs in fp32, so the real size per tensor sits between the two.
- Two tensors per layer across 12 layers is 24 tensors, which gives **2.42 GB if all are fp16 and 4.83 GB if all are fp32**. A mix of one fp16 and one fp32 tensor per layer gives about 3.6 GB.
- R3's measured peak is 6.96 GB, so the prediction is that **R4's peak lands around 2.1–4.8 GB, with a best guess of about 3.3 GB**.
- If only one T×T tensor per layer actually survives in the compiled graph (Inductor can save just the probabilities, because the softmax backward needs only those), the saving halves to about 1.2–2.4 GB. The measured drop tells you which of the two is true.

*Measured (T4, Dec 14, D4-b):* R4 peak = **4.54 GB**, so the drop from R3 (6.96 GB) is **2.42 GB**. That is exactly 24 fp16 tensors of shape (4, 12, 1024, 1024): 24 × 100.7 MB = 2.416 GB. So the "two tensors per layer survive" picture was right, but both of them were stored in fp16, not one fp16 and one fp32. The best guess of 3.3 GB was too low because it assumed the mix; the measured 4.54 GB sits inside the predicted 2.1–4.8 GB range, at the all-fp16 end.
A plausible story for which two fp16 tensors they were (a guess, not checked in a trace): the fp16 scores from `q @ k^T`, which Inductor keeps so it can recompute the fp32 softmax during the backward pass instead of storing it, and the fp16 copy of the probabilities that autocast makes for the `att @ v` matmul, which that matmul's backward needs. Either way, SDPA removes all of them and keeps only a (B, nh, T) log-sum-exp vector per layer, which is 4 × 12 × 1024 × 4 bytes ≈ 0.2 MB.

**Predict 2: how much faster will R5 (vocab 50304) make the whole step?**
Only the lm_head matmul (and the cross-entropy over its V outputs) changes, so this is an Amdahl's-law question: a speedup on one part of the step only helps in proportion to that part's share of the time.

- The lm_head costs 2·C·V FLOPs per token in the forward pass and three times that for forward plus backward: 6 × 768 × 50,257 = 231.6 MFLOPs per token.
- Your Day 1 formula gives 854.4 MFLOPs per token in total at T = 1024, so the lm_head's share is **f = 231.6 / 854.4 ≈ 0.27**. More than a quarter of all the FLOPs in GPT-2 small are in that one matmul, because V = 50,257 is so much larger than C = 768.
- The step time becomes t_new = (1 − f)·t_old + f·t_old / s, where s is how much faster the lm_head itself gets.
- Working backwards from Karpathy's A100 numbers (96 ms → 93 ms at this rung): 93/96 = 1 − 0.27·(1 − 1/s), which gives 1 − 1/s ≈ 0.115 and **s ≈ 1.13**. So in the video the lm_head matmul gets about 13% faster, and the whole step gets about 3% faster.
- Prediction for the T4: **R5 is about 3% faster than R4** if the lm_head speeds up by a similar factor. The micro-benchmark (D4-c) measures s directly, so you can check both numbers. Treating f as a time share is only approximate, because the lm_head runs at a different efficiency than the rest of the step.
- Note: at R5 the `mflops_tok` column uses V = 50,304, so MFU counts the 47 padded rows as useful work. That inflates MFU by about 0.03%, which is negligible.

*Measured (T4, Dec 14, D4-b and D4-c):* R4 = **281.7 ms**, R5 = **266.1 ms**, so the step is **5.5% faster** (15.6 ms saved), almost twice the 3% prediction. The micro-benchmark gives **s = 80.2 / 51.9 = 1.55** for the lm_head alone (50257 → 50304), which is much bigger than the 1.13 inferred from the video, so the T4's cuBLAS is hit harder by the misaligned shape than the A100's.
Plugging the measured s into the Amdahl formula predicts 1 − 0.27 × (1 − 1/1.55) = 0.905, which is a 9.5% faster step, so the real gain (5.5%) is only a bit more than half of what the micro-benchmark promises. Put in milliseconds: the micro-benchmark saves 28.3 ms per lm_head forward plus backward, but the full step only saves 15.6 ms. My best guess for the gap (not verified): Inductor has a shape-padding pass (`torch._inductor.config.shape_padding`) that can already pad badly aligned matmuls inside the compiled graph, so R4 was probably not paying the full misalignment cost; it was paying for extra pad and slice copies instead, and R5 removes those. You could test this by running R4 again with that option turned off, but it is not needed for Week 1.

## Day 4 theory notes: understanding checks
*(Written by Claude on Dec 14 at Mate's request, so these are **not closed book**. Cover each answer, try it yourself first, then compare. The online-softmax code in `01_perf/online_softmax.py` was also written by Claude; rewrite it yourself from check 1 when you revise.)*

**1. Derive the online-softmax update.**
Take one row of scores x, split into two blocks x⁽¹⁾ and x⁽²⁾, with value rows v. After block 1 you hold three numbers (per query row):
- m₁ = max of x⁽¹⁾,
- ℓ₁ = Σ over block 1 of exp(xᵢ − m₁),
- o₁ = Σ over block 1 of exp(xᵢ − m₁)·vᵢ.

When block 2 arrives, the new maximum is m = max(m₁, max of x⁽²⁾). Everything accumulated so far was computed relative to m₁, and it has to be re-expressed relative to m. Since exp(xᵢ − m) = exp(xᵢ − m₁)·exp(m₁ − m), every old term only needs to be multiplied by the single correction factor α = exp(m₁ − m):
- ℓ = α·ℓ₁ + Σ over block 2 of exp(xᵢ − m),
- o = α·o₁ + Σ over block 2 of exp(xᵢ − m)·vᵢ.

The factor α is at most 1 (because m ≥ m₁), so nothing overflows, and when block 2 doesn't contain a new maximum, α = 1 and nothing changes. Repeating this for every block gives, after the last block, ℓ = Σᵢ exp(xᵢ − m) and o = Σᵢ exp(xᵢ − m)·vᵢ over all keys, where m is the global maximum. Then

o / ℓ = Σᵢ exp(xᵢ − m)·vᵢ / Σⱼ exp(xⱼ − m) = Σᵢ [exp(xᵢ) / Σⱼ exp(xⱼ)]·vᵢ = Σᵢ softmax(x)ᵢ·vᵢ,

because the common factor exp(−m) cancels between numerator and denominator. That is exactly the softmax-weighted sum of the value rows, so the blockwise computation is exact, not an approximation. The code in `01_perf/online_softmax.py` implements exactly these three lines and matches `torch.softmax(...) @ v` to about 2e-7 for any block size.

**2. Why is FlashAttention faster even though it does more FLOPs?**
Setup: one head, T = 1024, head dimension d = 64, fp16 (2 bytes per element).
- One (T, T) matrix is 1024 × 1024 × 2 bytes = 2.1 MB. Naive attention writes the scores S, reads S and writes the masked scores, reads those and writes the probabilities P, and finally reads P for P @ V. That is about 6 passes over a (T, T) matrix, or roughly 12.6 MB, plus 0.5 MB for reading Q, K, V and writing O (four (T, d) matrices of 131 KB each). In total, about **13 MB of HBM traffic**.
- FlashAttention only has to read Q, K and V and write O, which is about 0.5 MB, plus some re-reading of blocks (about 1–2 MB in total, see check 3). That is roughly **10 times fewer bytes**.
- The FLOPs are the same for both in the forward pass: Q @ Kᵀ and P @ V are each 2·T²·d, so 4 × 1024² × 64 ≈ 268 MFLOPs. FlashAttention adds a little extra work for the rescaling, and in the backward pass it recomputes S, which costs another 2·T²·d FLOPs.
- On the T4 (65 TFLOP/s fp16, 320 GB/s), the naive version needs about 13 MB / 320 GB/s ≈ **41 µs to move its bytes** but only about 268 MFLOP / 65 TFLOP/s ≈ **4 µs of math**, so it is memory-bound by a factor of about ten. FlashAttention needs about 5 µs for its bytes and about 4–5 µs for its (slightly larger) math, so it becomes roughly balanced, and the whole thing is several times faster.
- The general lesson is the roofline from Day 2: when an operation is memory-bound, adding FLOPs is cheap and removing bytes is what speeds it up. Recomputing S in the backward pass trades about 2 µs of math for about 8 MB of avoided HBM traffic.

**3. FlashAttention's HBM accesses are Θ(N²d²/M). Explain each term, and why a bigger SRAM helps.**
In the paper's notation, N is the sequence length (our T), d is the head dimension and M is the size of on-chip SRAM, counted in elements.
- In Algorithm 1, the key/value block size is B_c = ⌈M / (4d)⌉: four blocks of shape (B_c, d) must fit in SRAM at the same time.
- The outer loop runs over the key/value blocks, so it runs T_c = ⌈N / B_c⌉ times.
- In each outer iteration, the K and V block is loaded once, and then the inner loop walks over all of Q, reading every Q block and every partial output O block (with its ℓ and m) and writing O back. That is Θ(N·d) HBM traffic per outer iteration.
- Multiplying: Θ(T_c · N·d) = Θ((N / B_c)·N·d) = Θ(N·N·d·4d / M) = **Θ(N²d²/M)**. The d² comes from d appearing once in the size of each row moved and once in how small the blocks have to be; the 1/M says that a bigger SRAM allows bigger blocks, which means fewer outer passes and therefore fewer re-reads of Q and O.
- Plugging in N = 1024, d = 64 and M ≈ 100 KB ÷ 2 bytes ≈ 51,200 elements: B_c = 51,200 / 256 = 200, so T_c = ⌈1024 / 200⌉ = 6 outer passes. Each pass reads Q and O and writes O, about 3 × 1024 × 64 ≈ 197,000 elements, so in total about **1.2 million element accesses**.
- Standard attention is Θ(N·d + N²) in the paper's counting, about 1.1 million elements at this size, but in practice it touches the N² matrix about 6 times (check 2), so it is closer to **6.5 million element accesses**. At this size FlashAttention does about 5 times fewer accesses with the constants included, and asymptotically the ratio is d²/M ≈ 4096 / 51,200 ≈ 0.08, i.e. about 12 times fewer.
- Why bigger SRAM matters in practice: a T4 SM has 64 KB of shared memory, an A100 up to 164 KB and an H100 up to 228 KB, so newer GPUs get bigger tiles and fewer passes. (FlashAttention-2 also swaps the loops, putting Q on the outside, so each O block stays in SRAM until it is finished. That removes the repeated reads and writes of O. This comes back in Week 2.)

**4. Why does the T4 get the memory-efficient kernel and not flash?**
PyTorch's flash backend is built from the FlashAttention-2 kernels, which are compiled only for compute capability 8.0 and newer (A100, RTX 30xx and later). Those kernels rely on Ampere features: the newer tensor-core instructions for fp16/bf16, asynchronous copies from global memory into shared memory (`cp.async`, which lets loading the next tile overlap with computing on the current one), and more shared memory per SM. The T4 is a Turing GPU with compute capability 7.5, so it has none of the asynchronous-copy hardware and only 64 KB of shared memory per SM. When flash is unavailable, `F.scaled_dot_product_attention` falls back to the **memory-efficient** backend, which comes from xFormers and is built on CUTLASS. It uses the same idea (tiles plus online softmax, never storing the T×T matrix) and supports much older GPUs, but it is not as fast as FlashAttention-2.
*Verify (D4-d, `sdpa_backend_check.py`, T4 sm 7.5, Dec 14):* FLASH_ATTENTION **FAILED** with "No available kernel", and the warning gives the reason directly: "Flash attention only supports gpu architectures in the range [sm80, sm121]. Attempting to run on a sm 7.5 gpu." EFFICIENT_ATTENTION **OK**, MATH **OK**. The default call launched **`fmha_cutlassF_f16_aligned_64x64_rf_sm75`**, which confirms the prediction. Reading the name piece by piece: `fmha` means fused multi-head attention (scores, softmax and the multiply by V all inside one kernel), `cutlass` means it is the xFormers memory-efficient kernel built on NVIDIA's CUTLASS library, `F` means forward pass, `f16` is the data type, `aligned` means it picked the fast path that needs 16-byte-aligned inputs (the same alignment idea as check 5, with head size 64), `64x64` is the tile size (64 query rows by 64 key columns per block, the B_r and B_c of the FlashAttention paper), `rf` means the output accumulator stays in registers, and `sm75` means it was compiled for Turing. The second kernel in the list, `FillFunctor<long>`, is a tiny fill of an integer tensor that runs alongside the attention call; it is not part of the attention math. The warnings also show a fourth backend, cuDNN attention, which PyTorch tries too; it was not used here.

**5. Why 50304 and not 50260? Tile versus wave quantization.**
Each number written as a power of 2 times an odd number:
- 50257 = 2⁰ × 50257 (odd; it factors as 29 × 1733),
- 50260 = 2² × 12565,
- 50264 = 2³ × 6283,
- 50304 = 2⁷ × 393.

*Tile quantization* (the work inside one output tile that is wasted at the edge of the matrix): with 128-wide tiles along V, every one of these values needs ⌈V / 128⌉ = **393 tiles**. Only the last tile differs: it is 81/128 = 63% full for 50257, 84/128 = 66% for 50260, 88/128 = 69% for 50264 and 100% for 50304. So padding saves at most part of one tile out of 393, about 0.1% of the work. Tile quantization alone cannot explain a noticeable speedup.

*Wave quantization* (SMs left idle in the last round of tiles): the lm_head output is (B·T, V) = (4096, V). With 128 × 128 output tiles that is 32 × 393 = 12,576 tiles. The T4 has 40 SMs, so with one tile per SM at a time that is ⌈12,576 / 40⌉ = 315 waves, and the last wave keeps only 16 of the 40 SMs busy. This is the same for all four values of V, because they all have 393 tiles, so padding V does **not** fix wave quantization here, and with 315 waves one partial wave only costs about 0.2% anyway. (Real kernels can run more than one tile per SM, which changes these numbers but not the conclusion.)

*So what does padding fix?* **Alignment.** With fp16, a row of the (4096, V) logits matrix is V × 2 bytes long. For V = 50257 that is 100,514 bytes, which is not a multiple of 16, so the rows don't start on 16-byte boundaries. Tensor-core kernels want every dimension and leading stride to be a multiple of 8 fp16 elements (16 bytes) so they can use full-width vector loads and stores; NVIDIA's matmul guide recommends multiples of 8 for fp16. When that isn't true, cuBLAS has to pick a slower, more general kernel. 50260 is only a multiple of 4 (8 bytes), so it still isn't enough. 50264 is the smallest value above 50257 that restores 16-byte alignment, and 50304 = 128 × 393 also makes V an exact multiple of the common tile widths (64 and 128), so no tile ever needs bounds checks. "Nice" powers of two cover every alignment a kernel might want.
*Prediction for D4-c:* 50257 and 50260 are the slow ones, and 50264 is about as fast as 50304. If that holds, the win is alignment and kernel selection, not tile count.
*Verify (D4-c, T4 fp16, M = 4096, C = 768, forward + backward):* 50257: **80.2 ms** (11.8 TFLOP/s), 50260: **64.6 ms** (14.7 TFLOP/s), 50264: **53.8 ms** (17.6 TFLOP/s), 50304: **51.9 ms** (18.3 TFLOP/s).
The prediction mostly holds. 50257 is the slowest by far, 50264 is within 3.6% of 50304, and the amount of extra work is the same 393 tiles for all four, so the differences come from alignment and kernel choice, not from tile or wave counts. The new detail is that 50260 sits in the middle (24% slower than 50304, but 19% faster than 50257): a row length that is a multiple of 4 elements (8 bytes) lets cuBLAS use a better kernel than odd V does, but it still needs a multiple of 8 elements (16 bytes) to get the fast one. So speed goes up step by step with alignment: 2 bytes, then 8 bytes, then 16 bytes, and then a small extra gain at 50304 where V is also an exact multiple of the 128-wide tile.

**6.** See checkpoint 3b below.

## 3b. Why vocab 50304 beats 50257 (2 sentences)
*(Written by Claude on Dec 14, so this is **not closed book**. Re-explain it from memory on Day 6.)*

50257 is odd, so the lm_head's vocabulary dimension, and the row length of its (B·T, V) logits in fp16, is not a multiple of 8 elements (16 bytes); tensor-core matmul kernels then can't use their aligned, full-width loads and stores, cuBLAS falls back to a slower general kernel, and the last 128-wide tile is only partly used. Padding to 50304 = 128 × 393 adds just 0.09% more FLOPs (47 extra rows that are never a target, whose logits the model quickly learns to push down), but makes the biggest matmul in GPT-2 small, about 27% of all its FLOPs, alignment- and tile-friendly, so the whole step gets a few percent faster.

*Verify (Day 4, T4):* lm_head micro-bench 50257: 80.2 ms vs 50304: 51.9 ms (s = 1.55); R4 → R5: 281.7 ms → 266.1 ms (5.5% faster, prediction ≈ 3%). The gain is bigger than predicted because the T4 punishes the misaligned shape more than the A100 in the video did, and smaller than Amdahl with s = 1.55 would give (9.5%), probably because Inductor already pads part of the misalignment away at R4 (a guess). 50304 = 2⁷ × 393, 50257 = 29 × 1733 (odd).

## Day 5 predictions (R6 fused AdamW)
*(Mate's own answers, written Dec 14. The "Correction and completion" part underneath was written by Claude on Mate's request, so that part is **not closed book**.)*

**Mate's answers**
- min time = 28 × 124 × 10⁶ / (320 × 10⁹) s = 0.01085 s = **10.85 ms**
- AdamW (`multi_tensor_apply_kernel`) takes **~46 ms/step** in both runs (from the Day 3 traces).

**Correction and completion (Claude)**
Both numbers are right. The arithmetic is correct: AdamW reads the weight, gradient, m and v (16 bytes per parameter, all fp32) and writes back the weight, m and v (12 bytes), so it moves 28 bytes × 124 M ≈ 3.48 GB per step, and 3.48 GB / 320 GB/s = 10.9 ms. (With V = 50,304 there are 124.48 M parameters instead of 124.44 M, which changes nothing.) Write the formula with brackets, as 28 × 124·10⁶ / (320·10⁹), because without them it reads as "divide by 320, then multiply by 10⁹". Three things were missing, so they are added here.

*1. A realistic floor, not just the ideal one.* The T4 never reaches its 320 GB/s spec. On Day 2 the GELU benchmark got 242 GB/s, which is about 75% of peak. At that rate the same 3.48 GB takes **about 14.4 ms**, so a perfect single-pass AdamW on this GPU would take roughly 11–15 ms.

*2. Why the current AdamW takes 46 ms, about 4 times the floor.* The default CUDA AdamW is the `foreach` version. It groups the tensors so there are few kernel launches, but it still runs the update as a chain of separate operations, and every operation reads its inputs from HBM and writes its output back. In PyTorch's `_multi_tensor_adam`, one step is roughly this sequence (bytes per parameter in brackets, all fp32):
- weight decay `p *= 1 − lr·λ` (read p, write p: 8 B). It runs because the plain `AdamW` uses weight_decay = 0.01 on every parameter until Day 5 adds the groups.
- `m = lerp(m, g, 1 − β₁)` (read m and g, write m: 12 B)
- `v *= β₂`, then `v += (1 − β₂)·g·g` (8 B + 12 B = 20 B)
- `denom = sqrt(v)` into a new temporary tensor (8 B), then `denom /= sqrt(bias correction 2)` (8 B), then `denom += ε` (8 B)
- `p += −step_size · m / denom` (read p, m and denom, write p: 16 B)

That adds up to about **80 bytes per parameter**, almost three times the 28 of a single pass. On top of that, the fp16 rungs have GradScaler's unscale, which is also a `multi_tensor_apply_kernel` and reads and writes every gradient once more (8 B). So the total is about 88 B × 124 M ≈ 10.9 GB per step, and 10.9 GB / 242 GB/s ≈ **45 ms**. That matches the 46 ms in the traces almost exactly, so the optimizer is limited by memory traffic, and the problem is how many passes it makes, not how fast each pass runs.

*3. The R6 prediction itself.* `fused=True` does the whole update for each parameter in one kernel: it loads p, g, m and v into registers once, does all the math there and writes p, m and v back once, which is the 28-byte case. With GradScaler, the fused optimizer also takes the scale factor as an argument and does the unscaling inside the same kernel, so the separate unscale pass mostly disappears (a quick inf/NaN check over the gradients probably remains, which is about 4 B per parameter). That puts the fused step at about 28–36 B per parameter, or roughly **14–19 ms** at 242 GB/s. The saving is therefore about 46 − 16 ≈ **30 ms per step**, so the prediction is that **R6 ≈ 266 − 30 ≈ 236 ms, which is about 11% faster than R5** (a reasonable range is 230–245 ms). Two caveats: compare R5 and R6 from the same dress-rehearsal run, because Colab T4s drift by over 10% between sessions (see Day 4), and the saving won't be the full 30 ms if part of the old optimizer time was overlapping with something else, which the Day 3 traces suggest it wasn't (GPU idle was only about 1%).

*Update after the Day 5 build (Claude).* The harness now clips gradients at every rung, and with GradScaler that means calling `scaler.unscale_()` before clipping, so the separate unscale pass stays even with `fused=True`. Clipping itself adds one more read of all gradients (to compute the norm) and one read and write (to scale them), which is the same at R5 and R6. So the comparison is foreach's ~80 B per parameter against fused's 28 B: about 52 B × 124 M ≈ 6.5 GB less traffic, or **about 27 ms** at 242 GB/s. The prediction becomes R6 ≈ R5 − 27 ms, measured in the same dress-rehearsal run (R5 itself will be a few ms slower than Day 4's 266 ms because of the clipping).

*Sanity check against Day 1 (Mac).* On the Mac the same 80 B per parameter of `foreach` traffic is about 10 GB per step, which at a realistic ~90–100 GB/s is around 100 ms. That is almost the whole fixed cost a ≈ 105 ms from the Day 1 fit, so the optimizer is not just a plausible share of a, it is probably most of it. (The Day 1 note above estimated only ~29 ms because it assumed a single 28-byte pass; this is a guess and was not measured on the Mac.)

*Measured (T4, Dec 14, dress rehearsal, one session):* R5 = **264.4 ms**, R6 = **242.8 ms**, and R5 again straight after R6 = **268.4 ms**. Against the average of the two R5 runs (266.4 ms), fused AdamW saved **23.6 ms per step, about 9%** (21.6 ms against the first R5, 25.6 ms against the second). The prediction was about 27 ms, so the measurement is about 87% of it. The byte-counting model of the optimizer works.

Where the remaining 13% probably went (a guess, R6 was not traced): the fused kernel is not a perfect 28-byte pass. It also reads the step counter, the grad scale and the found-inf flag, and it reaches a little less than the 242 GB/s that a simple GELU kernel gets, because it does more arithmetic per byte. A fused step at, say, 210 GB/s instead of 242 GB/s would account for the gap.

*What the traces say about the optimizer region (R2 eager and R3 compiled, both at foreach AdamW).* The GPU-side `optimizer` region takes **51.9 ms per step in 32 kernels**, the same in both traces, because torch.compile doesn't touch `optimizer.step()`. All 32 are `multi_tensor_apply_kernel` launches (foreach ops, two parameter groups) plus a few tiny cleanup kernels. A pass that reads one fp32 value per parameter and writes one costs about 4.2 ms here, so 51.9 ms is about 12 such passes, or about 100 bytes per parameter. That matches the count: about 80 B for foreach AdamW, 8 B for GradScaler's unscale, and about 12 B for clipping (the `LpNormFunctor` kernel that computes the global norm takes 1.8 ms, and the multiply that scales the gradients takes 4.3 ms). On Day 3, before clipping existed, the same kernels took about 46 ms, and the difference of about 6 ms is the clipping.

*Sanity checks from the logs.* The decay split prints 50 decay tensors with 124,318,464 parameters and 98 no-decay tensors with 121,344 parameters, which adds up to 124,439,808, exactly GPT-2 small. No run printed `norm inf`. GradScaler's starting scale of 65,536 never overflowed in 30 steps, so no step was skipped. The step-0 loss (10.93) and step-0 norm (31.12 at vocab 50257, 30.43 at 50304) are the same across every rung to 4 or 5 digits, and R5 and R6 still agree to 5 digits at step 2, so every rung starts from the same function. The small loss differences by step 29 (6.49 to 6.54) come from the order of floating-point operations, which differs between fp32 and fp16, eager and compiled, and foreach and fused, and the differences grow over the steps.

## Day 6 predictions (A100 SXM 80 GB, B=16, T=1024)
*(Written by Claude on Dec 15 at Mate's request, so this is **not closed book**. Re-derive one rung yourself before the run, and compare everything after it.)*

**Step 1: the ideal time per rung.** One step is B·T = 16 × 1024 = 16,384 tokens, and each token costs 854.4 MFLOPs (your Day 1 formula at T = 1024), so one step is 854.4·10⁶ × 16,384 ≈ **14.0 TFLOP**. Dividing by each rung's peak gives the time at 100% of peak: **718 ms** for R0 (fp32 on the normal CUDA cores, 19.5 TFLOP/s), **89.7 ms** for R1 (TF32 tensor cores, 156 TFLOP/s) and **44.9 ms** for R2 and above (bf16 tensor cores, 312 TFLOP/s).

**Step 2: a model of where the time goes.** A single MFU guess per rung hides the main lesson, so the step is split into three parts, each estimated separately:
- **M, the matmuls**, which are compute-bound: 14.0 TFLOP divided by the throughput cuBLAS actually reaches. Assumed: 80% of peak for fp32 (SGEMM is very mature), 60% for TF32 and bf16 (GPT-2's 768-wide matrices are too small to reach the large-matrix numbers). So M = **897 ms** for fp32, **150 ms** for TF32 and **75 ms** for bf16.
- **O, everything else in forward and backward** (layernorm, GELU, softmax, residual adds, dtype casts): memory-bound, so O = bytes moved ÷ bandwidth. The bytes come from the T4. On the T4 at R0, the matmuls take about 3.5 TFLOP / 4.34 TFLOP/s ≈ 806 ms (4.34 is what your roofline bench measured for fp32), the optimizer about 47 ms, so the rest is 1,199 − 806 − 47 ≈ 346 ms, which at 242 GB/s is about **84 GB per step at B = 4 in fp32**. The R2 trace gives the autocast number directly: 288 − 52 = 236 ms of non-matmul work, or about **57 GB** (autocast moves 1.46× fewer bytes, not 2×, because softmax and layernorm stay in fp32 and autocast adds cast kernels). B = 16 moves 4 times as many bytes, and the A100 is assumed to reach about 1.5 TB/s on these kernels (75% of 2.0 TB/s). That gives O = 335 GB / 1.5 TB/s ≈ **223 ms** in fp32 and 229 GB / 1.5 TB/s ≈ **153 ms** under autocast.
- **P, the optimizer plus clipping**: on the A100 there is no GradScaler (bf16 has the range of fp32), so foreach AdamW is about 80 B per parameter plus 12 B for clipping = 92 B × 124 M ≈ 11.4 GB → **7.6 ms**. Fused AdamW is 28 + 12 = 40 B per parameter ≈ 5.0 GB → **3.3 ms**.

**Step 3: each rung.**
| Rung | ideal ms | model (M + O + P) | predicted ms | tok/s | MFU vs 312 TF | vs R0 | reason |
|---|---|---|---|---|---|---|---|
| R0 fp32 | 718 | 897 + 223 + 8 | **≈ 1,130** | 14.5k | 4.0% | 1.0× | fp32 SIMT matmuls dominate (80% of the step) |
| R1 TF32 | 89.7 | 150 + 223 + 8 | **≈ 380** | 43k | 11.8% | 3.0× | matmuls 6× faster, but O is untouched, so only 3× overall (Amdahl) |
| R2 bf16 | 44.9 | 75 + 153 + 8 | **≈ 235** | 70k | 19.1% | 4.8× | matmuls 2× faster again; O shrinks 1.46×; now O is 65% of the step |
| R3 compile | 44.9 | 75 + 64 + 8 | **≈ 146** | 112k | 30.7% | 7.7× | fusion cut O by 2.4× on the T4 (236 → 99 ms), same factor here |
| R4 SDPA (flash) | 44.9 | R3 − 26 | **≈ 120** | 136k | 37.3% | 9.4× | no (16, 12, 1024, 1024) tensors: each is 403 MB in bf16, about 8 passes per layer × 12 layers ≈ 39 GB less traffic ≈ 26 ms |
| R5 vocab 50304 | 44.9 | R4 − 2 | **≈ 118** | 139k | 38.0% | 9.6× | the lm_head is 27% of M ≈ 20 ms; with the video's s ≈ 1.13 (the A100 is punished less than the T4's 1.55) it saves ≈ 2.3 ms |
| R6 fused AdamW | 44.9 | R5 − 4 | **≈ 114** | 144k | 39.4% | 9.9× | 11.4 → 5.0 GB of optimizer traffic saves ≈ 4.3 ms |

Using the T4 ratios directly, as the plan suggested, gives R3 ≈ 159 ms (235 / 1.48), R4 ≈ 124 ms (146 / 1.17) and R6 ≈ 108 ms (118 / 1.09). The model differs in two places, with reasons. R3 is lower than 159 because the non-matmul part O is a bigger share of the A100 step (65% at R2, against about 50% on the T4), so fusing it pays off more. R6 is higher than 108 because the optimizer is a much smaller share of the A100 step (8 ms of 118, about 7%, against 52 of 264, about 20%, on the T4), and there's no GradScaler unscale pass to remove.

**The big picture.** The whole ladder should give about **10×** on the A100, against 4.9× on the T4. The difference is mostly the precision step: the A100's bf16 tensor cores are 16× its fp32 cores (312 vs 19.5), while the T4's fp16 tensor cores are only 8× (65 vs 8.1).

**Cross-check against the video (Karpathy, A100 SXM 80 GB, same B and T, older torch, roughly):** fp32 ~1,000 ms, TF32 ~333, bf16 ~300, compile ~130, flash ~96, vocab ~93, fused AdamW ~90. The model agrees within about 15% everywhere except **R2 (235 predicted vs ~300)**. If R2 lands near 300 ms, then the 1.46× byte reduction from autocast, measured on the T4, doesn't carry over. The likely reason is that at B = 16 the fp32 softmax over the (16, 12, 1024, 1024) scores and the casts around it are a bigger share of the traffic. The later rungs (R4 to R6) are predicted 20–25% slower than the video. That's the other number to explain after the run: either flash attention removes more than 26 ms, or the matmuls reach more than 60% of peak.

*Measured (A100 SXM4 80 GB, RunPod, torch 2.8.0, Dec 15, one session; R5 drift check 88.9 vs 88.7 ms, so the session was stable):*

| Rung | predicted ms | measured ms | error | Karpathy (video) |
|---|---|---|---|---|
| R0 fp32 | 1,130 | **1,002** | −11% | ~1,000 |
| R1 TF32 | 380 | **336** | −12% | ~333 |
| R2 bf16 | 235 | **293** | **+25%** | ~300 |
| R3 compile | 146 | **126** | −14% | ~130 |
| R4 flash | 120 | **91.6** | **−24%** | ~96 |
| R5 vocab 50304 | 118 | **88.7** | −25% (but the step itself: −2.9 ms vs −2.3 predicted) | ~93 |
| R6 fused AdamW | 114 | **85.0** | −25% (but the step itself: −3.7 ms vs −4.3 predicted) | ~90 |

What the traces (`a100_r2_eager.json`, `a100_r3_compiled.json`) say about the two big misses:

**R2 was slower than predicted (293 vs 235 ms) for two reasons, and the trace shows both.** First, the matmuls took 106 ms, not 75. Of that, 48.6 ms is just the three lm_head matmuls (forward, and the two in backward), which cuBLAS ran on `cutlass_75_tensorop_bf16_s1688gemm_bf16_256x128_*_align1`. That is a Turing-generation fallback kernel with alignment 1, picked because V = 50,257 is odd, so the rows aren't 16-byte aligned. It is the Day 4 alignment lesson again, but much bigger on the A100. Second, the non-matmul part was 168 ms, not 153. Autocast keeps softmax in fp32, so each layer writes and reads fp32 (16, 12, 1024, 1024) tensors of 805 MB, and it adds 54 ms per step of pure dtype-conversion copies (`direct_copy_kernel` and `bfloat16_copy_kernel`, about 320 launches per step). The 1.46× byte saving measured on the T4 was too optimistic at B = 16.

**R3 to R6 were faster than predicted because compile did more on the A100 than on the T4.** Compile cut the non-matmul time from 168 to 43 ms (3.9×, against 2.4× on the T4), because the copies and the fp32 softmax that hurt R2 are exactly what fusion removes. It also cut the matmul time from 106 to 73 ms: in the compiled trace the lm_head runs on Ampere `s16816gemm` kernels, because Inductor's shape-padding pass pads V to an aligned size inside the graph. That is the Day 4 guess, now confirmed. Two more confirmations come from peak memory:
- R3 → R4 dropped **9.67 GB**, which is exactly 24 bf16 tensors of (16, 12, 1024, 1024) at 403 MB each. That's two per layer, the same count as the T4's 2.42 GB at B = 4. Flash attention never stores them.
- R4 → R5 dropped **1.62 GB**, which is one bf16 copy of padded logits (16,384 × 50,304 × 2 bytes = 1.65 GB). At R4, Inductor was padding the lm_head every step with an extra copy, and R5 makes that unnecessary. That's why R5 only gains 3% here. (On the T4, R5 freed no memory, so Inductor probably did not pad there, and the gap noted on Day 4 is still open.)

**R5 and R6 were predicted well as differences.** R5 saved 2.9 ms (predicted 2.3) and R6 saved 3.7–3.9 ms (predicted 4.3). The foreach optimizer kernels take 7.37 ms per step in the traces against the predicted 7.6 ms, so the bytes-per-parameter model of the optimizer works on both GPUs. Their absolute times are 25% off only because they inherit R4's lower starting point.

**R0 and R1 (−11%):** the A100's memory-bound kernels ran faster than the assumed 1.5 TB/s, or SGEMM beat 80% of peak, or both. There is no R0 trace, so the two can't be separated.

## 4. Open question: 2,217 tok/s at B=8 vs 812 tok/s at B=4 (MPS)
*(Written up with Claude on Dec 9 after the sweep, so this one is **not closed book**. Re-explain it from memory in 3 sentences on Day 6.)*

**Step 1: ms/step.** B=4: 1024 / 812 = **1,261 ms**. B=8: 2048 / 2217 = **924 ms**.
The bigger batch took *less* time per step. Batching efficiency can only make a bigger batch *cheaper per token*, never faster per step (t = a + b·B grows with B). So this rules out every "batch size" explanation. The two runs differed in something other than B.

**Step 2: what differed between the two runs** (commands in `00_bridge/README.md`):
- B=8: `--init scratch --overfit` (one cached batch, no eval, 200 steps)
- B=4: `--init gpt2` fine-tune (HF load, real data, eval every 100 steps, 300 steps, lr 1e-4)
- **They were run at the same time** (two training processes sharing one GPU and 120 GB/s of unified memory bandwidth).
- Bridge tok/s was a *mean* over steps 10+, not a median, so it's sensitive to slow stretches.

**Step 3: hypothesis.** The B=4 number is the anomaly. It was measured while another training job was competing for the same GPU, so it isn't a property of B=4. Prediction: B=4 run alone should land near the sweep line, ~2,100 tok/s.

**Verify: the sweep** (`results/mps_batch_sweep.csv`, B = 1→8 then 8→1, T=256, R0):

| B | ms/step (up / down) | tok/s | fit a + b·B |
|---|---|---|---|
| 1 | 199.5 / 200.5 | ~1,280 | 200 |
| 2 | 298.2 / 293.9 | ~1,730 | 295 |
| 4 | 477.4 / 487.6 | ~2,120 | 484 |
| 8 | 881.9 / 846.5 | ~2,370 | 864 |

- The up and down passes agree within ~4%, so there's no heat slowdown on runs this short.
- Least-squares fit: **t ≈ 105 ms + 95 ms · B** (residuals < 2%, so it's very linear).
- Today's B=4 alone = **2,078–2,145 tok/s** (2.6× the Bridge's 812), and today's B=8 ≈ 2,370 ≈ the Bridge's 2,217. ✅ The B=8 Bridge number was roughly honest, and the B=4 one wasn't.

**What a and b are, physically**
- **b ≈ 95 ms per sequence of 256 tokens** = the work that scales with B (activation matmuls, attention, elementwise ops). One sequence = 769.5 MFLOP/token × 256 = 197 GFLOP → 197 GFLOP / 95 ms ≈ **2.1 TFLOP/s ≈ 48% of the 4.3 TF peak**. That's the marginal efficiency: the best this eager fp32 MPS code does on the compute-bound part.
- **a ≈ 105 ms** = paid every step regardless of B:
  - AdamW: reads param, grad, m, v and writes param, m, v ≈ 28 B/param × 124M ≈ 3.5 GB → **~29 ms** at a perfect 120 GB/s (more in practice)
  - forward/backward weight reads + grad writes ≈ 3 × 4 B × 124M ≈ 1.5 GB → **~12 ms**
  - the rest (~60 ms): realistic bandwidth < peak, zero_grad, dense wte grad (V × C = 154 MB), plus kernel-launch/Python overhead for ~hundreds of small ops per step (brrr's **overhead** regime)
- **Throughput ceiling:** tok/s = B·T / (a + b·B) → T / b = 256 / 0.095 ≈ **2,700 tok/s** as B → ∞. B=8 is already at ~88% of it, so bigger batches on this Mac buy little. At small B the fixed `a` dominates (B=1: half the step is overhead).

**Status: verified (see Result below).** The sweep shows the 812 is off the B=4 line, and the re-run alone confirms the parallel-run cause. One loose end: if the two runs overlapped, the B=8 run should have been slowed too, yet it's only ~6% below today's. Either they only partly overlapped, or the run that overlapped with the B=4 fine-tune was the 6L scratch run (2000 steps, ~12 min). Minor: which runs overlapped wasn't pinned down; it doesn't change the conclusion.

**To close it:** re-run the slow command **alone**, laptop plugged in, nothing else running:
```bash
HF_HUB_DISABLE_XET=1 python 00_bridge/train_gpt2.py --init gpt2 --B 4 --T 256 --steps 100 --lr 1e-4 --out /tmp/ckpt_check
```
(`--steps 100 --out /tmp/...` so it doesn't overwrite the Bridge checkpoint.) Expect ~2,000 tok/s steady. Optional and stronger: run two `bench.py --B 4 --T 256` at once and watch both drop to roughly half.
Result (Dec 9): **~2,150 tok/s alone** (vs 812 in the Bridge) → on the sweep line (fit predicts 1024 / 0.484 s ≈ 2,115). ✅ **Closed:** the 812 came from two training jobs sharing one GPU and its memory bandwidth, not from B=4.
