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

## 3b. Why vocab 50304 beats 50257 (2 sentences)

*Verify (Day 4):* lm_head micro-bench 50257: … ms vs 50304: … ms; R4→R5: … → … ms. 50304 = …, 50257 = …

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
