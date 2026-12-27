# Week 3 notes: training memory, collectives, and parallelism

**How to fill this in.** Every place you write is marked ✏️. Nothing else needs writing. Answers can be fragments ("≈ 1.9 GiB, 16 B/param"). Hints are folded: open one if you're stuck for 5 minutes, and write "(hint)" next to that answer. After each run Claude fills the "measured" values; you write hit or miss and, for a miss, one line on why.

---

## Day 1: where training memory goes, part 1: the static bytes

Code: `mlsys/memcalc.py` (`count_params`, `static_memory`), `03_dist/mem_probe.py` (memory after every phase of two fp32 AdamW steps, plus a snapshot for https://pytorch.org/memory_viz), `tests/test_memcalc.py`.
Setup for every card: **GPT-2 small, `GPTConfig(vocab_size=50304)`, fp32 weights, fp32 AdamW, manual attention, B = 4, T = 1024, Colab T4.** 1 MiB = 2²⁰ bytes.

### Predictions (before running anything)

#### P1 · How many parameters does GPT-2 small have? ⏱ 10 min

**Question.** For `GPTConfig(vocab_size=50304)`, how many trainable parameters are there, in total and per part?

**Given.**
- C = 768, L = 12 blocks, block_size = 1024, V = 50,304.
- Every `nn.Linear` has a bias, except `lm_head`. `lm_head.weight` *is* `wte.weight` (tied), so it adds nothing.
- One block = `ln_1`, `attn.c_attn` (C → 3C), `attn.c_proj` (C → C), `ln_2`, `mlp.c_fc` (C → 4C), `mlp.c_proj` (4C → C).
- Each LayerNorm has a weight and a bias, each of size C. `ln_f` is one more LayerNorm after the last block.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | `wte`: V × C | 38,633,472 = 38.63M |
| b | `wpe`: block_size × C | 786,432 = 0.79M |
| c | one block: its two LayerNorms + its four Linears | 2C + 3C^2 + 3C + C^2 + C + 2C + 4C^2 + 4C + 4C^2 + C = 12C^2 + 13C = 7,087,872 = 7.09M |
| d | all 12 blocks | 85,054,464 = 85.05M |
| e | `ln_f` | 2C = 1,536 |
| f | total = a + b + d + e | 124,475,904 |

> ✏️ **Prediction (total):** 124.48M
>
> ✏️ **Biggest single part, and its share of the total:** wte: nearly 31%

<details><summary>Hint (open if stuck for 5 minutes)</summary>

A Linear from n_in to n_out has n_in·n_out weights + n_out biases. The total is a little under 125M.

</details>

**After running:** measured (`count_params` vs the real model) **124,475,904, all 11 tests pass** · ✏️ hit or miss: **hit**, exact (124,475,904).

---

#### P2 · Memory after each phase of the first two steps ⏱ 10 min

**Question.** What does `torch.cuda.memory_allocated()` report, in MiB, at these four moments?

| moment | when exactly |
|---|---|
| (1) init | after `model.to("cuda")` and creating the optimizer |
| (2) backward | after step 1's `loss.backward()` (activations are freed by then) |
| (3) step | right after step 1's `optimizer.step()`, before `zero_grad` |
| (4) zero_grad | after step 2's `optimizer.zero_grad(set_to_none=True)` |

**Given.**
- Your P1 total N. fp32 = 4 bytes.
- AdamW keeps two fp32 tensors per parameter (m and v). They are created *lazily*, inside the first `optimizer.step()`.
- The model also registers one **non-parameter buffer per attention layer**: a (1024, 1024) fp32 causal mask.
- `set_to_none=True` frees the gradient tensors (`.grad` becomes `None`).
- Ignore the two (4, 1024) int64 batches (64 KiB together).

**Work it out.**
| step | what to compute | ✏️ MiB |
|---|---|---|
| a | weights: N × 4 bytes | 474.21 MiB |
| b | buffers: 12 masks | 48 MiB |
| c | gradients: one fp32 copy of the weights | 474.21 MiB |
| d | AdamW state: m + v | N x (4 + 4) = 948.42 MiB |
| e | moment (1) = | a + b = 522.21 MiB |
| f | moment (2) = | a + b + c = 996.42 MiB |
| g | moment (3) = | a + b + c + d = 1944.84 MiB |
| h | moment (4) = | a + b + d = 1470.63 MiB |

> ✏️ **Prediction (moments 1 / 2 / 3 / 4, MiB):** 522.21, 996.42, 1944.84 and 1470.63 MiB respectively.
>
> ✏️ **Why moment 4 is bigger than moment 1, in one line:** Because of the AdamW state (lazy initialization / allocation).

<details><summary>Hint (open if stuck for 5 minutes)</summary>

Moment (3) is the only one with weights, grads *and* Adam state all alive at once. The buffers are easy to forget: 12 × 4 MiB.

</details>

**After running:** measured **526.7 / 1,812.9 / 2,771.5 / 2,287.7 MiB** as recorded. The last three include **786.0 MiB of step-1 logits that `mem_probe.py` kept alive by mistake** (`_, loss = model(x, y)`: the `_` variable holds the (4, 1024, 50304) fp32 logits until the next forward; the snapshot attributes exactly 786.0 MiB to `lm_head`). Without them: **526.7 / 1,026.9 / 1,985.5 / 1,501.7 MiB**. The rest of the gap (~30 MiB) is two cuBLAS workspaces (8.1 MiB each, one for the forward thread and one for autograd's backward thread, created at the first matmul) and ~13 MiB of allocator rounding (2,274.8 MiB requested vs 2,287.7 MiB in blocks at the end). Adam state measured 958.7 MiB in blocks for 949.7 requested · ✏️ hit or miss: **hit**, all four within 3%: +4.5 / +30.5 / +40.7 / +31.1 MiB over my numbers. About 2 MiB of that per weight-sized copy is my own arithmetic slip (474.21 instead of 474.84 MiB); the rest is the cuBLAS workspaces and rounding, which the calculator doesn't model.

---

#### P3 · Allocated vs reserved vs nvidia-smi ⏱ 5 min

**Question.** At the end of step 2, put these three in order from smallest to largest, and guess the size of each gap: `memory_allocated()`, `memory_reserved()`, and the device's used memory (what `nvidia-smi` shows).

**Given.**
- Allocated at the end of step 2 = your P2 moment (4).
- Each step peaks at several GB (activations + logits), and PyTorch's caching allocator **keeps freed blocks** for reuse instead of giving them back to the driver.
- The CUDA context (code, cuBLAS handles, the driver's own state) takes roughly 300–500 MiB on a T4, and only nvidia-smi sees it.

**Work it out.**
| step | what to compute | ✏️ MiB |
|---|---|---|
| a | allocated (P2 moment 4) | 1470.63 MiB |
| b | reserved ≈ ? (what did the peak leave behind in the cache?) | nearly the step's peak |
| c | nvidia-smi ≈ reserved + ? | CUDA context (roughly 300-500 MiB) |

> ✏️ **Prediction (smallest → largest, with rough gaps):** allocated, reserved (lot higher), nvidia-smi (roughly 300-500 MiB more than reserved).

<details><summary>Hint (open if stuck for 5 minutes)</summary>

Reserved never goes down on its own after a peak (only `torch.cuda.empty_cache()` gives memory back), so reserved at the end is close to the step's peak, rounded up to the allocator's blocks.

</details>

**After running:** measured allocated **2,287.7** (1,501.7 without the stale logits) · reserved **10,012.0** (step 2 peak was 9,292.0) · device used **10,150.9 MiB**, so the context was only **~139 MiB** · ✏️ hit or miss: **hit on the order** (allocated ≪ reserved < nvidia-smi). Reserved ended ~720 MiB above the step-2 peak (cached blocks the allocator couldn't reuse exactly); the context gap was smaller than the 300–500 MiB guess, most likely because CUDA loads kernel modules lazily.

---

### Measured (Colab T4, one session)
| quantity | predicted | measured |
|---|---|---|
| parameters (P1) | 124,475,904 | 124,475,904 (tests pass) |
| init / backward / step / zero_grad, MiB (P2) | 522.2 / 996.4 / 1,944.8 / 1,470.6 | 526.7 / 1,026.9 / 1,985.5 / 1,501.7 (without the 786.0 MiB of stale logits; raw: 526.7 / 1,812.9 / 2,771.5 / 2,287.7) |
| step 1 and step 2 peak allocated, MiB | — (Day 2 predicts this) | 8,323.7 and 9,292.0 (+968 = the Adam state that exists from step 2 on) |
| allocated / reserved / device used at the end, MiB (P3) | allocated ≪ reserved ≈ peak < nvidia-smi (+300–500) | 2,287.7 ≪ 10,012.0 < 10,150.9 (+139) |

### Questions (closed book first, then check)

#### Q1 · Where do the 16 bytes per parameter come from? · type: explain · ⏱ 5 min

**A complete answer covers:** (a) the four groups (weights, grads, Adam m, Adam v), each with its dtype and bytes; (b) the mixed-precision recipe (bf16 weights 2 + bf16 grads 2 + fp32 master 4 + Adam 4 + 4) and why the total stays about 16; (c) what that means for a 7B model, in GB, before any activation.

> ✏️ (a) fp32 AdamW, per parameter: weight 4 B (fp32) + gradient 4 B (fp32) + Adam m 4 B (fp32, first moment) + Adam v 4 B (fp32, second moment) = **16 B**. For GPT-2 small that is 124.5M × 16 B = 1,899 MiB, plus 48 MiB of causal-mask buffers = 1,947 MiB, which is what P2 measured (moment 3).
>
> (b) Mixed precision with bf16 weights and grads: 2 B (bf16 weight) + 2 B (bf16 grad) + 4 B (fp32 master copy) + 4 B (m) + 4 B (v) = **still 16 B**. The half-precision copies are cheap, but the optimizer must update an fp32 master copy (small updates vanish in bf16) and keep fp32 moments, so the 12 B of fp32 state stays. If gradients are also accumulated in fp32, it's 20 B. PyTorch autocast, which we use, keeps fp32 weights and grads and casts on the fly: 4 + 4 + 8 = 16 B, plus temporary half-precision weight copies during forward. Mixed precision saves activation memory and time, not static memory.
>
> (c) 7B × 16 B = **112 GB (≈ 104 GiB)** before a single activation: more than one 80 GB GPU, which is why ZeRO/FSDP exist.

**Check against:** Playbook, "Weights/grads/optimizer states memory"; your P2 table.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q2 · Allocated, reserved, nvidia-smi · type: explain · ⏱ 5 min

**A complete answer covers:** (a) what each of the three numbers counts; (b) why reserved stays high after the peak; (c) which one an out-of-memory error is really about.

> ✏️ (a) `memory_allocated()` = bytes in live tensors (rounded up to the allocator's block sizes). `memory_reserved()` = everything PyTorch's caching allocator holds from the driver: allocated + cached free blocks kept for reuse. nvidia-smi = all device memory the process uses: reserved + the CUDA context (kernel modules, cuBLAS/cuDNN handles, driver state), ~139 MiB here.
>
> (b) When forward/backward tensors are freed, the allocator keeps their blocks instead of calling cudaFree (slow, and it synchronizes the device), so the next step can reuse them. Reserved therefore stays near the highest peak so far (10,012 MiB after a 9,292 MiB peak) until `torch.cuda.empty_cache()`.
>
> (c) An OOM happens when the allocator needs a new block that no cached block fits and cudaMalloc fails, so it is about **reserved + context vs the card's capacity** (and fragmentation inside reserved), not about allocated. The error message prints both: "X allocated, Y reserved but unallocated".

**Check against:** PyTorch docs, *Understanding CUDA Memory Usage*; your P3 numbers.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q3 · Read your memory timeline · type: explain · ⏱ 10 min

Open `results/mem_snapshot.pickle` in https://pytorch.org/memory_viz ("Active Memory Timeline").

**A complete answer covers:** (a) where memory rises and why (forward, block by block); (b) where it falls and what appears instead (backward: activations out, gradients in); (c) why step 2 starts from a higher baseline than step 1; (d) where the peak is and roughly what it's made of.

> ✏️ (a) **Rise:** from the step's baseline (init ~527 MiB at step 1, ~2.3 GiB at step 2), memory climbs block by block during forward as each block's saved activations pile up (Day 2 counts exactly how much per block). At the end the LM head adds the (4, 1024, 50304) logits (786 MiB) and cross-entropy its log-softmax (another 786 MiB): forward ends at 6,752 MiB (step 1).
>
> (b) **Fall:** backward starts at the loss and walks the blocks in reverse. Each block's activations are freed once its backward is done, and its parameter gradients appear (474.8 MiB in total by the end). Memory falls in steps back down to baseline + grads (1,027 MiB at step 1, without the stale logits).
>
> (c) **Higher baseline at step 2:** the first `optimizer.step()` creates AdamW's m and v lazily (949.7 MiB), and they live for the rest of training. That's step 1 → step 2: 527 → ~1,502 MiB after zero_grad (+ the 786 MiB of stale logits in this run).
>
> (d) **Peak:** at the very start of backward, not the end of forward. All activations and the logits are still alive, and backward allocates 786 MiB buffers for the gradient of the logits / log-softmax (the snapshot's peak event is one of these, on autograd's thread). Step 1 peak 8,324 MiB = the 6,752 MiB at the end of forward + 1,572 MiB = exactly two more 786 MiB logits-sized gradient buffers. Step 2's peak is +968 MiB (the Adam state).

**Check against:** your snapshot; the timeline of one step in the HF blog *Visualize and understand GPU memory in PyTorch*.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

## Day 2: activation memory and recomputation (A) → collectives and the ring (B)

Code: `mlsys/memcalc.py` (`activation_memory`), `mlsys/gpt.py` (`GPTConfig.act_ckpt`: `"attn"` recomputes the attention core `_attn_core`, `"full"` recomputes whole blocks), `03_dist/ckpt_bench.py` (none / attn / full × manual / sdpa on the T4), `03_dist/ring_allreduce.py` (ring all-reduce from `isend` / `irecv`), `mlsys/dist.py`, `tests/test_act_ckpt.py`, `tests/test_ring.py`.
Setup for P1–P3: **GPT-2 small (vocab 50,304), fp32, AdamW, B = 4, T = 1024, Colab T4, no dropout.** 1 MiB = 2²⁰ bytes.

### Predictions (before running anything)

#### P1 · Activation bytes per block for your model ⏱ 15 min

**Question.** For one GPT-2 block at B = 4, T = 1024, fp32, manual attention, no dropout: how many MiB does autograd save for backward? And for all 12 blocks?

**Given.**
- C = 768, nh = 12, fp32 = 4 bytes. Write sizes in units of **B·T·C** (one (B, T, C) tensor = 12 MiB here) and **B·nh·T²** (one score-sized tensor = 192 MiB here).
- What each op's backward needs:

| op (in order)            | what its backward needs                                                                  | ✏️ new elements saved |
| ------------------------ | ---------------------------------------------------------------------------------------- | --------------------- |
| `ln_1(x)`                | its input x (+ two tiny per-row stats: ignore)                                           | BTC                   |
| `c_attn(·)`              | its input                                                                                | BTC                   |
| `q @ kᵀ`                 | q and k. They are views of the qkv output, so the **whole** qkv tensor stays alive       | 3BTC                  |
| `* scale`, `masked_fill` | `* scale`: nothing. `masked_fill`: the bool mask `mask == 0`, (T, T) bytes, tiny: ignore | 0                     |
| `softmax`                | its output                                                                               | B.nh.T²               |
| `att @ v`                | att (the softmax output, already counted) and v (already alive inside qkv)               | 0                     |
| `c_proj(y)`              | its input y (a new contiguous copy of the heads)                                         | BTC                   |
| `ln_2`, `c_fc`           | their inputs                                                                             | 2BTC                  |
| `gelu`                   | its input (the c_fc output, (B, T, 4C))                                                  | 4BTC                  |
| `mlp.c_proj`             | its input (the gelu output, (B, T, 4C))                                                  | 4BTC                  |

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | add up the column above: ? × B·T·C + ? × B·nh·T² | 16BTC + BnhT² |
| b | bytes per block (× 4 bytes), in MiB | 64BTC + 4BnhT² = 384 MiB |
| c | all 12 blocks, in MiB | 4608 MiB |
| d | Korthikanti's per-layer formula is s·b·h·(34 + 5·a·s/h) bytes for fp16 **with** dropout. His dropout terms are one a·s²·b mask (1 byte), the dropout output 2·a·s²·b, and two s·b·h masks (1 byte each). Drop them, double for fp32, and write it as s·b·h·(X + Y·a·s/h): X = ?, Y = ? Same as your a? | X = 64 and Y = 4, same as a |

> ✏️ **Prediction (one block / 12 blocks, MiB):** 384 MiB for one block, 4.6 GiB for all 12 blocks
>
> ✏️ **Which of the two kinds of terms is bigger at T = 1024, in one line:** Neither: they are exactly equal. Linear part 64·s·b·h = 16 × 12 MiB = 192 MiB; scores 4·a·s²·b = 192 MiB, because Y·a·s/h = 4 × 12 × 1024 / 768 = 64 = X. Below T = 1024 the linear part wins, above it the scores win (they grow as T², the rest as T).

<details><summary>Hint (open if stuck for 5 minutes)</summary>

The linear-in-T part comes to 16·B·T·C elements per block. Only one row is (T, T)-sized.

</details>

**After running:** measured **5,432.3 MiB** of saved activations with manual attention and no recomputation (`ckpt_bench.py`, step ≥ 2), vs **5,418 MiB** from `activation_memory` (12 × 384 for the blocks + 810 for the LM head): **+0.26%**, the per-row LayerNorm stats. · ✏️ hit or miss: **hit**: 384 MiB per block and 4,608 MiB for the blocks are confirmed to within 0.3%.

---

#### P2 · Peak memory and step time with full recomputation ⏱ 10 min

**Question.** With `act_ckpt="full"` (each block runs under `checkpoint`), what are the saved activations and the peak memory (MiB), and the step time (ms)? Compare with `act_ckpt="none"`.

**Given.**
- Day 1, measured on this T4 with manual attention and no checkpointing: step peak 8,324 MiB (step 1) and 9,292 MiB (step 2, Adam state alive). Both include the 786 MiB logits that `mem_probe.py` held during backward; `ckpt_bench.py` drops them, so its `"none"` row should peak ~786 MiB lower. Static memory before a step-2 forward = weights + buffers + Adam = 1,472.5 MiB.
- Your P1 per-block number.
- After the last block: `ln_f` keeps its input, `lm_head` keeps its input (each (B, T, C)), and cross-entropy keeps its log-softmax, which is the size of the logits, (B, T, V) fp32 = 786 MiB.
- Day 1 Q3: the peak is at the start of backward, where two more logits-sized gradient buffers (2 × 786 MiB) appear.
- Week 1 R0 step time on a T4 (fp32 eager, manual attention): ~1,200 ms. Forward ≈ 1/3 of forward + backward. The 12 blocks are about 70–75% of the forward FLOPs; the LM head is most of the rest.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | kept per block with full recomputation (only its input) × 12, in MiB | 12BTC = 144 MiB |
| b | the after-last-block part (ln_f + lm_head inputs + log-softmax), in MiB | 12 + 12 + 786 = 810 MiB |
| c | saved activations = a + b | 954 MiB |
| d | peak ≈ static (1,472.5) + grads that already exist + c + one block's activations while it is recomputed (P1) + the 2 × 786 MiB gradient buffers | 4382.5 MiB |
| e | extra time = one more forward of the 12 blocks only, in ms; step time | 1500 ms, extra = approx 300 ms |

> ✏️ **Prediction (saved MiB / peak MiB / ms per step):** saved : 954 MiB, peak : 4382.5 MiB, ms per step : 1500 ms.
>
> ✏️ **What is the biggest thing left in memory once the blocks are checkpointed, in one line:** **The LM head part: cross-entropy's log-softmax (786 MiB, saved for backward) and, at the start of backward, the two 786 MiB gradient buffers.** (The logits themselves are not saved by autograd; only the caller's reference keeps them alive.) The transformer blocks are no longer the dominant memory consumer.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

At the very start of backward no gradient exists yet, so step d's "grads that already exist" is about 0. Compare b with a: the LM head now dominates.

</details>

**After running:** measured saved **954.0 MiB** (exactly), peak **4,028.5 MiB**, **1,434.1 ms** per step (no recomputation: 1,144.8 ms, so **+289.3 ms**) · ✏️ hit or miss: **hit** on saved and on time (+289 vs ~300 ms). **Peak: 9% below the 4,382.5 upper bound**: 1,472.5 static + 954 saved + 2 × 786 gradient buffers = 3,998.5, plus ~30 MiB of cuBLAS workspaces and rounding = 4,028.5. So the 384 MiB block recompute is not alive at the same time as the two logits-sized buffers: those are freed in the LM-head backward, before the first block is recomputed.

---

#### P3 · Selective recomputation: which trade is better? ⏱ 5 min

**Question.** With `act_ckpt="attn"` (recompute only `q@kᵀ → softmax → @v`), how many MiB do you save compared with `"none"`, and how many ms do you pay? Which gives more MiB saved per ms of extra time, `"attn"` or `"full"`?

**Given.**
- Your P1 table: the softmax-output row is what `"attn"` stops saving (q, k, v are the core's inputs, so they stay).
- The attention core does 2 · 2 · B · nh · T² · d FLOPs (d = 64) plus a softmax pass over B·nh·T² elements. The T4 reaches ~4 TFLOP/s in fp32 matmuls and ~250 GB/s on elementwise passes.
- Your P2 numbers for `"full"`.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | MiB saved by `"attn"` (12 layers) | 2304 MiB |
| b | extra time for `"attn"`: 12 × (core matmuls + softmax pass), ms | 12(3.25 + 4.6) = 94.2 ms |
| c | MiB per ms for `"attn"` and for `"full"` | 24.45 and 14.9 MiB / ms respectively (full saves 4,608 − 144 = 4,464 MiB for ~300 ms) |

> ✏️ **Prediction (attn: MiB saved / ms extra; which trade wins):** attn: 2,304 MiB saved for ~94 ms extra (24.5 MiB/ms) vs full 14.9 MiB/ms, so attn wins per ms (but full saves about twice as much in total)

<details><summary>Hint (open if stuck for 5 minutes)</summary>

Per layer the two core matmuls are ~13 GFLOP (~3 ms at 4 TFLOP/s), and each elementwise pass over a 192 MiB tensor (scale, mask, softmax) reads and writes it (~1.6 ms each at 250 GB/s). With SDPA there is nothing big left inside the core to drop: think about why before you look at the sdpa rows.

</details>

**After running:** manual attention: `"attn"` saved **2,317 MiB** (5,432.3 → 3,115.2) for **+114.5 ms** (1,144.8 → 1,259.3) = **20.2 MiB/ms**; `"full"` saved 4,478 MiB for +289.3 ms = **15.5 MiB/ms**. SDPA: `"attn"` saved **nothing** (3,117.1 → 3,114.8) and cost +46.6 ms. · ✏️ hit or miss: **hit**: memory exact, time +115 vs ~94 ms predicted (the recompute also re-runs `mask == 0` and the scale pass), and `"attn"` wins per ms as predicted.

---

#### P4 · Ring vs "gather to rank 0, then broadcast" ⏱ 10 min

**Question.** To all-reduce N bytes over p ranks, how many bytes does the **busiest** rank send plus receive with (a) the ring and (b) the naive scheme (everyone sends its tensor to rank 0, rank 0 adds them up and sends the result back to everyone)?

**Given.** Ring: p − 1 reduce-scatter steps and p − 1 all-gather steps. In every step each rank sends one chunk of N/p bytes and receives one chunk of N/p bytes.

**Work it out.**
| p | ✏️ ring, busiest rank (send + receive) | ✏️ naive, rank 0 (send + receive) |
|---|---|---|
| 2 | 2N | 2N |
| 4 | 3N | 6N |
| 64 | 3.9375N | 126N |

> ✏️ **Prediction (formula for each, and which one's time grows with p):** for ring: 4(p-1)(N/p) and for naive:  2(p-1)N. The native one's time grows with p.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

Ring: 2(p − 1) steps × 2 directions × N/p. Naive: rank 0 receives p − 1 full tensors and sends p − 1 full tensors.

</details>

**After running:** ✏️ (no measurement) **hit**: Gibiansky's per-GPU data sent is 2(p − 1)·N/p, i.e. 4(p − 1)·N/p sent + received, the same as mine. Naive grows linearly with p at rank 0 (126N at p = 64); the ring tends to a constant 4N.

---

### Measured (Colab T4, one session)
| quantity | predicted | measured |
|---|---|---|
| saved activations, manual, none / attn / full (MiB) | 5,418 / 3,114 / 954 | 5,432.3 / 3,115.2 / 954.0 |
| saved activations, sdpa, none / attn / full (MiB) | 3,114 / 3,114 / 954 | 3,117.1 / 3,114.8 / 954.0 |
| peak, manual, none / attn / full (MiB) | ~8,506 (Day 1 − 786) / — / ≤ 4,382.5 | 8,506.0 / 6,184.7 / 4,028.5 |
| peak, sdpa, none / attn / full (MiB) | — | 6,196.0 / 6,193.7 / 4,028.5 |
| ms/step, manual, none / attn / full | ~1,200 / +~94 / ~1,500 | 1,144.8 / 1,259.3 / 1,434.1 |
| ms/step, sdpa, none / attn / full | — | 1,031.1 / 1,077.7 / 1,232.7 |
| ring all-reduce vs `dist.all_reduce` (CPU, gloo) | identical | **identical** (max abs diff ≤ 1e-6) for 2, 3, 4, 5 and 8 processes and lengths 1 → 4,099, including lengths shorter than p and not divisible by p; no collective called |

### Questions (closed book first, then check)

#### Q1 · Where do 34 and 5·a·s/h come from? · type: derive · ⏱ 10 min

**A complete answer covers:** (a) the attention terms and the MLP terms of 34, op by op (the paper lists them in §4.1); (b) the three a·s²·b terms that make up 5; (c) your fp32, no-dropout version (P1's X and Y); (d) which term dominates for GPT-2 at T = 1024 (compute 5·a·s/h) and what changes at T = 128.

> ✏️ (a) Per layer, in bytes with 16-bit activations (Korthikanti §4.1). **Attention block: 11·sbh.** The QKV matmul keeps its input (2sbh); QKᵀ keeps Q and K (4sbh); softmax × V keeps V (2sbh); the output projection keeps its input (2sbh); the output dropout keeps its mask (sbh). **MLP block: 19·sbh.** The first linear keeps its input (2sbh); GeLU keeps its input, which is 4h wide (8sbh); the second linear keeps the GeLU output (8sbh); the dropout keeps its mask (sbh). **LayerNorms: 4·sbh** (two of them, 2sbh each). 11 + 19 + 4 = **34**.
>
> (b) The 5·as²b comes from attention only: the softmax output (2as²b), the softmax-dropout mask (as²b) and the dropout output, which is what multiplies V (2as²b).
>
> (c) No dropout: 34 − 2 = 32 and 5 − 3 = 2. fp32 doubles both, so **X = 64, Y = 4**, i.e. 16 (B, T, C) tensors and one (B, nh, T, T) tensor per block, which is P1.
>
> (d) **GPT-2 at T = 1024:** 5·a·s/h = 5 × 12 × 1024 / 768 = **80 > 34**, so in Korthikanti's fp16 + dropout form the scores dominate (70% of the activations). In our fp32, no-dropout form it is 64 vs 64: exactly equal (192 MiB each per block). **At T = 128:** 5·a·s/h = 10 < 34 (ours: 8 vs 64), so the linear part dominates and recomputing the attention core would save little. The score term grows as T², everything else as T.

**Check against:** Korthikanti §4.1; your P1.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q2 · Full vs selective recomputation · type: compare · ⏱ 10 min

**A complete answer covers:** (a) what each keeps and what each recomputes; (b) memory saved and time paid in your measurements, for manual and for sdpa; (c) why selective is the better default at large scale (its share of memory vs its share of FLOPs); (d) what dominated your peak once the blocks were checkpointed, and one way to fix it.

> ✏️ (a) **Full:** keeps only each block's input (one (B, T, C) tensor); in backward it reruns the whole block's forward to rebuild everything. **Selective (`"attn"`):** keeps everything outside the attention core (16 (B, T, C) tensors per block, q, k, v included, since they are the core's inputs) and recomputes only q·kᵀ → mask → softmax → ·v.
>
> (b) **Manual attention:** `"attn"` cut saved activations 5,432 → 3,115 MiB (−2,317) and the peak 8,506 → 6,185 MiB for +114.5 ms (+10%). `"full"` cut them to 954 MiB (−4,478) and the peak to 4,029 MiB (−53%) for +289 ms (+25%, about one extra forward of the blocks). Per ms: 20.2 vs 15.5 MiB. **SDPA:** `"attn"` saved nothing and cost +47 ms, because SDPA already never stores the (T, T) scores: it keeps the output and one logsumexp per row and recomputes the scores in its own backward. With SDPA you get selective recomputation's memory for free and faster (3,117 MiB at 1,031 ms vs manual + `"attn"` 3,115 MiB at 1,259 ms). `"full"` on SDPA: 954 MiB for +202 ms (+20%).
>
> (c) At large scale (long sequences, many heads) the a·s²·b terms are most of the activation memory (5as/h ≫ 34), but the core's FLOPs (two matmuls over s² per head plus elementwise passes) are a small share of the layer's FLOPs, which are dominated by the 24·b·s·h² of the linear layers. So selective recomputation buys most of the memory back for a few percent of extra compute, while full recomputation pays a whole extra forward (~33% more FLOPs). Korthikanti combines it with sequence parallelism and makes it the default.
>
> (d) Once the blocks were checkpointed, the **LM head** dominated the peak: the 786 MiB log-softmax saved by cross-entropy plus two more 786 MiB gradient buffers at the start of backward = 2.3 GiB of the 4.0 GiB peak (static memory 1.5 GiB, the block inputs only 144 MiB). **Fix:** never build the full (B, T, V) tensors: compute the loss in chunks of tokens (chunked cross-entropy, recomputing each chunk's logits in backward) or use a fused linear + cross-entropy kernel; keeping the logits in bf16 halves it.

**Check against:** Korthikanti §5; `results/ckpt.csv` and `results/ckpt.png`.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q3 · Why is the ring bandwidth-optimal? · type: derive · ⏱ 10 min

**A complete answer covers:** (a) bytes sent per rank, 2(p − 1)/p · N, from the two phases; (b) the lower bound: why every rank must receive at least (p − 1)/p · N in the reduce part and again in the gather part; (c) what the ring pays instead (2(p − 1) latency steps), and when that matters.

> ✏️ (a) Ring all-reduce = p − 1 reduce-scatter steps + p − 1 all-gather steps. In each step every rank sends one chunk of N/p bytes to its right neighbour (and receives one from its left). So each rank sends 2(p − 1)·N/p bytes and receives the same: **2(p − 1)/p · N each way**, which tends to 2N, independent of p.
>
> (b) **Lower bound.** Reduce part: the sum of every element needs a contribution from all p ranks. If each rank ends up owning the final sum of a 1/p slice, every other rank's (p − 1)/p of the data has to leave that rank at least once, so on average each rank sends at least (p − 1)/p · N. Gather part: every rank must end with the full N, of which it owns only N/p, so it must receive at least (p − 1)/p · N. Together: at least 2(p − 1)/p · N per rank, which the ring achieves exactly, with every link busy in every step. That is why it is bandwidth-optimal.
>
> (c) **What it pays instead: latency.** 2(p − 1) sequential steps, each paying α (launch + link latency). Time ≈ 2(p − 1)·α + 2(p − 1)/p · N·β. For large messages the β term dominates and the ring is optimal; for small messages or very large p the 2(p − 1)·α term dominates, which is why NCCL switches to tree algorithms (O(log p) latency) for small messages and why DDP packs gradients into big buckets.

**Check against:** Gibiansky; Playbook appendix A0; your P4 table.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q4 · All-reduce = reduce-scatter + all-gather · type: explain · ⏱ 5 min

**A complete answer covers:** (a) what each rank holds after each half; (b) where those two halves are in your `ring_all_reduce`; (c) one situation where stopping after the first half is useful.

> ✏️ (a) **After reduce-scatter**, rank r holds the fully summed values of one 1/p chunk (chunk (r + 1) mod p in my indexing), and partial sums everywhere else. **After all-gather**, every rank holds all p summed chunks, i.e. the full all-reduce result.
>
> (b) In `ring_all_reduce`: the first loop (p − 1 steps, `t[rs:re] += recv_buf`) is the reduce-scatter: each step adds the incoming partial chunk into the local one. The second loop (p − 1 steps, `t[rs:re].copy_(recv_buf)`) is the all-gather: the finished chunks travel around the ring and are copied, not added.
>
> (c) **Stopping after the first half** is useful whenever a rank only needs its own slice of the sum. That is exactly ZeRO: with sharded optimizer states each rank only updates its 1/p of the parameters, so it only needs the summed gradient for that slice (reduce-scatter). It then all-gathers the updated parameters instead of the gradients, so ZeRO-1/2 cost the same communication as DDP's all-reduce.

**Check against:** Playbook appendix A0.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

## Day 3: collectives and the α–β model on two T4s (A) → data parallelism theory (B)

Code: `03_dist/allreduce_bench.py` (`time_collective`, `fit_alpha_beta`, `ring_time` + the sweep, CSV and plot), `03_dist/kaggle.ipynb`, `tests/test_alphabeta.py`.
Setup for every card: **Kaggle, 2 × Tesla T4, NCCL, fp32 buffers, p = 2.** 1 GB = 10⁹ bytes (bandwidths), 1 MiB = 2²⁰ bytes (buffer sizes).
The model: one ring all-reduce of n bytes over p ranks takes **T(n) = 2(p − 1)·α + 2(p − 1)/p · n·β**. For p = 2 that is **2α + n·β**.

### Predictions (before running anything: no Kaggle cell needed)

#### P1 · Bus bandwidth of the 2×T4 link, with and without P2P ⏱ 10 min

**Question.** What bus bandwidth (GB/s) will `all_reduce` reach on a 256 MiB buffer, and how long (ms) will that one all-reduce take, in each of the two runs: D3-b (NCCL's default, P2P allowed) and D3-c (`NCCL_P2P_DISABLE=1`)?

**Given.**
- The two T4s talk over **PCIe Gen3 ×16**: 15.75 GB/s per direction on paper, about 11–13 GB/s achievable. There is no NVLink.
- **P2P** = the GPUs copy straight into each other's memory over PCIe. When it works, NCCL reaches roughly 70–85% of the achievable link.
- **Without P2P**, NCCL stages every chunk through a buffer in host (CPU) memory: GPU 0 → host → GPU 1, two PCIe hops and a CPU-memory copy per chunk. That typically gives 4–8 GB/s.
- D3-c forces the second case. D3-b uses P2P only if the machine allows it: on cloud VMs the two GPUs are sometimes not allowed to talk directly, and then D3-b falls back to the host path too, and both runs come out the same.
- For p = 2, busbw = algbw × 2(p − 1)/p = algbw, and the ring moves exactly n bytes each way. 256 MiB = 268 MB.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | busbw with P2P (D3-b, if P2P is allowed), GB/s | ≈ 0.8 × 12 ≈ **9.5 GB/s** |
| b | busbw without P2P (D3-c), GB/s | middle of 4–8 ≈ **6 GB/s** |
| c | time at 256 MiB for each = 268 MB ÷ busbw, ms | 268 / 9.5 ≈ **28 ms** with P2P; 268 / 6 ≈ **45 ms** without |
| d | your guess: will D3-b actually use P2P on Kaggle's VM? (yes / no, and how sure) | **no, ~60% sure**: on cloud VMs two GPUs usually hang off the CPU's host bridge (or different sockets), and NCCL then avoids P2P, so D3-b ≈ D3-c |

> ✏️ **Prediction (D3-b busbw GB/s and ms / D3-c busbw GB/s and ms):** D3-b ≈ 6 GB/s, 45 ms (≈ 9.5 GB/s, 28 ms if P2P turns out to work) / D3-c ≈ 6 GB/s, 45 ms
>
> ✏️ **Why, in one line:** PCIe Gen3 ×16 gives ~12 GB/s; NCCL gets ~80% of it with direct GPU-to-GPU copies, but staging through host memory costs a second hop and a CPU-memory copy, roughly halving it.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

With P2P: ~0.8 × 12 ≈ 9–10 GB/s. Without: the middle of 4–8. For step d there is no way to know without running: just commit to a guess. Cell 2 of the notebook (`nvidia-smi topo -m` and `can_device_access_peer`) settles it after the fact.

</details>

**After running:** measured **4.05 GB/s, 66.2 ms (D3-b) / 4.06 GB/s, 66.1 ms (D3-c)**; GPU0↔GPU1 = PHB, `can_device_access_peer` = True · ✏️ hit or miss: **a–c miss** (4.05 vs 6 GB/s, a third low; 66 vs 45 ms). **d hit**: the two runs agree within 1% from 4 MiB up, so D3-b moved its bytes through host memory just like D3-c, even though peer access is allowed. With only the CPU's host bridge (PHB) between the cards, NCCL picked the host path (`NCCL_DEBUG=INFO` prints `via SHM` instead of `via P2P/IPC`). 4 GB/s is the low end of the host-path range: every byte crosses PCIe twice and passes through the VM's memory.

---

#### P2 · Latency α and the crossover size ⏱ 10 min

**Question.** What is α (µs per ring step), what does a 4 KiB all-reduce take, and at what buffer size are the latency term and the bandwidth term equal?

**Given.**
- A tiny all-reduce on GPUs pays a kernel launch (~5–10 µs, Week 1) plus NCCL's own handshake between the two GPUs over PCIe (a few µs to ~10 µs per step).
- For p = 2 there are 2(p − 1) = 2 steps, so a tiny all-reduce ≈ 2α.
- Your P1 busbw for D3-b (use the P2P number if you guessed yes in P1 d, the host-path number if no); β = 1 / busbw.
- Crossover: 2(p − 1)·α = 2(p − 1)/p · n·β, so n = p·α/β.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | α, µs | ~7 µs launch + ~8 µs NCCL handshake ≈ **15 µs** |
| b | 4 KiB all-reduce ≈ 2α + 4,096·β, µs | 30 + 4,096 / 6e9 s (0.7 µs) ≈ **31 µs** |
| c | crossover n = p·α/β, in KiB | 2 × 15e-6 s × 6e9 B/s = 180 KB ≈ **176 KiB** |

> ✏️ **Prediction (α µs / 4 KiB time µs / crossover KiB):** 15 µs / 31 µs / ~176 KiB (≈ 290 KiB if P2P gives 9.5 GB/s)

<details><summary>Hint (open if stuck for 5 minutes)</summary>

With α ≈ 15 µs and busbw ≈ 10 GB/s: n = 2 × 15e-6 × 10e9 ≈ 300 KB. Below a few hundred KB, all-reduce time barely depends on size.

</details>

**After running:** measured **α = 55.6 µs (66.4 µs with P2P off), 4 KiB = 111 µs, crossover = 437 KiB** · ✏️ hit or miss: **miss** on all three. α is 3.7× the guess: the measured α is everything per call that does not grow with size, and on the host path that is a kernel launch plus a CPU proxy thread that hands every step over through flags in host memory, plus the stream sync the timer needs. The crossover is 2.5× too big because α came out 3.7× higher while busbw came out 1.5× lower (n = p·α·busbw). The shape is as predicted: flat at ~100–140 µs up to 64 KiB, then linear.

---

#### P3 · Gradient all-reduce vs one training step ⏱ 5 min

**Question.** How long does one all-reduce of all GPT-2 gradients take on the 2×T4 link, as a % of one single-GPU training step?

**Given.**
- Gradients are fp32, one per parameter: 124,475,904 parameters (Day 1).
- One single-GPU step at B = 4, T = 1024 with fp16 autocast + SDPA + fused AdamW, no compile ≈ 350–400 ms (Week 1: R2 was 492 ms without SDPA, R4 284 ms with compile). Day 4 measures the real number.
- Your P1 busbw for D3-b and your P2 α.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | gradient bytes, MB | 124,475,904 × 4 = **497.9 MB** |
| b | all-reduce time = 2α + bytes × β, ms | 0.03 + 497.9 MB / 6 GB/s ≈ **83 ms** (52 ms at 9.5 GB/s) |
| c | % of a ~375 ms step | 83 / 375 ≈ **22%** (14% with P2P) |

> ✏️ **Prediction (ms / % of a step):** ~83 ms, ~22% of a step (52 ms, 14% if P2P works)
>
> ✏️ **Is overlapping it with backward worth it, in one line:** Yes: 22% is a lot to pay in plain DDP, and backward is ~2/3 of the step (~250 ms), so there is room to hide almost all 83 ms behind it, except the last bucket.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

~498 MB at ~10 GB/s is ~50 ms. Compare with the backward pass, which is about 2/3 of the step: that's how much time there is to hide it behind.

</details>

**After running:** from the fit, 2α + 497.9 MB × β = **124 ms, about 33% of a ~375 ms step** (Day 4 measures the real step) · ✏️ hit or miss: **miss** (83 ms predicted), entirely from P1's busbw miss. The conclusion gets stronger: a third of the step is well worth hiding behind the ~250 ms backward.

---

### Measured (Kaggle 2×T4, one session)
| quantity | predicted | measured |
|---|---|---|
| P2P used in D3-b? (`topo -m`, `can_device_access_peer`) | no (~60% sure) | no: PHB, peer access True, but D3-b = D3-c within 1% from 4 MiB up |
| busbw @ 256 MiB, P2P on / `NCCL_P2P_DISABLE=1` (GB/s) | 6 / 6 (9.5 if P2P) | 4.05 / 4.06 |
| all-reduce @ 256 MiB (ms) | 45 | 66.2 |
| fitted α (µs) and busbw (GB/s) | 15 / 6 | 55.6 / 4.03 (P2P off: 66.4 / 4.04) |
| 4 KiB all-reduce (µs), crossover size (KiB) | 31, 176 | 111, 437 |
| all-reduce of the GPT-2 gradients (ms, from the fit) | 83 | 124 |
| your ring vs NCCL @ 16 MiB and 128 MiB (µs) | — | 4,501 vs 4,220 (+7%) / 36,734 vs 33,147 (+11%) |

Plot: [`results/allreduce.png`](results/allreduce.png). Data: [`results/allreduce.csv`](results/allreduce.csv) (both runs, the P2P-off one tagged `p2p_off`).

### Questions (closed book first, then check)

#### Q1 · Your α–β fit · type: explain · ⏱ 10 min

**A complete answer covers:** (a) the fitted α and busbw, and which of P1's scenarios you were in (with the `NCCL_P2P_DISABLE=1` run as evidence); (b) the crossover size and where it sits on your plot; (c) how far your ring was from NCCL at small and at large sizes, and why.

> ✏️ **(a)** The fit gives **α = 55.6 µs per step and busbw = 4.03 GB/s**; the `NCCL_P2P_DISABLE=1` run gives 66.4 µs and 4.04 GB/s. That is the host-memory scenario in both runs: the topology is PHB (through the CPU's host bridge), and switching P2P off changed nothing from 4 MiB up, so NCCL was not using P2P to begin with. The fit is within 2% of every point from 0.5 MiB to 512 MiB; between 64 KiB and 256 KiB the measurements sit up to 24% above it, where NCCL switches between its small-message and large-message protocols, which one (α, β) pair can't capture.
>
> **(b)** The crossover is p·α/β = 2 × 55.6 µs × 4.03 GB/s ≈ **437 KiB**. On the plot it is the bend: the time curve is flat (~110 µs) up to ~64 KiB and a 45° line from ~2 MiB on, and busbw reaches half its peak (~2 GB/s) at 0.5 MiB. Below it you pay mostly latency, which is why DDP sends gradients in ~25 MB buckets, ~60× past the crossover, where every all-reduce runs at nearly full busbw.
>
> **(c)** At 64 KiB my ring took 653 µs vs NCCL's 115 (5.7×), at 1 MiB 589 vs 379 µs (1.6×), at 16 MiB +7%, at 128 MiB +11%. Small sizes: each of the 2 ring steps is its own grouped send/recv launch, a buffer allocation and a separate add (or copy) kernel, a few hundred µs of fixed cost per step, against NCCL's one fused kernel for the whole operation. Large sizes: both are bandwidth-bound, so they converge; the leftover ~10% is the extra pass over memory (receive into a buffer, then a second kernel reads it again to add) and no pipelining, where NCCL cuts each chunk into slices and reduces each slice as it lands while the next one is in flight.

**Check against:** `results/allreduce.png`, `results/allreduce.csv`.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q2 · algbw vs busbw · type: explain · ⏱ 5 min

**A complete answer covers:** (a) both definitions; (b) why busbw is the number to compare with the link's bandwidth, for any p; (c) the factor for all-gather and reduce-scatter, and why it is half of all-reduce's.

> ✏️ **(a)** **algbw = n / t**: the size of the user's buffer divided by the time, what the caller experiences. **busbw = algbw × factor**, where the factor is the share of the buffer each rank actually has to push through its link for that operation; for all-reduce it is 2(p − 1)/p.
>
> **(b)** Even on a perfect ring, all-reduce algbw falls as p grows, because each rank must send 2(p − 1)/p · n, which tends to 2n. busbw multiplies that back out, so on an ideal ring it equals the per-link bandwidth for any p. That makes it the number to put next to the hardware's bandwidth (PCIe, NVLink) and to compare across different p. For p = 2 the factor is 1, so here busbw = algbw.
>
> **(c)** All-gather and reduce-scatter use **(p − 1)/p**, half of all-reduce's, because each is one half of the ring all-reduce: every rank sends p − 1 chunks of n/p once, instead of twice. On our run, 128 MiB all-gather: algbw 6.41 GB/s, busbw 3.21 GB/s. That is below all-reduce's 4.05: standalone all-gather and reduce-scatter came out ~25% slower than "half an all-reduce" (20.9 ms vs the model's 16.7 ms), and at p = 2 NCCL's all-reduce (33.1 ms) beats a reduce-scatter plus an all-gather run separately (41.5 ms).

**Check against:** nccl-tests PERFORMANCE.md.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q3 · Karpathy's DDP loop · type: explain · ⏱ 10 min

**A complete answer covers:** (a) how each rank gets different data; (b) why gradients sync only on the last micro-step of gradient accumulation, and how that is switched off for the others; (c) why the loss is all-reduced and why that is only for logging.

> ✏️ **(a)** `DataLoaderLite` takes the rank and the world size. Every rank reads the same token stream, but rank r starts at position B·T·r and each step jumps ahead by B·T·world_size, so the ranks take interleaved, non-overlapping slices. The global batch stays 524,288 tokens: `grad_accum_steps = total_batch_size / (B·T·world_size)`, so 2 GPUs need half as many micro-steps.
>
> **(b)** With gradient accumulation, DDP would all-reduce after *every* micro-step's backward, but only the gradient summed over all micro-steps is needed, so grad_accum_steps − 1 of those all-reduces are wasted (each one is ~124 ms on our link). Karpathy sets `model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)` before each backward, so the hooks only launch the all-reduce on the last micro-step; it's the same flag the official `model.no_sync()` context manager flips. Each micro-step's loss is divided by grad_accum_steps, so the accumulated sum is a mean.
>
> **(c)** `loss_accum` on each rank is the mean over that rank's own micro-batches only. `dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)` averages it over the ranks, so the printed loss covers the whole global batch, the same number one GPU would print. It's only for logging: `loss_accum` is detached, and the gradients that drive the update were already averaged by DDP during backward.

**Check against:** the video, 2:46:52 → 3:10:21; the DDP design note.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q4 · Why buckets, why reverse order, why hooks? · type: explain · ⏱ 10 min

**A complete answer covers:** (a) what goes wrong with one all-reduce per parameter tensor (use your α and GPT-2's ~150 parameter tensors); (b) what goes wrong with one giant bucket; (c) why buckets follow the reverse of the forward order; (d) why every rank must build the same buckets in the same order.

> ✏️ **(a)** GPT-2 small has 148 parameter tensors (12 per block × 12 blocks, plus wte, wpe and ln_f's two; lm_head is tied to wte). One all-reduce each pays 2α = 111 µs of fixed cost, 148 times: ~16 ms of pure latency per step on top of the 124 ms bandwidth time. Worse, most tensors are tiny (a LayerNorm weight or bias is 768 × 4 B = 3 KiB), 100× below the 437 KiB crossover, so they run at under 0.1 GB/s. Every launch is also a separate kernel and a separate hand-off.
>
> **(b)** One bucket holding all 498 MB can only start once the *last* gradient is ready, which is the end of backward. Nothing overlaps, so the full 124 ms (about ⅓ of the step) is added after backward. Buckets of ~25 MB are big enough to sit far past the crossover (~4 GB/s) and small enough that the first ones finish while backward is still running.
>
> **(c)** Backward produces gradients in roughly the reverse of the forward order: the LM head and the last block first, the embeddings last. Bucketing in reverse order means the first bucket fills (and its all-reduce launches) as early as possible, while autograd still works on the earlier layers. DDP starts from the reverse of `model.parameters()` and rebuilds the buckets after the first iteration from the order the gradients actually arrived.
>
> **(d)** NCCL matches collectives by order, not by name: the k-th all-reduce on rank 0 is paired with the k-th on rank 1. If the ranks built different buckets or launched them in a different order, they would sum unrelated tensors (wrong gradients) or mismatched sizes (a hang). That's why bucket assignment is deterministic, why the rebuilt order is synced across ranks, and why a parameter that gets no gradient breaks things: its bucket never becomes ready, so that rank never launches the all-reduce and the others wait forever (`find_unused_parameters=True` marks such parameters ready).

**Check against:** PyTorch DDP paper §3–4.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

## Day 4: data parallelism built: naive vs your bucketed DP vs DDP (A) → ZeRO theory (B)

Code: `03_dist/dp_train.py` (`allreduce_grads`, `BucketedDP` + the launcher), `03_dist/dp_report.py` (sweep plot + overlap stats), `03_dist/kaggle.ipynb` cells D4-a → D4-f, `tests/test_dp.py`.
Setup for every card: **Kaggle, 2 × Tesla T4, GPT-2 small (124,475,904 params, vocab 50304), B = 4 per GPU, T = 1024, fp16 autocast + GradScaler, SDPA, fused AdamW, no compile.** Gradients are fp32 (the parameters are fp32): **497.9 MB per step.** 1 MB = 10⁶ bytes, 1 MiB = 2²⁰ bytes (bucket caps are in MiB).
From Day 3 (same link): **α = 55.6 µs per ring step, busbw = 4.03 GB/s**, so one all-reduce of n bytes over p = 2 takes **2α + n / busbw = 0.111 ms + n / 4.03 GB/s**. All of GPT-2's gradients in one all-reduce: **124 ms.**

### Predictions (before running anything: no Kaggle cell needed)

#### P1 · How many buckets does DDP make? ⏱ 5 min

**Question.** With DDP's defaults, how many buckets do GPT-2's gradients fall into?

**Given.**
- `bucket_cap_mb = 25` (25 MiB = 26.2 MB). DDP makes the **first** bucket only **1 MiB** (1.05 MB), so the first all-reduce can start early.
- DDP's rule: walk the parameters in **reverse** order of `model.parameters()`, add each one to the current bucket, and **close the bucket as soon as it reaches the cap**. A tensor is never split.
- The parameters in reverse order, with their gradient sizes:
  - `ln_f` weight and bias: 3 KB each
  - then each of the 12 blocks, last block first, **28.35 MB per block**, in this order: `mlp.c_proj` (bias 3 KB, weight **9.44 MB**), `mlp.c_fc` (bias 12 KB, weight **9.44 MB**), `ln_2` (2 × 3 KB), `attn.c_proj` (bias 3 KB, weight **2.36 MB**), `attn.c_attn` (bias 9 KB, weight **7.08 MB**), `ln_1` (2 × 3 KB)
  - `wpe`: **3.15 MB**
  - `wte`: **154.5 MB** (shared with `lm_head`, listed once)

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | the first bucket: which tensors, how many MB | `ln_f` (6 KB) + block 11's `mlp.c_proj` bias and weight: it reaches 1 MiB at the first big weight, **9.44 MB** |
| b | the middle buckets: how many MB each, and how many of them | each closes just past 26.2 MB, so about **28.4 MB** each, roughly one block's worth: (497.9 − 9.4 − ~177) / 28.4 ≈ **11** |
| c | the last bucket: what's in it, how many MB | the rest of block 0 (~19 MB) + `wpe` (3.15) + `wte` (154.5) = **~177 MB** |
| d | total buckets | 1 + 11 + 1 = **13** |

> ✏️ **Prediction (buckets / size of the last one, MB):** 13 buckets / ~177 MB
>
> ✏️ **Why, in one line:** DDP closes a bucket once it reaches the cap, and a block (28.35 MB) is just over 25 MiB, so it's about one bucket per block, and a tensor is never split, so `wte` (154.5 MB) makes the last bucket huge.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

The first bucket closes at the first big weight. After that a bucket closes once it reaches 26.2 MB, which takes a little less than one block (28.35 MB), so each block's tensors spill a little into the next bucket: roughly one bucket per block. Whatever is left at the end (the tail of block 0, `wpe` and `wte`) is the last bucket.

</details>

**After running:** measured **13 buckets** (13 NCCL all-reduces per step in the DDP trace), the last one 176.6 MB by DDP's own bucketing function · ✏️ hit or miss: **hit** on both. DDP re-buckets after the first step in the order the gradients actually arrived, and the count stayed 13.

---

#### P2 · Step time: single vs naive DP vs your bucketed DP vs DDP ⏱ 10 min

**Question.** What is the time per step (ms) of each of the four modes?

**Given.**
- **t_single ≈ 375 ms**: one T4 on this recipe, without compile. It comes from the Week 1 ladder: R2 (fp16 + GradScaler) was 492 ms, then SDPA (÷1.11), vocab 50304 (÷1.07) and fused AdamW (÷1.09). Kaggle's T4s can be ±10% off Colab's.
- Every DP mode does the same compute per GPU as single (B = 4 each), plus communication.
- Of t_single, about **240 ms is backward**, about 120 ms forward, and about 15 ms the optimizer step.
- **Naive:** one all-reduce per parameter tensor (148 tensors) after backward, nothing overlapped.
- **Bucketed (yours, 25 MiB):** 17 buckets. A bucket is all-reduced as soon as its last gradient is ready, while backward goes on. One all-reduce runs at a time, in launch order.
- **The catch:** `wte` is shared with `lm_head`, so its gradient is finished only when backward reaches the embedding, which is the very end of backward. Its bucket (154.5 MB, alone at 25 MiB) cannot start before backward ends.
- Assume communication that runs during backward costs nothing extra (the trace will tell you if that's true).

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | naive: t_single + 148 × 2α + 497.9 MB / busbw, ms | 375 + 148 × 0.111 (16 ms) + 497.9 / 4.03 (124 ms) ≈ **515 ms** |
| b | bucketed: everything except the `wte` bucket, does it fit behind 240 ms of backward? Then t_single + the `wte` bucket's all-reduce, ms | the other 343 MB take ~87 ms, far less than 240 ms, so yes. But the bucket just before `wte` (block 0's tail + `wpe`, 22 MB, ~5.5 ms) only fills at the very end too. 375 + 38 (`wte`, 154.5 MB) + ~5 ≈ **418 ms** |
| c | DDP: same as yours, better or worse, and why (13 buckets, last one 176.6 MB with `wpe` and `wte`) | its last bucket is 176.6 MB = 44 ms instead of 38 + 5.5, so the same exposure; its reducer runs in C++ instead of Python hooks, which is worth a few ms. **≈ 415 ms, the same as yours within noise** |
| d | single, ms | **375 ms** (given) |

> ✏️ **Prediction (single / naive / bucketed / DDP, ms):** 375 / 515 / 418 / 415
>
> ✏️ **Why, in one line:** naive pays the whole 124 ms (+16 ms of per-tensor latency) after backward; bucketing hides everything except `wte`'s bucket, which can't start until backward reaches the embedding, so ~40 ms stays exposed whatever you do.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

Naive: 375 + 16 + 124 ≈ 515 ms. Bucketed: the other 343 MB take ~85 ms, well inside 240 ms of backward, so only the `wte` bucket shows: 154.5 MB / 4.03 GB/s ≈ 38 ms, so ≈ 415 ms. DDP's last bucket is a bit bigger (176.6 MB ≈ 44 ms), but its reducer is C++ and it skips Python hooks; call it the same within a few %.

</details>

**After running:** measured **single 242.7 / naive 369.6 / bucketed 307.7 / DDP 320.0 ms** · ✏️ hit or miss: **single miss** (375 predicted, 35% slower than real): on Kaggle's T4 with torch 2.11, the no-compile fp16 + SDPA step is already as fast as Week 1's fully compiled R6 (243 ms), so scaling down from Week 1's R2 was off. The communication costs are what the card was about, and they mostly hit. **Naive hit:** +127 ms over single (predicted +140): 148 all-reduces after backward, 130 ms of NCCL time, none of it overlapped. **Bucketed: exposure hit, total miss.** The trace shows 44 ms of all-reduce running alone (predicted 38 + ~5.5), and the 38 ms of it is exactly the `wte` bucket, which starts the moment backward ends. But the step grew by 65 ms, not 44: compute kernels took 261 ms instead of 238.5 ms while NCCL ran next to them, so overlap is not free (~10% slower compute). **DDP miss on the order:** 12 ms *slower* than yours, not the same. It broadcasts the model's buffers (48 MiB of causal masks) from rank 0 at every forward, 4.5 ms per step, and its exposed time was 51 ms vs your 44.

---

#### P3 · The best bucket size ⏱ 10 min

**Question.** Of `bucket_cap_mb` ∈ {1, 5, 25, 100, 500}, which gives the fastest DDP step, and what does the curve of step time against cap look like?

**Given.**
- DDP's buckets for GPT-2 at each cap (computed with DDP's own bucketing function), and the size of the **last** bucket, the one that holds `wte` and can only start after backward:

  | cap (MiB) | 1 | 5 | 25 | 100 | 500 |
  |---|---|---|---|---|---|
  | buckets | 50 | 37 | your P1 | 5 | 2 |
  | last bucket (MB) | 154.5 | 157.7 | 176.6 | 154.5 | 488.5 |

- Each bucket costs 2α = 0.111 ms of latency plus its bytes / busbw; DDP also pays some fixed work per bucket (launching it, copying gradients in and out).
- t_single ≈ 375 ms, backward ≈ 240 ms (P2).
- At 500 MiB, the first bucket is the 1 MiB starter (9.4 MB, the first weight); the second holds everything else.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | for each cap: buckets × 2α, ms | 1: 5.6 · 5: 4.1 · 25: 1.4 · 100: 0.6 · 500: 0.2 |
| b | for each cap: the last bucket's all-reduce, ms (it is exposed) | 1: 38 · 5: 39 · 25: 44 · 100: 38 · 500: 121. Plus the bucket *before* it, which also fills near the end of backward: negligible at 1–5 MiB, ~7 ms at 25, ~27 ms at 100 (a 107 MB bucket holding the first blocks) |
| c | for each cap: predicted step ≈ t_single + a + b, ms | 1: ~420 · 5: ~420 · 25: ~427 · 100: ~441 · 500: ~496 |
| d | the fastest cap, and the shape of the curve | **1–5 MiB, ~420 ms**, with 25 within ~2%. Not a real U on this link: flat from 1 to 25, rising at 100, a jump at 500 (a hockey stick) |

> ✏️ **Prediction (fastest cap / its step time, ms / shape):** 5 MiB / ~420 ms / flat 1–25 MiB, up ~20 ms at 100, up ~75 ms at 500
>
> ✏️ **Why, in one line:** with α = 56 µs even 50 buckets cost only ~6 ms, so the left side barely rises; what matters is how many bytes are still waiting when backward ends, which grows with the cap (and explodes at 500, where one bucket holds 98% of the gradients).

<details><summary>Hint (open if stuck for 5 minutes)</summary>

The α part is tiny at every cap (50 × 0.111 ≈ 5.6 ms at most), so on this link the curve is set by the exposed last bucket: about 38–44 ms for 1 to 100 MiB, and about 121 ms at 500 MiB, where almost nothing can overlap. So: nearly flat from 1 to 100 MiB, then a jump at 500. If the small caps measure slower than this, that's per-bucket overhead that α doesn't count.

</details>

**After running:** measured **1: 318.1 · 5: 323.9 · 25: 320.0 · 100: 347.5 · 500: 412.6 ms** · ✏️ hit or miss: **shape hit**: a hockey stick, flat within 2% from 1 to 25 MiB, then +28 ms at 100 and +93 ms at 500 (predicted +14 and +69 relative to 25). **Fastest hit**: 1 MiB, but 1, 5 and 25 are within noise. The absolute levels are lower only because t_single was. The right arm rose faster than predicted because backward is shorter than I assumed (~160 ms, not 240), so the buckets before the last one also finish late.

---

### Measured (Kaggle 2×T4, one session)
| quantity | predicted | measured |
|---|---|---|
| single (ms/step) | 375 | 242.7 |
| naive DP (ms/step) | 515 | 369.6 |
| your BucketedDP @ 25 MiB (ms/step, buckets) | 418, 17 | 307.7, 17 |
| DDP @ 25 MiB (ms/step, buckets) | 415, 13 | 320.0, 13 |
| DDP sweep 1 / 5 / 25 / 100 / 500 MiB (ms/step) | 420 / 420 / 427 / 441 / 496 | 318.1 / 323.9 / 320.0 / 347.5 / 412.6 |
| all-reduce time overlapped / exposed per step, naive (ms) | 0 / 140 | 0 / 130.2 (148 all-reduces) |
| same, your BucketedDP (ms) | ~87 / ~43 | 93.3 / 44.2 (68% overlapped; the `wte` bucket alone is 38.1) |
| same, DDP (ms) | ~87 / ~44 | 91.3 / 51.0 (64%), + a 4.5 ms buffer broadcast per forward |
| compute kernel time per step, naive / bucketed / DDP (ms) | (assumed equal) | 238.5 / 261.1 / 266.3 |
| peak memory, naive / bucketed / DDP (MiB) | | 5,414 / 5,889 / 5,889 (+475 MiB = one flat copy of the gradients) |

Kaggle, Dec 25, one session, commit a789092. Plot: [`results/bucket_sweep.png`](results/bucket_sweep.png). Data: [`results/dp.csv`](results/dp.csv). Overlap numbers: `python 03_dist/dp_report.py` on the traces (not committed, 7–9 MB each).

### Questions (closed book first, then check)

#### Q1 · Your overlap trace · type: explain · ⏱ 10 min

**A complete answer covers:** (a) how much of the all-reduce time overlapped backward for naive and for bucketed (from `dp_report.py`); (b) which bucket was exposed and why that one always is; (c) how your BucketedDP compared with DDP, and one thing DDP does that yours doesn't.

> ✏️ **(a)** Naive: 148 all-reduces per step (one per parameter tensor), 130 ms of NCCL time, **0% overlapped**: all of it runs after backward. Bucketed (yours, 25 MiB): 17 all-reduces, 137.5 ms of NCCL time, **93 ms (68%) overlapped** with compute and 44 ms exposed. DDP: 13 all-reduces plus one buffer broadcast, 142 ms, 91 ms (64%) overlapped, 51 ms exposed.
>
> **(b)** The exposed one is the **last bucket, the one holding `wte`** (154.5 MB, alone in your buckets): its all-reduce starts when backward ends and takes 38.1 ms, nearly all of the 44 ms. It's always exposed because `wte` is tied to `lm_head`: its gradient gets one contribution at the start of backward (the LM head) and one at the very end (the embedding lookup), and the hook fires only after the second. And more generally, the last bucket to fill has no backward work left to hide behind. At 4 GB/s that's ≥ 38 ms whatever the bucket size.
>
> **(c)** Yours: 307.7 ms, DDP: 320.0 ms, so yours was 12 ms faster. DDP broadcasts every buffer from rank 0 at each forward (`broadcast_buffers=True`): here that's 48 MiB of causal masks that never change, 4.5 ms per step (`broadcast_buffers=False` would drop it). Things DDP does that yours doesn't: rebuilds its buckets after the first step in the order gradients actually arrived; handles parameters that get no gradient (`find_unused_parameters`); `no_sync()` for gradient accumulation; `gradient_as_bucket_view` to skip the copy into the bucket; communication hooks (e.g. fp16 compression of the buckets). Both pay the same +475 MiB of peak memory for the flat buffers. And for both, overlap isn't free: compute kernels took ~23–28 ms longer while NCCL ran next to them (NCCL's kernels hold SMs and memory bandwidth), so step ≈ 243 + 44 exposed + 23 slowdown ≈ 310 ms.

**Check against:** the `dp_report.py` table; `results/dp.csv`.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q2 · Your bucket sweep · type: explain · ⏱ 10 min

**A complete answer covers:** (a) the shape of the curve; (b) which side is limited by per-bucket cost (α and overhead) and which side by exposed communication; (c) whether your α–β numbers predicted the minimum, and what they missed.

> ✏️ **(a)** A hockey stick, not a U: 318 / 324 / 320 ms at 1 / 5 / 25 MiB (flat within 2%), then 348 at 100 and 413 at 500.
>
> **(b)** The small-cap side is limited by the per-bucket cost: 50 buckets × 2α is only ~5.6 ms on this link, and DDP's per-bucket overhead didn't show either, so that arm stays flat. The large-cap side is exposure-bound: at 100 MiB a 107 MB bucket of the first blocks also fills near the end of backward, and at 500 MiB the second bucket holds 488.5 MB (98% of the gradients), ~121 ms of all-reduce that can only start after backward.
>
> **(c)** Yes for the shape and the minimum region (1–25 MiB, flat). It missed the levels (t_single was 243 ms, not 375, and the ~10% compute slowdown under overlap isn't in the model) and the steepness of the right arm (+28 / +93 ms vs +14 / +69): backward is ~160 ms, not 240, so the second-to-last bucket has less time to finish behind it. On a fast link with a small α the left arm stays flat like here; with a slow, high-latency link (many nodes over Ethernet) it would rise and give the real U.

**Check against:** `results/bucket_sweep.png`; P3.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q3 · ZeRO memory per GPU · type: derive · ⏱ 10 min

**A complete answer covers:** (a) the four formulas (DP, ZeRO-1, ZeRO-2, ZeRO-3) for Ψ parameters with mixed precision and K = 12 bytes of optimizer state per parameter; (b) the 7.5B-parameter, 64-GPU numbers from the paper's Figure 1; (c) GPT-2 small on 2 GPUs with our fp32 recipe (16 B per parameter, from `static_memory`).

> ✏️ **(a)** Mixed precision, Ψ parameters, N_d GPUs: fp16 weights 2Ψ, fp16 gradients 2Ψ, and K = 12 bytes per parameter of fp32 optimizer state (master weights, momentum, variance, 4 B each).
> - **DP:** (2 + 2 + K)·Ψ = 16Ψ, everything replicated.
> - **ZeRO-1** (optimizer states sharded): 2Ψ + 2Ψ + K·Ψ / N_d
> - **ZeRO-2** (+ gradients sharded): 2Ψ + (2 + K)·Ψ / N_d
> - **ZeRO-3** (+ weights sharded): (2 + 2 + K)·Ψ / N_d
>
> **(b)** Ψ = 7.5B, N_d = 64: DP 16 × 7.5 = **120 GB**; ZeRO-1 15 + 15 + 90/64 = **31.4 GB**; ZeRO-2 15 + 105/64 = **16.6 GB**; ZeRO-3 120/64 = **1.9 GB**, the four numbers in Figure 1. The first step does most of the work because K is the biggest term; the last one is the only one that scales everything down with N_d.
>
> **(c)** Our fp32 recipe stores 16 B per parameter differently: weights 4, gradients 4, m and v 4 + 4 (no separate master copy), so per GPU with Ψ = 124,475,904 (474.8 MiB per 4 bytes) and N_d = 2:
> - DP: 474.8 + 474.8 + 949.7 = **1,899 MiB** (+ 48 MiB of mask buffers = 1,947 MiB, Day 1's measured static memory)
> - ZeRO-1: 474.8 + 474.8 + 949.7 / 2 = **1,424 MiB** (−475)
> - ZeRO-2: 474.8 + (474.8 + 949.7) / 2 = **1,187 MiB** (−712)
> - ZeRO-3: 1,899 / 2 = **950 MiB** (−950)
>
> For GPT-2 small that's small next to the activations (~3.1 GiB at B = 4 with SDPA, Day 2), which ZeRO doesn't touch: ZeRO is for when the *model state* doesn't fit, recomputation is for when the activations don't.

**Check against:** ZeRO paper, Figure 1.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q4 · Why ZeRO-1/2 are free and ZeRO-3 costs 1.5× · type: derive · ⏱ 5 min

**A complete answer covers:** (a) the collectives each stage runs per step; (b) their volumes in units of Ψ; (c) why ZeRO-3 needs the extra all-gather in backward.

> ✏️ **(a)** Per step:
> - **DP:** one all-reduce of the gradients (which a ring does as reduce-scatter + all-gather).
> - **ZeRO-1 and ZeRO-2:** **reduce-scatter** the gradients (each rank receives the summed gradient of its own shard only), each rank updates its shard of the weights with its shard of the optimizer state, then **all-gather** the updated weights so every rank has the full model again. ZeRO-2 also frees the gradients it doesn't own as soon as their bucket is reduced.
> - **ZeRO-3:** **all-gather** each layer's weights just before its forward (and free them after), **all-gather** them again just before its backward, and **reduce-scatter** the gradients. No final all-gather: each rank only ever keeps its own shard.
>
> **(b)** Each of reduce-scatter and all-gather moves about Ψ per rank (exactly (N_d − 1)/N_d · Ψ). DP: Ψ + Ψ = **2Ψ**. ZeRO-1/2: reduce-scatter Ψ + all-gather Ψ = **2Ψ**, the same, only split differently around the optimizer step, so they're free. ZeRO-3: forward all-gather Ψ + backward all-gather Ψ + reduce-scatter Ψ = **3Ψ = 1.5× DP**.
>
> **(c)** Backward needs the weights again: the gradient with respect to a layer's input is dY·Wᵀ. ZeRO-3's whole saving comes from dropping the non-owned weights right after each layer's forward, so by backward they're gone and must be gathered a second time. Keeping them from forward would bring back the full copy of the weights that ZeRO-3 exists to remove.

**Check against:** ZeRO paper §7.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

## Day 5: ZeRO-1 built (A) → tensor and sequence parallelism (B)

Code: `03_dist/zero1.py` (`ZeRO1` + the DDP-vs-ZeRO-1 launcher), `03_dist/tp_mlp.py` (f, g, `ColumnParallelLinear`, `RowParallelLinear`, `TPMLP` + the launcher), `mlsys/dist.py` (`reduce_scatter`, `all_gather`), `03_dist/kaggle.ipynb` cells D5-a → D5-d, `tests/test_zero1.py`, `tests/test_tp_mlp.py`.
Setup for every card: **Kaggle, 2 × Tesla T4, GPT-2 small (Ψ = 124,475,904 parameters), fp32 weights, grads and AdamW (m, v), SDPA, B = 4 per GPU, T = 1024.** One fp32 copy of the parameters = Ψ × 4 B = **474.8 MiB** (497.9 MB). 1 MiB = 2²⁰ bytes.
From Day 3 (same link): **α = 55.6 µs per ring step, all-reduce busbw = 4.03 GB/s**; all-gather and reduce-scatter on their own ran slower, **busbw ≈ 3.2 GB/s** (128 MiB took 20.9 ms and 20.6 ms).

### Predictions (before running anything: no Kaggle cell needed)

#### P1 · Memory per GPU: DDP vs your ZeRO-1 ⏱ 10 min

**Question.** After step 2's `zero_grad(set_to_none=True)`, how many MiB does each GPU hold (`memory_allocated`) with DDP and with your ZeRO-1? And what would the drop be on 8 GPUs?

**Given.**
- At that moment the gradients are gone (set to None). What's left is what each method keeps *between* steps.
- **Every GPU, both methods:** the full fp32 weights (474.8 MiB), 48 MiB of causal-mask buffers, ~16 MiB of cuBLAS workspaces (Day 1).
- **DDP:** AdamW's m and v for every parameter (2 × 474.8 MiB), plus its bucket buffers, which stay allocated between steps: one more fp32 copy of the gradients (474.8 MiB; Day 4 measured +475 MiB).
- **Your ZeRO-1:** the model's weights *are* the flat buffer (views into it, no second copy; the padding is a few bytes). AdamW's m and v exist only for this rank's slice, Ψ/p parameters. The flat gradient used for the reduce-scatter is created inside `step()` and freed at the end of it.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | DDP per GPU, MiB | 474.8 (weights) + 949.7 (m, v) + 474.8 (buckets) + 48 + 16 ≈ **1,963 MiB** |
| b | ZeRO-1 per GPU, MiB | 474.8 (weights = the flat buffer) + 474.8 (m, v for half) + 48 + 16 ≈ **1,014 MiB** |
| c | the drop, MiB and % | 474.8 (half of Adam) + 474.8 (no bucket copy) = **949 MiB, 48%** |
| d | ZeRO-1 per GPU and the drop vs DDP with p = 8 (on paper) | 474.8 + 949.7 / 8 + 64 ≈ **658 MiB**, a drop of 1,306 MiB = **67%** |

> ✏️ **Prediction (DDP MiB / ZeRO-1 MiB / drop % / drop % at p = 8):** 1,963 / 1,014 / 48% / 67%
>
> ✏️ **Why, in one line:** half the drop is ZeRO-1 itself (Adam state for half the parameters), the other half is that it needs no persistent bucket buffers; the full weights stay, so ZeRO-1 can never go below one copy of them.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

DDP: 474.8 + 949.7 + 474.8 + 48 + 16. ZeRO-1: 474.8 + 949.7 / 2 + 48 + 16 (no bucket copy, half the Adam state). At p = 8, Adam is 949.7 / 8.

</details>

**After running:** measured **DDP 1,982.4 MiB, ZeRO-1 1,255.8 MiB** per GPU (both ranks the same); peaks 7,457.5 vs 6,730.9 MiB · ✏️ hit or miss: **DDP hit** (+1%). **ZeRO-1 miss by 242 MiB**: a drop of 727 MiB (37%), not 949 (48%). The 242 MiB is one slice-sized fp32 tensor (124.5M / 2 × 4 B = 237 MiB): `step()` hands AdamW the averaged gradient as `self.local_params.grad` and never clears it, so it stays allocated until the next step. Setting it to `None` after `optimizer.step()` would give ~1,019 MiB, the predicted number.

---

#### P2 · ZeRO-1 step time vs DDP ⏱ 10 min

**Question.** Is your ZeRO-1 step faster, slower or equal to DDP's on 2×T4, and by how many ms?

**Given.**
- One fp32 step on one T4 (forward + backward + AdamW), SDPA, B = 4, T = 1024: **≈ 1,031 ms** (Day 2, Colab). Backward is about 2/3 of the forward + backward.
- **DDP** overlaps its all-reduce with backward. On Day 4 (fp16, a shorter backward) that left 44–51 ms exposed (the tied `wte` bucket alone is 38 ms) plus ~25 ms of compute slowed down by NCCL running alongside.
- **Your ZeRO-1** runs everything after backward, nothing overlapped: a reduce-scatter of the 497.9 MB flat gradient, AdamW on its slice, an all-gather of the 497.9 MB of weights. Each of those collectives moves (p − 1)/p of the buffer per rank.
- AdamW on all 124M fp32 parameters takes ~30 ms (Day 4's trace: 26 ms for fused AdamW); on half of them about half as long. Building the flat gradient and copying is a few ms.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | ZeRO-1 communication: reduce-scatter + all-gather, ms (at 3.2 GB/s, and at 4.03 GB/s) | each moves 497.9 / 2 = 249 MB per rank: 249 / 3.2 ≈ 78 ms, so **~156 ms** for both (124 ms at 4.03), all exposed |
| b | DDP's exposed communication + slowdown, ms | backward is ~650 ms in fp32, so everything but the `wte` bucket hides: ~40 ms exposed + ~25 ms slowdown ≈ **65 ms** |
| c | optimizer time saved by ZeRO-1, ms | ~30 / 2 ≈ **15 ms**, minus ~5 ms of building the flat gradient |
| d | net: ZeRO-1 minus DDP, ms per step | 156 − 15 + 5 − 65 ≈ **+80 ms** (ZeRO-1 slower) |

> ✏️ **Prediction (DDP ms / ZeRO-1 ms / difference):** ~1,095 / ~1,175 / ZeRO-1 ~80 ms (7%) slower
>
> ✏️ **Why, in one line:** both move the same bytes, but DDP hides almost all of them behind backward while this ZeRO-1 does all of its communication after backward; the half-size Adam step wins back only ~15 ms.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

Each collective: 249 MB at 3.2 GB/s ≈ 78 ms, so ~156 ms for both (124 ms at 4.03), all exposed. DDP: ~70 ms. Adam saves ~15 ms. ZeRO-1 ends up roughly 60–70 ms slower: same bytes, no overlap.

</details>

**After running:** measured **DDP 1,095.1 ms, ZeRO-1 1,189.7 ms** per step (median of 10) · ✏️ hit or miss: **hit**: DDP exactly as predicted, ZeRO-1 +1%, and the gap +95 ms vs the predicted +80. Same bytes on the wire; DDP hides all but ~65 ms behind backward, ZeRO-1's reduce-scatter + all-gather (~156 ms) all run after it.

---

#### P3 · TP MLP: communication vs compute on 2 T4s ⏱ 15 min

**Question.** For one MLP at B = 4, T = 1024, C = 768, fp32, split over 2 GPUs: how many bytes are all-reduced in forward + backward, how long does that take, and is it more or less than the MLP's compute time per GPU? And with NVLink?

**Given.**
- One all-reduce of a (B, T, C) fp32 tensor in forward (g) and one in backward (f).
- MLP FLOPs: forward 2 · B·T · (C · 4C) · 2 (two matmuls); backward ≈ 2× forward. Split evenly over 2 GPUs.
- T4 fp32 achieved ≈ 4 TFLOP/s.
- NVLink: busbw ~100 GB/s, α ~10 µs.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | bytes per all-reduce | 4 · 1024 · 768 · 4 B = **12.6 MB** |
| b | communication, forward + backward, ms (2 × (2α + bytes / busbw)) | 2 × (0.11 + 12.6 / 4.03) ≈ **6.5 ms** |
| c | compute per GPU, forward + backward, ms | fwd 2 · 4096 · 768 · 3072 · 2 = 38.7 GFLOP, fwd + bwd ≈ 116 GFLOP, per GPU 58 GFLOP / 4 TFLOP/s ≈ **14.5 ms** |
| d | ratio communication / compute, on PCIe and on NVLink | PCIe 6.5 / 14.5 ≈ **0.45**; NVLink 2 × (0.02 + 0.13) ≈ 0.3 ms → **0.02** |
| e | TP MLP time (c + b) vs the unsplit MLP on one GPU (2c) | TP ≈ 14.5 + 6.5 = **21 ms** vs unsplit **29 ms**: 1.4× faster, not 2× |

> ✏️ **Prediction (MB per all-reduce / comm ms / compute ms per GPU / ratio PCIe, NVLink / TP vs unsplit ms):** 12.6 MB / 6.5 ms / 14.5 ms / 0.45, 0.02 / 21 vs 29 ms
>
> ✏️ **Why, in one line:** TP's all-reduces sit between the matmuls (nothing to hide them behind), and on PCIe each 12.6 MB one costs about a quarter of the MLP's compute; NVLink's ~25× bandwidth makes them almost free, which is why TP stays inside a node.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

4 · 1024 · 768 · 4 B = 12.6 MB; 2 × (0.11 + 12.6 / 4.03) ≈ 6.5 ms. FLOPs fwd = 2 · 4096 · 768 · 3072 · 2 ≈ 38.7 G, fwd + bwd ≈ 116 G, per GPU 58 G → ~14.5 ms. TP pays about 45% extra on PCIe, ~2% on NVLink.

</details>

**After running:** measured **…** · ✏️ hit or miss:

---

### Measured (Kaggle 2×T4, one session)
| quantity | predicted | measured |
|---|---|---|
| MiB per GPU after step 2, DDP (rank 0 / rank 1) | 1,963 | 1,982.4 / 1,982.4 (peak 7,457.5) |
| MiB per GPU after step 2, ZeRO-1 (rank 0 / rank 1) | 1,014 | 1,255.8 / 1,255.8 (peak 6,730.9); ~1,019 without the leftover slice gradient |
| ms per step, DDP / ZeRO-1 | ~1,095 / ~1,175 | 1,095.1 / 1,189.7 |
| TP MLP fwd + bwd (ms), unsplit MLP on 1 GPU (ms) | | |
| the TP MLP's 2 all-reduces on their own (ms) | | |
| weights per GPU, TP vs unsplit (MiB) | | |

### Questions (closed book first, then check)

#### Q1 · FSDP vs ZeRO-3 · type: compare · ⏱ 10 min

**A complete answer covers:** (a) what a unit is and why sharding per unit matters for peak memory; (b) when weights are gathered and freed in forward and in backward; (c) how prefetching hides the all-gathers.

> ✏️ **(a)** A **unit** is a group of layers, usually one transformer block, whose parameters FSDP flattens into one `FlatParameter` and shards across the ranks (each rank keeps a contiguous 1/F of it, F = the sharding factor). Sharding per unit matters for peak memory because only one or two units are ever unsharded (full) at a time: peak ≈ everything sharded + the full weights of the largest unit or two, instead of the full model. It also makes every collective one large, contiguous buffer per unit, well past the latency-bound sizes.
>
> **(b)** Forward: just before unit i runs, **all-gather** its FlatParameter, compute, then **free** the gathered weights (reshard). Backward: just before unit i's backward, **all-gather it again**, compute the gradients, **reduce-scatter** them so each rank keeps the gradient of its own shard, then free the full weights and gradients. The optimizer then steps on the shards only. That is ZeRO-3, done per unit with flat buffers, where DeepSpeed's ZeRO-3 works parameter by parameter.
>
> **(c)** FSDP records the order units run in during the first iteration and issues the **next** unit's all-gather before the current unit's compute finishes, on a separate stream: forward prefetch (the next unit) and backward prefetch (the unit before, in forward order). Communication then overlaps compute. A rate limiter caps how many units can be gathered ahead, so prefetching can't bring back the memory that sharding saved.

**Check against:** FSDP paper §3.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q2 · Your ZeRO-1 result · type: explain · ⏱ 5 min

**A complete answer covers:** (a) the memory drop measured vs P1; (b) the speed vs DDP vs P2, and the main reason for the gap.

> ✏️ **(a)** DDP 1,982 → ZeRO-1 1,256 MiB per GPU, a drop of 727 MiB (37%) against the predicted 949 (48%). The missing 242 MiB is the averaged slice gradient that stays attached to `local_params.grad` between steps; clear it after `optimizer.step()` and ZeRO-1 lands on ~1,019 MiB, as predicted. Peak memory dropped by the same 727 MiB (7,458 → 6,731), because the activations dominate it and ZeRO-1 doesn't touch them.
>
> **(b)** ZeRO-1 was 95 ms (8.6%) slower: 1,189.7 vs 1,095.1 ms, against the predicted ~80 ms. The main reason is overlap, not volume: reduce-scatter + all-gather move the same bytes as DDP's all-reduce, but this ZeRO-1 runs them after backward, so ~156 ms is exposed, while DDP leaves only ~65 ms exposed. Halving the Adam step won back only ~15 ms. Real ZeRO-1/2 implementations bucket the reduce-scatter into backward like DDP does, which removes most of that gap.

**Check against:** `results/zero1.csv`.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q3 · Why column, then row? · type: derive · ⏱ 10 min

**A complete answer covers:** (a) what goes wrong if you split the first Linear by rows (GELU of a partial sum); (b) why column-then-row needs exactly one all-reduce in forward and one in backward; (c) where f and g sit and what each does in each direction.

> ✏️ **(a)** Split `c_fc` by rows (input features) and each rank computes X_r·A_r, a *partial sum* of X·A. GELU is nonlinear, so GELU(Σ partials) ≠ Σ GELU(partials): you'd have to all-reduce **before** the GELU, a sync point in the middle of the MLP, and then `c_proj` would need its own communication too (two all-reduces in forward instead of one).
>
> **(b)** Column split: rank r gets whole hidden features, h_r = GELU(X·A_r), because GELU is elementwise and every rank has the full X. `c_proj` split by rows then matches exactly: Y = Σ_r h_r·B_r, each rank computes its own term, and **one all-reduce** sums them. Backward mirrors it: the output gradient dY is already on every rank (g's backward is the identity), so dh_r = dY·B_rᵀ and the weight gradients are local; only dX = Σ_r d(X·A_r)·A_rᵀ needs a sum, **one all-reduce**. So 1 + 1 per MLP, and the same for attention (QKV split by heads = column, output projection = row).
>
> **(c)** **f** sits before `c_fc`: identity in forward (every rank already has X), all-reduce in backward (sums the rank-partial input gradients). **g** sits after `c_proj`: all-reduce in forward (sums the partial outputs), identity in backward (the gradient of a sum with respect to each term is the incoming gradient). f and g are each other's transpose. The `c_proj` bias is added once, after g, otherwise it would be summed p times.

**Check against:** Megatron-LM §3, Figure 3.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q4 · Sequence parallelism · type: explain · ⏱ 10 min

**A complete answer covers:** (a) which activations TP alone leaves replicated; (b) how SP splits them; (c) why the communication volume doesn't change (all-reduce = reduce-scatter + all-gather, again).

> ✏️ **(a)** TP splits the matmuls and the attention core, but the LayerNorms, the dropouts and the residual adds work on the full (B, T, C) tensor on every rank. That's Korthikanti's **10·sbh** term in sbh(10 + 24/t + 5as/(ht)): it doesn't shrink with t, so at large t it dominates.
>
> **(b)** Those ops are per-token, so SP splits them along the **sequence**: each rank keeps T/t tokens of the LayerNorm / dropout / residual activations, no communication needed for them. At the borders the layout changes: going into a column-parallel matmul the rank needs the whole sequence, so an **all-gather** along T replaces f; coming out of a row-parallel matmul a **reduce-scatter** along T replaces g's all-reduce (each rank gets the summed output, only for its own T/t tokens). Backward swaps them (all-gather ↔ reduce-scatter).
>
> **(c)** All-reduce = reduce-scatter + all-gather (Day 2's ring is literally those two phases). TP's all-reduce at the end of one block is split into a reduce-scatter there and an all-gather at the start of the next, so each rank still sends 2(t − 1)/t · S bytes per block: same volume, and every activation is now divided by t: sbh/t · (34 + 5as/h).

**Check against:** Korthikanti §4.2.2; Playbook, Sequence Parallelism.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q5 · Why TP stays inside a node · type: explain · ⏱ 5 min

**A complete answer covers:** (a) bytes communicated per layer per step; (b) that they're on the critical path; (c) your P3 ratio on PCIe vs NVLink.

> ✏️ **(a)** Per layer per step: 4 all-reduces of a (B, T, C) tensor, 2 in forward (after attention and after the MLP, g) and 2 in backward (f). For GPT-2 at B = 4, T = 1024, fp32 that's 12.6 MB each, **50 MB per layer, 604 MB per step for 12 layers**, more than DP's whole 498 MB gradient all-reduce, and it repeats for every micro-batch.
>
> **(b)** They're on the **critical path**: the next layer needs the summed output (forward) or the summed input gradient (backward) before it can start, so there's no independent work to hide them behind. DP's gradient all-reduce, by contrast, overlaps the rest of backward (Day 4: 64–68% hidden).
>
> **(c)** P3: the MLP's two all-reduces cost 6.5 ms against 14.5 ms of compute per GPU on this PCIe link (ratio **0.45**), so the TP MLP lands at ~21 ms vs 29 ms unsplit, 1.4× instead of 2×. With NVLink (~100 GB/s) the ratio is **0.02**. Across nodes (InfiniBand, ~25–50 GB/s per GPU plus higher latency) TP would be back to PCIe-like ratios, which is why TP stays inside the NVLink domain (≤ 8 GPUs) and DP / PP cross nodes.

**Check against:** `results/tp_mlp.csv`; Playbook, Tensor Parallelism.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:


---

## Day 6: pipeline parallelism, the 5D picture, and the week checkpoints

Code: `03_dist/decision_table.md` (one row per parallelism scheme). No GPU runs today.
Setup for every card: **p pipeline stages on p GPUs, the batch split into m micro-batches; one micro-batch's forward through one stage takes t_f, its backward t_b ≈ 2·t_f.**

### Predictions (before running anything)

#### P1 · Bubble and in-flight memory ⏱ 15 min

**Question.** For p = 4 stages: what fraction of time is bubble with m = 4 and with m = 16 micro-batches (GPipe), and how many micro-batches' activations does stage 1 hold at its peak under GPipe vs 1F1B?

**Given.**
- GPipe bubble = (p − 1)/m of the ideal time m·(t_f + t_b).
- GPipe runs all m forwards, then all m backwards.
- 1F1B: stage s (1 = first) runs p − s warm-up forwards, then alternates one forward and one backward, then drains the remaining backwards.
- A micro-batch's activations are held from its forward until its backward on that stage.

**Work it out.**
| step | what to compute | number |
|---|---|---|
| a | bubble, m = 4 and m = 16 (as a fraction of the ideal time, and of the total time) | m = 4: 3/4 = **75%** of ideal, 3/7 = **43%** of total · m = 16: 3/16 = **19%** of ideal, 3/19 = **16%** of total |
| b | GPipe peak in-flight at stage 1 | all forwards happen before any backward: **m** (4 or 16) |
| c | 1F1B peak in-flight at stage 1 | p − 1 warm-up forwards + 1 = **p = 4**, whatever m is (stage s holds p − s + 1: 4, 3, 2, 1) |
| d | 1F1B timeline for p = 4, m = 8 | below |

> **Prediction (bubble m = 4 / m = 16 / GPipe peak / 1F1B peak):** 75% / 19% of ideal (43% / 16% of the total) / m micro-batches / p = 4 micro-batches
>
> **Why, in one line:** the bubble is the fill + drain, p − 1 slots on each side no matter how the middle is ordered; 1F1B only reorders the middle so each stage frees a micro-batch's activations before taking a new one.

1F1B, p = 4, m = 8, one column = t_f (a backward takes 2 columns). Simulated: 33 columns vs 24 ideal, so the bubble is 9 = (p − 1)·(t_f + t_b), 37.5% of ideal = (p − 1)/m.
```
stage 1 |F1|F2|F3|F4|  |  |  |  |  |  |B1|B1|F5|B2|B2|F6|B3|B3|F7|B4|B4|F8|B5|B5|  |B6|B6|  |B7|B7|  |B8|B8|
stage 2 |  |F1|F2|F3|  |  |  |  |B1|B1|F4|B2|B2|F5|B3|B3|F6|B4|B4|F7|B5|B5|F8|B6|B6|  |B7|B7|  |B8|B8|  |  |
stage 3 |  |  |F1|F2|  |  |B1|B1|F3|B2|B2|F4|B3|B3|F5|B4|B4|F6|B5|B5|F7|B6|B6|F8|B7|B7|  |B8|B8|  |  |  |  |
stage 4 |  |  |  |F1|B1|B1|F2|B2|B2|F3|B3|B3|F4|B4|B4|F5|B5|B5|F6|B6|B6|F7|B7|B7|F8|B8|B8|  |  |  |  |  |  |
```
GPipe with the same p, m takes the same 33 columns, but stage 1 holds all 8 micro-batches before its first backward.

---

### Questions

#### Q1 · The bubble · type: derive · ⏱ 10 min

**A complete answer covers:** (a) the derivation of (p − 1)/m; (b) why 1F1B doesn't shrink the bubble but does shrink memory; (c) what interleaving changes and what it costs.

> **(a)** Each stage does m forwards and m backwards: m·(t_f + t_b) of useful work. The last stage can't start until micro-batch 1 has gone through the p − 1 stages before it, (p − 1)·t_f, and the first stage finishes last, (p − 1)·t_b after the last stage's final backward. So total = (m + p − 1)·(t_f + t_b), bubble = (p − 1)·(t_f + t_b), and bubble / ideal = **(p − 1)/m**. As a share of the total it's (p − 1)/(m + p − 1).
>
> **(b)** 1F1B doesn't change the fill and drain: the first backward still waits for micro-batch 1 to reach the last stage, and the last backward still has to travel back through all stages. It only reorders the middle so that each stage runs a backward (freeing one micro-batch's activations) before every new forward. So stage 1 holds at most **p** micro-batches instead of **m**, and that's what lets you raise m to shrink the bubble without running out of memory.
>
> **(c)** Interleaving gives each GPU v non-adjacent chunks of layers (GPU 1 has layers 1–2 and 9–10, …). A micro-batch then crosses each GPU v times, and each pass is v times shorter, so the fill and drain shrink: bubble = **(p − 1)/(v·m)**. The cost: v times more point-to-point sends per micro-batch, and m must be a multiple of p. Zero-bubble / DualPipe go further by splitting backward into input-gradient (on the critical path) and weight-gradient (can be done later, to fill the holes).

**Check against:** Playbook, Pipeline Parallelism; P1 above.
**Self-grade:** ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q2 · CP and EP in one paragraph each · type: explain · ⏱ 10 min

**A complete answer covers:** for each: (a) what is sharded; (b) which collective it needs and how big; (c) the situation that calls for it.

> **Context parallelism (CP).** **(a)** Shards the *sequence* of every activation, attention included: each of the c ranks holds T/c tokens for the whole layer (SP only did that for LayerNorm / dropout, and gathered the sequence back for attention). **(b)** Attention needs every key and value, so **ring attention** passes the K, V blocks around the ring with point-to-point sends: c − 1 hops per layer, each 2·B·(T/c)·C values, overlapped with computing attention on the block already received (an online softmax, exactly like FlashAttention's tiles). Weights are replicated across the CP group, so their gradients are all-reduced like DP. With a causal mask the work is uneven, so the sequence is split zig-zag (each rank gets an early and a late chunk). **(c)** Very long contexts (32k–1M tokens), where the activations of a single sequence don't fit even with TP + SP + recomputation.
>
> **Expert parallelism (EP).** **(a)** Shards the *experts* of a mixture-of-experts layer: each of the e ranks holds E/e of the experts' weights; attention and everything else are handled by DP / TP as usual. **(b)** The router sends each token to its top-k experts, so an **all-to-all** dispatches the tokens' hidden vectors to the ranks that own those experts, and a second all-to-all brings the results back: about 2·k·B·T·C values per MoE layer in forward, the same again in backward. Load imbalance (one popular expert) makes everyone wait. **(c)** MoE models with many experts (DeepSeek-V3: 256 per layer), where the expert weights are too big to replicate on every GPU but each token only uses a few of them.

**Check against:** Playbook, Context Parallelism and Expert Parallelism.
**Self-grade:** ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q3 · Pick a configuration · type: compare · ⏱ 10 min

**A complete answer covers:** for a 70B dense model on 64 nodes × 8 GPUs (80 GB, NVLink inside nodes): (a) TP degree and why; (b) whether you need PP and why; (c) what DP/ZeRO stage across the rest; (d) the one number you'd check first to see if it's communication-bound.

> **(a) TP = 8**, the whole NVLink node. TP's 4 all-reduces per layer per micro-batch are on the critical path, so it must stay on NVLink; 8 is the most a node gives. Per GPU that's 70B / 8 = 8.75B parameters.
>
> **(b) Not strictly.** With TP = 8 and ZeRO-1 across DP = 64, the static memory per GPU is bf16 weights + grads 4 B × 8.75B = 35 GB, plus Adam (12 B × 8.75B = 105 GB) / 64 = 1.6 GB, so ~37 GB. Activations at T = 4096, micro-batch 1, with SP and selective recomputation (h = 8192, 80 layers): sbh·34/t per layer = 4096 · 8192 · 34 / 8 B ≈ 143 MB, × 80 ≈ 11.4 GB. ~49 GB fits in 80 GB. PP = 2–4 becomes worth it if you want longer sequences, bigger micro-batches, or a slower inter-node network (PP only sends one activation per micro-batch per boundary).
>
> **(c) DP = 64 across the nodes with ZeRO-1** (or ZeRO-2). Its reduce-scatter + all-gather overlap with backward and with the gradient-accumulation steps; ZeRO-3 isn't needed because the model already fits, and it would add 50% more communication.
>
> **(d)** **Compute time per step vs the DP communication time.** Here: 6 · 70B · 4M tokens / (512 GPUs × ~400 TFLOP/s) ≈ 8 s of compute vs moving each GPU's 8.75B bf16 gradient shard twice (reduce-scatter + all-gather, ~35 GB) at ~50 GB/s ≈ 0.7 s. A ratio of ~0.1 that overlaps is fine. For TP the same check is per layer: (B·T·C bytes / NVLink bandwidth) vs that layer's matmul time.

**Check against:** Playbook, "Finding the Best Training Configuration"; scaling book, *Training*.
**Self-grade:** ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

## Week checkpoints

#### C1 · 7B with Adam in mixed precision · type: derive

**A complete answer covers:** (a) ≈ 16 B/param ≈ 112 GB before activations, by group; (b) per-GPU memory with ZeRO-1, -2, -3 on 8 GPUs; (c) which stage first fits on 80 GB GPUs, and what activations add at B = 1, T = 4096 (Korthikanti with selective recomputation).

> **(a)** Per parameter: bf16 weights 2 B + bf16 gradients 2 B + fp32 master weights 4 B + Adam m 4 B + v 4 B = **16 B**. Ψ = 7B → 14 + 14 + 84 = **112 GB**.
>
> **(b)** On N = 8 GPUs (ZeRO paper: 2Ψ + 2Ψ + 12Ψ, shard more of it at each stage):
> - DDP: 16Ψ = **112 GB**
> - ZeRO-1 (optimizer state sharded): 2Ψ + 2Ψ + 12Ψ/8 = 14 + 14 + 10.5 = **38.5 GB**
> - ZeRO-2 (+ gradients): 2Ψ + 14Ψ/8 = 14 + 12.25 = **26.25 GB**
> - ZeRO-3 (+ weights): 16Ψ/8 = **14 GB**
>
> **(c)** **ZeRO-1** is the first that fits the static part. Activations (Llama-2-7B shape: h = 4096, a = 32, L = 32) at B = 1, T = 4096 with selective recomputation: sbh·34 = 4096 · 4096 · 34 B ≈ 570 MB per layer, × 32 ≈ **18 GB**, so ZeRO-1 totals ~57 GB and fits on 80 GB. Without recomputation the 5as/h term adds 5 · 32 · 4096 / 4096 = 160 more per sbh: 194·sbh ≈ 3.3 GB per layer, ~104 GB, which doesn't fit (FlashAttention removes that term the same way).

#### C2 · Communication per step: DDP vs ZeRO-3 · type: derive

**A complete answer covers:** (a) the collectives each runs and their volumes in Ψ; (b) the time for a 7B model on 8 GPUs at 100 GB/s busbw with the α–β model; (c) why the ring all-reduce is bandwidth-optimal.

> **(a)** DDP: one all-reduce of the gradients = reduce-scatter + all-gather, **2Ψ** values per rank. ZeRO-1/2: reduce-scatter the gradients (Ψ) + all-gather the updated weights (Ψ) = **2Ψ**, the same. ZeRO-3: all-gather the weights in forward (Ψ), again in backward (Ψ), reduce-scatter the gradients (Ψ) = **3Ψ**, 1.5×.
>
> **(b)** bf16 gradients: S = 2 B × 7B = 14 GB. With busbw, an all-reduce takes 2(p − 1)/p · S / busbw = 1.75 · 14 / 100 = **245 ms**; the α term is 2(p − 1)·α = 14 × ~10 µs ≈ 0.1 ms per call, negligible at this size even with ~500 buckets (~50 ms if none of it overlapped, and most of it does). ZeRO-3: three collectives of (p − 1)/p · S / busbw = 122.5 ms each = **368 ms**. Both overlap with compute when bucketed / prefetched.
>
> **(c)** In an all-reduce every rank must *send* out at least (p − 1)/p of its data (the other ranks' chunks need its contribution) and *receive* (p − 1)/p of the result. That's 2(p − 1)/p · S per rank at minimum, and the ring hits it exactly: reduce-scatter p − 1 steps of S/p, then all-gather p − 1 steps of S/p, with every link busy in both directions at every step. The bytes per rank don't grow with p; only the α term (2(p − 1) steps) does.

#### C3 · TP inside, PP across · type: explain

**A complete answer covers:** (a) TP's bytes per layer and why they're on the critical path; (b) PP's bytes per stage boundary; (c) the bubble formula and how m and interleaving change it.

> **(a)** TP: 4 all-reduces of B·T·C per layer per step (2 forward, 2 backward), e.g. 4 × 12.6 MB for GPT-2 at B = 4, T = 1024, fp32. Each one sits between two matmuls that need its result, so nothing can overlap it: it must run at NVLink speed, inside a node (Day 5 Q5).
>
> **(b)** PP: one B·T·C activation per micro-batch per stage boundary in forward and its gradient in backward, point-to-point, and only at the p − 1 boundaries, not at every layer. Small and latency-tolerant, so PP can cross nodes.
>
> **(c)** Bubble / ideal = (p − 1)/m: more micro-batches shrink it (1F1B keeps the memory at p micro-batches while m grows); interleaving v chunks per GPU makes it (p − 1)/(v·m), for v× the point-to-point traffic.

#### C4 · Activation recomputation · type: explain

**A complete answer covers:** (a) Korthikanti's per-layer formula and your fp32 version; (b) your measured none / attn / full numbers; (c) why selective is the default.

> **(a)** Korthikanti, 16-bit activations with dropout: **sbh(34 + 5as/h)** bytes per layer (34 = the (s, b, h)-sized tensors attention, MLP and the LayerNorms save; 5as/h = the a·s² scores, softmax and dropout mask). Ours (fp32, no dropout, `activation_memory`): per block **16 (B, T, C) tensors × 4 B**, plus one (B, nh, T, T) fp32 tensor for manual attention; the LM head adds 2 (B, T, C) + the (B, T, V) log-softmax. It matched every measurement within 0.3%.
>
> **(b)** GPT-2, B = 4, T = 1024, manual attention: none **5,432 MiB, 1,145 ms** · attn **3,115 MiB, 1,259 ms** · full **954 MiB, 1,434 ms**. SDPA without any recomputation already sits at 3,117 MiB and 1,031 ms.
>
> **(c)** The attention scores are the largest saved tensors (here 5as/h = 5 · 12 · 1024 / 768 = 80 against 34) but the cheapest to recompute (a softmax and a scale, almost no FLOPs). So recomputing only them saves most of the memory for ~10% time (2.3 GiB for +10%), while full recomputation reruns every matmul (+25%). FlashAttention / SDPA does exactly this inside its kernel, which is why it's the default.

#### C5 · Overlap · type: explain

**A complete answer covers:** (a) how bucketing + hooks overlap DP communication with backward; (b) what stays exposed; (c) your measured overlap and best bucket size vs the α–β prediction.

> **(a)** Backward produces gradients last layer first. A post-accumulate-grad hook on each parameter copies its gradient into a bucket (filled in reverse parameter order); when a bucket is full it launches an **async** all-reduce on NCCL's stream and backward keeps going on the compute stream. One `wait` at the end (`finish()`) before the optimizer.
>
> **(b)** Whatever finishes last: the final bucket's all-reduce can't start before backward ends. In GPT-2 that's the tied `wte` (154.5 MB, its gradient completes at the embedding lookup, the very last op), **~38 ms** exposed whatever the bucket size. On top of that, compute slows ~10% while NCCL shares the SMs and memory bandwidth (238.5 → 261 ms).
>
> **(c)** Measured on 2×T4: naive 369.6 ms (130 ms exposed), bucketed **307.7 ms (68% overlapped**, 44 ms exposed), DDP 320.0 ms (64%). Bucket sweep: 318 / 324 / 320 / 348 / 413 ms at 1 / 5 / 25 / 100 / 500 MiB. The α–β crossover is 437 KiB, so any bucket ≥ ~1 MiB is bandwidth-bound and the per-call α is no longer the issue; past ~25 MiB, bigger buckets only delay the first launch and grow the exposed last bucket. Best: 1–25 MiB, flat, as predicted.
