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
