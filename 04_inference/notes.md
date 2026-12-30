# Week 4 notes: inference, serving, and the capstone study

**How to fill this in.** Every place to write is marked ✏️. Nothing else needs writing. Answers can be fragments ("≈ 1.9 GiB, 16 B/param"). Hints are folded: open one if you're stuck for 5 minutes, and write "(hint)" next to that answer. The measured values are filled in after each run; then write hit or miss and, for a miss, one line on why.

**Words used all week**
- **Prefill:** the first forward pass, over the whole prompt. It fills the KV cache and gives the first output token.
- **Decode:** every pass after that, one new token per request.
- **TTFT:** time to first token. **TBT:** time between two output tokens of the same request.

---

## Day 1: inference arithmetic and the KV cache

Code: `KVCache` and `generate` in `04_inference/kvcache.py`; `_attn_cached` and `_forward_cached` in `mlsys/gpt.py`; `tests/test_kvcache.py`; `04_inference/decode_bench.py` (measured on Day 2).
Setup for every card: **GPT-2 small (124M), fp16, eager PyTorch, Colab T4.** 1 KiB = 1,024 bytes, 1 MB = 10⁶ bytes.

### Predictions (before running anything)

#### P1 · How big is GPT-2's KV cache? ⏱ 10 min

**Question.** In fp16, how many KiB does one token add to the cache, and how many full-length requests (1,024 tokens each) fit in 10 GiB?

**Given.**
- 12 layers, 12 heads, head size 64.
- fp16 = 2 bytes per value.
- Every head of every layer stores one key vector and one value vector per token.
- The model's weights take 248.9 MB in fp16.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | bytes per token in one layer | 2 × 12 × 64 × 2 bytes = 3,072 B |
| b | KiB per token over all layers | 12 × 3,072 = 36,864 B = **36 KiB** |
| c | MiB for one request of 1,024 tokens | 36 MiB |
| d | requests of that length in 10 GiB | 10,240 ÷ 36 = **284** |
| e | one such request as a % of the weight bytes | 37.7 MB ÷ 248.9 MB = 15% |

> **Prediction (KiB per token / requests in 10 GiB):** 36 KiB / 284 requests
>
> **What limits the number of requests you can serve at once, in one line:** GPU memory for the cache. About 7 full-length requests already take as much memory as the whole model.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

12 heads × 64 is just C = 768. So one layer stores 2 × 768 values per token.

</details>

**Check:** `KVCache(...).nbytes()` for B = 1, max_len = 1,024, fp16 gives **37,748,736 bytes = 36.0 MiB**, so 36 KiB per token · **hit**

---

#### P2 · Batch-1 decode speed on the T4 ⏱ 15 min

**Question.** How many tokens per second does batch-1 decoding reach, and which limit sets it: memory bandwidth, or the time Python needs to launch the kernels?

**Given.**
- One decode step reads all 248.9 MB of weights once, plus the cache of the tokens so far. Assume 200 cached tokens (use P1 b).
- The T4 reaches about 259 GB/s in practice (Week 2 vector add).
- One eager decode step launches about 150 kernels, and each launch costs about 28 µs of CPU time on Colab (Week 2).
- The CPU launches kernels while the GPU runs the earlier ones, so the step takes about as long as the *slower* of the two.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | ms to read the weights and the cache | (248.9 + 200 × 0.0369 = 256.3 MB) ÷ 259 GB/s = 0.99 ms |
| b | tok/s if bandwidth were the only limit | 1 ÷ 0.99 ms ≈ 1,010 |
| c | ms to launch the kernels | 150 × 28 µs = 4.2 ms |
| d | step time, and tok/s | max(0.99, 4.2) = 4.2 ms → **≈ 240 tok/s** |
| e | at batch 8: ms to read weights + 8 caches | (248.9 + 8 × 7.4 = 307.9 MB) ÷ 259 GB/s = 1.19 ms |
| f | at batch 8: step time, and total tok/s | still 4.2 ms → 8 ÷ 4.2 ms **≈ 1,900 tok/s** |

> **Prediction (batch 1 tok/s / batch 8 tok/s):** ≈ 240 / ≈ 1,900
>
> **Which limit wins at batch 1, and why, in one line:** launch overhead. The model is so small that the GPU finishes each kernel before Python has launched the next one, so the step runs about 4× slower than the bandwidth bound.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

The number of kernels doesn't depend on the batch size. Compare b) with d): the ratio tells you how far this small model is from the textbook "bandwidth ÷ model bytes".

</details>

**After running** (Day 2, `results/decode.csv`): measured **188 tok/s at batch 1 (5.31 ms per step) and 1,406 tok/s at batch 8 (5.69 ms)** · **hit on the limit, but the number was too optimistic** (27% too fast at batch 1, 35% at batch 8). Launching takes 5.0 of the 5.3 ms, so launch overhead does set the speed. The estimate of 4.2 ms was low: it counted 150 kernels at 28 µs, while the measured launch time is about 33 µs per kernel. The step also runs about 300 view operations, which launch nothing but still cost Python time.

---

### Questions (after the build)

#### Q1 · Why is prefill compute-bound and decode memory-bound? · type: explain · ⏱ 10 min

**A complete answer covers:** (a) FLOPs per weight byte loaded, for a 512-token prefill and for one decode step; (b) the T4's ridge point in fp16 (65 TFLOP/s ÷ 320 GB/s), and which side of it each phase is on; (c) what batching does to decode's position.

> **(a) FLOPs per weight byte.** Every token does one multiply and one add per weight, so 2 FLOPs per weight, and an fp16 weight is 2 bytes. That is 1 FLOP per byte for each token that shares the load. A 512-token prefill loads each block weight once and uses it for 512 tokens: about **512 FLOPs per byte**. A decode step loads the same weights for one token: about **1 FLOP per byte**.
>
> **(b) Against the ridge.** The T4's ridge point in fp16 is 65 TFLOP/s ÷ 320 GB/s ≈ 203 FLOPs per byte. Prefill at 512 is to the right of it, so it is compute-bound. Decode at 1 is about 200× to the left, so it is memory-bound: the compute units mostly wait for weights. A short prompt (under about 200 tokens) is on the memory-bound side too.
>
> **(c) What batching does.** B requests share one read of the weights, so the weight part of decode rises to about B FLOPs per byte. The KV cache doesn't get shared: each request reads its own. With 200 cached tokens (7.4 MB per request) the whole step does about B × 254 MFLOP over 249 + 7.4 × B MB, which gives 1 at B = 1, about 7 at B = 8 and about 17 at B = 32. It can never pass 254 ÷ 7.4 ≈ 34. So batching makes decode far more efficient, but it stays memory-bound, first because of the weights and later because of the caches.
>
> One caveat: this compares only compute and memory. For GPT-2 small in eager mode, P2 says a third limit, launching the kernels from Python, is reached before either.

**Check against:** kipply, "Batch sizes"; `01_perf/notes.md`, the roofline section.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q2 · What does the KV cache save, and what does it cost? · type: derive · ⏱ 10 min

**A complete answer covers:** (a) how many tokens go through the model to generate n tokens after a prompt of P, with and without a cache; (b) the memory it costs per token; (c) why memory, not compute, usually limits how many requests you can serve together.

> **(a) Tokens through the model.** Without a cache, every new token re-runs the whole sequence: P + (P + 1) + … + (P + n − 1) = **nP + n(n − 1)/2**. With a cache, the prompt goes through once and then each new token once, except the last one, which is never fed back: **P + n − 1**. For P = 64 and n = 200 that is 32,700 against 263, about 124× fewer. The time saved is smaller than that, because a one-token step is far less efficient per token than a long pass (Q1) and still pays the full launch overhead.
>
> **(b) Memory.** 2 × layers × heads × head size × bytes per value for every token of every request: 36 KiB per token for GPT-2 small in fp16, so 36 MiB for a full 1,024-token request.
>
> **(c) Why memory is the limit.** The weights are stored once, but every request needs its own cache, and the cache grows with every token. Adding a request to a decode batch costs little extra time, because the weight read is shared, so the batch can keep growing until the caches no longer fit. That is why serving systems work so hard on how KV memory is allocated: waste there directly lowers the batch size, and with it the throughput.

**Check against:** kipply, "KV cache" and "Capacity"; P1 above.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

## Day 2: decode on the T4, continuous batching, and paged KV memory

Code: `BlockManager` in `04_inference/engine/block_manager.py`; `locate`, `write`, `gather` in `engine/paged_kv.py`; `preempt`, `schedule` in `engine/scheduler.py`. Around them: `engine/request.py`, `engine/engine.py` (the loop and the mixed forward pass), `engine_demo.py`.
Setup for every card: **GPT-2 small (124M), fp16, eager PyTorch, Colab T4.**

### Decode on the T4 (cells D1-a → D1-c)

#### Q1 · The decode numbers against the formula · type: explain · ⏱ 15 min

**A complete answer covers:** (a) measured batch-1 tok/s against both limits in Day 1 P2 (bandwidth and launch time); (b) the measured bandwidth utilization (the `mbu` column), and why it is so far from the 72% in *GPT, Fast*; (c) at which batch size tok/s stops growing in proportion, and what limits it there (compare `launch_ms` with `step_ms`).

> **(a) Against both limits.** GPT-2 small decodes at **188 tok/s** at batch 1, which is 5.31 ms per step. Reading the weights and the cache would take 0.99 ms at 259 GB/s, so bandwidth alone would allow about 1,000 tok/s. The Python call that launches the kernels takes 5.01 ms, which is 94% of the step. So the step is overhead-bound: the GPU finishes its small kernels early and waits for the CPU.
>
> **(b) Bandwidth utilization.** `mbu` is **19%**, against 72% in *GPT, Fast*. Two things differ. Their model is much bigger (7B parameters, about 14 GB in fp16), so each kernel keeps the GPU busy for longer. And 72% is their result *after* `torch.compile` and a static cache removed most of the launch overhead. Their eager starting point was 25.5 tok/s against 107 after, which works out to about 17%, close to the 19% here. GPT-2 large shows the size effect alone: with 6× the weights and the same eager code, `mbu` doubles to 40%. (They divide by the A100's peak bandwidth and this benchmark by the achieved 259 GB/s. Against the T4's 320 GB/s peak, 19% becomes 15%.)
>
> **(c) Where batching stops helping.** For GPT-2 small it doesn't within this sweep. From B = 1 to 32 the step only grows from 5.3 to 6.0 ms, so throughput grows 28× to **5,329 tok/s**, and launching still takes 90% of the step. The number of kernels doesn't depend on the batch size, so extra requests are almost free until the GPU's own work takes longer than the launch. From bandwidth alone, that needs (249 + 8.7 × B) MB ÷ 259 GB/s ≈ 5.4 ms, so roughly B = 130. That is an estimate, not a measurement.
>
> GPT-2 large scales almost perfectly up to B = 16 (15×), and then doubling the batch to 32 gives only 1.5× more. The cause isn't clear from this run. The bandwidth bound is 11.3 ms, well below the 22.0 ms step, and the launch time itself rose from 15.5 to 20.8 ms, which more requests shouldn't cause. Launch times also jumped around elsewhere in the run (6 to 12 ms for the same kernels in the prefill rows), so noise on the Colab CPU is a likely explanation. Repeating B = 16, 32 and 64 would settle it.

**Check against:** `results/decode.csv`; the *GPT, Fast* post, Steps 1–2.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

### Predictions (before running the engine)

#### P1 · Contiguous slabs vs 16-token blocks ⏱ 10 min

**Question.** What % of the allocated KV memory holds real tokens, with one 1,024-token slab per request and with 16-token blocks?

**Given.**
- Eight requests are running. They currently hold 60, 150, 300, 90, 700, 40, 220 and 510 tokens.
- Slabs: every request gets room for 1,024 tokens when it starts, because its final length is unknown.
- Blocks: every request holds just enough 16-token blocks for the tokens it has.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | real tokens, all requests | 60 + 150 + 300 + 90 + 700 + 40 + 220 + 510 = 2,070 |
| b | tokens allocated with slabs | 8 × 1,024 = 8,192 |
| c | % used with slabs | 2,070 ÷ 8,192 = **25%** |
| d | blocks per request (round up), and the total | 4 + 10 + 19 + 6 + 44 + 3 + 14 + 32 = 132 |
| e | % used with blocks | 2,070 ÷ (132 × 16 = 2,112) = **98%** |
| f | the most tokens one request can waste with blocks | 15 (a last block that holds one token) |

> **Prediction (slabs % / blocks %):** 25% / 98%
>
> **How many times more requests fit in the same memory with blocks:** 8,192 ÷ 2,112 ≈ 3.9× at these lengths. The gain shrinks as requests get closer to 1,024 tokens.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

60 tokens need 60 ÷ 16 = 3.75, so 4 blocks. The memory allocated with blocks is the total number of blocks × 16.

</details>

**After running** (`kv_used` and `kv_used_slab` in `results/engine.csv`; a different set of requests): measured **…** · ✏️ hit or miss:

---

#### P2 · Static vs continuous batching ⏱ 10 min

**Question.** How many decode iterations do eight requests take with 4 slots, under static and under continuous batching?

**Given.**
- Output lengths in arrival order: 10, 80, 20, 100, 30, 60, 90, 15 tokens. One iteration gives every running request one token.
- All eight are waiting at the start. Ignore the prefill passes.
- Static: the first four run until the longest one is done, then the next four.
- Continuous: a slot that becomes free takes the next waiting request at once.

**Work it out.**
| step | what to compute | ✏️ your number |
|---|---|---|
| a | static: first group + second group | max(10, 80, 20, 100) + max(30, 60, 90, 15) = 100 + 90 = **190** |
| b | continuous: when does each of the first four finish, and who takes that slot? | request 1 at 10 → request 5 (10–40) · request 3 at 20 → request 6 (20–80) · request 5 at 40 → request 7 (40–130) · request 2 at 80 → request 8 (80–95) · request 4 at 100, nobody is left |
| c | continuous: when does the last slot finish? | request 7, at **130** |
| d | output tokens in total | 405 |
| e | average tokens per iteration, static and continuous | 405 ÷ 190 = 2.1 · 405 ÷ 130 = 3.1 (of 4 slots) |

> **Prediction (static / continuous iterations):** 190 / 130
>
> **Speedup, and where it comes from, in one line:** 190 ÷ 130 ≈ 1.5×. Slots are refilled as soon as they are free, instead of standing empty until the longest request of the group is done. What is left is the tail, when no requests are waiting.

<details><summary>Hint (open if stuck for 5 minutes)</summary>

Draw four rows, one per slot, and write start–end on every request. Request 5 starts at iteration 10, when request 1 is done.

</details>

**Check:** a count of the iterations in a small simulation gives 190 and 130 · **hit**

---

### Questions (after the build)

#### Q2 · Why does paging remove fragmentation? · type: explain · ⏱ 10 min

**A complete answer covers:** (a) the three kinds of waste with contiguous slabs; (b) which of them blocks remove, and what is left; (c) what paging costs (an extra lookup, plus a copy or a custom attention kernel), and what a larger or smaller block size changes.

> ✏️

**Check against:** vLLM §3.1 and §4.1–4.3; P1 above.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q3 · Iteration-level scheduling and selective batching · type: explain · ⏱ 10 min

**A complete answer covers:** (a) what goes wrong when a batch is fixed until all of its requests finish; (b) what the scheduler decides before every forward pass; (c) which layers can run on tokens of different requests packed together, and why attention can't.

> ✏️

**Check against:** Orca §3; P2 above; `forward_batch` in `engine/engine.py`.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q4 · Recompute or swap? · type: compare · ⏱ 10 min

**Given.** A request with 500 cached tokens is evicted. The cache takes 36 KiB per token. Copies between GPU and CPU run at about 4 GB/s (Week 3). Prefill costs about 17 µs per token.

**A complete answer covers:** (a) swap: bytes moved, and the time to move them out and back in; (b) recompute: the time to prefill the 500 tokens again; (c) which one is cheaper here, and what would have to change to flip the answer.

> ✏️

**Check against:** vLLM §4.5; the measured µs per token in `results/prefill.csv`.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:
