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
| a | bytes per token in one layer | |
| b | KiB per token over all layers | |
| c | MiB for one request of 1,024 tokens | |
| d | requests of that length in 10 GiB | |
| e | one such request as a % of the weight bytes | |

> ✏️ **Prediction (KiB per token / requests in 10 GiB):**
>
> ✏️ **What limits the number of requests you can serve at once, in one line:**

<details><summary>Hint (open if stuck for 5 minutes)</summary>

12 heads × 64 is just C = 768. So one layer stores 2 × 768 values per token.

</details>

**Check:** `KVCache(...).nbytes()` for B = 1, max_len = 1,024, fp16 gives **…** · ✏️ hit or miss:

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
| a | ms to read the weights and the cache | |
| b | tok/s if bandwidth were the only limit | |
| c | ms to launch the kernels | |
| d | step time, and tok/s | |
| e | at batch 8: ms to read weights + 8 caches | |
| f | at batch 8: step time, and total tok/s | |

> ✏️ **Prediction (batch 1 tok/s / batch 8 tok/s):**
>
> ✏️ **Which limit wins at batch 1, and why, in one line:**

<details><summary>Hint (open if stuck for 5 minutes)</summary>

The number of kernels doesn't depend on the batch size. Compare b) with d): the ratio tells you how far this small model is from the textbook "bandwidth ÷ model bytes".

</details>

**After running** (Day 2, `results/decode.csv`): measured **…** · ✏️ hit or miss:

---

### Questions (after the build)

#### Q1 · Why is prefill compute-bound and decode memory-bound? · type: explain · ⏱ 10 min

**A complete answer covers:** (a) FLOPs per weight byte loaded, for a 512-token prefill and for one decode step; (b) the T4's ridge point in fp16 (65 TFLOP/s ÷ 320 GB/s), and which side of it each phase is on; (c) what batching does to decode's position.

> ✏️

**Check against:** kipply, "Batch sizes"; `01_perf/notes.md`, the roofline section.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:

---

#### Q2 · What does the KV cache save, and what does it cost? · type: derive · ⏱ 10 min

**A complete answer covers:** (a) how many tokens go through the model to generate n tokens after a prompt of P, with and without a cache; (b) the memory it costs per token; (c) why memory, not compute, usually limits how many requests you can serve together.

> ✏️

**Check against:** kipply, "KV cache" and "Capacity"; P1 above.
**Self-grade:** ✏️ ✅ solid · 🟡 shaky · ❌ re-read → what I missed:
