# 03_dist: training memory, collectives, and parallelism

Every byte of GPT-2 training memory accounted for, the α–β cost of collectives measured on two T4s, and data / ZeRO / tensor parallelism built from scratch and checked against PyTorch.

**Headline:** on GPT-2 small (fp32, B = 4, T = 1024), **activation recomputation** cuts saved activations 5,432 → 3,115 → 954 MiB (none / attention / full) for +10% / +25% time, predicted to within 0.3%. The **2×T4 link** fits T(n) = 2(p − 1)·α + 2(p − 1)/p · n·β with **α = 55.6 µs, busbw 4.03 GB/s** (within 2% from 0.5 to 512 MiB). A hand-written **bucketed, overlapped DP** hides **68%** of the gradient all-reduce and beats PyTorch DDP (307.7 vs 320.0 ms/step). **ZeRO-1** from scratch cuts memory per GPU 1,982 → 1,256 MiB (−37%; −48% with the slice gradient freed). A Megatron **TP MLP** runs 1.56× faster on 2 GPUs, with its all-reduces taking 35% of the time over PCIe.

## How to run
Days 1–2 run on one T4 through [`colab.ipynb`](colab.ipynb) (run the setup cells, then the cells for the day). Days 3–5 run on Kaggle's 2×T4 through `kaggle.ipynb`. Day 6 (pipeline parallelism and the full picture) has no runs: see [`decision_table.md`](decision_table.md) and the end of [`notes.md`](notes.md). Every distributed function is first tested on the Mac CPU with 2–4 processes (`gloo`).

- `mlsys/memcalc.py` + `tests/test_memcalc.py`: parameter count and static training memory (weights, grads, optimizer state, buffers) computed from a `GPTConfig` alone, checked against the real model and a real AdamW step.
- `mem_probe.py`: two fp32 AdamW steps of GPT-2 on the GPU; `memory_allocated` / `memory_reserved` after every phase (init, forward, backward, step, zero_grad) next to the calculator's prediction → `results/mem_probe.csv`, and a snapshot for https://pytorch.org/memory_viz → `results/mem_snapshot.pickle`.

- `mlsys/gpt.py` `GPTConfig.act_ckpt` + `ckpt_bench.py` + `tests/test_act_ckpt.py`: activation recomputation, `"attn"` (only the attention core `_attn_core` is recomputed in backward) or `"full"` (every block). The tests check identical loss and gradients and that fewer bytes are saved; the bench measures saved activations, peak memory and ms/step for none / attn / full × manual / sdpa → `results/ckpt.csv`, `results/ckpt.png`. `mlsys/memcalc.py` `activation_memory` predicts the saved bytes.
- `mlsys/dist.py`: process-group setup for torchrun (NCCL on GPUs, gloo on CPU), `reduce_scatter` that also works on gloo, and `run_workers` to start local gloo processes in tests.
- `ring_allreduce.py` + `tests/test_ring.py`: ring all-reduce (reduce-scatter then all-gather) from `isend` / `irecv` only, checked against `dist.all_reduce` with 2 and 4 processes.
- [`kaggle.ipynb`](kaggle.ipynb): Days 3–5 on Kaggle's 2×T4 (setup, topology check, one cell per `torchrun` run).
- `allreduce_bench.py` + `tests/test_alphabeta.py`: all_reduce from 4 KiB to 512 MiB, all_gather and reduce_scatter, and `ring_all_reduce` vs NCCL, each timed as the slowest rank sees it; least-squares fit of the ring model T(n) = 2(p − 1)·α + 2(p − 1)/p · n·β in relative error → `results/allreduce.csv`, `results/allreduce.png`.
- `dp_train.py` + `tests/test_dp.py`: data parallelism on 2 GPUs, four modes on the same random-token batches: `single`, `naive` (`allreduce_grads` after backward), `bucketed` (`BucketedDP`: gradient hooks fill buckets in reverse parameter order and launch async all-reduces during backward) and `ddp` (PyTorch's DDP, `--bucket_mb`). Tests check both against one process training on the global batch (2 gloo processes). → `results/dp.csv`, `--trace` → `results/traces/dp_<mode>.json`.
- `dp_report.py`: the DDP bucket-size sweep plot (`results/bucket_sweep.png`) and, from each trace, how much NCCL kernel time ran alongside compute kernels (overlapped) and how much alone (exposed).
- `zero1.py` + `tests/test_zero1.py`: ZeRO stage 1 from scratch (the weights live in one flat fp32 buffer; reduce-scatter the gradients, AdamW on this rank's slice, all-gather the weights), checked against plain AdamW on 2 and 3 processes; the launcher compares memory per GPU and ms per step with DDP. → `results/zero1.csv`.
- `tp_mlp.py` + `tests/test_tp_mlp.py`: Megatron-style tensor-parallel MLP (f, column-parallel `c_fc`, GELU, row-parallel `c_proj`, g), checked against the unsplit MLP on 2 and 4 processes (output, input gradient, every weight-gradient slice); the launcher times it against the unsplit MLP on one GPU. → `results/tp_mlp.csv`.
- [`decision_table.md`](decision_table.md): one row per parallelism scheme (DP, ZeRO-1/2/3, TP, SP, PP, CP, EP): what it shards, what it sends and how often, whether that's on the critical path, where it lives, when it wins and when it hurts; plus the 5D recipe.
- `mlsys/dist.py`: `setup`, `reduce_scatter` and `all_gather` (NCCL's ops, with gloo fallbacks so every test runs on the CPU), `run_workers` for the tests.

## Results (Tesla T4)

### Static memory, GPT-2 small, fp32 + AdamW (Day 1, Dec 20, B = 4, T = 1024, MiB of `memory_allocated`)
Prediction from `static_memory` (124,475,904 params × 16 B + 48 MiB of causal-mask buffers). The ~30 MiB above the prediction from backward on is two 8.1 MiB cuBLAS workspaces plus allocator rounding.

| phase | predicted MiB | measured MiB |
|---|---|---|
| init | 522.8 | 526.7 |
| after backward (step 1) | 997.7 | 1,026.9 |
| after optimizer step (step 1) | 1,947.4 | 1,985.5 |
| after zero_grad (step 2) | 1,472.5 | 1,501.7 |
| step peak (step 1 / step 2) | — | 8,323.7 / 9,292.0 (both include the 786 MiB logits the probe held during backward) |

### Activation recomputation, GPT-2 small, fp32 + AdamW, B = 4, T = 1024 (Day 2)
Saved activations = `memory_allocated` right after forward (logits dropped) minus before it, step ≥ 2; predicted by `activation_memory` (per block 16 (B, T, C) tensors + one (B, nh, T, T) tensor for manual attention, LM head 2 (B, T, C) + the (B, T, V) log-softmax). Colab T4, Dec 21, one session. Plot: [`results/ckpt.png`](results/ckpt.png).

| attention | act_ckpt | saved activations MiB (predicted) | peak MiB | ms/step |
|---|---|---|---|---|
| manual | none | 5,432 (5,418) | 8,506 | 1,145 |
| manual | attn | 3,115 (3,114) | 6,185 | 1,259 |
| manual | full | 954 (954) | 4,029 | 1,434 |
| sdpa | none | 3,117 (3,114) | 6,196 | 1,031 |
| sdpa | attn | 3,115 (3,114) | 6,194 | 1,078 |
| sdpa | full | 954 (954) | 4,029 | 1,233 |

- **The calculator is exact to within 0.3%** for every configuration: the gap is the per-row LayerNorm and logsumexp stats it ignores.
- **Selective (`attn`) vs full:** with manual attention `attn` saves 2.3 GiB for +10% time (20 MiB per ms), `full` saves 4.4 GiB for +25% (15.5 MiB per ms).
- **SDPA already is selective recomputation:** it never stores the (T, T) scores, so `attn` on top of it saves nothing and only costs time, and plain SDPA matches manual + `attn` in memory while being 18% faster.
- **With full recomputation the LM head is the peak:** 786 MiB log-softmax + two 786 MiB gradient buffers = 2.3 GiB of the 4.0 GiB peak.

### Ring all-reduce from send/recv (Day 2)
`ring_all_reduce` (reduce-scatter then all-gather, `isend` / `irecv` to the ring neighbours only) matches `dist.all_reduce` to ≤ 1e-6 for 2, 3, 4, 5 and 8 CPU processes (gloo) and lengths from 1 to 4,099, including lengths shorter than p and not divisible by p. Each rank sends 2(p − 1)/p · N bytes, which tends to 2N for any p, against 2(p − 1)·N through rank 0 for gather-then-broadcast. Timing on the 2×T4 link is Day 3.

### Collectives on 2×T4 (Kaggle, Day 3)
| | value |
|---|---|
| link (`nvidia-smi topo -m`, P2P) | PHB (through the CPU's host bridge), PCIe Gen3 ×16; `can_device_access_peer` True, but NCCL moved data through host memory either way |
| fitted α (µs per step) / busbw (GB/s) | 55.6 / 4.03 (`NCCL_P2P_DISABLE=1`: 66.4 / 4.04) |
| busbw @ 256 MiB, P2P on / off (GB/s) | 4.05 / 4.06 |
| crossover size (latency = bandwidth) | p·α/β = 437 KiB |
| GPT-2 gradient all-reduce (498 MB) | 124 ms, about a third of a single-GPU step |
| `ring_all_reduce` vs NCCL @ 16 / 128 MiB | 4,501 vs 4,220 µs (+7%) / 36,734 vs 33,147 µs (+11%); 5.7× slower at 64 KiB |

Kaggle, Dec 23, one session, plot [`results/allreduce.png`](results/allreduce.png). The α–β fit (relative error) is within 2% of every all-reduce from 0.5 MiB to 512 MiB. All-gather and reduce-scatter ran ~25% slower than the model's "half an all-reduce" (busbw 3.2 GB/s at 128 MiB), and at p = 2 one all-reduce (33.1 ms) beats a reduce-scatter plus an all-gather (41.5 ms).

### Data parallelism on 2×T4 (Kaggle, Day 4)
| mode | ms/step | all-reduces per step | all-reduce overlapped / exposed (ms) | peak MiB |
|---|---|---|---|---|
| single | 242.7 | — | — | 5,414 |
| naive (`allreduce_grads`) | 369.6 | 148 | 0 / 130 | 5,414 |
| bucketed (`BucketedDP`, 25 MiB) | **307.7** | 17 | 93 / 44 (68% overlapped) | 5,889 |
| DDP (25 MiB) | 320.0 | 13 | 91 / 51 (64%) | 5,889 |

Kaggle, Dec 25, B = 4 per GPU, T = 1024, fp16 autocast, SDPA, fused AdamW, no compile. Bucketing + overlap cuts the communication cost from +127 ms to +65 ms per step. What's left: the bucket holding the tied `wte` (154.5 MB, 38 ms) can only start when backward ends, and compute runs ~10% slower while NCCL shares the GPU. DDP bucket sweep ([`results/bucket_sweep.png`](results/bucket_sweep.png)): 318 / 324 / 320 / 348 / 413 ms at 1 / 5 / 25 / 100 / 500 MiB, flat until the last bucket gets big.

### ZeRO-1 and a tensor-parallel MLP on 2×T4 (Kaggle, Day 5)
| | DDP | ZeRO-1 |
|---|---|---|
| MiB per GPU after step 2 (fp32 + AdamW) | 1,982 | 1,256 (~1,019 if the slice gradient is freed) |
| ms per step | 1,095 | 1,190 |

Kaggle, Dec 25, fp32 + AdamW, B = 4 per GPU, T = 1024. ZeRO-1 drops the Adam state to half and needs no bucket buffers, but its reduce-scatter + all-gather run after backward, so it is 95 ms slower than DDP, which overlaps the same bytes with backward.

| TP MLP (B = 4, T = 1024, C = 768, fp32) | value |
|---|---|
| fwd + bwd, TP on 2 GPUs vs unsplit on 1 (ms) | 17.98 vs 28.09 (1.56×) |
| its two all-reduces on their own (ms) | 6.33 (2 × 12.58 MB) |
| weights per GPU (MiB) | 9.0 vs 18.0 |

Kaggle, Dec 27. TP's output and input gradient match the unsplit MLP to 2.7e-6. The two all-reduces sit between the matmuls, so nothing hides them: they are 35% of the TP MLP's time on this PCIe link, which is why the speedup is 1.56× and not 2×. With NVLink (~100 GB/s) they would be ~2%.

## Gotchas
- **A `.grad` handed to an optimizer stays allocated.** ZeRO-1 sets `local_params.grad` to the averaged slice gradient and never clears it, so 237 MiB (half the model in fp32) sits in memory between steps: 1,256 MiB measured vs 1,019 predicted. Set it to `None` after `optimizer.step()`.
- **A tied embedding finishes its gradient last.** `wte` is shared with `lm_head`, so its gradient is complete only when backward reaches the embedding lookup, and its 154.5 MB bucket is always exposed (38 ms here), whatever the bucket size.
- **DDP broadcasts every buffer at every forward** (`broadcast_buffers=True`). GPT-2's 48 MiB of causal masks cost 4.5 ms per step for nothing; pass `broadcast_buffers=False` when the buffers never change.
- **Overlap isn't free.** While NCCL kernels run, compute kernels slow down (238.5 → 261 ms per step here), because they share SMs and memory bandwidth.
- **Separate `isend` / `irecv` can deadlock on NCCL.** NCCL runs unbatched point-to-point ops one after another on one stream, so when both ranks send first, each send waits for a receive queued behind the other rank's send. Small chunks slip through NCCL's buffers, large ones hang (the CPU/gloo tests can't see it). Post each step's send and receive together with `dist.batch_isend_irecv`.
- **Don't time a barrier.** A `dist.barrier()` inside the timed region is itself a tiny collective and roughly doubled small-message times on CPU. Time the call alone and take the MAX over ranks afterwards.
- **`can_device_access_peer` True doesn't mean NCCL uses P2P.** On this PHB topology `NCCL_P2P_DISABLE=1` changed nothing; `NCCL_DEBUG=INFO` shows the transport NCCL picked.
- **nvidia-smi reports PCIe Gen 1 on an idle T4.** The link drops to Gen 1 to save power and trains back up under load; read the max generation, not the current one, when the GPU is idle.
- **A throwaway variable can hold GBs.** `_, loss = model(x, y)` keeps the logits ((4, 1024, 50304) fp32 = 786 MiB) alive until the next forward. The Dec 20 run had this bug; the measured column above subtracts it (raw values: 1,812.9 / 2,771.5 / 2,287.7 MiB). `mem_probe.py` now deletes the logits.
- **cuBLAS workspaces count as allocated memory**: 8.1 MiB per thread that runs a matmul (the forward thread and autograd's backward thread), created at the first matmul.
- **`memory_reserved` stays at the peak.** After step 2, 2.3 GB of live tensors sat in 10.0 GB reserved; nvidia-smi showed only ~139 MiB more (the CUDA context, smaller than expected thanks to lazy module loading).
- **The peak with full recomputation is not static + saved + one recomputed block + the logits gradients.** The two 786 MiB logits-sized gradient buffers are freed during the LM-head backward, before the first block is recomputed, so they never overlap: peak = 1,472.5 + 954 + 2 × 786 + ~30 = 4,028.5 MiB.
