# 03_dist: training memory, collectives, and parallelism

Every byte of GPT-2 training memory accounted for, the α–β cost of collectives measured on two T4s, and data / ZeRO / tensor parallelism built from scratch and checked against PyTorch.

**Headline:** *(filled in at the end of the week)*

## How to run
Days 1–2 run on one T4 through [`colab.ipynb`](colab.ipynb) (run the setup cells, then the cells for the day). Days 3–5 run on Kaggle's 2×T4 through `kaggle.ipynb`. Every distributed function is first tested on the Mac CPU with 2–4 processes (`gloo`).

- `mlsys/memcalc.py` + `tests/test_memcalc.py`: parameter count and static training memory (weights, grads, optimizer state, buffers) computed from a `GPTConfig` alone, checked against the real model and a real AdamW step.
- `mem_probe.py`: two fp32 AdamW steps of GPT-2 on the GPU; `memory_allocated` / `memory_reserved` after every phase (init, forward, backward, step, zero_grad) next to the calculator's prediction → `results/mem_probe.csv`, and a snapshot for https://pytorch.org/memory_viz → `results/mem_snapshot.pickle`.

## Results (Tesla T4)

### Static memory, GPT-2 small, fp32 + AdamW (Day 1, Dec 20, B = 4, T = 1024, MiB of `memory_allocated`)
Prediction from `static_memory` (124,475,904 params × 16 B + 48 MiB of causal-mask buffers). The ~30 MiB above the prediction from backward on is two 8.1 MiB cuBLAS workspaces plus allocator rounding.

| phase | predicted MiB | measured MiB |
|---|---|---|
| init | 522.8 | 526.7 |
| after backward (step 1) | 997.7 | 1,026.9 |
| after optimizer step (step 1) | 1,947.4 | 1,985.5 |
| after zero_grad (step 2) | 1,472.5 | 1,501.7 |
| step peak (step 1 / step 2) | — | 8,323.7 / 9,292.0 |

## Gotchas
- **A throwaway variable can hold GBs.** `_, loss = model(x, y)` keeps the logits ((4, 1024, 50304) fp32 = 786 MiB) alive until the next forward. The Dec 20 run had this bug; the measured column above subtracts it (raw values: 1,812.9 / 2,771.5 / 2,287.7 MiB). `mem_probe.py` now deletes the logits.
- **cuBLAS workspaces count as allocated memory**: 8.1 MiB per thread that runs a matmul (the forward thread and autograd's backward thread), created at the first matmul.
- **`memory_reserved` stays at the peak.** After step 2, 2.3 GB of live tensors sat in 10.0 GB reserved; nvidia-smi showed only ~139 MiB more (the CUDA context, smaller than expected thanks to lazy module loading).
