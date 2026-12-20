# 03_dist: training memory, collectives, and parallelism

Every byte of GPT-2 training memory accounted for, the α–β cost of collectives measured on two T4s, and data / ZeRO / tensor parallelism built from scratch and checked against PyTorch.

**Headline:** *(filled in at the end of the week)*

## How to run
Days 1–2 run on one T4 through [`colab.ipynb`](colab.ipynb) (run the setup cells, then the cells for the day). Days 3–5 run on Kaggle's 2×T4 through `kaggle.ipynb`. Every distributed function is first tested on the Mac CPU with 2–4 processes (`gloo`).

- `mlsys/memcalc.py` + `tests/test_memcalc.py`: parameter count and static training memory (weights, grads, optimizer state, buffers) computed from a `GPTConfig` alone, checked against the real model and a real AdamW step.
- `mem_probe.py`: two fp32 AdamW steps of GPT-2 on the GPU; `memory_allocated` / `memory_reserved` after every phase (init, forward, backward, step, zero_grad) next to the calculator's prediction → `results/mem_probe.csv`, and a snapshot for https://pytorch.org/memory_viz → `results/mem_snapshot.pickle`.

## Results (Tesla T4)

### Static memory, GPT-2 small, fp32 + AdamW (Day 1)
| phase | predicted MiB | measured MiB |
|---|---|---|
| init | | |
| after backward (step 1) | | |
| after optimizer step (step 1) | | |
| after zero_grad (step 2) | | |
| step peak (step 1 / step 2) | — | |

## Gotchas
