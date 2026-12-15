# 02_kernels: the GPU execution model, kernels, and FlashAttention

Hand-written CUDA kernels (vector add → SGEMM 1–3), a Triton fused softmax, and a tiled FlashAttention forward in plain PyTorch, each predicted from first principles before being measured on a T4.

**Headline:** *(filled in at the end of the week: tiled FlashAttention peak memory vs naive at T = 8k; SGEMM kernel 3 as % of cuBLAS on the T4)*

## How to run
Everything CUDA runs on a T4 through [`colab.ipynb`](colab.ipynb): run the setup cells, then the cells for the day. Locally (no NVIDIA GPU) only the pure-PyTorch parts run.

- `mlsys/cuda_ext.py`: builds a `.cu` file with `torch.utils.cpp_extension.load_inline` (`-O3`, only for the current GPU's architecture), reads registers and shared memory per kernel from the binary (`cuobjdump -res-usage`), and times kernels two ways: GPU time with CUDA events (`triton.testing.do_bench`, L2 flushed) and wall time per call.
- `csrc/vec_add.cu` + `vec_add_bench.py`: 1-D vector add and 2-D row-bias add → `results/vec_add.csv`.

## Results (Tesla T4, Colab)

### Vector add and row-bias add (fp32)
| case | gpu µs | GB/s | % of 320 GB/s |
|---|---|---|---|
| vector add, N = 2²⁶, block 256 | | | |
| PyTorch a + b, N = 2²⁶ | | | |
| row-bias add, (8192, 8192), 32 × 8 | | | |
| PyTorch x + bias | | | |

## Gotchas
- Kernel launches are asynchronous: time with CUDA events or a synchronized wall-clock window, never `time.time()` around a single call.
- The first `load_inline` build in a fresh Colab session takes 1–3 minutes; later runs reuse the cached build until the `.cu` file changes.
- An error inside a kernel only surfaces at the next synchronizing call. Rerun with `CUDA_LAUNCH_BLOCKING=1` to get it at the launch that caused it.
- Colab T4 speeds drift by up to 13% between sessions: compare numbers from the same session only.
