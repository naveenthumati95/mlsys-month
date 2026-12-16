# 02_kernels: the GPU execution model, kernels, and FlashAttention

Hand-written CUDA kernels (vector add → SGEMM 1–3), a Triton fused softmax, and a tiled FlashAttention forward in plain PyTorch, each predicted from first principles before being measured on a T4.

**Headline:** *(filled in at the end of the week: tiled FlashAttention peak memory vs naive at T = 8k; SGEMM kernel 3 as % of cuBLAS on the T4)*

## How to run
Everything CUDA runs on a T4 through [`colab.ipynb`](colab.ipynb): run the setup cells, then the cells for the day. Locally (no NVIDIA GPU) only the pure-PyTorch parts run.

- `mlsys/cuda_ext.py`: builds a `.cu` file with `torch.utils.cpp_extension.load_inline` (`-O3`, only for the current GPU's architecture), reads registers and shared memory per kernel from the binary (`cuobjdump -res-usage`), and times kernels two ways: GPU time with CUDA events (`triton.testing.do_bench`, L2 flushed) and wall time per call.
- `csrc/vec_add.cu` + `vec_add_bench.py`: 1-D vector add and 2-D row-bias add → `results/vec_add.csv`.
- `csrc/sgemm.cu` + `sgemm_bench.py`: SGEMM kernel 1 (naive), kernel 2 (coalesced) vs cuBLAS → `results/sgemm.csv`.

## Results (Tesla T4, Colab)

### Vector add and row-bias add (fp32, Dec 16, one session)
Bytes counted as the minimum DRAM traffic: 12 B/element for c = a + b, 8 B/element (+ the 32 KB bias once) for y = x + bias. GPU time from CUDA events with L2 flushed (`do_bench`, median).

| case | gpu µs | GB/s | % of 320 GB/s |
|---|---|---|---|
| vector add, N = 2²⁶, block 256 | 3,109 | 259 | 81% |
| PyTorch `a + b`, N = 2²⁶ | 3,350 | 240 | 75% |
| row-bias add, (8192, 8192), 32 × 8 | 2,355 | 228 | 71% |
| PyTorch `x + bias` | 2,206 | 243 | 76% |

**N sweep (block 256):** flat at ~5–8 µs GPU time and ~10–12 µs wall time per call up to N = 2¹⁶ (launch-bound), crossover near N ≈ 130k elements (1.6 MB), then linear in N with bandwidth leveling off at 256–260 GB/s from N = 2²⁴.

**Block-size sweep (N = 2²⁶):**

| block | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|
| resident warps / SM (of 32) | 16 | 32 | 32 | 32 | 32 | 32 |
| GB/s | 137 | 261 | 259 | 259 | 259 | 258 |

Block 32 hits the 16-blocks-per-SM limit, leaving half the warp slots empty, and gets about half the bandwidth: a memory-bound kernel needs enough warps in flight to keep DRAM busy.

## Gotchas
- Kernel launches are asynchronous: time with CUDA events or a synchronized wall-clock window, never `time.time()` around a single call.
- The first `load_inline` build in a fresh Colab session takes 1–3 minutes; later runs reuse the cached build until the `.cu` file changes.
- An error inside a kernel only surfaces at the next synchronizing call. Rerun with `CUDA_LAUNCH_BLOCKING=1` to get it at the launch that caused it.
- Colab T4 speeds drift by up to 13% between sessions: compare numbers from the same session only.
- `do_bench` flushes L2 before each call, so its GPU time is a cold-DRAM number. A back-to-back wall-clock loop over arrays that fit in the T4's 4 MB L2 (N = 2¹⁸: 3.1 MB) runs from a warm cache and can come out *faster* than the GPU time (11.3 vs 16.7 µs). Use the L2-flushed number for bandwidth.
