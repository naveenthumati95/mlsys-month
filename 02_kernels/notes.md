# Week 2 notes: the GPU execution model, kernels, and FlashAttention

Reference numbers (T4, sm_75): 40 SMs · 8.1 TFLOP/s fp32 · 320 GB/s · L2 4 MB · per SM: max 1024 threads (32 warps), max 16 blocks, 64K registers, up to 64 KB shared memory · warp = 32 threads · DRAM transactions in 32-byte sectors.

## Day 1: the execution model

### Predictions (before running anything)
1. **Vector add, N = 2²⁶ fp32.** Bytes moved, ideal time at 320 GB/s, and the % of 320 GB/s I expect to reach (and why not 100%):
   -
2. **N sweep, 2¹⁰ → 2²⁸.** With a fixed cost of ~5–10 µs per launch: the N where bandwidth time = fixed cost, and the shape of the curve below and above it:
   -
3. **Block-size sweep at N = 2²⁶ (32 … 1024).** Resident threads per SM for each block size (limits: 1024 threads, 16 blocks per SM), and which block sizes will be slower:
   | block | blocks/SM | resident threads/SM | prediction |
   |---|---|---|---|
   | 32 | | | |
   | 64 | | | |
   | 128 | | | |
   | 256 | | | |
   | 512 | | | |
   | 1024 | | | |
4. **2-D row-bias add, (8192, 8192), 32 × 8 blocks.** Minimum DRAM bytes, and GB/s compared with vector add:
   -

### Measured (Colab T4, one session)
| quantity | predicted | measured |
|---|---|---|
| vector add 2²⁶: GB/s (% of 320) | | |
| crossover N | | |
| flat-region height (gpu µs / wall µs) | | |
| slow block sizes | | |
| row-bias add GB/s | | |
| ptxas registers/thread (vec_add, row_bias_add) | — | |

### Understanding checks (closed book first)
1. Global index for a 1-D launch, and row/col for a 2-D launch. What goes wrong without the bounds check?
   -
2. Why blocks instead of one flat array of threads? Two things threads in one block can do that threads in different blocks can't, and why that restriction lets one kernel run on GPUs with different SM counts.
   -
3. `if (threadIdx.x % 2 == 0)` vs `if ((threadIdx.x / 32) % 2 == 0)`: which diverges, what divergence costs, and why the other is free.
   -
4. What a warp scheduler does every cycle, and why switching warps is free.
   -
5. The N-sweep plot with numbers: flat region and its height, crossover vs prediction, large-N GB/s as % of 320.
   -
6. The block-size sweep via resident threads per SM, and what the same sweep would look like on an A100 (2048 threads, 32 blocks per SM).
   -
