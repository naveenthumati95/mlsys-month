# Week 2 notes: the GPU execution model, kernels, and FlashAttention

Reference numbers (T4, sm_75): 40 SMs · 8.1 TFLOP/s fp32 · 320 GB/s · L2 4 MB · per SM: max 1024 threads (32 warps), max 16 blocks, 64K registers, up to 64 KB shared memory · warp = 32 threads · DRAM transactions in 32-byte sectors.

## Day 1: the execution model

### Predictions (before running anything)
1. **Vector add, N = 2²⁶ fp32.** Bytes moved, ideal time at 320 GB/s, and the % of 320 GB/s I expect to reach (and why not 100%):
   - Bytes moved = (3N) * 4 = 12N =  805,306,368 Bytes. Because for each N, 2 Reads (x & y) and 1 Write (z) and fp32 = 4 Bytes of data
   - Ideal time at 320 GB/s = 805306368 / (320 * 10^9) = 2.51 ms
   - We expect nearly 75% of 320 GB/s as a rule of thumb. It can't be 100% because nothing can be ideal, might be due to dram properties, traffic etc..
2. **N sweep, 2¹⁰ → 2²⁸.** With a fixed cost of ~5–10 µs per launch: the N where bandwidth time = fixed cost, and the shape of the curve below and above it:
   - T(N) = t0 + 12N / B, 12N / B = t0 gives N = B*t0 / 12. So the crossover is at roughly 100,000–200,000 elements, or 1–2 MB moved.
   - Curve below: flat and Curve above: straight line with slope 1
3. **Block-size sweep at N = 2²⁶ (32 … 1024).** Resident threads per SM for each block size (limits: 1024 threads, 16 blocks per SM), and which block sizes will be slower:
   | block | blocks/SM | resident threads/SM | prediction |
   |---|---|---|---|
   | 32 | 16 | 512 | Slower, limited by blocks |
   | 64 | 16 | 1024 | Limited by both blocks and threads just exactly |
   | 128 | 8 | 1024 | Limited by threads |
   | 256 | 4 | 1024 | Limited by threads |
   | 512 | 2 | 1024 | Limited by threads |
   | 1024 | 1 | 1024 | Limited by threads |
   - At size 32, filling the SM would take 32 blocks, but only 16 are allowed, so half the thread slots stay empty.
4. **2-D row-bias add, (8192, 8192), 32 × 8 blocks.** Minimum DRAM bytes, and GB/s compared with vector add:
   - X has 8192² = 2²⁶ fp32 values, so reading it is 268 MB and writing Y is another 268 MB. b is only 32 KB, so it stays in L2/L1 and costs almost nothing from DRAM. That puts the minimum at about 537 MB, and the ideal time at 320 GB/s is about 1.7 ms. I expect about the same GB/s as vector add (around 80–90% of 320). Each warp is 32 threads along one row, so its loads are 128 contiguous bytes (4 sectors), which is fully coalesced, and the bias reads hit the cache. It might come out slightly lower because each thread does a bit more index math, but the kernel is still memory-bound, so that shouldn't matter much.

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
