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

### Measured (Colab T4, one session, commit 3259fb3)
| quantity | predicted | measured |
|---|---|---|
| vector add 2²⁶: time, GB/s (% of 320) | 2.52 ms ideal; ~75% | **3.11 ms, 259 GB/s (81%)**; PyTorch `a + b`: 3.35 ms, 240 GB/s (75%) |
| crossover N (bandwidth time = fixed cost) | 100k–200k elements (1–2 MB) | **≈ 130k elements (1.6 MB)**: between 2¹⁶ (8.2 µs, still near the floor) and 2¹⁸ (16.7 µs, clearly rising) |
| flat-region height (gpu µs / wall µs) | 5–10 µs | **gpu ≈ 5–6 µs, wall ≈ 10–12 µs** (2¹⁰ → 2¹⁶) |
| slow block sizes | only 32 (half the thread slots empty) | **only 32: 137 GB/s (53% of the others)**; 64 → 1024 all 258–261 GB/s |
| row-bias add (8192², 32 × 8) | ≈ vector add, 80–90% | **2.36 ms, 228 GB/s (71%)**: 12% below vector add; PyTorch `x + b`: 2.21 ms, 243 GB/s (76%) |
| registers/thread (vec_add, row_bias_add) | — | 12 and 12 (sm_75 ptxas build of the same kernels) |

**Where the predictions held and where they didn't.**
- Predictions 1–3 held. Large vector adds plateau at about 81% of 320 GB/s from N = 2²⁴ up (256, 259, 259.5 GB/s at 2²⁴, 2²⁶, 2²⁸), slightly above the 75% guess. 2²⁰ only reaches 231 GB/s because 12.6 MB takes about 50 µs, so the ~5 µs fixed cost is still about 10% of the time.
- The block-size sweep matched the table exactly: block 32 is the only slow one, and it runs at almost exactly half speed with half the resident warps (16 of 32). That ratio is the first hint of Day 2's latency-hiding story: for a memory-bound kernel, bandwidth scales with how many loads are in flight, and that scales with resident warps.
- Prediction 4 missed: the row-bias add reached 228 GB/s, not ~259. Its access pattern is fully coalesced, so that isn't the cause. The likely reason is bytes in flight: each vector-add thread issues two independent 4-byte DRAM loads, while each row-bias thread issues only one (the bias load hits the cache), so the same 32 resident warps keep half as many read bytes in flight. The write share is also higher (1 write per read instead of 1 per 2). PyTorch's `x + b` reaches 243 GB/s, and its elementwise kernel processes several elements per thread, which fits this explanation. This is a hypothesis, not tested yet: Little's law on Day 2 is the tool to check it.
- One surprise in the N sweep: at N = 2¹⁸ the wall time per call (11.3 µs) is *lower* than the GPU time (16.7 µs). The arrays total 3.1 MB, which fits in the T4's 4 MB L2. `do_bench` flushes L2 before each timed call, so its GPU time is a cold-DRAM number, while the back-to-back wall-clock loop reuses the same arrays and runs from a warm L2. From 2²⁰ (12.6 MB, larger than L2) the two clocks agree again (54.5 vs 51.1 µs).

### Understanding checks
1. **Indexing and the bounds check.** 1-D: `i = blockIdx.x * blockDim.x + threadIdx.x`. 2-D: `col = blockIdx.x * blockDim.x + threadIdx.x` and `row = blockIdx.y * blockDim.y + threadIdx.y`, with element (row, col) at offset `row * N + col`. The grid is rounded up with a ceiling division, so when n is not a multiple of the block size the last block has threads whose index is ≥ n. Without `if (i < n)` they read past the end of a and b and write past the end of c. That is either an illegal-address error or, worse, a silent overwrite of whatever tensor the caching allocator placed next. The correctness check covers this with n = 1, 257, 1000 and 2²⁰ + 3, and shapes like (37, 4099).
2. **Why blocks.** Threads in one block run on the same SM, so they can (a) share data through that SM's shared memory and (b) wait for each other with `__syncthreads()`. Threads in different blocks can do neither. Because blocks can't depend on each other, the block scheduler may run them in any order on any SM. A GPU with more SMs simply runs more blocks at once, so the same kernel runs unchanged on the T4's 40 SMs and the A100's 108.
3. **Divergence.** `threadIdx.x % 2 == 0` diverges: every warp has 16 even and 16 odd lanes, so the warp runs A() with the odd lanes masked off and then B() with the even lanes masked off. Both paths cost their full time, and each lane is idle for one of them. `(threadIdx.x / 32) % 2 == 0` gives the same answer for all 32 lanes of a warp (they share `threadIdx.x / 32`), so each warp takes exactly one path. Different warps taking different paths costs nothing, because warps are scheduled independently.
4. **Warp scheduler.** Each SM has 4 schedulers. Every cycle, each one picks one of its warps that is eligible (its next instruction's operands are ready and it isn't waiting on memory) and issues that instruction for all 32 lanes. Switching costs nothing because every resident warp's registers stay in the SM's register file the whole time (64K registers per SM; these kernels use 12 per thread). There is no context to save or restore, only a different warp to pick.
5. **N sweep.** From 2¹⁰ to 2¹⁶ the GPU time is flat at about 5–8 µs (the fixed cost of a launch on the GPU side) and the wall time is flat at about 10–12 µs (Python → pybind → `empty_like` → launch on the CPU side). Achieved bandwidth there is tiny: 2 GB/s at 2¹⁰ and 96 GB/s at 2¹⁶. The crossover is near 130k elements, where 12N / 259 GB/s ≈ 6 µs, inside the predicted 100k–200k. Above it, time grows linearly with N (slope 1 on the log–log plot): 2¹⁸ → 2²⁰ → 2²² → 2²⁴ take 16.7 → 54.5 → 200 → 786 µs, and bandwidth levels off at 259 GB/s, 81% of 320.
6. **Block-size sweep.** With the T4 limits (1024 threads and 16 blocks per SM), block 32 can only fill 16 × 32 = 512 thread slots (16 of 32 warps), while every block size from 64 up fills all 1024. Measured: block 32 gets 137 GB/s and the rest 258–261 GB/s, so half the warps gives about half the bandwidth. On an A100 (2048 threads and 32 blocks per SM), block 32 gives 32 × 32 = 1024 of 2048 slots, again half. Block 64 gives 32 × 64 = 2048, which is full. So the A100 sweep would have the same shape, with only block 32 slow.

## Day 2: memory hierarchy, coalescing, latency hiding, occupancy → SGEMM 1 → 2

### Predictions (before running anything)
1. **Kernel 1 (naive, `threadIdx.x` along rows of C) at M = N = K = 4096.** Sectors per warp for one inner-loop load of A and of B; total bytes if every sector came from DRAM; time at 320 GB/s; GFLOP/s (FLOPs = 2·4096³). Then why the real number will be higher (what L1/L2 catch):
   -
2. **Kernel 2 (coalesced, `threadIdx.x` along columns of C).** Same sector count; predicted speed ratio kernel 2 / kernel 1:
   -
3. **cuBLAS (`torch.mm`, fp32) at 4096.** GFLOP/s as a % of 8.1 TFLOP/s:
   -
4. **Occupancy of the 32 × 32 launch.** Blocks per SM, occupancy, and whether that means "the SM is always busy":
   -

### Measured (Colab T4, one session)
| quantity | predicted | measured |
|---|---|---|
| kernel 1 GFLOP/s @ 4096 | | |
| kernel 2 GFLOP/s @ 4096 | | |
| kernel 2 / kernel 1 | | |
| cuBLAS GFLOP/s @ 4096 (% of 8.1 TF) | | |
| registers/thread (k1, k2) | — | |

### Understanding checks (closed book first)
1. One warp's accesses to A, B and C in kernel 1 vs kernel 2 (addresses, sectors per load), and how that explains the measured speedup.
   -
2. Little's law. Bytes in flight across the T4 to reach 320 GB/s at ~500 ns DRAM latency; per SM.
   -
3. The four occupancy limits. Occupancy on the T4 for 64 registers/thread, 256-thread blocks, no shared memory.
   -
4. One reason more occupancy can stop helping.
   -
