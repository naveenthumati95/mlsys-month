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
   - The 32 thread (one warp) were at the same column but different rows, so 32 sectors of A and 1 sector of B. Total = 33 * 32 B = 1056 B.
   - For the whole matmul: warp iterations = 4096^3 / 32 = 2^31 = 2.15 billion.
   - total bytes = 2.27 TB.
   - time = 7.08 s.
   - GFLPOS/s = FLOPS / time = 2 * 4096^3 / 7.08 = 19.41 GFLOP / s
   - Most of these requests never reach DRAM: L1 catches the repeats within a block, because each 32-byte sector of A holds the values for 8 consecutive i steps and all 32 warps of the block read the same 32 rows of A, while L2 catches rows of A and columns of B that are reused by blocks on other SMs.

2. **Kernel 2 (coalesced, `threadIdx.x` along columns of C).** Same sector count; predicted speed ratio kernel 2 / kernel 1:
   - One warp now has 32 threads in the **same row** and 32 consecutive columns. The load of A[row, k] is the same address for all 32 threads, so it is a broadcast: **1 sector**. The load of B[k, col .. col+31] is 32 consecutive floats = 128 contiguous bytes: **4 sectors**, with every byte used. That is 5 sectors = **160 B per warp iteration**, against 33 sectors = 1056 B for kernel 1.
   - Same pessimistic model (every sector from DRAM): 2³¹ warp iterations × 160 B = **344 GB → 1.07 s at 320 GB/s → 128 GFLOP/s**. The pessimistic ratio is 1056 / 160 = **6.6×**.
   - Realistic numbers: neither kernel is really DRAM-bound once the caches work, so both will beat their pessimistic bounds. Kernel 1 is held back by the L1 having to serve **32 separate sectors per A load** even when they hit, which costs about 8 cycles of L1 throughput per warp-load instead of 1–2. A rough count (2³¹ warp-loads ÷ 40 SMs × ~8 cycles at ~1.3 GHz on a power-capped T4) gives about 0.3 s, so roughly **100–150 GFLOP/s for kernel 1**. Kernel 2 needs only 5 sectors per iteration, and all 32 warps of a block read the same B sectors, so most of its loads are L1 hits. It becomes limited by load/FMA instruction issue and L1 bandwidth (about 2 loads per FMA), not by DRAM. Estimate **~600–800 GFLOP/s for kernel 2**.
   - **Predicted ratio kernel 2 / kernel 1 ≈ 5–7× (best guess 6×)**. Cross-check: siboehm measured 309 → 1,987 GFLOP/s (6.4×) on an A6000, which has about 2.4× the T4's bandwidth and SM throughput, so dividing his numbers by ~2.4 gives about 130 and 830 GFLOP/s.
3. **cuBLAS (`torch.mm`, fp32) at 4096.** GFLOP/s as a % of 8.1 TFLOP/s:
   - The fp32 peak of 8.1 TFLOP/s assumes the 1,590 MHz boost clock. On Colab the T4 is capped at 70 W, so a long SGEMM runs at a lower clock, and the real ceiling is closer to 6–6.5 TFLOP/s. cuBLAS usually reaches 80–90% of what the clock allows.
   - Prediction: **~4.3–4.5 TFLOP/s, about 55% of 8.1**. Week 1's `roofline_bench.py` already measured fp32 `torch.mm` at 4096 on a T4: 4.34 TFLOP/s (54%) on Dec 10, which anchors this. A new session can drift by up to 13%.
   - That puts kernel 2 at roughly **15% of cuBLAS** and kernel 1 at about 3%.
4. **Occupancy of the 32 × 32 launch.** Blocks per SM, occupancy, and whether that means "the SM is always busy":
   - Each block is 32 × 32 = 1024 threads, and the T4 allows at most 1024 resident threads per SM, so **1 block per SM**. Registers don't bind: a filled-in build of these kernels uses 26 registers per thread, and 26 × 1024 = 26.6K, well under 64K. There is no shared memory. So the SM holds 32 of 32 possible warps: **occupancy = 100%**.
   - That is **not** the same as "the SM is always busy". Occupancy only counts resident warps. It says nothing about whether any of them is ready to issue. In kernel 1 most warps spend most cycles waiting on their A loads, so the schedulers often find no eligible warp, even at 100% occupancy.
   - With only one block per SM, there is also a gap at every block boundary: when the block's last warps finish, the SM sits idle until the next block is launched onto it. A smaller block (for example 16 × 16 = 256 threads, 4 blocks per SM) would give the same 100% occupancy without that gap.
   - Waves: a 4096² output is 128 × 128 = 16,384 blocks over 40 SMs = 409.6 waves. The last wave is 60% full, which costs under 0.1%. Wave quantization doesn't matter here.

### Measured (Colab T4, one session, commit baba6c6)
| quantity | predicted | measured |
|---|---|---|
| kernel 1 GFLOP/s @ 4096 | 19.4 (all-DRAM bound); ~100–150 with caches | **62.1** (2.21 s per call); 60.6 @ 1024, 61.8 @ 2048 |
| kernel 2 GFLOP/s @ 4096 | ~600–800 | **582** (236 ms); 689 @ 1024, 604 @ 2048 |
| kernel 2 / kernel 1 | ~6× (6.6× from sector counts) | **9.4×** @ 4096 (11.4× @ 1024, 9.8× @ 2048) |
| cuBLAS GFLOP/s @ 4096 (% of 8.1 TF) | ~4,300–4,500 (55%) | **4,179 (52%)**; 4,729 (58%) @ 2048, 2,979 @ 1024 |
| kernel 2 as % of cuBLAS @ 4096 | ~15% | **13.9%** (kernel 1: 1.5%) |
| registers/thread (k1, k2) | 26 (from a clang build) | **52, 52** (nvcc); occupancy conclusion unchanged, see check 3 |

**Where the predictions held and where they didn't.**
- **Kernel 1 landed between the two estimates:** 3.2× above the all-DRAM bound, but below the 100–150 guess. A useful way to read 62 GFLOP/s: the kernel requests 2.27 TB of sectors in total (prediction 1), and it ran in 2.21 s, so the memory system served those requests at about **1.0 TB/s**. That is about 3× DRAM bandwidth, so most requests are not going to DRAM. But it is not the near-free L1 reuse the 100–150 guess assumed either. Each warp's A load touches 32 different rows, and with 32 warps per SM that is about 1,024 different 128-byte lines (~128 KB) in play, more than the T4's L1 can hold. So the "8 consecutive k-steps from one sector" reuse is mostly lost, and nearly every A request travels to L2. Kernel 1 is effectively bound by L2 throughput for strided requests. Its speed is also flat across sizes (61–62 GFLOP/s), which fits a per-request cost rather than a data-size effect.
- **Kernel 2 was on target** (582 vs 600–800 GFLOP/s, 13.9% vs ~15% of cuBLAS). The ratio came out bigger than predicted (9.4× vs ~6×). The sector count (33 vs 5 per warp-iteration) only covers the request side. On top of that, kernel 2's requests are cache-friendly: all 32 warps of a block read the same 4 B-sectors at the same k (same 32 columns), and the A sector is a broadcast reused for 8 k-steps. So most of kernel 2's traffic is L1 hits, while kernel 1's goes to L2.
- **Kernel 2 slows as the size grows** (689 → 604 → 582). At 1024, A and B are 4 MB each, so a good share of the reused rows and columns stays in the 4 MB L2. At 4096 they are 64 MB each, so more requests fall through to DRAM.
- **cuBLAS:** 4,179 GFLOP/s at 4096 is a bit below the Week 1 number (4,340 on Dec 10). 2048 is faster (4,729) than 4096. A likely reason is the 70 W power cap: a 4096 SGEMM runs for 33 ms per call back to back, long enough for the clock to drop, while 1024 is too small to fill the GPU efficiently (2,979). This is an interpretation; clocks weren't logged.
- **Registers:** nvcc used 52 registers per thread, not the 26 from my clang build. 52 × 1024 = 53,248 ≤ 65,536, so it is still 1 block per SM and 100% occupancy. Prediction 4 stands.

### Understanding checks
1. **One warp, kernel 1 vs kernel 2.** In kernel 1 a warp is 32 consecutive rows in one column. Per k-step, its A load hits 32 addresses K × 4 = 16 KB apart: **32 sectors** for 128 useful bytes. Its B load is one address shared by all 32 threads: **1 sector**. The final C write goes to 32 rows of one column: 32 sectors, but only once per thread. In kernel 2 a warp is one row and 32 consecutive columns. Per k-step, A is one shared address (**1 sector**) and B is 128 contiguous bytes (**4 sectors**, all used), and the C write is 4 sectors. That is 33 vs 5 sector requests per k-step, 6.6× fewer. The measured 9.4× is larger because kernel 2's few sectors are also shared by the other 31 warps of its block and stay in L1, while kernel 1's 32 scattered lines per warp overflow L1 and go to L2 (≈1.0 TB/s of requests served, see above).
2. **Little's law.** Bytes in flight = bandwidth × latency. To sustain 320 GB/s with ~500 ns DRAM latency the T4 needs 320e9 × 500e-9 = **160 KB in flight** across the GPU, which is **4 KB per SM** (40 SMs). For example, 32 resident warps each with one coalesced 128-byte load outstanding is exactly 4 KB. Day 1 fits this: vector add with block 32 had only 16 resident warps per SM, half the loads in flight, and reached about half the bandwidth (137 vs 259 GB/s). It is also consistent with the row-bias add (one DRAM load per thread instead of two) reaching less than vector add.
3. **Occupancy limits.** Resident warps per SM are limited by whichever runs out first: (1) threads per SM (1024 on the T4), (2) blocks per SM (16), (3) registers (64K per SM, shared by all resident threads), (4) shared memory (up to 64 KB per SM). For **64 registers/thread and 256-thread blocks with no shared memory**: one block needs 64 × 256 = 16,384 registers, so registers allow 65,536 / 16,384 = 4 blocks. Threads allow 1024 / 256 = 4 blocks, and the block limit (16) doesn't bind. So 4 blocks = 1024 threads = 32 warps: **100% occupancy**. Today's kernels: 52 × 1024 = 53,248 registers per block, so 1 block per SM, also 100%. With 1024-thread blocks, anything above 64 registers per thread would not fit at all, and the launch would fail with "too many resources requested".
4. **When more occupancy stops helping.** Once there are enough loads in flight to saturate the bottleneck (Little's law: ~4 KB per SM for DRAM), adding warps only adds waiting. Day 1 shows the plateau: block sizes 64 to 1024 all ran at 258–261 GB/s once all 32 warp slots were filled. Higher occupancy also leaves fewer registers and less shared memory per thread. Kernels that keep more data in registers (register tiling, Day 3's kernel 4 reading) can be faster at lower occupancy, because each thread does more work per load.

## Day 3: shared-memory tiling, the matmul roofline, register blocking → SGEMM 3

### Predictions (before running anything)
1. **Kernel 3's global arithmetic intensity with BLOCK = 32.** Bytes one block loads from global memory over the whole K loop, its FLOPs, the ratio, compared with kernel 2 and with the T4's ridge point (~25 FLOP/byte). Still DRAM-bound?
   - It loads the whole respective rows and columns in both A and B, so Bytes = (32 * K + 32 * K) * 4 B = 256K B
   - We are basically multiplying a 32 X K matrix with K X 32, so FLOPs = 2 * (32 * K * 32) = 2048K B
   - AI for Kernel 3 = FLOPs / Bytes = 8 vs AI for Kernel 2 = 0.25.
   - Comparing to T4's ridge point (25 FLOP / byte) we conclude that Kernel 3 is still memory-bound.
2. **Kernel 3's GFLOP/s at 4096**, and as a % of cuBLAS. If the new bottleneck is shared memory (two shared loads per FMA), estimate that limit:
   - **Find the smallest ceiling, not just the DRAM one.** Kernel 3 is below the ridge point on paper (8 vs ~25 FLOP/byte), but three resources each cap its speed, and the tightest one wins. Clock: ~1.4 GHz, because the 70 W cap keeps a long SGEMM below the 1.59 GHz boost.
   - **DRAM ceiling:** 8 FLOP/byte × 320 GB/s = **2.56 TFLOP/s**. This assumes every tile byte comes from DRAM. Really it is higher, because L2 catches the reuse: all 128 blocks in one row of the grid load the same A tiles, and all 128 in one column load the same B tiles.
   - **Shared-memory ceiling:** in the inner loop a warp does, per `kk`, one load of `As[ty][kk]` (all 32 lanes read the same word: a broadcast, 1 access) and one load of `Bs[kk][tx]` (32 consecutive words in 32 different banks: no conflict, 1 access), then 32 FMAs = 64 FLOPs. A T4 SM serves about 1 shared-memory access per cycle (32 banks × 4 B = 128 B/cycle), so the SM gets at most 64 / 2 = 32 FLOP/cycle. × 40 SMs × 1.4 GHz = **1.79 TFLOP/s**.
   - **FMA ceiling:** 64 fp32 lanes × 2 FLOP = 128 FLOP/cycle per SM → 40 × 128 × 1.4 GHz = **7.2 TFLOP/s**. The shared-memory ceiling is only 25% of this, so shared memory, not DRAM or the FMA units, is the binding limit. That is the problem register blocking (kernel 4) solves: each shared load feeds several FMAs.
   - **From ceiling to realistic.** Three costs keep kernel 3 below 1.79 TFLOP/s. (a) Every 32-step tile starts with 2 global loads per thread and 2 shared stores. (b) With one 1024-thread block per SM, each `__syncthreads()` stalls the whole SM, so the ~500-cycle global-load latency of the next tile is not hidden behind compute: per tile the SM spends ~2,048 cycles on shared-memory reads (32 steps × 2 accesses × 32 warps) and then waits roughly 500–800 cycles for the next tile, about 70–80% useful. (c) Loop and index instructions take issue slots. Expect **~50–70% of the shared-memory ceiling**.
   - **Prediction: ~1,000 GFLOP/s at 4096 (range 850–1,250).** That is **~1.7× kernel 2** (582) and **~24% of cuBLAS** (4,179). Cross-check: siboehm saw kernel 3 run ~1.5× faster than kernel 2, which would give ~870 here, inside the range.
3. **Occupancy of kernel 3.** 1024-thread blocks plus 2 × 32 × 32 × 4 B = 8 KB of shared memory: blocks per SM, and what happens to the SM at each `__syncthreads()` with one resident block:
   - **Blocks per SM: 1.** Check each limit. Threads: 1024 per block against 1024 per SM allows 1 block. Shared memory: 8 KB per block against up to 64 KB per SM would allow 8 blocks, so it doesn't bind. Registers: a clang build of kernel 3 used 40 per thread, and nvcc used about twice clang's count on Day 2 (52 vs 26). Any count up to 64 fits, since 64 × 1024 = 65,536 is exactly the register file. **Above 64 per thread the launch would fail** with "too many resources requested", so check the D3-a register line. Blocks: 1 of 16 allowed. The thread limit binds, so it is **1 block = 32 warps = 100% occupancy**.
   - **What happens at each `__syncthreads()`:** all 32 resident warps belong to the same block, so a warp that reaches the barrier has to wait for the slowest of the other 31. Right after the first barrier of a tile everyone computes. Then comes the second barrier, then everyone issues the next tile's global loads at the same moment and waits ~500 cycles for them. During that wait no warp on the SM has anything to do, because there is no second block whose warps could compute meanwhile. So 100% occupancy here does **not** mean the latency is hidden. The SM goes idle once per tile, 128 times per block at K = 4096 (256 barriers in all).
   - **How this would normally be avoided:** with smaller blocks (for example 16 × 16 = 256 threads and 2 KB of shared memory) 4 blocks fit per SM, and while one block waits at its barrier the other three keep the SM busy. But a 16-wide tile halves the reuse (global AI drops from 8 to 4 FLOP/byte). Kernels 4–5 solve both problems by giving each thread several outputs instead of shrinking the tile.

### Measured (Colab T4, one session)
| quantity | predicted | measured |
|---|---|---|
| kernel 3 GFLOP/s @ 4096 (% of cuBLAS) | | |
| kernel 3 / kernel 2 | | |
| kernel 1, kernel 2, cuBLAS @ 4096 (same session) | — | |
| registers/thread and shared memory/block (k3) | — | |

### Understanding checks (closed book first)
1. **Checkpoint 1:** why kernel 1 is slow and what kernels 2 and 3 fix, with each one's global arithmetic intensity.
   -
2. What goes wrong without the first `__syncthreads()`? Without the second?
   -
3. Bank conflicts in kernel 3's inner loop: `As[ty][k]` and `Bs[k][tx]` for one warp.
   -
4. Why register blocking (kernel 4) raises arithmetic intensity with respect to shared memory: one paragraph with a count.
   -
5. Kernel 3 measured vs Predict 2, and which bottleneck the result points to.
   -
