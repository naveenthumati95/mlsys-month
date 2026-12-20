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

### Measured (Colab T4, one session, Dec 17)
| quantity | predicted | measured |
|---|---|---|
| kernel 3 GFLOP/s @ 4096 (% of cuBLAS) | ~1,000 (850–1,250), ~24% | **834 (22.3%)**; 947 @ 1024, 874 @ 2048 |
| kernel 3 / kernel 2 | ~1.7× (siboehm's ratio: ~1.5×) | **1.53×** @ 4096 (1.47× @ 1024, 1.53× @ 2048) |
| kernel 3 as % of the shared-memory ceiling (1.79 TF) | 50–70% | **47%** |
| kernel 1, kernel 2, cuBLAS @ 4096 (same session) | — | 62.1, 546, 3,749 GFLOP/s |
| registers/thread and shared memory/block (k3) | ≤ 64 regs (else the launch fails); 8 KB | **42 registers, 8,192 B** → 42 × 1024 = 43K ≤ 64K: 1 block/SM, 100% occupancy |

Plot: `results/sgemm.png` (GFLOP/s vs size, log scale, all four plus the fp32 peak).

**Where the predictions held and where they didn't.**
- **Ratio and % of cuBLAS were close; the absolute number was a bit low.** Kernel 3 is 1.53× kernel 2, right on siboehm's ratio, and 22% of cuBLAS against a predicted 24%. But 834 GFLOP/s is just under the predicted range, at 47% of the shared-memory ceiling instead of 50–70%.
- **This whole session ran slower than Day 2's.** cuBLAS got 3,749 GFLOP/s at 4096 today vs 4,179 yesterday (−10%), and kernel 2 got 546 vs 582 (−6%). That is the usual Colab T4 drift (up to 13%), probably a lower clock today. Adjusting for it, kernel 3 would be near 900 GFLOP/s, inside the range. Ratios within one session are still valid.
- **Kernel 3 slows down as the matrix grows (947 → 874 → 834).** A kernel limited only by shared-memory throughput would run at the same speed at every size, because the inner loop is identical. The drop means part of the time goes to waiting for tile loads from global memory, and that wait grows as fewer tiles hit in L2 (A and B are 4 MB each at 1024 vs 64 MB at 4096). That is the per-tile barrier stall from Predict 3: with one block per SM, nothing covers the global-load latency. So kernel 3 is limited by shared-memory throughput **plus** exposed load latency at the barriers, not by shared memory alone.
- **Registers:** 42, below the 64 limit. Unlike Day 2, nvcc used about the same count as the clang build (40).

### Understanding checks
1. **Checkpoint 1: why kernel 1 is slow and what kernels 2 and 3 fix.** All three do 2·M·N·K FLOPs; they differ in how many bytes they make the memory system fetch per FLOP. **Kernel 1:** a warp is 32 rows of one column, so each step its A load hits 32 addresses K floats apart (32 sectors) and its B load is a broadcast (1 sector): 33 sectors = 1,056 B requested for 64 FLOPs, **≈ 0.06 FLOP per requested byte**. The 32 scattered lines per warp overflow L1, so most of those requests go to L2: 62 GFLOP/s. **Kernel 2** swaps the mapping so a warp is one row and 32 consecutive columns: A is a broadcast (1 sector), B is 128 contiguous bytes (4 sectors), 160 B for 64 FLOPs, **≈ 0.4 FLOP/B**, and the block's 32 warps share those B sectors in L1: 546–582 GFLOP/s (9.4×). It fixes the access pattern but still loads every A and B element once per output: each thread reads 2K floats for 2K FLOPs, a global AI of **0.25 FLOP/B**. **Kernel 3** fixes the reuse: each block copies a 32 × 32 tile of A and of B into shared memory once and every thread reads it 32 times, so global traffic drops 32×, to **8 FLOP/B**. That moves the limit from global memory to shared memory (and barrier stalls): 834 GFLOP/s, 1.5× kernel 2. It is still only 22% of cuBLAS, because each FMA still needs two shared-memory reads.
2. **The two barriers.** Without the **first** `__syncthreads()`, a warp can start the inner loop before other warps have written their elements of As and Bs, so it reads stale values from the previous tile (or uninitialized memory on the first tile) and computes wrong sums. Without the **second**, a fast warp can finish its inner loop, go on to the next tile and overwrite As/Bs while slower warps are still reading the current tile, so they mix two tiles. Both bugs depend on timing, so they appear and disappear between runs and sizes.
3. **Bank conflicts in the inner loop.** A warp has one `ty` and `tx` = 0 … 31. `As[ty][kk]` is the same word for all 32 lanes: a broadcast, served in one access, no conflict. `Bs[kk][tx]` is 32 consecutive floats; word i sits in bank i mod 32, so the 32 lanes hit 32 different banks: one access, no conflict. The tile stores `As[ty][tx]` and `Bs[ty][tx]` are also 32 consecutive words. So kernel 3 has no bank conflicts. With the indices swapped (`As[tx][kk]`), the 32 lanes would read 32 words that are 32 floats apart, all in the same bank: a 32-way conflict, 32 accesses instead of 1.
4. **Why register blocking raises arithmetic intensity with respect to shared memory.** In kernel 3 each thread computes 1 output, so every FMA needs 2 shared-memory reads (one A value, one B value): 8 bytes for 2 FLOPs, **0.25 FLOP per shared byte**. In kernel 4 each thread computes TM = 8 outputs in one column. For each `kk` it reads one B value into a register and 8 A values, then does 8 FMAs that all reuse the B register: 9 reads for 8 FMAs, about 1.1 reads per FMA instead of 2, **≈ 0.44 FLOP/B**. Kernel 5 extends this to an 8 × 8 block of outputs per thread: 8 A values + 8 B values in registers feed 64 FMAs, 16 reads for 64 FMAs = 0.25 reads per FMA, **2 FLOP/B**, 8× kernel 3. Because the reused values sit in registers, which cost nothing extra to read, shared memory stops being the bottleneck and the FMA units can run closer to their peak. The price is more registers per thread, so lower occupancy.
5. **Kernel 3 vs Predict 2.** Predicted ~1,000 GFLOP/s (50–70% of the 1.79 TFLOP/s shared-memory ceiling), measured 834 (47%), or about 900 if adjusted for today's slower session. The ratio to kernel 2 (1.53×) matched. The fact that kernel 3 gets slower with size points to the second cost in Predict 2: the global loads for each new tile are not hidden, because the only block on the SM is waiting at the barrier. A shared-memory-only limit would be flat across sizes. Two remedies follow: more independent work per SM (smaller blocks, or several blocks per SM), or more FLOPs per shared-memory read and per tile (kernels 4–5).

## Day 4: the block programming model — what Triton abstracts and what it doesn't → fused softmax

Baselines in `softmax_triton.py`: **naive** = max, subtract, exp, sum, divide as separate PyTorch ops (one kernel each); **torch** = `torch.softmax`, already a hand-fused CUDA kernel; **compiled** = `torch.compile(naive)`. GB/s is effective bandwidth: 2·M·N·4 bytes (read x once, write y once) ÷ time.

### Predictions (before running anything)
1. **Bytes moved for a (4096, N) fp32 tensor.** Kernels in the naive version and the DRAM bytes each reads and writes (in units of M·N·4 B; the (M, 1) row vectors are tiny); total vs the fused kernel's 2·M·N·4 B; predicted fused speedup over naive at N = 1024:
   - eager softmax moves 16M(2*N + 1) bytes.
   - fused kernel moves 8MN bytes.
   - at N=1024, speedup = 16M(2N + 1) / 8MN = 2(2N + 1) / N = 4x
   - Per-kernel breakdown behind that count (units of MN·4 B; each (M, 1) row vector adds only 4M B): **max** reads 1, writes ≈ 0; **subtract** reads 1, writes 1; **exp** reads 1, writes 1; **sum** reads 1, writes ≈ 0; **divide** reads 1, writes 1. That is 5 full reads + 3 full writes = 8·MN·4 = 32MN B, plus 4 small row-vector transfers = 16M B, which is exactly 16M(2N + 1).
   - From bytes to time: at N = 1024 the tensor is 16 MB, so every naive op moves 16–32 MB and takes roughly 60–130 µs of DRAM time, while a launch costs only ~5–10 µs. So all five naive kernels are memory-bound, like the fused one, and the time ratio should be close to the byte ratio: **≈ 4× (range 3.5–4.5×)**. It can land slightly above 4× because the two reductions (max, sum) usually run a little below the bandwidth that an elementwise op reaches.
2. **GB/s vs N from 256 to 16384** for triton, naive, torch, compiled: where the fused kernel's advantage shrinks or the kernel slows down, and why (where does a whole row live during the computation?):
   - **Ceiling.** Day 1's vector add reached 259 GB/s (81% of 320). A softmax that reads x once and writes y once can't do better than that, so ~250 GB/s is the realistic top of the plot for every line.
   - **triton: about flat at ~240–260 GB/s from N = 1024 to 8192.** In this range the kernel is pure DRAM streaming: each row is read once, everything else happens in registers, and the result is written once.
   - **triton, small N (256–512): a bit lower, ~210 GB/s at 256 and ~230 at 512.** At N = 256 the kernel moves 2·4096·256·4 = 8 MB, which takes ~32 µs at 250 GB/s; adding the fixed ~5 µs launch cost gives 32 / 37 ≈ 86% of the ceiling. At N = 512 it moves 16 MB (~64 µs), so the launch is only ~7% and the dip almost disappears. (Latency hiding is not the problem here: 8 small programs per SM keep ~8 KB in flight, more than the ~4 KB per SM that Little's law needs.)
   - **triton, N = 16384: a small dip, ~10–20%.** This is where "where does the row live?" matters. The whole row lives in **registers**: a 64 KB row over 16 warps (512 threads) is 32 floats per thread for x alone, plus the temporaries (x − max, exp). At roughly 100 registers per thread, one program uses 512 × 100 ≈ 51K of the SM's 64K registers, so only **1 program fits per SM**. That program runs its phases one after another: load the row, reduce, exp, reduce, divide, store. While it is reducing there are no loads in flight, and no second program is there to overlap its own loads with that compute, so DRAM sits idle for part of the time. (At N = 8192, 16 floats per thread, two programs fit per SM and cover for each other, which is why the dip shows up only at 16384.) Just past 16384 (not in this sweep), the row no longer fits in registers and spills to local memory, which lives in DRAM. That is the real cliff, and the fix is the online softmax (understanding check 4).
   - **naive: ~4× below triton across the range, ~55–65 GB/s effective.** Each of its 5 kernels streams the full tensor through DRAM, whatever N is. At N = 256 two effects pull in opposite directions, so treat that point as uncertain. The 4 MB tensor is about the size of the T4's 4 MB L2, so some of naive's re-reads may hit in L2, which helps it. But it also pays 5 launches instead of 1, which hurts it.
   - **torch.softmax: about equal to triton up to ~8192, then a dip at 16384 (~20–30% below triton).** Up to N = 1024, PyTorch uses a kernel that holds the row in registers, one warp per row, which is the same idea as yours. For longer rows it uses one block per row and stages the row in shared memory, so it still reads DRAM only once. At N = 16384 the 64 KB row no longer fits in the 48 KB default shared memory per block. It then falls back to a kernel that reads the row from global memory 2–3 times (once for max, once for sum, once for the output). Most of those re-reads hit L2, so the dip is moderate, not 2–3×. (Medium confidence: this depends on PyTorch's internal dispatch thresholds.)
   - **compiled: matches triton for short rows, falls ~15–30% behind for N ≥ 2048.** For short rows, Inductor generates a "persistent reduction": the whole row is held in registers, essentially your kernel. For long rows it switches to a looped reduction that walks the row in chunks. One pass computes max and sum (online), and a second pass re-reads the row to write the output. That is 2 reads + 1 write instead of 1 + 1, which is 1.5× the bytes if both reads come from DRAM. The second read partly hits L2, so expect a loss of less than 33%.
   - **Where the fused advantage shrinks:** against naive, only at the very small end (N = 256, if L2 helps naive). Against torch and compiled, there is no advantage at all for short rows (all three are one-read-one-write kernels at the bandwidth ceiling). triton should only pull ahead for long rows, where the other two stop holding the row on-chip and go back to DRAM/L2 for it.
3. **Will `torch.compile` beat, match or lose to your kernel?** One sentence:
   - It should **match** my kernel within ~5% for N ≤ 1024, because Inductor generates essentially the same register-resident Triton kernel, and **lose by ~15–30%** for N ≥ 2048, because it switches to a looped reduction that reads each row twice.

### Measured (Colab T4, one session, Dec 19, commit 75380e0)
| quantity | predicted | measured |
|---|---|---|
| triton GB/s @ N = 1024 (% of 320) | ~250 (≈ 78%) | **227 (71%)**; flat at 227–232 from N = 512 to 16384 |
| triton / naive speedup @ N = 1024 | ≈ 4× (3.5–4.5×) | **3.94×** (582 vs 148 µs); 4.1× at 256, 3.7× at 16384 |
| torch.softmax and compiled GB/s @ N = 1024 | both ~240–250 (≈ triton) | torch **213**, compiled **227** |
| where triton slows down (N) | a little at N = 256 (launch overhead, ~86%) and a small dip at 16384 (row in registers → 1 program per SM, no overlap of load and compute) | **only at N = 256: 175 GB/s (76% of its plateau). No dip at 16384 (229).** |
| torch.softmax @ 16384 | ~20–30% below triton | **168 GB/s, 27% below triton** |
| compiled @ N ≥ 2048 | ~15–30% below triton | **equal to triton (227–233) all the way to 16384** |

Correctness (D4-a): PASS for all shapes, including non-powers of 2 and the large-input stability test. Plot: `results/softmax.png`.

**Where the predictions held and where they didn't.**
- **The byte count held almost exactly.** The fused kernel is 3.94× faster than naive at N = 1024, and 3.7–4.6× across the whole sweep (4.6× at N = 512, where naive is still partly launch-bound). Naive's effective bandwidth sits at ~60 GB/s, a quarter of triton's ~230. Every naive kernel streams at about the same real bandwidth as the fused one, so time is simply proportional to bytes moved: 8 units vs 2.
- **The absolute level was ~9% below the prediction (227 vs ~250).** Two possible reasons, which this session can't separate. First, Colab T4 sessions drift by up to 13%, and the 259 GB/s reference came from a different session (Dec 16). Second, unlike vector add, each softmax program has a short compute phase (two reductions across 128–512 threads) between its load and its store. That compute phase leaves DRAM unused for a moment. A same-session vector-add run would settle it.
- **No dip at 16384: that prediction was wrong.** My estimate of the compute phase's cost was too high. Loading one 64 KB row at an SM's share of the bandwidth (~230 GB/s ÷ 40 SMs ≈ 5.8 GB/s) takes ~11 µs, while the two reductions over 512 threads take on the order of 1 µs. So even if only one program fits per SM, DRAM idles for a few percent of the time at most. My ~100 registers per thread was also probably an overestimate. A 64 KB row still fits in registers here; the cliff is further out, past this sweep.
- **torch.softmax held: a 27% drop at N = 16384**, right in the predicted 20–30%. Its line also shows the different PyTorch kernels by row length: ~6% below triton at N = 1024–2048, ~4% above at 4096–8192 (where the row is staged in shared memory), then the drop at 16384, where a 64 KB row no longer fits in shared memory and the kernel re-reads it.
- **torch.compile matched triton everywhere: that prediction was wrong.** I expected Inductor to switch to a looped reduction that reads each row twice for long rows. It either kept the whole row in registers (a "persistent reduction") for these fixed shapes, or its second read came entirely from cache. To see which, run it once with `TORCH_LOGS=output_code` and check whether the generated kernel has a loop over the row (`for roffset in range(...)`).
- **Small N: Triton paid more launch overhead than predicted.** At N = 256 the kernel moves 8 MB, which should take ~36 µs at its plateau of ~230 GB/s. It took 48 µs, so ~11 µs went to launch, where torch.softmax spent ~4 µs (40 µs, 209 GB/s). The most likely reason is Triton's Python-side launcher (argument handling and a kernel-cache lookup on every call). `do_bench` times between CUDA events recorded around the call, so CPU launch time shows up when the kernel is this short. At N = 512 the kernel runs for 74 µs and the gap is gone.

### Understanding checks
1. **What Triton did for me, and what it left to me.** Three things I did not write that I wrote by hand in CUDA:
   - **Per-thread index math.** In CUDA every thread computed its own element from `blockIdx`, `blockDim` and `threadIdx`. Here the program has one row index (`tl.program_id(0)`) and a vector of offsets (`tl.arange`), and Triton decides which thread holds which elements.
   - **Coalesced, vectorized loads and stores.** Triton spreads the row across the 32 lanes of each warp so that one warp's load covers contiguous memory, and it uses wide vector loads.
   - **Shared memory and barriers for the reductions.** `tl.max` and `tl.sum` across 128–512 threads need warp shuffles plus a pass through shared memory with `__syncthreads()` in between. In CUDA I would have written that tree reduction by hand. Triton generates it.
   - Bounds checks are also simpler: a `mask=` on the load and store instead of an `if` in every thread.

   Decisions Triton still left to me:
   - **The grid and the work per program** (one program per row).
   - **`BLOCK_SIZE`** (the next power of 2 ≥ N, which only works while a row fits on-chip).
   - **`num_warps`.**
   - **What to fuse.**
   - **What value the masked lanes take.**
2. **Why −∞ and not 0.** The padded lanes (columns N … BLOCK_SIZE − 1) take part in both reductions.
   - **With −∞:** they can never be the max, and exp(−∞ − max) = 0, so they add nothing to the sum.
   - **With 0, the sum is wrong:** each padded lane adds exp(0 − max) > 0 to the sum, so every real output is divided by too large a denominator and the row no longer sums to 1.
   - **With 0, the max is wrong too:** if all real entries are negative, the max becomes 0 instead of the true row max. (Softmax doesn't depend on which constant you subtract, so this alone wouldn't change the result, but the sum error above already makes it wrong.)
3. **The shape of the N-sweep plot.**
   - **Triton:** for N ≥ 512 it is flat at ~230 GB/s, about 72% of 320. It is a pure streaming kernel, and its time is just 2·M·N·4 bytes ÷ bandwidth.
   - **Naive:** flat at ~60 GB/s, a quarter of that, because it moves 32MN + 16M bytes (8 full passes) against the fused kernel's 8MN bytes (2 passes): (2N + 1)·2/N ≈ 4×. "Effective GB/s" divides both by the same 2·M·N·4, so moving 4× the bytes shows up as ¼ of the bandwidth.
   - **Small N:** both lines dip, because the tensor is small (4 MB) and launch cost becomes a visible part of the time. Naive drops more (42.7 GB/s at 256), because it pays 5 launches.
4. **A row too long to fit on-chip.** Process the row in chunks of BLOCK_SIZE inside the program, in two passes.
   - **Pass 1** reads the chunks one by one and keeps a running max m and running sum ℓ, exactly as in Week 1's online softmax: m_new = max(m, max(chunk)), ℓ = ℓ·exp(m − m_new) + Σ exp(chunk − m_new).
   - **Pass 2** reads the chunks again and writes exp(x − m) / ℓ.
   - **Cost:** 2 reads + 1 write instead of 1 + 1, which is 1.5× the bytes, and the re-read may partly hit L2. In exchange there is no limit on N, because only one chunk is in registers at a time.
   - **Alternative for very long rows and few rows:** split a row across several programs that each produce a partial (m, ℓ), then combine them in a second small kernel. That is the same rescaling trick FlashAttention uses across blocks.

## Day 5: FlashAttention in depth, FA1 → FA2 → tiled forward in PyTorch

Code: `flash_fwd.py` (naive reference, SDPA, and `flash_attn_fwd`, the tiled forward in FA2 loop order: outer loop over Q blocks of 128 rows, inner loop over K/V blocks of 128, batched over B and heads), `tests/test_flash_fwd.py` (CPU). Setup for every prediction: **B = 1, nh = 12, d = 64, fp32, causal**, which is GPT-2 124M's attention shape. "Extra memory" = peak allocated during one forward minus what was allocated before it (q, k, v excluded, the output included).

### Predictions (before running anything)
1. **Peak memory.**
   - **One (B, nh, T, T) score tensor** = 1 · 12 · T² · 4 bytes = **48·T² bytes**: 48 MiB at T = 1k, 192 MiB at 2k, 768 MiB at 4k, 3 GiB at 8k, 12 GiB at 16k. It grows 4× per doubling of T.
   - **How many naive holds at once.** `(q @ kᵀ) * scale` creates the matmul result and then a scaled copy, so 2 are alive at that moment. `masked_fill` creates a new tensor while the old one is alive (2). `softmax` reads s and writes p (2). Plus the bool causal mask, T² bytes (1/48 of a score tensor). So the peak is about **2 score tensors ≈ 98·T² bytes: ~98 MiB at 1k, ~390 MiB at 2k, ~1.5 GiB at 4k, ~6.1 GiB at 8k.**
   - **Where naive fails on the 15 GB T4: T = 16k.** It needs ~24.5 GiB (one score tensor alone is 12 GiB, so the second can't be allocated). 8k still fits.
   - **Tiled.** The output O is (1, 12, T, 64) fp32 = 3 KiB · T (24 MiB at 8k), and the logsumexp is 48·T bytes (negligible). The per-block working set doesn't depend on T: a score tile is 12 · 128 · 128 · 4 = 768 KiB, and about 4–5 of them are alive at once (s, the scaled copy, the masked copy, s − m, p), plus the o accumulator (12 · 128 · 64 · 4 = 384 KiB) and a copy or two of it. That is ~4–5 MiB. **Total ≈ 3 KiB · T + ~5 MiB: ~8 MiB at 1k, ~11 at 2k, ~17 at 4k, ~29 at 8k, ~53 at 16k.** That is linear in T, so it doubles at most per doubling of T, and less at small T, where the constant part dominates.
   - **Ratio at 8k:** ~6.1 GiB vs ~29 MiB, so **naive needs ~200× more**.
   - **SDPA** (the memory-efficient kernel on a T4) never builds a score matrix either: ~output only, **~3 KiB · T (~24 MiB at 8k)**, a bit below tiled because it has no per-block PyTorch temporaries.
2. **Speed at T = 4096, causal.**
   - **Tiled: inner-loop iterations.** 4096 / 128 = 32 Q blocks. With causal skipping, Q block i visits only K/V blocks 0 … i, so there are 1 + 2 + … + 32 = **528 iterations** (non-causal would be 32² = 1,024).
   - **Tiled: launches.** Each iteration runs ~16 small PyTorch ops: matmul, scale, `arange`, the mask (diagonal tiles only), max, maximum, two subtracts, two exps, sum, two multiply-adds, the p @ v matmul. So ~8,500 launches in all. At ~8–10 µs each (Week 1 Day 3's per-op overhead on Colab) that is **~70–85 ms of CPU launch time**.
   - **Tiled: GPU work per iteration.** The two matmuls are 2 · 12 · 128 · 128 · 64 · 2 ≈ 50 MFLOP, about 12 µs at ~4 TFLOP/s. The elementwise ops each move ~1.5 MB, about 6 µs each, ~10 of them. So ~70 µs of GPU work per iteration against ~140 µs of launching. **It is launch-bound: predict ~70 ms (range 50–90).**
   - **Naive.** The two big matmuls: 2 · 2 · 12 · 4096² · 64 ≈ 52 GFLOP, ~13 ms at 4 TFLOP/s (no causal saving: naive computes the whole square and masks afterwards). The elementwise passes over 768 MiB tensors (scale, masked_fill, softmax) each read and write ~1.6 GB, ~6.5 ms each at ~250 GB/s, ~20 ms together. **Predict ~35 ms.**
   - **SDPA.** One fused kernel that skips the future half: ~26 GFLOP. The fp32 path on Turing has no tensor cores, so maybe 2–3 TFLOP/s. **Predict ~10–15 ms.**
   - **Order: SDPA < naive < tiled.** The tiled version computes half the FLOPs of naive and moves far fewer bytes, but loses anyway, because a Python loop pays a launch for every small op. That is Week 1 Day 3's overhead lesson again: the algorithm is right, and the speed only appears once the loops live inside one kernel, which is what FA2 and Triton tutorial 06 do.

### Measured (Colab T4, one session)
| quantity | predicted | measured |
|---|---|---|
| tiled vs SDPA, T = 1024, causal and non-causal | allclose, max abs diff ~1e-6 | |
| naive extra memory @ T = 8k | ~6.1 GiB | |
| tiled extra memory @ T = 8k (and @ 16k) | ~29 MiB (~53 MiB) | |
| SDPA extra memory @ T = 8k | ~24 MiB | |
| naive @ T = 16k | OOM | |
| time @ T = 4096, causal: naive / tiled / SDPA | ~35 / ~70 / ~10–15 ms | |

### Understanding checks (closed book first)
1. **Checkpoint 3:** derive the online-softmax rescaling, and FA's Θ(N²d²/M) HBM accesses.
   -
2. Every difference between FA1's and FA2's Algorithm 1, and what each one saves.
   -
3. Why FA2 parallelizes over sequence blocks, and when that matters most.
   -
4. Why the forward pass saves the logsumexp, and how the backward pass uses it.
   -
5. **Checkpoint 4:** the tiled forward passes allclose and shows O(T) extra memory. Explain the memory plot and the speed result with Predict 1 and 2.
   -

## Extra (optional): register blocking → SGEMM 4 (1-D blocktiling) and 5 (2-D blocktiling)

Not part of the Week 2 plan. Reading: siboehm, kernel 4 and kernel 5 sections (https://siboehm.com/articles/22/CUDA-MMM). Code: `csrc/sgemm.cu` (section EXTRA), run with cells X-a → X-c of `colab.ipynb`; results in `results/sgemm_k45.csv` and `results/sgemm_k45.png`.

| | kernel 3 | kernel 4 | kernel 5 |
|---|---|---|---|
| C tile per block (BM x BN), BK | 32 x 32, 32 | 64 x 64, 8 | 128 x 128, 8 |
| threads per block | 1024 | 512 | 256 |
| outputs per thread | 1 | TM = 8 (a column strip) | TM x TN = 8 x 8 |
| shared memory per block | 8 KB | 4 KB | 8 KB |

### Predictions (before running anything)
1. **Shared-memory ceiling for kernels 4 and 5.** Day 3 check 4 gives the shared-memory reads per FMA for each kernel. Turn each into a TFLOP/s ceiling the way Day 3 Predict 2 did for kernel 3 (1.79 TFLOP/s: ~1 shared access per cycle per SM, 40 SMs, ~1.4 GHz). Count per warp, not per thread: for each `dotIdx`, how many shared-memory accesses does one warp make (watch for broadcasts), and how many FMAs does it do? Compare each ceiling with the FMA ceiling (7.2 TFLOP/s) and say which one binds.
   - **How the count works.** The shared-memory pipe of a T4 SM serves one access ("wavefront") per cycle: 32 banks × 4 B. A warp's load costs one wavefront if all 32 lanes read the same word (broadcast) or 32 different banks, and n wavefronts if n different words sit in the same bank (an n-way bank conflict). The FMA units do 64 lanes × 2 = 128 FLOP/cycle per SM. Kernel 3 for comparison: per `kk` a warp makes 2 accesses for 32 FMAs = 64 FLOP, so 32 FLOP/cycle → 1.79 TFLOP/s at 40 SMs × 1.4 GHz.
   - **Kernel 4.** A warp is 32 consecutive `tid`s: one `threadRow` and 32 consecutive `threadCol`s. Per `dotIdx` it reads `Bs(dotIdx, threadCol)`: 32 consecutive words, 1 access. Then it makes 8 reads of `As(threadRow·8 + i, dotIdx)`: every lane reads the same word, so each is a broadcast, 8 accesses. That is 9 accesses for 8 FMAs per lane = 256 FMAs = 512 FLOP per warp → 512 / 9 ≈ 57 FLOP/cycle → **shared-memory ceiling ≈ 3.2 TFLOP/s** (57 × 40 × 1.4 GHz), 1.8× kernel 3's. It is still below the FMA ceiling (7.2 TFLOP/s), so **shared memory still binds**, but each access now feeds about 0.9 FMAs per lane (8 FMAs for 9 accesses) instead of kernel 3's 0.5.
   - **Kernel 5.** A warp is 32 consecutive `tid`s: `threadCol` = 0 … 15 and two values of `threadRow`. For `regM[i]` = `As((threadRow·8 + i)·8 + dotIdx)` the warp reads 2 different words (one per `threadRow`), 64 words apart, so both are in the same bank: a 2-way conflict, 2 accesses per `i`, **16 accesses for regM**. For `regN[j]` = `Bs(dotIdx·128 + threadCol·8 + j)` the 16 different words are 8 words apart, so they fall in only 4 banks (0, 8, 16, 24 + j): a 4-way conflict, 4 accesses per `j`, **32 accesses for regN**. Total 48 accesses per `dotIdx`, for 64 FMAs per lane = 2,048 FMAs = 4,096 FLOP per warp → 4,096 / 48 ≈ 85 FLOP/cycle → **shared-memory ceiling ≈ 4.8 TFLOP/s**. That is 67% of the FMA ceiling, so **shared memory still binds on paper**, because of the bank conflicts. Without them (16 accesses per `dotIdx`) it would be 256 FLOP/cycle, twice the FMA rate, and the FMA units would bind. (If nvcc turns the 8 contiguous `regN` reads into two 128-bit loads, the count drops and the ceiling rises toward the FMA ceiling.)
2. **Global arithmetic intensity of kernels 4 and 5.** Bytes one block loads from global memory per K-step and FLOPs it does in that step (as Day 3 Predict 1 did for kernel 3, 8 FLOP/byte). Is either kernel now above the T4's ridge point (~25 FLOP/byte)?
   - Per K-step a block loads a BM × BK tile of A and a BK × BN tile of B, (BM + BN)·BK·4 bytes, and does 2·BM·BN·BK FLOPs, so global AI = BM·BN / (2·(BM + BN)). It depends only on the C tile per block, not on BK. Check with kernel 3: 32·32 / (2·64) = **8 FLOP/byte**.
   - **Kernel 4:** 64·64 / (2·128) = **16 FLOP/byte** (4 KB loaded per K-step for 65,536 FLOPs). Still below the ridge point (~25), so on the DRAM roofline alone its ceiling is 16 × 320 GB/s = 5.1 TFLOP/s. That is above the 3.2 TFLOP/s shared-memory ceiling, so DRAM does not bind, especially since L2 catches the reuse between neighbouring blocks.
   - **Kernel 5:** 128·128 / (2·256) = **32 FLOP/byte** (8 KB per K-step for 262,144 FLOPs). **Above the ridge point**: the first kernel that is compute-side bound even if every byte came from DRAM (32 × 320 GB/s = 10.2 TFLOP/s > the FMA ceiling).
3. **Registers and occupancy.** Kernel 5 keeps 64 accumulators plus regM and regN per thread. Guess the registers per thread for kernels 4 and 5, and from that the blocks per SM and resident warps on the T4 (65,536 registers, 1,024 threads per SM). Will the lower occupancy hurt, given what each warp now does between barriers?
   - **Kernel 4:** 8 accumulators, one B register, plus indices and pointers, so **~35–45 registers**. Blocks per SM: threads allow 1024 / 512 = 2; registers at 40 per thread allow 3; shared memory (4 KB) allows 16. So **2 blocks/SM = 32 warps = 100% occupancy, limited by threads**. Better than kernel 3 in the way that matters: with 2 blocks per SM, when one block waits at a barrier for its next tile, the other block's warps keep computing.
   - **Kernel 5:** 64 accumulators + 8 `regM` + 8 `regN` = 80 registers before any index or address, so **~100–128 registers**. At 128 per thread a warp takes 4,096 of the 65,536 registers, so 16 warps fit: **2 blocks of 8 warps = 16 warps = 50% occupancy, limited by registers** (anything from 81 to 128 registers gives the same 2 blocks). Shared memory (8 KB) would allow 8 blocks, threads 4.
   - **Will it hurt? Not much.** Each warp now has 64 independent FMAs per `dotIdx` (instruction-level parallelism), so a warp rarely waits on its own previous instruction, and 16 warps are enough to keep the FMA and shared-memory pipes busy. The cost is at the barriers: per K-step a block does ~3,000 cycles of shared-memory work (8 warps × 8 `dotIdx` × 48 accesses) against ~500–800 cycles of global-load latency, and the second block covers most of that wait. Lower occupancy is the price of keeping more values in registers, and it is a good trade here.
4. **GFLOP/s at 4096 for kernels 4 and 5**, as a % of cuBLAS and as a multiple of kernel 3 (834 on Dec 17). Cross-check with the ratios in siboehm's table.
   - **Kernel 4:** ceiling 3.2 TFLOP/s (shared memory). Kernel 3 reached 47% of its ceiling with 1 block/SM; kernel 4 has 2 blocks/SM, so its barrier stalls are better hidden, but it spends a larger share of issue slots on index math and loop overhead. Expect ~55–65% → **~1,900 GFLOP/s at 4096 (range 1,600–2,400)**, **~2.3× kernel 3** (834), **~48% of cuBLAS** (~4,000). Cross-check: siboehm's kernel 4 is 2.84× his kernel 3, which would give ~2,370 here, inside the range.
   - **Kernel 5:** ceiling ~4.8 TFLOP/s (shared memory with the bank conflicts), FMA ceiling 7.2. The 70 W power cap also lowers the clock on FMA-heavy kernels (cuBLAS itself only reaches ~4.2 TFLOP/s, ~58% of peak). Expect ~60% of 4.8 → **~2,800 GFLOP/s at 4096 (range 2,300–3,400)**, **~1.5× kernel 4**, **~3.4× kernel 3**, **~70% of cuBLAS**. Cross-check: siboehm's kernel 5 is 1.88× his kernel 4 and 68.7% of cuBLAS; the % of cuBLAS matches, the ratio to kernel 4 should come out smaller here because the power cap squeezes the faster kernel more.
   - **Size dependence:** at n = 1024 kernel 5 has only 8 × 8 = 64 blocks for 40 SMs × 2 slots = 80 slots, so the GPU is under-filled and kernel 5 should be noticeably slower at 1024 than at 2048/4096. Kernel 4 has 256 blocks at 1024 (3.2 waves of 80), a smaller tail effect.

### Measured (Colab T4, one session, Dec 18, commit 67d3659)
| quantity | predicted | measured |
|---|---|---|
| kernel 4 GFLOP/s @ 4096 (% of cuBLAS) | ~1,900 (1,600–2,400), ~48% | **1,750 (42.2%)**; 1,928 @ 1024, 1,854 @ 2048 |
| kernel 5 GFLOP/s @ 4096 (% of cuBLAS) | ~2,800 (2,300–3,400), ~70% | **2,633 (63.4%)**; 2,578 @ 1024, 2,720 @ 2048 |
| kernel 4 / kernel 3, kernel 5 / kernel 4 | ~2.3×, ~1.5× | **1.98×, 1.50×** (kernel 5 / kernel 3 = 2.98×) |
| % of the shared-memory ceiling (k4 3.2 TF, k5 4.8 TF) | 55–65%, ~60% | **55%, 55%** |
| registers/thread → blocks/SM (k4, k5) | k4 ~35–45 → 2 blocks (32 warps); k5 ~100–128 → 2 blocks (16 warps) | **k4 66 → 1 block (16 warps, limited by registers)**; **k5 110 → 2 blocks (16 warps, limited by registers)** |
| shared memory/block (k4, k5) | 4 KB, 8 KB | 4,096 B, 8,192 B |
| cuBLAS, k1, k2, k3 @ 4096 (same session) | — | 4,151, 62.0, 569, 884 GFLOP/s |

Plot: `results/sgemm_k45.png` (GFLOP/s vs size, log scale, all six plus the fp32 peak).

**Where the predictions held and where they didn't.**
- **Both speeds landed inside the predicted ranges, a bit below the centre.** Kernel 4 reached 1,750 GFLOP/s and kernel 5 2,633, both at 55% of their shared-memory ceilings. Kernel 5 / kernel 4 = 1.50× was exactly the prediction. Kernel 4 / kernel 3 was 1.98× instead of ~2.3× (siboehm: 2.84×), and the register count explains why.
- **Kernel 4's registers were the big miss: 66, not ~40.** Most likely nvcc fully unrolls the `dotIdx` and `i` loops and loads As values into registers ahead of the FMAs that use them, which buys instruction-level parallelism but costs registers. At 66 registers a warp needs 9 × 256 = 2,304 registers, so only 28 warps fit in 65,536, which is less than the 32 warps of two 512-thread blocks. Kernel 4 therefore runs **1 block/SM (16 warps)**, not 2. With one block per SM, nothing covers the global-load wait at each barrier, the same problem kernel 3 had, and kernel 4 also slows as n grows (1,928 → 1,854 → 1,750), like kernel 3 (970 → 915 → 884).
- **Kernel 5 behaved as predicted: 110 registers, 2 blocks/SM.** With two blocks per SM, one block's barrier wait is covered by the other, and kernel 5 is flat across sizes (2,578 / 2,720 / 2,633).
- **The predicted dip for kernel 5 at n = 1024 was small: −5% vs 2048.** 64 blocks for 80 slots leaves 16 SMs with one block instead of two, but one block of 8 warps with 64 independent FMAs each still keeps an SM fairly busy. At 1024 kernel 5 reaches 85% of cuBLAS, because cuBLAS itself is weak at that size (3,042 GFLOP/s).
- **This session ran at normal speed.** cuBLAS got 4,151 GFLOP/s at 4096 (Dec 16: 4,179; Dec 17: 3,749), and kernel 3 got 884 vs 834 on Dec 17, so the Dec 17 session was the slow one.

### Understanding checks
1. Why kernel 5 is faster than kernel 4, in shared-memory accesses per FMA and in global bytes per FLOP.
   - **Shared memory.** Per `dotIdx` a kernel 4 warp makes 9 accesses for 8 warp-FMAs (1.1 per warp-FMA, 57 FLOP/cycle per SM), and a kernel 5 warp makes 48 accesses for 64 warp-FMAs (0.75 per warp-FMA, 85 FLOP/cycle), even with its bank conflicts. Kernel 3 needed 2 per warp-FMA. Holding an 8 × 8 block of outputs lets each loaded A value be reused across 8 columns and each B value across 8 rows, instead of reusing only the B value as kernel 4 does.
   - **Global memory.** The C tile per block grows from 64 × 64 to 128 × 128, so global arithmetic intensity doubles from 16 to 32 FLOP/byte: half the global bytes per FLOP, and half as many tile loads and barriers per FLOP.
   - **Occupancy.** Kernel 5 keeps 2 blocks/SM (110 registers × 256 threads), while kernel 4 drops to 1 block/SM (66 × 512), so kernel 5 also hides the barrier waits that kernel 4 exposes. Together: 1.50× at 4096.
2. Bank conflicts in kernel 5's inner loop: for one warp (tid 0 … 31), which `threadRow` and `threadCol` values does it have, and how many distinct shared-memory words does it read for `regM` and for `regN` at one `dotIdx`?
   - `threadCol = tid % 16` and `threadRow = tid / 16`, so warp 0 has `threadCol` 0 … 15 (each twice) and `threadRow` 0 and 1.
   - **regM[i]** reads `As[(threadRow·8 + i)·8 + dotIdx]`: **2 distinct words**, one per `threadRow`, 64 words apart. 64 is a multiple of 32, so both words are in the same bank: a **2-way conflict**, 2 wavefronts per load (16 for all 8 values of `i`).
   - **regN[j]** reads `Bs[dotIdx·128 + threadCol·8 + j]`: **16 distinct words** (the two `threadRow` halves read the same ones, a broadcast), 8 words apart, so they fall in only 4 banks (j, 8 + j, 16 + j, 24 + j) with 4 words each: a **4-way conflict**, 4 wavefronts per load (32 for all 8 values of `j`).
   - That is 48 wavefronts per `dotIdx` where a conflict-free layout would need 16. These conflicts are why kernel 5's ceiling is 4.8 TFLOP/s instead of the FMA ceiling (7.2), and they are what siboehm's kernel 6 (transposed As, vectorized loads) and kernel 10 (warptiling) remove.
3. What is still between kernel 5 and cuBLAS? Name two of the steps in siboehm's kernels 6–10 and the cost each one removes.
   - **Kernel 6, vectorized memory access:** global loads become 128-bit (`float4`) loads, and As is stored transposed in shared memory so that `regM` is 8 contiguous floats read with two 128-bit shared loads. This removes most of the shared-memory instructions and the 2-way conflict on As, and cuts global load instructions by 4×.
   - **Kernel 10, warptiling:** adds a level between the block tile and the thread tile, so that the 32 threads of a warp compute one contiguous warp tile. Each warp's shared reads then hit distinct banks or broadcast (no conflicts), and register reuse improves. siboehm reaches 93.7% of cuBLAS with it.
   - **Also:** kernel 9 autotunes BM, BN, BK, TM, TN for the specific GPU, and double buffering (loading the next tile into a second shared buffer while computing the current one) hides the global-load latency at the barriers, which matters most when only 1–2 blocks fit per SM.
