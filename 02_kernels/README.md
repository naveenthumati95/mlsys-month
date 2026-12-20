# 02_kernels: the GPU execution model, kernels, and FlashAttention

Hand-written CUDA kernels (vector add → SGEMM kernels 1–5), a Triton fused softmax, and a tiled FlashAttention forward in plain PyTorch, each predicted from first principles before being measured on a T4.

**Headline (Tesla T4):**
- **Tiled FlashAttention forward** (plain PyTorch, FA2 loop order, online softmax, causal block skipping): **27.8 MiB of extra memory at T = 8k vs 6.1 GiB for naive attention (224× less)**, and it still runs at T = 16k, where naive attention runs out of memory. Exact: allclose vs `scaled_dot_product_attention`.
- **SGEMM from scratch:** shared-memory tiling (kernel 3) reaches 834 GFLOP/s = 22% of cuBLAS at n = 4096. Register blocking (kernel 5) reaches **2,633 GFLOP/s = 63% of cuBLAS**, 42× the naive kernel.
- **Fused softmax in Triton:** ~230 GB/s (72% of DRAM peak), 3.9× faster than the unfused PyTorch ops, and on par with `torch.compile`.

## How to run
Everything CUDA runs on a T4 through [`colab.ipynb`](colab.ipynb): run the setup cells, then the cells for the day. Locally (no NVIDIA GPU) only the pure-PyTorch parts run.

- `mlsys/cuda_ext.py`: builds a `.cu` file with `torch.utils.cpp_extension.load_inline` (`-O3`, only for the current GPU's architecture), reads registers and shared memory per kernel from the binary (`cuobjdump -res-usage`), and times kernels two ways: GPU time with CUDA events (`triton.testing.do_bench`, L2 flushed) and wall time per call.
- `csrc/vec_add.cu` + `vec_add_bench.py`: 1-D vector add and 2-D row-bias add → `results/vec_add.csv`.
- `csrc/sgemm.cu` + `sgemm_bench.py`: SGEMM kernel 1 (naive), kernel 2 (coalesced), kernel 3 (shared-memory tiles) vs cuBLAS → `results/sgemm.csv`, `results/sgemm.png`. Extra: kernel 4 (1-D register blocking) and kernel 5 (2-D register blocking) → `results/sgemm_k45.csv`, `results/sgemm_k45.png`. The bench prints registers, shared memory and blocks per SM for every kernel.
- `softmax_triton.py`: row softmax as one fused Triton kernel vs naive PyTorch ops, `torch.softmax` and `torch.compile` → `results/softmax.csv`, `results/softmax.png`.
- `flash_fwd.py` + `tests/test_flash_fwd.py`: tiled FlashAttention forward in plain PyTorch (FA2 loop order, online softmax, causal block skipping) vs naive attention and SDPA: correctness, peak memory vs T, time at T = 4096 → `results/flash_mem.csv`, `results/flash_mem.png`. The tests run on CPU.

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

### SGEMM kernels 1–2 vs cuBLAS (fp32, square, Dec 16, one session)
GFLOP/s = 2n³ / GPU time (CUDA events, L2 flushed, median). Both kernels: 32 × 32 blocks, 52 registers/thread, 1 block/SM, 100% occupancy.

| n | cuBLAS GFLOP/s | kernel 1 (naive) | kernel 2 (coalesced) | k2 / k1 | k2 % of cuBLAS |
|---|---|---|---|---|---|
| 1024 | 2,979 | 60.6 | 689 | 11.4× | 23.1% |
| 2048 | 4,729 | 61.8 | 604 | 9.8× | 12.8% |
| 4096 | 4,179 | 62.1 | 582 | 9.4× | 13.9% |

Only the thread → element mapping differs between kernels 1 and 2. Kernel 1's warps read A down a column (32 sectors per load, mostly served from L2 at ~1 TB/s); kernel 2's warps read B along a row (4 sectors, shared by the whole block in L1).

### SGEMM kernels 1–3 vs cuBLAS (fp32, square, Dec 17, one session)
![SGEMM GFLOP/s vs size](results/sgemm.png)

| n | cuBLAS | kernel 1 (naive) | kernel 2 (coalesced) | kernel 3 (shared-memory tiles) | k3 / k2 | k3 % of cuBLAS |
|---|---|---|---|---|---|---|
| 1024 | 3,684 | 61.2 | 645 | 947 | 1.47× | 25.7% |
| 2048 | 4,297 | 61.9 | 570 | 874 | 1.53× | 20.3% |
| 4096 | 3,749 | 62.1 | 546 | 834 | 1.53× | 22.3% |

Kernel 3: 42 registers/thread, 8 KB shared memory/block, 1 block/SM. Each block copies 32 × 32 tiles of A and B into shared memory and reuses each element 32 times, raising global arithmetic intensity from 0.25 to 8 FLOP/byte. Its new limits are shared-memory throughput (two shared reads per FMA cap it at ~1.8 TFLOP/s on the T4) and the global-load latency exposed at each tile barrier, which is why it slows slightly as n grows. This session ran ~10% slower than Dec 16 (cuBLAS 3,749 vs 4,179 at 4096): compare ratios within a session.

### Extra: SGEMM kernels 4–5 (register blocking) vs kernels 1–3 and cuBLAS (fp32, square, Dec 18, one session)
![SGEMM kernels 1-5 GFLOP/s vs size](results/sgemm_k45.png)

| n | cuBLAS | k1 (naive) | k2 (coalesced) | k3 (smem tiles) | k4 (1-D blocktiling) | k5 (2-D blocktiling) | k5 % of cuBLAS |
|---|---|---|---|---|---|---|---|
| 1024 | 3,042 | 61.1 | 671 | 970 | 1,928 | 2,578 | 84.7% |
| 2048 | 4,589 | 61.7 | 592 | 915 | 1,854 | 2,720 | 59.3% |
| 4096 | 4,151 | 62.0 | 569 | 884 | 1,750 | **2,633** | **63.4%** |

At 4096: kernel 4 is 1.98× kernel 3, kernel 5 is 1.50× kernel 4, and kernel 5 is **42× kernel 1 and 3.0× kernel 3**.

| | tile (BM × BN, BK) | threads/block | outputs/thread | registers | shared memory | blocks/SM |
|---|---|---|---|---|---|---|
| kernel 4 | 64 × 64, 8 | 512 | 8 (column strip) | 66 | 4 KB | 1 (registers) |
| kernel 5 | 128 × 128, 8 | 256 | 8 × 8 | 110 | 8 KB | 2 (registers) |

Each thread keeps several outputs in registers, so a value read from shared memory feeds several FMAs: kernel 4 needs 9 shared accesses per 8 warp-FMAs and kernel 5 48 per 64, against 2 per warp-FMA for kernel 3. Global arithmetic intensity rises from 8 (k3) to 16 (k4) and 32 FLOP/byte (k5), above the T4's ridge point. Both kernels run at 55% of their shared-memory ceilings (3.2 and 4.8 TFLOP/s). Kernel 5's ceiling is set by 2-way (As) and 4-way (Bs) bank conflicts in its inner loop. Kernel 4 stays at one block per SM because of its 66 registers, so its barrier waits are exposed and it slows as n grows, like kernel 3. Kernel 5 fits two blocks per SM and is flat across sizes.

### Fused softmax in Triton vs PyTorch (fp32, M = 4096 rows, Dec 19, one session)
![Row softmax GB/s vs N](results/softmax.png)

Effective GB/s = 2·M·N·4 bytes (read x once, write y once) ÷ GPU time (CUDA events, L2 flushed, median). **naive** = max, subtract, exp, sum, divide as five PyTorch ops; **torch** = `torch.softmax`; **compiled** = `torch.compile(naive)`.

| N | triton | naive | torch | compiled | triton / naive (time) |
|---|---|---|---|---|---|
| 256 | 175 | 42.7 | 209 | 191 | 4.1× |
| 512 | 228 | 49.6 | 216 | 221 | 4.6× |
| 1024 | 227 | 57.7 | 213 | 227 | **3.9×** |
| 2048 | 229 | 59.2 | 213 | 230 | 3.9× |
| 4096 | 232 | 60.0 | 242 | 233 | 3.9× |
| 8192 | 230 | 60.9 | 236 | 227 | 3.8× |
| 16384 | 229 | 61.2 | **168** | 229 | 3.7× |

The fused kernel loads each row once into registers, does max, exp, sum and divide there, and writes once: 8MN bytes. The naive version runs five kernels that each read the full tensor and three that write it: 32MN + 16M bytes, so it is ~4× slower at every size. The Triton kernel stays at ~230 GB/s (72% of 320) up to N = 16384. `torch.compile` generates an equally good kernel. `torch.softmax` falls 27% behind at N = 16384, where a 64 KB row no longer fits in shared memory and its kernel reads the row more than once.

### Tiled FlashAttention forward vs naive attention and SDPA (fp32, B = 1, 12 heads, d = 64, causal, Dec 20, one session)
![Attention forward memory vs T](results/flash_mem.png)

Extra memory = peak allocated during one forward minus what was allocated before it (q, k, v excluded, output included). Time = GPU time per forward (CUDA events, L2 flushed, median).

| T | naive (MiB) | tiled (MiB) | SDPA (MiB) | naive / tiled |
|---|---|---|---|---|
| 1,024 | 100 | 6.45 | 3.0 | 16× |
| 2,048 | 394 | 9.49 | 6.0 | 42× |
| 4,096 | 1,564 | 15.6 | 12.0 | 100× |
| 8,192 | 6,232 | 27.8 | 24.0 | **224×** |
| 16,384 | OOM | 52.2 | 48.0 | — |

| time per forward, T = 4096 | naive | tiled | SDPA |
|---|---|---|---|
| ms | 40.7 | 262.9 | 8.5 |

Naive attention materializes the (12, T, T) score matrix and its softmax: 98·T² bytes, 4× per doubling of T, out of memory at 16k. The tiled forward keeps only m, ℓ and an un-normalized output per Q block of 128 rows plus one 128 × 128 score tile, so its extra memory is the output (3 KiB per token) plus a constant ~3.4 MiB. SDPA's is exactly the output. The tiled version is slow on purpose: its two loops are Python loops of small PyTorch ops (528 inner iterations × ~18 calls at T = 4096), so it is bound by per-call CPU cost. It shows the algorithm and the memory, and SDPA shows the speed the same algorithm reaches inside one kernel. Correctness: `tests/test_flash_fwd.py` (CPU: T not a multiple of the block size, block_q ≠ block_k, logsumexp, huge scores) and allclose vs SDPA on the T4.

## Gotchas
- Kernel launches are asynchronous: time with CUDA events or a synchronized wall-clock window, never `time.time()` around a single call.
- The first `load_inline` build in a fresh Colab session takes 1–3 minutes; later runs reuse the cached build until the `.cu` file changes.
- An error inside a kernel only surfaces at the next synchronizing call. Rerun with `CUDA_LAUNCH_BLOCKING=1` to get it at the launch that caused it.
- Colab T4 speeds drift by up to 13% between sessions: compare numbers from the same session only.
- `do_bench` flushes L2 before each call, so its GPU time is a cold-DRAM number. A back-to-back wall-clock loop over arrays that fit in the T4's 4 MB L2 (N = 2¹⁸: 3.1 MB) runs from a warm cache and can come out *faster* than the GPU time (11.3 vs 16.7 µs). Use the L2-flushed number for bandwidth.
- The Colab T4 is power-capped at 70 W: a long run of big kernels can lower the clock. cuBLAS reached 4.73 TFLOP/s at n = 2048 but 4.18 at n = 4096 in the same session.
- Register counts depend on the compiler: nvcc gave 52 registers/thread for the naive SGEMM. With 1024-thread blocks, more than 64 registers/thread would make the launch fail.
- Unrolling costs registers: nvcc most likely unrolls kernel 4's inner loops and preloads shared-memory values, giving 66 registers/thread instead of the ~40 the code suggests. With 512-thread blocks that drops it from 2 blocks/SM to 1 (registers are allocated per warp in chunks of 256). Read the `[ptxas]` line before reasoning about occupancy.
- Triton launches cost more CPU time than PyTorch's built-in ops (~11 µs vs ~4 µs here). For kernels that run only a few tens of µs (softmax at N = 256: 48 µs), that overhead shows up in the event-timed GPU time and lowers the measured bandwidth.
- A Python loop of small PyTorch ops is bound by CPU cost per call, not by the GPU: the tiled attention forward spends ~500 µs per inner iteration on Colab for ~70–100 µs of GPU work (~28 µs per PyTorch call). Event-based GPU timing includes those gaps.
