// SGEMM kernels (fp32): C = A @ B with A (M, K), B (K, N), C (M, N), all row-major.
// Built from Python by mlsys/cuda_ext.py (load_cuda); benchmarked by 02_kernels/sgemm_bench.py.
//
//   kernel 1: naive, one thread per element of C, threadIdx.x runs along the ROWS of C
//   kernel 2: naive, one thread per element of C, threadIdx.x runs along the COLUMNS of C (coalesced)
//   kernel 3: shared-memory tiling, same thread → element mapping as kernel 2
//   kernel 4 (extra): 1-D blocktiling, each thread computes a column strip of TM = 8 elements of C
//   kernel 5 (extra): 2-D blocktiling, each thread computes a TM x TN = 8 x 8 block of C
//
// Kernels 1-3 use 32 x 32 = 1024-thread blocks and do identical math; only the thread → element mapping
// differs. Kernels 4-5 (register blocking, after siboehm's kernels 4 and 5) use 1-D blocks of 512 and 256
// threads; see the section marked EXTRA below.
// Row-major: element (r, c) of an (R, C) matrix is at offset r * C + c.
// The placeholder lines marked TODO(you) compile but give wrong answers, so the bench's correctness
// check fails until they are filled in.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_INPUT(x)                                                                        \
    TORCH_CHECK((x).is_cuda() && (x).is_contiguous() && (x).scalar_type() == torch::kFloat32, \
                #x " must be a contiguous fp32 CUDA tensor")

inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a + b - 1) / b; }

constexpr int BS = 32;  // block is BS x BS threads

// ------------------------------------------------------------------------------------------------
// Kernel 1: naive. The grid's x dimension covers the M rows of C, its y dimension the N columns,
// so consecutive threadIdx.x values in a warp get consecutive ROWS (and the same column).

__global__ void sgemm_k1_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    // TODO(you): row of C from the .x indices, column of C from the .y indices.
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    // TODO(you): bounds check on row and col; then the dot product of row `row` of A with column `col`
    // of B over k = 0 .. K-1 (accumulate in a float register), and write it to C at (row, col).
    if (row < M && col < N)
    {
        float acc = 0.0f;
        for (int k = 0; k < K; k++)
        {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
    return;
}

// ------------------------------------------------------------------------------------------------
// Kernel 2: coalesced. The grid's x dimension covers the N columns of C, its y dimension the M rows,
// so consecutive threadIdx.x values in a warp get consecutive COLUMNS (and the same row).

__global__ void sgemm_k2_coalesced(const float* A, const float* B, float* C, int M, int N, int K) {
    // TODO(you): column of C from the .x indices, row of C from the .y indices.
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    // TODO(you): same bounds check, dot product and write as kernel 1.
    if (row < M && col < N)
    {
        float acc = 0.0f;
        for (int k = 0; k < K; k++)
        {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
    return;
}

// ------------------------------------------------------------------------------------------------
// Kernel 3: shared-memory tiling. Same mapping as kernel 2 (one thread per element of C, threadIdx.x
// along columns). The block walks along K one BS-wide tile at a time: for each tile, the whole block
// copies a BS x BS tile of A (rows of this block, columns t .. t+BS-1) and a BS x BS tile of B
// (rows t .. t+BS-1, columns of this block) into shared memory, and then every thread reads its row of
// As and its column of Bs from shared memory instead of from global memory.
// Each thread loads exactly one element of each tile: element (ty, tx) of the tile.
// No thread may return early: every thread of the block must reach every __syncthreads().

__global__ void sgemm_k3_smem(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BS][BS];
    __shared__ float Bs[BS][BS];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * BS + ty;  // row of C (and of A) this thread owns
    int col = blockIdx.x * BS + tx;  // column of C (and of B) this thread owns
    float acc = 0.0f;

    for (int t = 0; t < K; t += BS) {  // t = first k index covered by this tile
        // TODO(you): As[ty][tx] = element (row, t + tx) of A, or 0.0f if that element is outside A.
        As[ty][tx] = (row < M && t + tx < K) ? A[row * K + t + tx] : 0.0f;
        // TODO(you): Bs[ty][tx] = element (t + ty, col) of B, or 0.0f if that element is outside B.
        Bs[ty][tx] = (t + ty < K && col < N) ? B[(t + ty) * N + col] : 0.0f;
        // TODO(you): barrier, so the whole tile is loaded before anyone reads it.
        __syncthreads();
        // TODO(you): accumulate this tile's part of the dot product into acc, reading only As and Bs
        // (loop over the BS positions of the tile).
        for (int i = 0; i < BS; i++)
        {
            acc += As[ty][i] * Bs[i][tx];
        }
        // TODO(you): barrier, so nobody overwrites As/Bs with the next tile while others still read them.
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

// ================================================================================================
// EXTRA (optional, beyond the Week 2 plan): register blocking, after siboehm's kernels 4 and 5.
//
// Kernel 3 computes one output per thread, so every FMA needs two shared-memory reads. Kernels 4 and 5
// keep kernel 3's loop (copy a tile of A and a tile of B into shared memory, barrier, compute, barrier)
// but give each thread SEVERAL outputs of C, kept in a register array. A value read from shared memory
// into a register is then reused for several FMAs, so fewer shared-memory reads are needed per FMA.
//
// Conventions for both kernels:
// - The block is 1-D (blockDim.x = THREADS) and tid = threadIdx.x. The block computes the BM x BN tile of C
//   whose top-left element is (cRow, cCol); it walks along K in steps of BK.
// - The shared tiles are flat row-major arrays: As is BM x BK, element (r, c) at As[r * BK + c];
//   Bs is BK x BN, element (r, c) at Bs[r * BN + c].
// - Consecutive tid values must get consecutive COLUMNS (of the tile they load, and of C), so that a
//   warp's global loads and stores are coalesced and its Bs reads hit different banks.
// - A load from outside A or B stores 0.0f into the tile, and a write outside C is skipped, so any
//   M, N, K works (the correctness check uses odd and thin shapes, as for kernels 1-3).
// - Every thread must reach every __syncthreads(): no early return.

// ------------------------------------------------------------------------------------------------
// Kernel 4: 1-D blocktiling. BM x BN = 64 x 64 tile of C per block, BK = 8, and 512 threads, so each
// thread owns TM = 8 outputs: rows threadRow * TM .. threadRow * TM + TM - 1 of ONE column threadCol of
// the tile. Per K-step each thread loads exactly one element of As (64 x 8 = 512 elements) and one of
// Bs (8 x 64 = 512). In the inner loop, for each dotIdx it reads one Bs value into a register and uses
// it for TM FMAs.

namespace k4 {
constexpr int BM = 64, BN = 64, BK = 8, TM = 8;
constexpr int THREADS = BM * BN / TM;  // 512
}  // namespace k4

__global__ void sgemm_k4_blocktile1d(const float* A, const float* B, float* C, int M, int N, int K) {
    using namespace k4;
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int cRow = blockIdx.y * BM;  // first row of C (and of A) covered by this block
    const int cCol = blockIdx.x * BN;  // first column of C (and of B) covered by this block
    const int tid = threadIdx.x;       // 0 .. THREADS - 1

    // TODO(you): the outputs this thread owns. threadCol = its column in the C tile (0 .. BN - 1) and
    // threadRow = which strip of TM rows (0 .. BM / TM - 1), with consecutive tid → consecutive threadCol.
    int threadCol = tid % BN;
    int threadRow = tid / BN;
    // TODO(you): the element of each tile this thread loads, with consecutive tid → consecutive columns.
    // As is BM x BK: innerColA in 0 .. BK - 1 and innerRowA in 0 .. BM - 1.
    // Bs is BK x BN: innerColB in 0 .. BN - 1 and innerRowB in 0 .. BK - 1.
    int innerRowA = tid / BK, innerColA = tid % BK;
    int innerRowB = tid / BN, innerColB = tid % BN;

    float acc[TM] = {0.0f};  // this thread's TM outputs, in registers

    for (int t = 0; t < K; t += BK) {  // t = first k index covered by this tile
        // TODO(you): As(innerRowA, innerColA) = element (cRow + innerRowA, t + innerColA) of A, or 0.0f outside A.
        As[innerRowA * BK + innerColA] =
            (cRow + innerRowA < M && t + innerColA < K) ? A[(cRow + innerRowA) * K + t + innerColA] : 0.0f;
        // TODO(you): Bs(innerRowB, innerColB) = element (t + innerRowB, cCol + innerColB) of B, or 0.0f outside B.
        Bs[innerRowB * BN + innerColB] =
            (t + innerRowB < K && cCol + innerColB < N) ? B[(t + innerRowB) * N + cCol + innerColB] : 0.0f;
        // TODO(you): barrier, so both tiles are complete before anyone reads them.
        __syncthreads();
        for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
            // TODO(you): read Bs(dotIdx, threadCol) into a register once; then for i = 0 .. TM - 1 add
            // As(threadRow * TM + i, dotIdx) times that register into acc[i].
            float tmpB = Bs[dotIdx * BN + threadCol];
            for (int i = 0; i < TM; ++i) {
                acc[i] += As[(threadRow * TM + i) * BK + dotIdx] * tmpB;
            }
        }
        // TODO(you): barrier, so nobody overwrites As/Bs with the next tile while others still read them.
        __syncthreads();
    }
    // TODO(you): for i = 0 .. TM - 1, write acc[i] to C at (cRow + threadRow * TM + i, cCol + threadCol),
    // skipping elements outside C.
    for (int i = 0; i < TM; ++i) {
        int row = cRow + threadRow * TM + i, col = cCol + threadCol;
        if (row < M && col < N) C[row * N + col] = acc[i];
    }
}

// ------------------------------------------------------------------------------------------------
// Kernel 5: 2-D blocktiling. BM x BN = 128 x 128 tile of C per block, BK = 8, and 256 threads arranged as
// a (BM / TM) x (BN / TN) = 16 x 16 grid over the tile, so each thread owns a TM x TN = 8 x 8 block of C:
// rows threadRow * TM .. + TM - 1, columns threadCol * TN .. + TN - 1, accumulated in acc[i * TN + j].
// The tiles now have more elements than the block has threads (As: 128 x 8 = 1024, Bs: 8 x 128 = 1024),
// so each thread loads 4 elements of each, in a loop that moves down the tile by a fixed number of rows
// (strideA, strideB) per step. In the inner loop, for each dotIdx a thread reads TM values of As into
// regM and TN values of Bs into regN, and then does all TM x TN products between them (an outer product).

namespace k5 {
constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
constexpr int THREADS = (BM / TM) * (BN / TN);  // 256
}  // namespace k5

__global__ void sgemm_k5_blocktile2d(const float* A, const float* B, float* C, int M, int N, int K) {
    using namespace k5;
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int cRow = blockIdx.y * BM;
    const int cCol = blockIdx.x * BN;
    const int tid = threadIdx.x;  // 0 .. THREADS - 1

    // TODO(you): the TM x TN block this thread owns: threadCol in 0 .. BN / TN - 1 and threadRow in
    // 0 .. BM / TM - 1, with consecutive tid → consecutive threadCol.
    int threadCol = tid % (BN / TN);
    int threadRow = tid / (BN / TN);
    // All THREADS threads together fill strideA full rows of As (and strideB full rows of Bs) per load step.
    constexpr int strideA = THREADS / BK;  // 32 rows of As per step → 4 steps to fill BM = 128 rows
    constexpr int strideB = THREADS / BN;  // 2 rows of Bs per step → 4 steps to fill BK = 8 rows
    // TODO(you): the element this thread loads in the FIRST load step of each tile, with consecutive tid →
    // consecutive columns. As: innerColA in 0 .. BK - 1, innerRowA in 0 .. strideA - 1.
    // Bs: innerColB in 0 .. BN - 1, innerRowB in 0 .. strideB - 1.
    int innerRowA = tid / BK, innerColA = tid % BK;
    int innerRowB = tid / BN, innerColB = tid % BN;

    float acc[TM * TN] = {0.0f};  // this thread's 64 outputs, in registers
    float regM[TM];               // TM values of one column of As
    float regN[TN];               // TN values of one row of Bs

    for (int t = 0; t < K; t += BK) {
        for (int off = 0; off < BM; off += strideA) {
            // TODO(you): As(innerRowA + off, innerColA) = element (cRow + innerRowA + off, t + innerColA) of A,
            // or 0.0f outside A.
            int r = cRow + innerRowA + off, c = t + innerColA;
            As[(innerRowA + off) * BK + innerColA] = (r < M && c < K) ? A[r * K + c] : 0.0f;
        }
        for (int off = 0; off < BK; off += strideB) {
            // TODO(you): Bs(innerRowB + off, innerColB) = element (t + innerRowB + off, cCol + innerColB) of B,
            // or 0.0f outside B.
            int r = t + innerRowB + off, c = cCol + innerColB;
            Bs[(innerRowB + off) * BN + innerColB] = (r < K && c < N) ? B[r * N + c] : 0.0f;
        }
        // TODO(you): barrier.
        __syncthreads();
        for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
            // TODO(you): regM[i] = As(threadRow * TM + i, dotIdx) for i = 0 .. TM - 1, and
            // regN[j] = Bs(dotIdx, threadCol * TN + j) for j = 0 .. TN - 1.
            for (int i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
            for (int j = 0; j < TN; ++j) regN[j] = Bs[dotIdx * BN + threadCol * TN + j];
            // TODO(you): acc[i * TN + j] += regM[i] * regN[j] for every i, j (TM x TN FMAs, no shared reads).
            for (int i = 0; i < TM; ++i) {
                for (int j = 0; j < TN; ++j) {
                    acc[i * TN + j] += regM[i] * regN[j];
                }
            }
        }
        // TODO(you): barrier.
        __syncthreads();
    }
    // TODO(you): write acc[i * TN + j] to C at (cRow + threadRow * TM + i, cCol + threadCol * TN + j) for
    // every i, j, skipping elements outside C.
    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
            int row = cRow + threadRow * TM + i, col = cCol + threadCol * TN + j;
            if (row < M && col < N) C[row * N + col] = acc[i * TN + j];
        }
    }
}

// ------------------------------------------------------------------------------------------------

torch::Tensor sgemm(torch::Tensor A, torch::Tensor B, int64_t kernel) {
    CHECK_INPUT(A);
    CHECK_INPUT(B);
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(1) == B.size(0), "need A (M, K) and B (K, N)");
    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = torch::empty({M, N}, A.options());
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 block(BS, BS);
    if (kernel == 1) {
        dim3 grid(cdiv(M, BS), cdiv(N, BS));  // x over rows, y over columns
        sgemm_k1_naive<<<grid, block, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else if (kernel == 2) {
        dim3 grid(cdiv(N, BS), cdiv(M, BS));  // x over columns, y over rows
        sgemm_k2_coalesced<<<grid, block, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else if (kernel == 3) {
        dim3 grid(cdiv(N, BS), cdiv(M, BS));  // x over columns, y over rows (as kernel 2)
        sgemm_k3_smem<<<grid, block, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else if (kernel == 4) {
        dim3 grid(cdiv(N, k4::BN), cdiv(M, k4::BM));  // x over column tiles, y over row tiles
        sgemm_k4_blocktile1d<<<grid, k4::THREADS, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else if (kernel == 5) {
        dim3 grid(cdiv(N, k5::BN), cdiv(M, k5::BM));
        sgemm_k5_blocktile2d<<<grid, k5::THREADS, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else {
        TORCH_CHECK(false, "unknown kernel ", kernel);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}
