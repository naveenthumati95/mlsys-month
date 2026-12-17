// SGEMM kernels (fp32): C = A @ B with A (M, K), B (K, N), C (M, N), all row-major.
// Built from Python by mlsys/cuda_ext.py (load_cuda); benchmarked by 02_kernels/sgemm_bench.py.
//
//   kernel 1: naive, one thread per element of C, threadIdx.x runs along the ROWS of C
//   kernel 2: naive, one thread per element of C, threadIdx.x runs along the COLUMNS of C (coalesced)
//   kernel 3: shared-memory tiling, same thread → element mapping as kernel 2
//
// All three use 32 x 32 = 1024-thread blocks and do identical math; only the thread → element mapping differs.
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
    } else {
        TORCH_CHECK(false, "unknown kernel ", kernel);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}
