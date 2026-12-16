// Day 1 kernels (fp32): a 1-D vector add and a 2-D row-bias add.
// Built from Python by mlsys/cuda_ext.py (load_cuda); benchmarked by 02_kernels/vec_add_bench.py.
//
// Each host function below allocates the output, picks the launch configuration, launches the kernel
// on PyTorch's current CUDA stream, and checks the launch for errors.
// The placeholder lines marked TODO(you) compile but give wrong answers, so the bench's correctness
// check fails until they are filled in.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_INPUT(x)                                                                    \
    TORCH_CHECK((x).is_cuda() && (x).is_contiguous() && (x).scalar_type() == torch::kFloat32, \
                #x " must be a contiguous fp32 CUDA tensor")

// Ceiling division: the smallest number of blocks of size b that covers a elements.
inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a + b - 1) / b; }

// ------------------------------------------------------------------------------------------------
// 1-D: c[i] = a[i] + b[i] for i in [0, n). One thread per element.

__global__ void vec_add_kernel(const float* a, const float* b, float* c, int n) {
    // TODO(you): this thread's global index, from blockIdx.x, blockDim.x and threadIdx.x.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // TODO(you): bounds check, so the threads past the end of the array (in the last block) do nothing.
    if (i < n) {
        c[i] = a[i] + b[i];
    }
    return;
}

torch::Tensor vec_add(torch::Tensor a, torch::Tensor b, int64_t block_size) {
    CHECK_INPUT(a);
    CHECK_INPUT(b);
    TORCH_CHECK(a.numel() == b.numel(), "a and b must have the same number of elements");
    TORCH_CHECK(block_size >= 1 && block_size <= 1024, "block_size must be in [1, 1024]");
    auto c = torch::empty_like(a);
    int n = a.numel();
    // TODO(you): number of blocks so that blocks * block_size >= n (use cdiv above).
    unsigned int blocks = cdiv(n, block_size);
    vec_add_kernel<<<blocks, block_size, 0, c10::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

// ------------------------------------------------------------------------------------------------
// 2-D: y[r, c] = x[r, c] + bias[c] for a row-major (M, N) matrix x and a length-N bias.
// One thread per element. Block = (block_x, block_y) threads: x runs along columns, y along rows.

__global__ void row_bias_add_kernel(const float* x, const float* bias, float* y, int M, int N) {
    // TODO(you): this thread's column (from the .x indices) and row (from the .y indices).
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    // TODO(you): bounds check on both row and col, and the row-major offset of element (row, col).
    if (row < M && col < N) {
        int idx = row * N + col;
        y[idx] = x[idx] + bias[col];
    }
    return;
}

torch::Tensor row_bias_add(torch::Tensor x, torch::Tensor bias, int64_t block_x, int64_t block_y) {
    CHECK_INPUT(x);
    CHECK_INPUT(bias);
    TORCH_CHECK(x.dim() == 2 && bias.dim() == 1 && bias.size(0) == x.size(1), "need x (M, N) and bias (N,)");
    TORCH_CHECK(block_x * block_y <= 1024, "at most 1024 threads per block");
    auto y = torch::empty_like(x);
    int M = x.size(0), N = x.size(1);
    dim3 block(block_x, block_y);
    // TODO(you): a 2-D grid with enough blocks along x to cover N columns and along y to cover M rows.
    dim3 grid(cdiv(N, block_x), cdiv(M, block_y));
    row_bias_add_kernel<<<grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), bias.data_ptr<float>(), y.data_ptr<float>(), M, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
