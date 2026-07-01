#include "../include/cuda/cuda_utils.h"
#include "../include/tensor/Tensor.h"
#include "../include/math/ops.h"

__global__ void add_kernel(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
}

__global__ void add_scalar_kernel(const float* A, float scalar, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + scalar;
}

__global__ void sub_kernel(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] - B[i];
}

__global__ void mul_kernel(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] * B[i];
}

__global__ void mul_scalar_kernel(const float* A, float scalar, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] * scalar;
}

__global__ void transpose_kernel(const float* A, float* C, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        C[col * rows + row] = A[row * cols + col];
    }
}

__global__ void copy_kernel(const float* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void add_bcast_row_kernel(const float* A, const float* B, float* C,
                                      int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        C[row * cols + col] = A[row * cols + col] + B[col];
    }
}

__global__ void add_bcast_col_kernel(const float* A, const float* B, float* C,
                                      int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        C[row * cols + col] = A[row * cols + col] + B[row];
    }
}

__global__ void mul_bcast_row_kernel(const float* A, const float* B, float* C,
                                      int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        C[row * cols + col] = A[row * cols + col] * B[col];
    }
}

__global__ void mul_bcast_col_kernel(const float* A, const float* B, float* C,
                                      int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        C[row * cols + col] = A[row * cols + col] * B[row];
    }
}

__global__ void div_bcast_row_kernel(const float* A, const float* B, float* C,
                                      int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < cols) {
        C[row * cols + col] = A[row * cols + col] / B[col];
    }
}

namespace ops {

void add(const Tensor& A, const Tensor& B, Tensor& C) {
    if (C.size != A.size || C.size != B.size) {
        if (C.owner && C.d_data) cudaFree(C.d_data);
        C.shape = A.shape;
        C.size = A.size;
        checkCuda(cudaMalloc(&C.d_data, C.size * sizeof(float)));
        C.owner = true;
    }
    int n = (int)A.size;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    add_kernel<<<grid, block>>>(A.d_data, B.d_data, C.d_data, n);
}

void add(const Tensor& A, float scalar, Tensor& C) {
    if (C.size != A.size) {
        if (C.owner && C.d_data) cudaFree(C.d_data);
        C.shape = A.shape;
        C.size = A.size;
        checkCuda(cudaMalloc(&C.d_data, C.size * sizeof(float)));
        C.owner = true;
    }
    int n = (int)A.size;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    add_scalar_kernel<<<grid, block>>>(A.d_data, scalar, C.d_data, n);
}

void sub(const Tensor& A, const Tensor& B, Tensor& C) {
    if (C.size != A.size || C.size != B.size) {
        if (C.owner && C.d_data) cudaFree(C.d_data);
        C.shape = A.shape;
        C.size = A.size;
        checkCuda(cudaMalloc(&C.d_data, C.size * sizeof(float)));
        C.owner = true;
    }
    int n = (int)A.size;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    sub_kernel<<<grid, block>>>(A.d_data, B.d_data, C.d_data, n);
}

void mul(const Tensor& A, const Tensor& B, Tensor& C) {
    if (C.size != A.size || C.size != B.size) {
        if (C.owner && C.d_data) cudaFree(C.d_data);
        C.shape = A.shape;
        C.size = A.size;
        checkCuda(cudaMalloc(&C.d_data, C.size * sizeof(float)));
        C.owner = true;
    }
    int n = (int)A.size;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    mul_kernel<<<grid, block>>>(A.d_data, B.d_data, C.d_data, n);
}

void mul(const Tensor& A, float scalar, Tensor& C) {
    if (C.size != A.size) {
        if (C.owner && C.d_data) cudaFree(C.d_data);
        C.shape = A.shape;
        C.size = A.size;
        checkCuda(cudaMalloc(&C.d_data, C.size * sizeof(float)));
        C.owner = true;
    }
    int n = (int)A.size;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    mul_scalar_kernel<<<grid, block>>>(A.d_data, scalar, C.d_data, n);
}

void transpose(const Tensor& A, Tensor& C) {
    int rows = A.shapeAt(0), cols = A.shapeAt(1);
    if (C.size != (size_t)rows * cols) {
        if (C.owner && C.d_data) cudaFree(C.d_data);
        C.shape = {cols, rows};
        C.size = rows * cols;
        checkCuda(cudaMalloc(&C.d_data, C.size * sizeof(float)));
        C.owner = true;
    } else {
        C.shape = {cols, rows};
    }
    dim3 block(16, 16);
    dim3 grid((cols + 15) / 16, (rows + 15) / 16);
    transpose_kernel<<<grid, block>>>(A.d_data, C.d_data, rows, cols);
}

void copy(const Tensor& src, Tensor& dst) {
    if (dst.size != src.size) {
        if (dst.owner && dst.d_data) cudaFree(dst.d_data);
        dst.shape = src.shape;
        dst.size = src.size;
        checkCuda(cudaMalloc(&dst.d_data, dst.size * sizeof(float)));
        dst.owner = true;
    }
    int n = (int)src.size;
    dim3 block(256);
    dim3 grid((n + 255) / 256);
    copy_kernel<<<grid, block>>>(src.d_data, dst.d_data, n);
}

} // namespace ops
