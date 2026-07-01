#include "../include/cuda/cuda_utils.h"
#include "../include/tensor/Tensor.h"
#include "../include/math/ops.h"

__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int M, int N, int K,
                              bool transA, bool transB) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < K; i++) {
            float a_val = transA ? A[i * M + row] : A[row * K + i];
            float b_val = transB ? B[col * K + i] : B[i * N + col];
            sum += a_val * b_val;
        }
        C[row * N + col] = sum;
    }
}

__global__ void matmul_kernel_naive(const float* A, const float* B, float* C,
                                    int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

namespace ops {

void matmul(const Tensor& A, const Tensor& B, Tensor& C,
            bool transA, bool transB) {
    int M = transA ? A.shapeAt(1) : A.shapeAt(0);
    int K = transA ? A.shapeAt(0) : A.shapeAt(1);
    int N = transB ? B.shapeAt(0) : B.shapeAt(1);

    if (C.size != (size_t)M * N) {
        if (C.owner && C.d_data) cudaFree(C.d_data);
        C.shape = {M, N};
        C.size = M * N;
        checkCuda(cudaMalloc(&C.d_data, C.size * sizeof(float)));
        C.owner = true;
    }

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    matmul_kernel<<<grid, block>>>(A.d_data, B.d_data, C.d_data,
                                   M, N, K, transA, transB);
    checkCuda(cudaDeviceSynchronize());
}

void batchedMatmul(const Tensor& A, const Tensor& B, Tensor& C,
                   bool transA, bool transB) {
    int batch = A.shapeAt(0);
    int M = transA ? A.shapeAt(2) : A.shapeAt(1);
    int K = transA ? A.shapeAt(1) : A.shapeAt(2);
    int N = transB ? B.shapeAt(1) : B.shapeAt(2);

    int a_stride = A.shapeAt(1) * A.shapeAt(2);
    int b_stride = B.shapeAt(1) * B.shapeAt(2);
    int c_stride = M * N;

    if (C.size != (size_t)batch * M * N) {
        if (C.owner && C.d_data) cudaFree(C.d_data);
        C.shape = {batch, M, N};
        C.size = batch * M * N;
        checkCuda(cudaMalloc(&C.d_data, C.size * sizeof(float)));
        C.owner = true;
    }

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    for (int b = 0; b < batch; b++) {
        matmul_kernel<<<grid, block>>>(
            A.d_data + b * a_stride,
            B.d_data + b * b_stride,
            C.d_data + b * c_stride,
            M, N, K, transA, transB);
    }
    checkCuda(cudaDeviceSynchronize());
}

} // namespace ops
