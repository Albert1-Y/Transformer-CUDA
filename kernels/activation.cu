#include "../include/cuda/cuda_utils.h"

__global__ void relu_forward_kernel(const float* input, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        output[i] = fmaxf(input[i], 0.0f);
    }
}

__global__ void relu_backward_kernel(const float* input, const float* grad_output,
                                      float* grad_input, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        grad_input[i] = (input[i] > 0.0f) ? grad_output[i] : 0.0f;
    }
}

void launch_relu_forward(const float* input, float* output, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    relu_forward_kernel<<<blocks, threads>>>(input, output, n);
    checkCuda(cudaDeviceSynchronize());
}

void launch_relu_backward(const float* input, const float* grad_output,
                           float* grad_input, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    relu_backward_kernel<<<blocks, threads>>>(input, grad_output, grad_input, n);
    checkCuda(cudaDeviceSynchronize());
}
