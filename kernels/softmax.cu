#include "../include/cuda/cuda_utils.h"

__global__ void softmax_kernel(const float* input, float* output, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* in_row = input + row * cols;
    float* out_row = output + row * cols;

    float max_val = in_row[0];
    for (int i = 1; i < cols; i++) {
        if (in_row[i] > max_val) max_val = in_row[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < cols; i++) {
        out_row[i] = expf(in_row[i] - max_val);
        sum += out_row[i];
    }

    for (int i = 0; i < cols; i++) {
        out_row[i] /= sum;
    }
}

__global__ void softmax_backward_kernel(const float* output, const float* grad_output,
                                         float* grad_input, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* out_row = output + row * cols;
    const float* grad_row = grad_output + row * cols;
    float* grad_in_row = grad_input + row * cols;

    float dot = 0.0f;
    for (int i = 0; i < cols; i++) {
        dot += grad_row[i] * out_row[i];
    }

    for (int i = 0; i < cols; i++) {
        grad_in_row[i] = out_row[i] * (grad_row[i] - dot);
    }
}

void launch_softmax_forward(const float* input, float* output, int rows, int cols) {
    softmax_kernel<<<rows, 1>>>(input, output, rows, cols);
    checkCuda(cudaDeviceSynchronize());
}

void launch_softmax_backward(const float* output, const float* grad_output,
                              float* grad_input, int rows, int cols) {
    softmax_backward_kernel<<<rows, 1>>>(output, grad_output, grad_input, rows, cols);
    checkCuda(cudaDeviceSynchronize());
}
