#include "../include/cuda/cuda_utils.h"

__global__ void layernorm_forward_kernel(const float* input, float* output,
                                          const float* gamma, const float* beta,
                                          int rows, int cols, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* in_row = input + row * cols;
    float* out_row = output + row * cols;

    float mean = 0.0f;
    for (int i = 0; i < cols; i++) {
        mean += in_row[i];
    }
    mean /= cols;

    float var = 0.0f;
    for (int i = 0; i < cols; i++) {
        float diff = in_row[i] - mean;
        var += diff * diff;
    }
    var /= cols;

    float inv_std = 1.0f / sqrtf(var + eps);

    for (int i = 0; i < cols; i++) {
        float normalized = (in_row[i] - mean) * inv_std;
        out_row[i] = normalized * gamma[i] + beta[i];
    }
}

__global__ void layernorm_backward_kernel(const float* input, const float* grad_output,
                                           const float* gamma,
                                           float* grad_input, float* grad_gamma, float* grad_beta,
                                           int rows, int cols, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* in_row = input + row * cols;
    const float* gout_row = grad_output + row * cols;
    float* gin_row = grad_input + row * cols;

    float mean = 0.0f;
    for (int i = 0; i < cols; i++) mean += in_row[i];
    mean /= cols;

    float var = 0.0f;
    for (int i = 0; i < cols; i++) {
        float diff = in_row[i] - mean;
        var += diff * diff;
    }
    var /= cols;

    float inv_std = 1.0f / sqrtf(var + eps);

    float d_var = 0.0f;
    float d_mean = 0.0f;

    for (int i = 0; i < cols; i++) {
        float x_hat = (in_row[i] - mean) * inv_std;
        d_var += gout_row[i] * gamma[i] * (in_row[i] - mean) * -0.5f * inv_std * inv_std * inv_std;
        d_mean += gout_row[i] * gamma[i] * (-inv_std);
    }

    for (int i = 0; i < cols; i++) {
        float x_hat = (in_row[i] - mean) * inv_std;
        float dx_hat = gout_row[i] * gamma[i];
        gin_row[i] = dx_hat * inv_std + d_var * 2.0f * (in_row[i] - mean) / cols + d_mean / cols;
    }

    for (int i = 0; i < cols; i++) {
        float x_hat = (in_row[i] - mean) * inv_std;
        atomicAdd(&grad_gamma[i], gout_row[i] * x_hat);
        atomicAdd(&grad_beta[i], gout_row[i]);
    }
}

void launch_layernorm_forward(const float* input, float* output,
                               const float* gamma, const float* beta,
                               int rows, int cols, float eps) {
    layernorm_forward_kernel<<<rows, 1>>>(input, output, gamma, beta, rows, cols, eps);
    checkCuda(cudaDeviceSynchronize());
}

void launch_layernorm_backward(const float* input, const float* grad_output,
                                const float* gamma,
                                float* grad_input, float* grad_gamma, float* grad_beta,
                                int rows, int cols, float eps) {
    layernorm_backward_kernel<<<rows, 1>>>(input, grad_output, gamma,
                                           grad_input, grad_gamma, grad_beta,
                                           rows, cols, eps);
    checkCuda(cudaDeviceSynchronize());
}
