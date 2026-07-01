#include "../../include/layers/Linear.h"
#include "../../include/math/ops.h"
#include <cmath>

__global__ void linear_forward_kernel(const float* input, const float* weight,
                                       const float* bias, float* output,
                                       int batch_size, int in_features, int out_features) {
    int b = blockIdx.z;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (b < batch_size && col < out_features) {
        float sum = bias[col];
        for (int k = 0; k < in_features; k++) {
            sum += input[b * in_features + k] * weight[k * out_features + col];
        }
        output[b * out_features + col] = sum;
    }
}

Linear::Linear(int in_features, int out_features)
    : in_features(in_features), out_features(out_features),
      weight({in_features, out_features}),
      bias({out_features}),
      d_weight({in_features, out_features}),
      d_bias({out_features}) {
    float xavier_limit = sqrtf(6.0f / (in_features + out_features));
    weight = Tensor::random({in_features, out_features}, xavier_limit);
    bias = Tensor::zeros({out_features});
    d_weight.zero();
    d_bias.zero();
}

Tensor Linear::forward(const Tensor& input) {
    int total_elements = (int)input.size;
    int last_dim = input.shape.back();
    int batch_size = total_elements / last_dim;

    std::vector<int> out_shape = input.shape;
    out_shape.back() = out_features;
    Tensor output(out_shape);

    dim3 block(256, 1);
    dim3 grid((out_features + 255) / 256, 1, batch_size);
    linear_forward_kernel<<<grid, block>>>(
        input.d_data, weight.d_data, bias.d_data, output.d_data,
        batch_size, in_features, out_features);
    checkCuda(cudaDeviceSynchronize());

    return output;
}

Tensor Linear::backward(const Tensor& input, const Tensor& grad_output, float lr) {
    int total_elements = (int)input.size;
    int last_dim = input.shape.back();
    int batch_size = total_elements / last_dim;

    std::vector<int> grad_shape = input.shape;
    grad_shape.back() = in_features;
    Tensor grad_input(grad_shape);

    Tensor input_flat({batch_size, in_features}, const_cast<float*>(input.d_data), false);
    Tensor grad_flat({batch_size, out_features}, const_cast<float*>(grad_output.d_data), false);
    Tensor grad_in_flat({batch_size, in_features}, grad_input.d_data, false);

    ops::matmul(grad_flat, weight, grad_in_flat, false, true);
    ops::matmul(input_flat, grad_flat, d_weight, true, false);

    int n = (int)d_bias.size;
    std::vector<float> h_grad_bias(n, 0.0f);
    std::vector<float> h_grad_out(grad_output.size);
    grad_output.copyToHost(h_grad_out.data());
    for (int b = 0; b < batch_size; b++) {
        for (int j = 0; j < n; j++) {
            h_grad_bias[j] += h_grad_out[b * n + j];
        }
    }
    d_bias.copyFromHost(h_grad_bias.data());

    std::vector<float> h_weight((int)weight.size);
    std::vector<float> h_dw((int)d_weight.size);
    weight.copyToHost(h_weight.data());
    d_weight.copyToHost(h_dw.data());
    for (size_t i = 0; i < weight.size; i++) {
        h_weight[i] -= lr * h_dw[i];
    }
    weight.copyFromHost(h_weight.data());

    std::vector<float> h_bias(n);
    bias.copyToHost(h_bias.data());
    std::vector<float> h_db(n);
    d_bias.copyToHost(h_db.data());
    for (int i = 0; i < n; i++) {
        h_bias[i] -= lr * h_db[i];
    }
    bias.copyFromHost(h_bias.data());

    return grad_input;
}
