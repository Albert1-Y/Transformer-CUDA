#include "../../include/layers/LayerNorm.h"

extern void launch_layernorm_forward(const float* input, float* output,
                                      const float* gamma, const float* beta,
                                      int rows, int cols, float eps);

extern void launch_layernorm_backward(const float* input, const float* grad_output,
                                       const float* gamma,
                                       float* grad_input, float* grad_gamma, float* grad_beta,
                                       int rows, int cols, float eps);

LayerNorm::LayerNorm(int normalized_shape, float eps)
    : normalized_shape(normalized_shape), eps(eps),
      gamma({normalized_shape}), beta({normalized_shape}),
      d_gamma({normalized_shape}), d_beta({normalized_shape}) {
    gamma.fill(1.0f);
    beta.fill(0.0f);
    d_gamma.zero();
    d_beta.zero();
}

Tensor LayerNorm::forward(const Tensor& input) {
    int total_elements = (int)input.size;
    int batch_size = total_elements / normalized_shape;
    Tensor output(input.shape);

    launch_layernorm_forward(input.d_data, output.d_data,
                              gamma.d_data, beta.d_data,
                              batch_size, normalized_shape, eps);
    return output;
}

Tensor LayerNorm::backward(const Tensor& input, const Tensor& grad_output) {
    int total_elements = (int)input.size;
    int batch_size = total_elements / normalized_shape;
    Tensor grad_input(input.shape);

    d_gamma.zero();
    d_beta.zero();

    launch_layernorm_backward(input.d_data, grad_output.d_data, gamma.d_data,
                               grad_input.d_data, d_gamma.d_data, d_beta.d_data,
                               batch_size, normalized_shape, eps);

    std::vector<float> h_gamma(normalized_shape), h_dgamma(normalized_shape);
    std::vector<float> h_beta(normalized_shape), h_dbeta(normalized_shape);

    gamma.copyToHost(h_gamma.data());
    d_gamma.copyToHost(h_dgamma.data());
    beta.copyToHost(h_beta.data());
    d_beta.copyToHost(h_dbeta.data());

    for (int i = 0; i < normalized_shape; i++) {
        h_gamma[i] -= 0.01f * h_dgamma[i];
        h_beta[i] -= 0.01f * h_dbeta[i];
    }

    gamma.copyFromHost(h_gamma.data());
    beta.copyFromHost(h_beta.data());

    return grad_input;
}
