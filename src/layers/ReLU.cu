#include "../../include/layers/ReLU.h"

extern void launch_relu_forward(const float* input, float* output, int n);
extern void launch_relu_backward(const float* input, const float* grad_output,
                                  float* grad_input, int n);

Tensor ReLU::forward(const Tensor& input) {
    cache = input;
    Tensor output(input.shape);
    launch_relu_forward(input.d_data, output.d_data, (int)input.size);
    return output;
}

Tensor ReLU::backward(const Tensor& input, const Tensor& grad_output) {
    Tensor grad_input(input.shape);
    launch_relu_backward(input.d_data, grad_output.d_data, grad_input.d_data, (int)input.size);
    return grad_input;
}
