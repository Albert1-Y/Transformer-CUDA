#include "../../include/layers/Softmax.h"

extern void launch_softmax_forward(const float* input, float* output, int rows, int cols);
extern void launch_softmax_backward(const float* output, const float* grad_output,
                                     float* grad_input, int rows, int cols);

Tensor Softmax::forward(const Tensor& input) {
    int rows = input.shape[0];
    int cols = (input.dims() > 1) ? input.shape[1] : 1;

    Tensor output(input.shape);
    launch_softmax_forward(input.d_data, output.d_data, rows, cols);
    output_cache = output;
    return output;
}

Tensor Softmax::backward(const Tensor& grad_output) {
    int rows = output_cache.shape[0];
    int cols = (output_cache.dims() > 1) ? output_cache.shape[1] : 1;

    Tensor grad_input(output_cache.shape);
    launch_softmax_backward(output_cache.d_data, grad_output.d_data,
                             grad_input.d_data, rows, cols);
    return grad_input;
}
