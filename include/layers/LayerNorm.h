#pragma once
#include "../tensor/Tensor.h"

class LayerNorm {
public:
    int normalized_shape;
    Tensor gamma;
    Tensor beta;
    Tensor d_gamma;
    Tensor d_beta;

    explicit LayerNorm(int normalized_shape, float eps = 1e-5f);

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& input, const Tensor& grad_output);

private:
    float eps;
};
