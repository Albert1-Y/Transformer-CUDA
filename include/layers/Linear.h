#pragma once
#include "../tensor/Tensor.h"

class Linear {
public:
    int in_features;
    int out_features;
    Tensor weight;
    Tensor bias;
    Tensor d_weight;
    Tensor d_bias;

    Linear(int in_features, int out_features);
    ~Linear() = default;

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& input, const Tensor& grad_output, float lr);
};
