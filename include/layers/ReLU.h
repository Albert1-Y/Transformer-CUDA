#pragma once
#include "../tensor/Tensor.h"

class ReLU {
public:
    Tensor cache; // stores input for backward

    ReLU() = default;
    ~ReLU() = default;

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& input, const Tensor& grad_output);
};
