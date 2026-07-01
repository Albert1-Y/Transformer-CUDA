#pragma once
#include "../tensor/Tensor.h"

class Softmax {
public:
    Tensor output_cache;

    Softmax() = default;
    ~Softmax() = default;

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& grad_output);
};
