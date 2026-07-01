#pragma once
#include "../tensor/Tensor.h"

class ScaledDotProductAttention {
public:
    Tensor attention_weights;
    Tensor output_cache;
    Tensor Q_cache;
    Tensor K_cache;
    Tensor V_cache;
    float scale;

    ScaledDotProductAttention() = default;

    Tensor forward(const Tensor& Q, const Tensor& K, const Tensor& V);
    void backward(const Tensor& grad_output, Tensor& dQ, Tensor& dK, Tensor& dV);
};
