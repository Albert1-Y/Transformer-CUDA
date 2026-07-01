#pragma once
#include "../tensor/Tensor.h"
#include "../layers/Linear.h"
#include "ScaledDotProduct.h"

class MultiHeadAttention {
public:
    int d_model;
    int num_heads;
    int d_k;

    Linear W_q;
    Linear W_k;
    Linear W_v;
    Linear W_o;

    ScaledDotProductAttention attention;

    Tensor Q_proj_cache;
    Tensor K_proj_cache;
    Tensor V_proj_cache;
    Tensor attn_out_cache;
    Tensor concat_cache;

    MultiHeadAttention(int d_model, int num_heads);

    Tensor forward(const Tensor& Q, const Tensor& K, const Tensor& V);
    Tensor backward(const Tensor& input_Q, const Tensor& input_K, const Tensor& input_V,
                    const Tensor& grad_output, float lr);
};
