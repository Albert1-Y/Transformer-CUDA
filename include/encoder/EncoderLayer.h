#pragma once
#include "../tensor/Tensor.h"
#include "../attention/MultiHeadAttention.h"
#include "../layers/LayerNorm.h"
#include "../layers/Linear.h"
#include "../layers/ReLU.h"

class EncoderLayer {
public:
    int d_model;
    int d_ff;

    MultiHeadAttention mha;
    LayerNorm ln1;
    LayerNorm ln2;

    Linear ff1;
    ReLU relu;
    Linear ff2;

    Tensor attn_output;
    Tensor ff_output;
    Tensor ln1_output;
    Tensor ln2_output;
    Tensor ff_hidden_cache;
    Tensor ff_activated_cache;
    Tensor attn_cache;

    EncoderLayer(int d_model, int num_heads, int d_ff);

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& input, const Tensor& grad_output, float lr);
};
