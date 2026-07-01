#pragma once
#include "../tensor/Tensor.h"
#include "../layers/PatchEmbed.h"
#include "../layers/PositionalEncoding.h"
#include "EncoderLayer.h"
#include <vector>

class TransformerEncoder {
public:
    int num_layers;
    int d_model;

    PatchEmbed patch_embed;
    PositionalEncoding pos_enc;
    std::vector<EncoderLayer> layers;

    TransformerEncoder(int num_layers, int d_model, int num_heads, int d_ff,
                       int img_size, int patch_size, int max_len);

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& grad_output, float lr);

private:
    std::vector<Tensor> layer_inputs;
    Tensor embed_out_cache;
};
