#include "../../include/encoder/TransformerEncoder.h"

TransformerEncoder::TransformerEncoder(int num_layers, int d_model, int num_heads, int d_ff,
                                       int img_size, int patch_size, int max_len)
    : num_layers(num_layers), d_model(d_model),
      patch_embed(img_size, patch_size, d_model),
      pos_enc(max_len, d_model) {
    for (int i = 0; i < num_layers; i++) {
        layers.emplace_back(d_model, num_heads, d_ff);
    }
}

Tensor TransformerEncoder::forward(const Tensor& input) {
    Tensor x = patch_embed.forward(input);
    x = pos_enc.forward(x);
    embed_out_cache = x;

    layer_inputs.clear();
    for (int i = 0; i < num_layers; i++) {
        layer_inputs.push_back(x);
        x = layers[i].forward(x);
    }

    return x;
}

Tensor TransformerEncoder::backward(const Tensor& grad_output, float lr) {
    Tensor grad = grad_output;
    for (int i = num_layers - 1; i >= 0; i--) {
        grad = layers[i].backward(layer_inputs[i], grad, lr);
    }
    return grad;
}
