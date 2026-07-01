#include "../../include/encoder/EncoderLayer.h"
#include "../../include/math/ops.h"

EncoderLayer::EncoderLayer(int d_model, int num_heads, int d_ff)
    : d_model(d_model), d_ff(d_ff),
      mha(d_model, num_heads),
      ln1(d_model), ln2(d_model),
      ff1(d_model, d_ff), ff2(d_ff, d_model) {}

Tensor EncoderLayer::forward(const Tensor& input) {
    attn_cache = mha.forward(input, input, input);
    ops::add(attn_cache, input, attn_output);
    ln1_output = ln1.forward(attn_output);

    ff_hidden_cache = ff1.forward(ln1_output);
    ff_activated_cache = relu.forward(ff_hidden_cache);
    Tensor ff_out = ff2.forward(ff_activated_cache);
    ops::add(ff_out, ln1_output, ff_output);
    ln2_output = ln2.forward(ff_output);

    return ln2_output;
}

Tensor EncoderLayer::backward(const Tensor& input, const Tensor& grad_output, float lr) {
    Tensor dln2 = ln2.backward(ff_output, grad_output);
    Tensor dff2 = ff2.backward(ff_activated_cache, dln2, lr);
    Tensor drelu = relu.backward(ff_hidden_cache, dff2);
    Tensor dff1 = ff1.backward(ln1_output, drelu, lr);
    ops::add(dff1, dln2, dff1);

    Tensor dln1 = ln1.backward(attn_output, dff1);
    Tensor dmha = mha.backward(input, input, input, dln1, lr);
    ops::add(dmha, dln1, dmha);

    return dmha;
}
