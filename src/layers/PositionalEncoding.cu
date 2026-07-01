#include "../../include/layers/PositionalEncoding.h"
#include <cmath>

PositionalEncoding::PositionalEncoding(int max_len, int d_model)
    : max_len(max_len), d_model(d_model) {
    pe = Tensor({max_len, d_model});
    std::vector<float> h_pe(max_len * d_model);

    for (int pos = 0; pos < max_len; pos++) {
        for (int i = 0; i < d_model; i++) {
            float denom = powf(10000.0f, (2.0f * (i / 2)) / (float)d_model);
            if (i % 2 == 0) {
                h_pe[pos * d_model + i] = sinf(pos / denom);
            } else {
                h_pe[pos * d_model + i] = cosf(pos / denom);
            }
        }
    }

    pe.copyFromHost(h_pe.data());
}

Tensor PositionalEncoding::forward(const Tensor& input) {
    int batch_size = input.shape[0];
    int num_tokens = input.shape[1];
    Tensor output(input.shape);

    int n = (int)input.size;
    std::vector<float> h_input(n), h_output(n), h_pe(pe.size);
    input.copyToHost(h_input.data());
    pe.copyToHost(h_pe.data());

    for (int b = 0; b < batch_size; b++) {
        for (int t = 0; t < num_tokens; t++) {
            for (int d = 0; d < d_model; d++) {
                int idx = b * num_tokens * d_model + t * d_model + d;
                int pe_idx = t * d_model + d;
                h_output[idx] = h_input[idx] + h_pe[pe_idx];
            }
        }
    }

    output.copyFromHost(h_output.data());
    return output;
}
