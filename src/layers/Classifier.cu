#include "../../include/layers/Classifier.h"
#include <cmath>

Classifier::Classifier(int d_model, int num_classes)
    : d_model(d_model), num_classes(num_classes),
      fc(d_model, num_classes) {}

Tensor Classifier::forward(const Tensor& input) {
    int batch_size = input.shape[0];
    int num_tokens = input.shape[1];

    std::vector<float> h_in = input.toVector();
    std::vector<float> h_pooled(batch_size * d_model, 0.0f);

    for (int b = 0; b < batch_size; b++) {
        for (int d = 0; d < d_model; d++) {
            float sum = 0.0f;
            for (int t = 0; t < num_tokens; t++) {
                sum += h_in[b * num_tokens * d_model + t * d_model + d];
            }
            h_pooled[b * d_model + d] = sum / num_tokens;
        }
    }

    Tensor pooled({batch_size, d_model});
    pooled.copyFromHost(h_pooled.data());
    pooled_cache = pooled;

    Tensor logits = fc.forward(pooled);
    return softmax.forward(logits);
}

Tensor Classifier::backward(const Tensor& input, const Tensor& grad_output, float lr) {
    int batch_size = input.shape[0];
    int num_tokens = input.shape[1];

    Tensor dpooled = fc.backward(pooled_cache, grad_output, lr);

    std::vector<float> h_dpooled = dpooled.toVector();
    Tensor grad_input(input.shape);
    std::vector<float> h_grad_in(input.size, 0.0f);

    for (int b = 0; b < batch_size; b++) {
        for (int t = 0; t < num_tokens; t++) {
            for (int d = 0; d < d_model; d++) {
                h_grad_in[b * num_tokens * d_model + t * d_model + d] =
                    h_dpooled[b * d_model + d] / num_tokens;
            }
        }
    }

    grad_input.copyFromHost(h_grad_in.data());
    return grad_input;
}
