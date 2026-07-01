#include "../../include/loss/CrossEntropy.h"
#include <cmath>

float CrossEntropyLoss::forward(const Tensor& input, const std::vector<int>& targets) {
    int batch_size = input.shape[0];
    int num_classes = input.shape[1];

    std::vector<float> h_probs = input.toVector();
    prob_cache = input;

    float loss = 0.0f;
    for (int b = 0; b < batch_size; b++) {
        int label = targets[b];
        float p = fmaxf(h_probs[b * num_classes + label], 1e-15f);
        loss -= logf(p);
    }

    return loss / batch_size;
}

Tensor CrossEntropyLoss::backward(const Tensor& input, const std::vector<int>& targets) {
    int batch_size = input.shape[0];
    int num_classes = input.shape[1];

    std::vector<float> h_probs = input.toVector();
    std::vector<float> h_grad(batch_size * num_classes, 0.0f);

    for (int b = 0; b < batch_size; b++) {
        for (int c = 0; c < num_classes; c++) {
            float t = (c == targets[b]) ? 1.0f : 0.0f;
            h_grad[b * num_classes + c] = (h_probs[b * num_classes + c] - t) / batch_size;
        }
    }

    Tensor grad({batch_size, num_classes});
    grad.copyFromHost(h_grad.data());
    return grad;
}
