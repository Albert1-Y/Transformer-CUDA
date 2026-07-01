#pragma once
#include "../tensor/Tensor.h"
#include <vector>

class SGDOptimizer {
public:
    float lr;

    explicit SGDOptimizer(float lr) : lr(lr) {}

    void step(Tensor& param, const Tensor& grad) {
        int n = (int)param.size;
        std::vector<float> h_param(n), h_grad(n);
        param.copyToHost(h_param.data());
        grad.copyToHost(h_grad.data());
        for (int i = 0; i < n; i++) {
            h_param[i] -= lr * h_grad[i];
        }
        param.copyFromHost(h_param.data());
    }
};
