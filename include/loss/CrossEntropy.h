#pragma once
#include "../tensor/Tensor.h"
#include <vector>

class CrossEntropyLoss {
public:
    Tensor prob_cache;

    CrossEntropyLoss() = default;

    float forward(const Tensor& input, const std::vector<int>& targets);
    Tensor backward(const Tensor& input, const std::vector<int>& targets);
};
