#pragma once
#include "../tensor/Tensor.h"
#include "Linear.h"
#include "Softmax.h"

class Classifier {
public:
    int d_model;
    int num_classes;
    Linear fc;
    Softmax softmax;

    Tensor pooled_cache;

    Classifier(int d_model, int num_classes);

    Tensor forward(const Tensor& input);
    Tensor backward(const Tensor& input, const Tensor& grad_output, float lr);
};
