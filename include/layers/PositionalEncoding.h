#pragma once
#include "../tensor/Tensor.h"

class PositionalEncoding {
public:
    Tensor pe;
    int max_len;
    int d_model;

    PositionalEncoding(int max_len, int d_model);

    Tensor forward(const Tensor& input);
};
