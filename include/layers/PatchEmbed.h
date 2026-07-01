#pragma once
#include "../tensor/Tensor.h"
#include "Linear.h"

class PatchEmbed {
public:
    int img_size;
    int patch_size;
    int num_patches;
    int embed_dim;
    Linear proj;

    PatchEmbed(int img_size, int patch_size, int embed_dim);

    Tensor forward(const Tensor& input);
};
