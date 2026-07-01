#include <iostream>
#include <cmath>
#include "../include/tensor/Tensor.h"
#include "../include/encoder/TransformerEncoder.h"

int main() {
    std::cout << "=== Encoder Shape Test ===" << std::endl;

    const int IMG_SIZE = 28;
    const int PATCH_SIZE = 7;
    const int D_MODEL = 64;
    const int NUM_HEADS = 4;
    const int D_FF = 256;
    const int NUM_LAYERS = 2;
    const int MAX_LEN = (IMG_SIZE / PATCH_SIZE) * (IMG_SIZE / PATCH_SIZE);

    TransformerEncoder encoder(NUM_LAYERS, D_MODEL, NUM_HEADS, D_FF,
                                IMG_SIZE, PATCH_SIZE, MAX_LEN);

    Tensor input({1, IMG_SIZE, IMG_SIZE});
    input.fill(0.5f);

    Tensor output = encoder.forward(input);

    std::cout << "Input shape: [1, " << IMG_SIZE << ", " << IMG_SIZE << "]" << std::endl;
    std::cout << "Output shape: [";
    for (int i = 0; i < output.dims(); i++) {
        if (i > 0) std::cout << ", ";
        std::cout << output.shape[i];
    }
    std::cout << "]" << std::endl;

    bool ok = (output.dims() == 3 &&
               output.shape[0] == 1 &&
               output.shape[1] == MAX_LEN &&
               output.shape[2] == D_MODEL);

    std::cout << "Shape check: " << (ok ? "PASS" : "FAIL") << std::endl;

    return 0;
}
