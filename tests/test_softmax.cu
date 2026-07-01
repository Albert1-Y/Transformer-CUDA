#include <iostream>
#include <cmath>
#include "../include/tensor/Tensor.h"
#include "../include/layers/Softmax.h"

int main() {
    std::cout << "=== Softmax Tests ===" << std::endl;

    Tensor input({1, 4});
    std::vector<float> h = {1.0f, 2.0f, 3.0f, 4.0f};
    input.copyFromHost(h.data());

    Softmax sm;
    Tensor output = sm.forward(input);
    auto out = output.toVector();

    float sum = 0;
    for (auto v : out) sum += v;
    bool ok = std::abs(sum - 1.0f) < 1e-4f;
    std::cout << "Softmax sums to 1: " << (ok ? "PASS" : "FAIL")
              << " (sum=" << sum << ")" << std::endl;

    std::cout << "Softmax output: [";
    for (auto v : out) std::cout << v << " ";
    std::cout << "]" << std::endl;

    return 0;
}
