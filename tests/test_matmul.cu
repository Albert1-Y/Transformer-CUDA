#include <iostream>
#include <cmath>
#include "../include/tensor/Tensor.h"
#include "../include/math/ops.h"

int main() {
    std::cout << "=== MatMul Tests ===" << std::endl;

    Tensor A({2, 3});
    Tensor B({3, 2});

    std::vector<float> hA = {1, 2, 3, 4, 5, 6};
    std::vector<float> hB = {7, 8, 9, 10, 11, 12};
    A.copyFromHost(hA.data());
    B.copyFromHost(hB.data());

    Tensor C;
    ops::matmul(A, B, C);

    auto hC = C.toVector();
    // CPU reference
    std::vector<float> ref = {
        1*7 + 2*9 + 3*11, 1*8 + 2*10 + 3*12,
        4*7 + 5*9 + 6*11, 4*8 + 5*10 + 6*12
    };

    bool ok = true;
    for (int i = 0; i < 4; i++) {
        if (std::abs(hC[i] - ref[i]) > 1e-4f) {
            std::cout << "  Mismatch at " << i << ": got " << hC[i]
                      << " expected " << ref[i] << std::endl;
            ok = false;
        }
    }
    std::cout << "MatMul 2x3 * 3x2: " << (ok ? "PASS" : "FAIL") << std::endl;

    std::cout << "C output: [";
    for (int i = 0; i < 4; i++) std::cout << hC[i] << " ";
    std::cout << "]" << std::endl;

    return 0;
}
