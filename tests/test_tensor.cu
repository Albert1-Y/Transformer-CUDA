#include <iostream>
#include <cmath>
#include "../include/tensor/Tensor.h"

int main() {
    std::cout << "=== Tensor Tests ===" << std::endl;

    Tensor t({3, 4});
    std::cout << "Created tensor shape=[3,4], size=" << t.size << std::endl;

    std::vector<float> h_data(12);
    for (int i = 0; i < 12; i++) h_data[i] = (float)i;
    t.copyFromHost(h_data.data());

    auto out = t.toVector();
    bool ok = true;
    for (int i = 0; i < 12; i++) {
        if (std::abs(out[i] - h_data[i]) > 1e-5) { ok = false; break; }
    }
    std::cout << "Copy test: " << (ok ? "PASS" : "FAIL") << std::endl;

    Tensor z = Tensor::zeros({2, 3});
    auto zv = z.toVector();
    ok = true;
    for (auto v : zv) if (std::abs(v) > 1e-6) { ok = false; break; }
    std::cout << "Zeros test: " << (ok ? "PASS" : "FAIL") << std::endl;

    Tensor r = Tensor::random({5, 5}, 1.0f);
    auto rv = r.toVector();
    ok = true;
    for (auto v : rv) if (std::abs(v) > 1.0f + 1e-5) { ok = false; break; }
    std::cout << "Random test: " << (ok ? "PASS" : "FAIL") << std::endl;

    Tensor copy = t;
    auto cv = copy.toVector();
    ok = true;
    for (int i = 0; i < 12; i++) if (std::abs(cv[i] - h_data[i]) > 1e-5) { ok = false; break; }
    std::cout << "Copy construct: " << (ok ? "PASS" : "FAIL") << std::endl;

    Tensor moved = std::move(copy);
    auto mv = moved.toVector();
    ok = true;
    for (int i = 0; i < 12; i++) if (std::abs(mv[i] - h_data[i]) > 1e-5) { ok = false; break; }
    std::cout << "Move construct: " << (ok ? "PASS" : "FAIL") << std::endl;

    std::cout << "=== All tests done ===" << std::endl;
    return 0;
}
