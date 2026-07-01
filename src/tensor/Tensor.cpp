#include "../../include/tensor/Tensor.h"
#include <cstring>
#include <numeric>
#include <random>
#include <algorithm>
#include <iomanip>

Tensor::Tensor() : d_data(nullptr), size(0), owner(true) {}

Tensor::Tensor(const std::vector<int>& shape)
    : shape(shape), size(0), owner(true) {
    if (shape.empty()) {
        size = 0;
        d_data = nullptr;
        return;
    }
    size = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<size_t>());
    if (size > 0) {
        checkCuda(cudaMalloc(&d_data, size * sizeof(float)));
    } else {
        d_data = nullptr;
    }
}

Tensor::Tensor(const std::vector<int>& shape, float* d_data, bool owner)
    : shape(shape), d_data(d_data), owner(owner) {
    size = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<size_t>());
}

Tensor::~Tensor() {
    if (owner && d_data) {
        cudaFree(d_data);
        d_data = nullptr;
    }
}

Tensor::Tensor(const Tensor& other)
    : shape(other.shape), size(other.size), owner(true) {
    if (size > 0) {
        checkCuda(cudaMalloc(&d_data, size * sizeof(float)));
        checkCuda(cudaMemcpy(d_data, other.d_data, size * sizeof(float), cudaMemcpyDeviceToDevice));
    } else {
        d_data = nullptr;
    }
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        if (owner && d_data) cudaFree(d_data);
        shape = other.shape;
        size = other.size;
        owner = true;
        if (size > 0) {
            checkCuda(cudaMalloc(&d_data, size * sizeof(float)));
            checkCuda(cudaMemcpy(d_data, other.d_data, size * sizeof(float), cudaMemcpyDeviceToDevice));
        } else {
            d_data = nullptr;
        }
    }
    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape(std::move(other.shape)), d_data(other.d_data), size(other.size), owner(other.owner) {
    other.d_data = nullptr;
    other.size = 0;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        if (owner && d_data) cudaFree(d_data);
        shape = std::move(other.shape);
        d_data = other.d_data;
        size = other.size;
        owner = other.owner;
        other.d_data = nullptr;
        other.size = 0;
    }
    return *this;
}

int Tensor::dims() const { return shape.size(); }

int Tensor::shapeAt(int i) const { return shape[i]; }

void Tensor::copyFromHost(const float* host_data) {
    if (d_data && host_data && size > 0) {
        checkCuda(cudaMemcpy(d_data, host_data, size * sizeof(float), cudaMemcpyHostToDevice));
    }
}

void Tensor::copyToHost(float* host_data) const {
    if (d_data && host_data && size > 0) {
        checkCuda(cudaMemcpy(host_data, d_data, size * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

std::vector<float> Tensor::toVector() const {
    std::vector<float> vec(size);
    copyToHost(vec.data());
    return vec;
}

void Tensor::reshape(const std::vector<int>& new_shape) {
    size_t new_size = std::accumulate(new_shape.begin(), new_shape.end(), 1, std::multiplies<size_t>());
    if (new_size != size) {
        std::cerr << "reshape error: new size " << new_size << " != current size " << size << std::endl;
        return;
    }
    shape = new_shape;
}

void Tensor::fill(float val) {
    if (d_data && size > 0) {
        std::vector<float> host(size, val);
        copyFromHost(host.data());
    }
}

void Tensor::zero() {
    if (d_data && size > 0) {
        checkCuda(cudaMemset(d_data, 0, size * sizeof(float)));
    }
}

float Tensor::at(int idx) const {
    if (idx < 0 || idx >= (int)size) {
        std::cerr << "index out of bounds: " << idx << " / " << size << std::endl;
        return 0.0f;
    }
    float val;
    checkCuda(cudaMemcpy(&val, d_data + idx, sizeof(float), cudaMemcpyDeviceToHost));
    return val;
}

float Tensor::at(int i, int j) const {
    if (shape.size() != 2) {
        std::cerr << "at(i,j) requires 2D tensor" << std::endl;
        return 0.0f;
    }
    return at(i * shape[1] + j);
}

Tensor Tensor::zeros(const std::vector<int>& shape) {
    Tensor t(shape);
    t.zero();
    return t;
}

Tensor Tensor::ones(const std::vector<int>& shape) {
    Tensor t(shape);
    t.fill(1.0f);
    return t;
}

Tensor Tensor::random(const std::vector<int>& shape, float scale) {
    Tensor t(shape);
    std::vector<float> host(t.size);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < t.size; i++) {
        host[i] = dist(gen);
    }
    t.copyFromHost(host.data());
    return t;
}

Tensor Tensor::arange(int n) {
    Tensor t({n});
    std::vector<float> host(n);
    for (int i = 0; i < n; i++) host[i] = (float)i;
    t.copyFromHost(host.data());
    return t;
}

void Tensor::print(const std::string& name) const {
    if (!name.empty()) {
        std::cout << name << " ";
    }
    std::cout << "Tensor shape=[";
    for (size_t i = 0; i < shape.size(); i++) {
        if (i > 0) std::cout << ",";
        std::cout << shape[i];
    }
    std::cout << "] size=" << size << std::endl;

    auto h = toVector();
    int print_n = std::min((int)size, 12);
    std::cout << "  [";
    for (int i = 0; i < print_n; i++) {
        if (i > 0) std::cout << ", ";
        std::cout << std::fixed << std::setprecision(4) << h[i];
    }
    if ((int)size > print_n) std::cout << ", ...";
    std::cout << "]" << std::endl;
}
