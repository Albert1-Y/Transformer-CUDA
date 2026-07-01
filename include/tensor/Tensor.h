#pragma once
#include <vector>
#include <string>
#include "../cuda/cuda_utils.h"

class Tensor {
public:
    std::vector<int> shape;
    float* d_data;
    size_t size;
    bool owner;

    Tensor();
    explicit Tensor(const std::vector<int>& shape);
    Tensor(const std::vector<int>& shape, float* d_data, bool owner = false);

    ~Tensor();

    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);

    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    int dims() const;
    int shapeAt(int i) const;

    void copyFromHost(const float* host_data);
    void copyToHost(float* host_data) const;
    std::vector<float> toVector() const;

    void reshape(const std::vector<int>& new_shape);
    void fill(float val);
    void zero();

    float at(int idx) const;
    float at(int i, int j) const;

    static Tensor zeros(const std::vector<int>& shape);
    static Tensor ones(const std::vector<int>& shape);
    static Tensor random(const std::vector<int>& shape, float scale = 0.1f);
    static Tensor arange(int n);

    void print(const std::string& name = "") const;
};
