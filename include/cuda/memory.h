#pragma once
#include "cuda_utils.h"

template <typename T>
class DevicePtr {
public:
    T* ptr;
    size_t count;

    DevicePtr() : ptr(nullptr), count(0) {}

    DevicePtr(size_t n) : count(n) {
        if (n > 0) {
            checkCuda(cudaMalloc(&ptr, n * sizeof(T)));
        } else {
            ptr = nullptr;
        }
    }

    ~DevicePtr() {
        if (ptr) cudaFree(ptr);
    }

    DevicePtr(const DevicePtr&) = delete;
    DevicePtr& operator=(const DevicePtr&) = delete;

    DevicePtr(DevicePtr&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }

    DevicePtr& operator=(DevicePtr&& other) noexcept {
        if (this != &other) {
            if (ptr) cudaFree(ptr);
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    void resize(size_t n) {
        if (ptr) cudaFree(ptr);
        count = n;
        if (n > 0) {
            checkCuda(cudaMalloc(&ptr, n * sizeof(T)));
        } else {
            ptr = nullptr;
        }
    }

    void copyFromHost(const T* host_data) {
        if (ptr && host_data && count > 0) {
            checkCuda(cudaMemcpy(ptr, host_data, count * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void copyToHost(T* host_data) const {
        if (ptr && host_data && count > 0) {
            checkCuda(cudaMemcpy(host_data, ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void zero() {
        if (ptr && count > 0) {
            checkCuda(cudaMemset(ptr, 0, count * sizeof(T)));
        }
    }
};
