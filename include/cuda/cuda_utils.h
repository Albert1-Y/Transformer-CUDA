#pragma once
#include <cuda_runtime.h>
#include <iostream>
#include <string>

#define checkCuda(ans) { checkCudaImpl((ans), __FILE__, __LINE__); }

inline void checkCudaImpl(cudaError_t code, const char* file, int line) {
    if (code != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(code)
                  << " at " << file << ":" << line << std::endl;
        exit(EXIT_FAILURE);
    }
}

inline int getCudaDeviceCount() {
    int count;
    checkCuda(cudaGetDeviceCount(&count));
    return count;
}

inline void setCudaDevice(int device) {
    checkCuda(cudaSetDevice(device));
}

inline dim3 getBlockGrid(size_t n, size_t block_size = 256) {
    return dim3((n + block_size - 1) / block_size);
}

inline dim3 getBlockGrid2D(size_t rows, size_t cols, size_t block_rows = 16, size_t block_cols = 16) {
    return dim3((cols + block_cols - 1) / block_cols,
                (rows + block_rows - 1) / block_rows);
}
