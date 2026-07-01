#pragma once
#include "../tensor/Tensor.h"

namespace ops {

void matmul(const Tensor& A, const Tensor& B, Tensor& C, bool transA = false, bool transB = false);

void add(const Tensor& A, const Tensor& B, Tensor& C);
void add(const Tensor& A, float scalar, Tensor& C);
void sub(const Tensor& A, const Tensor& B, Tensor& C);
void mul(const Tensor& A, const Tensor& B, Tensor& C);
void mul(const Tensor& A, float scalar, Tensor& C);

void transpose(const Tensor& A, Tensor& C);

void batchedMatmul(const Tensor& A, const Tensor& B, Tensor& C,
                   bool transA = false, bool transB = false);

void copy(const Tensor& src, Tensor& dst);

} // namespace ops
