# Transformer-CUDA

Transformer (Attention Is All You Need) implementado desde cero en C++17 y CUDA, sin frameworks externos.

Clasifica MNIST usando solo el Encoder con Patch Embedding.

## Requisitos

- Windows 10/11
- Visual Studio 2022 con componentes "Desarrollo para el escritorio con C++"
- CUDA Toolkit 12.x o 13.x (probado con 13.3)
- CMake 3.20+
- GPU NVIDIA con Compute Capability 7.5+ (RTX 30xx, 40xx, A-series, etc.)

## Descargar MNIST

```bash
# Crear carpeta
mkdir datasets

# Descargar (o usa tu método preferido)
curl -L -o datasets/train-images-idx3-ubyte https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte
curl -L -o datasets/train-labels-idx1-ubyte https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte
curl -L -o datasets/t10k-images-idx3-ubyte https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte
curl -L -o datasets/t10k-labels-idx1-ubyte https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte
```

## Compilar

```bash
cmake -S . -B build
cmake --build build --config Release
```

## Ejecutar

```bash
# Modo batcheado (32 samples por batch, rápido)
.\build\Release\mnist_train.exe datasets

# Modo online (1 sample por iteración, lento)
.\build\Release\mnist_train.exe datasets --online
```

## Tests

```bash
.\build\Release\test_tensor.exe
.\build\Release\test_matmul.exe
.\build\Release\test_softmax.exe
.\build\Release\test_encoder.exe
```

## Arquitectura

```
MNIST 28x28
  → PatchEmbed (patches 7x7, 16 tokens, proyección a d_model=64)
  → PositionalEncoding (sinusoidal)
  → 2x EncoderLayer
      MultiHeadAttention (4 cabezas)
      + residual + LayerNorm
      FFN (Linear 64→256→64 + ReLU)
      + residual + LayerNorm
  → Classifier (mean pooling → Linear 64→10 → Softmax)
  → CrossEntropyLoss
```

## Estructura

```
include/
├── tensor/Tensor.h          # Tensor GPU con shape, CPU/GPU transfer
├── math/ops.h               # matmul, add, sub, mul, scale, transpose
├── cuda/cuda_utils.h        # checkCuda, grid helpers
├── memory.h                 # RAII DevicePtr
├── layers/                  # Linear, ReLU, Softmax, LayerNorm, PatchEmbed, PositionalEncoding, Classifier
├── attention/               # ScaledDotProductAttention, MultiHeadAttention
├── encoder/                 # EncoderLayer, TransformerEncoder
├── loss/                    # CrossEntropyLoss
└── dataset/                 # MNISTLoader
src/                         # Implementaciones .cu
kernels/                     # Kernels CUDA (matmul, elementwise, softmax, layernorm, activation)
examples/mnist_train.cu      # Training loop
tests/                       # Tests unitarios
```

## Parámetros por defecto

| Parámetro | Valor |
|-----------|-------|
| d_model | 64 |
| heads | 4 |
| layers | 2 |
| d_ff | 256 |
| patch_size | 7 |
| epochs | 5 |
| batch_size | 32 (batched) / 1 (online) |
| learning_rate | 0.01 |
| optimizer | SGD |
| weight_init | Xavier uniform |

## Resultados (MNIST, 10 épocas)

| Época | Loss | Train Acc | Test Acc |
|-------|------|-----------|----------|
| 1 | 2.19 | 21.7% | 23.5% |
| 2 | 1.67 | 43.0% | 52.3% |
| 3 | 1.01 | 66.0% | 70.8% |
| 4 | 0.72 | 77.0% | 78.5% |
| 5 | 0.55 | 83.1% | 82.1% |
| 10 | 0.27 | 91.7% | 91.5% |
