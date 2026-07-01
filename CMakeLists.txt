cmake_minimum_required(VERSION 3.18)
project(Transformer-CUDA LANGUAGES CUDA CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES "75;80;86")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/MD")

set(SOURCES
    src/tensor/Tensor.cpp
    dataset/MNISTLoader.cpp
    kernels/matmul.cu
    kernels/elementwise.cu
    kernels/softmax.cu
    kernels/layernorm.cu
    kernels/activation.cu
    src/layers/Linear.cu
    src/layers/ReLU.cu
    src/layers/Softmax.cu
    src/layers/LayerNorm.cu
    src/layers/PatchEmbed.cu
    src/layers/PositionalEncoding.cu
    src/layers/Classifier.cu
    src/attention/ScaledDotProduct.cu
    src/attention/MultiHeadAttention.cu
    src/encoder/EncoderLayer.cu
    src/encoder/TransformerEncoder.cu
    src/loss/CrossEntropy.cu
)

include_directories(include)
include_directories(include/dataset)
include_directories(dataset)

add_library(transformer_lib STATIC ${SOURCES})

add_executable(mnist_train examples/mnist_train.cu)
target_link_libraries(mnist_train transformer_lib)

add_executable(test_tensor tests/test_tensor.cu)
target_link_libraries(test_tensor transformer_lib)

add_executable(test_matmul tests/test_matmul.cu)
target_link_libraries(test_matmul transformer_lib)

add_executable(test_softmax tests/test_softmax.cu)
target_link_libraries(test_softmax transformer_lib)

add_executable(test_encoder tests/test_encoder.cu)
target_link_libraries(test_encoder transformer_lib)
