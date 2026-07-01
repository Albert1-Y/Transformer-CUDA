NVCC = nvcc
NVCCFLAGS = -O3 -std=c++17 -arch=sm_75 -Xcompiler "/MD"
INCLUDES = -Iinclude -Idataset

KERNELS = kernels/matmul.cu kernels/elementwise.cu kernels/softmax.cu \
          kernels/layernorm.cu kernels/activation.cu

SRC = src/tensor/Tensor.cpp dataset/MNISTLoader.cpp \
      src/layers/Linear.cu src/layers/ReLU.cu src/layers/Softmax.cu \
      src/layers/LayerNorm.cu src/layers/PatchEmbed.cu \
      src/layers/PositionalEncoding.cu src/layers/Classifier.cu \
      src/attention/ScaledDotProduct.cu src/attention/MultiHeadAttention.cu \
      src/encoder/EncoderLayer.cu src/encoder/TransformerEncoder.cu \
      src/loss/CrossEntropy.cu

LIB_OBJS = $(SRC:.cpp=.o) $(SRC:.cu=.o) $(KERNELS:.cu=.o)
LIB_OBJS := $(LIB_OBJS:.cpp=.o)

%.o: %.cu
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

%.o: %.cpp
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

libtransformer.a: $(LIB_OBJS)
	ar rcs $@ $^

mnist_train: examples/mnist_train.cu libtransformer.a
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< libtransformer.a

test_tensor: tests/test_tensor.cu libtransformer.a
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< libtransformer.a

test_matmul: tests/test_matmul.cu libtransformer.a
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< libtransformer.a

test_softmax: tests/test_softmax.cu libtransformer.a
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< libtransformer.a

test_encoder: tests/test_encoder.cu libtransformer.a
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $@ $< libtransformer.a

all: libtransformer.a mnist_train test_tensor test_matmul test_softmax test_encoder

clean:
	rm -f $(LIB_OBJS) libtransformer.a mnist_train test_tensor test_matmul test_softmax test_encoder

.PHONY: all clean
