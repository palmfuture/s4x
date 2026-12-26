CC ?= cc
NVCC ?= nvcc
PYTHON ?= python3
CUDA_ARCH ?= sm_86

.PHONY: test ref-test cuda-sm86 verify-sm86 clean

test: ref-test

ref-test:
	$(PYTHON) reference/s4x_ref_decoder_v1p1.py --verify

cuda-sm86:
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) --ptxas-options=-v \
		-Ireference -Ikernels/cuda_sm86 \
		--compiler-options -fPIC -shared \
		kernels/cuda_sm86/s4x_gemm_v1p1_sm86.cu reference/s4x_ref_decoder_v1p1.c \
		-lm -o build/libs4x_gemm_v1p1_sm86.so
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) --ptxas-options=-v \
		-Ireference -Ikernels/cuda_sm86 \
		kernels/cuda_sm86/s4x_gemm_v1p1_sm86.cu kernels/cuda_sm86/s4x_bench_v1p1_sm86.cu reference/s4x_ref_decoder_v1p1.c \
		-lcublas -lcublasLt -lm -o build/s4x_bench_v1p1_sm86

verify-sm86: cuda-sm86
	./build/s4x_bench_v1p1_sm86 --verify

clean:
	rm -rf build /tmp/s4x_v1p1_ref_test
