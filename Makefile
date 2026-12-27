CC ?= cc
NVCC ?= nvcc
HIPCC ?= hipcc
PYTHON ?= python3
CUDA_ARCH ?= sm_86
ROCM_ARCH ?= gfx1200

.PHONY: test ref-test test-kv test-quantizer test-eval cuda-sm86 verify-sm86 cuda-kv-sm86 verify-kv-sm86 cuda-sm121 cuda-sm121-libs ptx-kv-sm86 ptx-kv-sm120 rocm-gfx1200 verify-gfx1200 rocm-kv-gfx1200 verify-kv-gfx1200 clean

test: ref-test test-kv test-quantizer test-eval

ref-test:
	$(PYTHON) reference/s4x_ref_decoder_v1p1.py --verify

test-kv:
	$(PYTHON) reference/s4x_kv_ref_v1.py --verify

test-quantizer:
	$(PYTHON) quantizer/test_quantizer.py

test-eval:
	$(PYTHON) eval/test_palmfuture_eval.py

cuda-sm86:
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) --ptxas-options=-v \
		-Ireference -Ikernels -Ikernels/cuda_sm86 \
		--compiler-options -fPIC -shared \
		kernels/cuda_sm86/s4x_gemm_v1p1_sm86.cu reference/s4x_ref_decoder_v1p1.c \
		-lm -o build/libs4x_gemm_v1p1_sm86.so
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) --ptxas-options=-v \
		-Ireference -Ikernels -Ikernels/cuda_sm86 \
		kernels/cuda_sm86/s4x_gemm_v1p1_sm86.cu kernels/cuda_sm86/s4x_bench_v1p1_sm86.cu reference/s4x_ref_decoder_v1p1.c \
		-lcublas -lcublasLt -lm -o build/s4x_bench_v1p1_sm86

verify-sm86: cuda-sm86
	./build/s4x_bench_v1p1_sm86 --verify

cuda-kv-sm86:
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) --ptxas-options=-v \
		-Ireference -Ikernels -Ikernels/cuda_sm86 \
		--compiler-options -fPIC -shared \
		kernels/cuda_sm86/s4x_kv_v1_sm86.cu reference/s4x_kv_ref_v1.c \
		-lm -o build/libs4x_kv_v1_sm86.so
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) --ptxas-options=-v \
		-Ireference -Ikernels -Ikernels/cuda_sm86 \
		kernels/cuda_sm86/s4x_kv_v1_sm86.cu kernels/cuda_sm86/s4x_kv_bench_v1_sm86.cu reference/s4x_kv_ref_v1.c \
		-lm -o build/s4x_kv_bench_v1_sm86

verify-kv-sm86: cuda-kv-sm86
	./build/s4x_kv_bench_v1_sm86 --verify

cuda-sm121-libs:
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_121,code=sm_121 --ptxas-options=-v \
		-Ireference -Ikernels -Ikernels/cuda_sm86 -Ikernels/cuda_sm121 \
		--compiler-options -fPIC -shared \
		kernels/cuda_sm121/s4x_gemm_v1p1_sm121.cu reference/s4x_ref_decoder_v1p1.c \
		-lm -o build/libs4x_gemm_v1p1_sm121.so
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_121,code=sm_121 --ptxas-options=-v \
		-Ireference -Ikernels -Ikernels/cuda_sm86 -Ikernels/cuda_sm121 \
		--compiler-options -fPIC -shared \
		kernels/cuda_sm121/s4x_kv_v1_sm121.cu reference/s4x_kv_ref_v1.c \
		-lm -o build/libs4x_kv_v1_sm121.so

cuda-sm121: cuda-sm121-libs
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -gencode arch=compute_121,code=sm_121 --ptxas-options=-v \
		-Ireference -Ikernels -Ikernels/cuda_sm86 -Ikernels/cuda_sm121 \
		kernels/cuda_sm121/s4x_gemm_v1p1_sm121.cu kernels/cuda_sm121/s4x_fused_moe_v1p1_sm121.cu \
		kernels/cuda_sm121/s4x_kv_v1_sm121.cu kernels/cuda_sm121/s4x_kv_v1_dsa_sm121.cu \
		kernels/cuda_sm121/bench_all_sm121.cu reference/s4x_ref_decoder_v1p1.c reference/s4x_kv_ref_v1.c \
		-lcublas -lcublasLt -lm -o build/bench_all_sm121

ptx-kv-sm86:
	mkdir -p build
	$(NVCC) -O3 -std=c++17 --ptx -arch=sm_86 -Ikernels -Ikernels/cuda_sm86 \
		kernels/cuda_sm86/s4x_kv_v1_sm86.cu -o build/s4x_kv_v1_sm86.ptx

ptx-kv-sm120:
	mkdir -p build
	$(NVCC) -O3 -std=c++17 --ptx -arch=sm_120 -Ikernels -Ikernels/cuda_sm86 \
		kernels/cuda_sm86/s4x_kv_v1_sm86.cu -o build/s4x_kv_v1_sm120.ptx

ROCM_LDFLAGS ?= $(if $(ROCM_PATH),-L$(ROCM_PATH)/lib,) $(if $(ROCM_LIBS),-L$(ROCM_LIBS) -Wl,-rpath,$(ROCM_LIBS),)

rocm-gfx1200:
	mkdir -p build
	$(CC) -O3 -std=c99 -fPIC -c reference/s4x_ref_decoder_v1p1.c -o build/s4x_ref_decoder_v1p1.o
	$(HIPCC) -O3 -std=c++17 --offload-arch=$(ROCM_ARCH) -Rpass-analysis=kernel-resource-usage \
		-Ireference -Ikernels -Ikernels/rocm_gfx1200 -fPIC -c \
		kernels/rocm_gfx1200/s4x_gemm_v1p1_gfx1200.hip -o build/s4x_gemm_v1p1_gfx1200.o
	$(HIPCC) -O3 -std=c++17 --offload-arch=$(ROCM_ARCH) \
		-Ireference -Ikernels -Ikernels/rocm_gfx1200 -c \
		kernels/rocm_gfx1200/s4x_bench_v1p1_gfx1200.hip -o build/s4x_bench_v1p1_gfx1200.o
	$(HIPCC) --offload-arch=$(ROCM_ARCH) -shared $(ROCM_LDFLAGS) \
		build/s4x_gemm_v1p1_gfx1200.o build/s4x_ref_decoder_v1p1.o \
		-lm -o build/libs4x_gemm_v1p1_gfx1200.so
	$(HIPCC) --offload-arch=$(ROCM_ARCH) $(ROCM_LDFLAGS) \
		build/s4x_gemm_v1p1_gfx1200.o build/s4x_bench_v1p1_gfx1200.o build/s4x_ref_decoder_v1p1.o \
		-lhipblaslt -lm -o build/s4x_bench_v1p1_gfx1200

verify-gfx1200: rocm-gfx1200
	./build/s4x_bench_v1p1_gfx1200 --verify

rocm-kv-gfx1200:
	mkdir -p build
	$(CC) -O3 -std=c99 -fPIC -c reference/s4x_kv_ref_v1.c -o build/s4x_kv_ref_v1.o
	$(HIPCC) -O3 -std=c++17 --offload-arch=$(ROCM_ARCH) -Rpass-analysis=kernel-resource-usage \
		-Ireference -Ikernels -Ikernels/rocm_gfx1200 -fPIC -c \
		kernels/rocm_gfx1200/s4x_kv_v1_gfx1200.hip -o build/s4x_kv_v1_gfx1200.o
	$(HIPCC) -O3 -std=c++17 --offload-arch=$(ROCM_ARCH) \
		-Ireference -Ikernels -Ikernels/rocm_gfx1200 -c \
		kernels/rocm_gfx1200/s4x_kv_bench_v1_gfx1200.hip -o build/s4x_kv_bench_v1_gfx1200.o
	$(HIPCC) --offload-arch=$(ROCM_ARCH) -shared $(ROCM_LDFLAGS) \
		build/s4x_kv_v1_gfx1200.o build/s4x_kv_ref_v1.o \
		-lm -o build/libs4x_kv_v1_gfx1200.so
	$(HIPCC) --offload-arch=$(ROCM_ARCH) $(ROCM_LDFLAGS) \
		build/s4x_kv_v1_gfx1200.o build/s4x_kv_bench_v1_gfx1200.o build/s4x_kv_ref_v1.o \
		-lm -o build/s4x_kv_bench_v1_gfx1200

verify-kv-gfx1200: rocm-kv-gfx1200
	./build/s4x_kv_bench_v1_gfx1200 --verify

clean:
	rm -rf build /tmp/s4x_v1p1_ref_test
