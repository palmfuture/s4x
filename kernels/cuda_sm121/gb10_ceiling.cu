#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)
#define CHECK_CUBLAS(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); exit(1); } } while(0)

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

template<int USE_CS, int UNROLL>
__global__ void stream_read_u4_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_u4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    size_t i = tid;
    size_t step = stride * UNROLL;
    for (; i + step <= n_u4; i += step) {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            uint4 v = USE_CS ? ld_cs_u4(src + i + u * stride) : __ldg(src + i + u * stride);
            acc0 ^= v.x; acc1 ^= v.y; acc2 ^= v.z; acc3 ^= v.w;
        }
    }
    for (; i < n_u4; i += stride) {
        uint4 v = USE_CS ? ld_cs_u4(src + i) : __ldg(src + i);
        acc0 ^= v.x; acc1 ^= v.y; acc2 ^= v.z; acc3 ^= v.w;
    }
    uint32_t out = acc0 ^ acc1 ^ acc2 ^ acc3;
    if (out == 0xdeadbeefu) sink[tid & 1023] = out;
}

__global__ void stream_copy_u4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v = ld_cs_u4(src + i);
        dst[i] = v;
    }
}

static float median_ms(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    int clock_khz = 0, mem_clock_khz = 0, mem_bus = 0, l2_bytes = 0;
    int max_smem_optin = 0, regs_sm = 0, sm_threads = 0, sm_blocks = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&mem_bus, cudaDevAttrGlobalMemoryBusWidth, 0);
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0);
    cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    cudaDeviceGetAttribute(&regs_sm, cudaDevAttrMaxRegistersPerMultiprocessor, 0);
    cudaDeviceGetAttribute(&sm_threads, cudaDevAttrMaxThreadsPerMultiProcessor, 0);
    cudaDeviceGetAttribute(&sm_blocks, cudaDevAttrMaxBlocksPerMultiprocessor, 0);

    printf("=== GPU PROPERTIES ===\n");
    printf("name=%s\n", prop.name);
    printf("cc=%d.%d\n", prop.major, prop.minor);
    printf("sm_count=%d\n", prop.multiProcessorCount);
    printf("l2_cache_bytes=%d (%.2f MiB)\n", l2_bytes, l2_bytes / (1024.0 * 1024.0));
    printf("smem_per_sm=%zu (%zu KiB)\n", prop.sharedMemPerMultiprocessor, prop.sharedMemPerMultiprocessor / 1024);
    printf("smem_per_block=%zu (%zu KiB)\n", prop.sharedMemPerBlock, prop.sharedMemPerBlock / 1024);
    printf("smem_per_block_optin=%d (%d KiB)\n", max_smem_optin, max_smem_optin / 1024);
    printf("regs_per_sm=%d regs_per_block=%d\n", regs_sm, prop.regsPerBlock);
    printf("max_threads_per_sm=%d max_blocks_per_sm=%d warp_size=%d\n", sm_threads, sm_blocks, prop.warpSize);
    printf("clock_mhz=%.1f mem_clock_mhz=%.1f mem_bus_bits=%d\n", clock_khz / 1000.0, mem_clock_khz / 1000.0, mem_bus);
    printf("total_global_mem_gib=%.2f integrated=%d unified=%d\n", prop.totalGlobalMem / (1024.0*1024.0*1024.0), prop.integrated, prop.unifiedAddressing);

    // 1. Empirical LPDDR5X Read & Copy Bandwidth (512 MB buffer, cold L2)
    printf("\n=== EMPIRICAL LPDDR5X BANDWIDTH (COLD L2) ===\n");
    size_t sizes_mb[] = {256, 512};
    uint32_t* d_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sink, 4096));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    double best_read_gbs = 0.0;
    for (size_t sz_mb : sizes_mb) {
        size_t bytes = sz_mb * 1024ULL * 1024ULL;
        size_t n_u4 = bytes / 16;
        uint4* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, bytes));
        CHECK_CUDA(cudaMemset(d_buf, 0x5A, bytes));

        int mults[] = {4, 8, 16, 32, 64};
        for (int m : mults) {
            int grid = prop.multiProcessorCount * m;
            int block = 256;
            for (int cs = 0; cs <= 1; ++cs) {
                for (int w = 0; w < 5; ++w) {
                    if (cs) stream_read_u4_kernel<1, 4><<<grid, block>>>(d_buf, d_sink, n_u4);
                    else    stream_read_u4_kernel<0, 4><<<grid, block>>>(d_buf, d_sink, n_u4);
                }
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<float> times;
                for (int it = 0; it < 20; ++it) {
                    CHECK_CUDA(cudaEventRecord(ev0));
                    if (cs) stream_read_u4_kernel<1, 4><<<grid, block>>>(d_buf, d_sink, n_u4);
                    else    stream_read_u4_kernel<0, 4><<<grid, block>>>(d_buf, d_sink, n_u4);
                    CHECK_CUDA(cudaEventRecord(ev1));
                    CHECK_CUDA(cudaEventSynchronize(ev1));
                    float ms = 0.f;
                    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                    times.push_back(ms);
                }
                float med = median_ms(times);
                double gbs = (double)bytes / (med * 1e6);
                if (gbs > best_read_gbs) best_read_gbs = gbs;
                printf("read_%s_%zuMB grid=%d (%dxSM) med=%.3fms bw=%.2f GB/s\n",
                       cs ? "ldcs_u4" : "ldg_u4", sz_mb, grid, m, med, gbs);
            }
        }
        // Copy bandwidth (256MB -> 256MB = 512MB total traffic)
        if (sz_mb == 256) {
            uint4* d_dst = nullptr;
            CHECK_CUDA(cudaMalloc(&d_dst, bytes));
            int grid = prop.multiProcessorCount * 16;
            for (int w = 0; w < 5; ++w) stream_copy_u4_kernel<<<grid, 256>>>(d_buf, d_dst, n_u4);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> times;
            for (int it = 0; it < 20; ++it) {
                CHECK_CUDA(cudaEventRecord(ev0));
                stream_copy_u4_kernel<<<grid, 256>>>(d_buf, d_dst, n_u4);
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                times.push_back(ms);
            }
            float med = median_ms(times);
            double gbs = (double)(2 * bytes) / (med * 1e6);
            printf("copy_256MB_rw512MB grid=%d med=%.3fms bw=%.2f GB/s\n", grid, med, gbs);
            CHECK_CUDA(cudaFree(d_dst));
        }
        CHECK_CUDA(cudaFree(d_buf));
    }
    printf("BEST_EMPIRICAL_READ_BW=%.2f GB/s\n", best_read_gbs);

    // 2. cuBLAS BF16, FP16, INT8 Tensor Core benchmarks
    // Flush L2 between iterations for small-M shapes using a 64 MB buffer!
    printf("\n=== CUBLAS TENSOR CORE CEILING ===\n");
    size_t flush_bytes = 64ULL * 1024 * 1024;
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    CHECK_CUDA(cudaMemset(d_flush, 1, flush_bytes));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    struct Shape { const char* name; int M, N, K; };
    Shape shapes[] = {
        {"mlp_gate_M1",    1, 12288, 4096},
        {"mlp_gate_M4",    4, 12288, 4096},
        {"mlp_gate_M8",    8, 12288, 4096},
        {"mlp_gate_M16",  16, 12288, 4096},
        {"mlp_gate_M512", 512, 12288, 4096},
        {"mlp_gate_M2048",2048, 12288, 4096},
        {"mlp_down_M1",    1, 4096, 12288},
        {"mlp_down_M8",    8, 4096, 12288},
        {"mlp_down_M512", 512, 4096, 12288},
        {"sq4096_M4096",  4096, 4096, 4096},
    };

    // Allocate max sizes
    int maxM = 4096, maxN = 12288, maxK = 12288;
    __nv_bfloat16 *d_A_bf16, *d_B_bf16, *d_C_bf16;
    int8_t *d_A_s8, *d_B_s8;
    int32_t *d_C_s32;
    CHECK_CUDA(cudaMalloc(&d_A_bf16, (size_t)maxM * maxK * 2));
    CHECK_CUDA(cudaMalloc(&d_B_bf16, (size_t)maxN * maxK * 2));
    CHECK_CUDA(cudaMalloc(&d_C_bf16, (size_t)maxM * maxN * 2));
    CHECK_CUDA(cudaMalloc(&d_A_s8,   (size_t)maxM * maxK));
    CHECK_CUDA(cudaMalloc(&d_B_s8,   (size_t)maxN * maxK));
    CHECK_CUDA(cudaMalloc(&d_C_s32,  (size_t)maxM * maxN * 4));
    CHECK_CUDA(cudaMemset(d_A_bf16, 0x3c, (size_t)maxM * maxK * 2));
    CHECK_CUDA(cudaMemset(d_B_bf16, 0x3c, (size_t)maxN * maxK * 2));
    CHECK_CUDA(cudaMemset(d_A_s8, 1, (size_t)maxM * maxK));
    CHECK_CUDA(cudaMemset(d_B_s8, 1, (size_t)maxN * maxK));

    float alpha_f = 1.0f, beta_f = 0.0f;
    int32_t alpha_i = 1, beta_i = 0;

    // Row-major C[M,N] = A[M,K] @ B[N,K]^T  <==> Col-major C^T[N,M] = B^T[N,K]^T?
    // Wait: B row-major [N,K] is col-major [K,N]. So op(B)=T gives [N,K].
    // A row-major [M,K] is col-major [K,M]. So op(A)=N gives [K,M].
    // C_col[N,M] = op_T(B_col[K,N]) * op_N(A_col[K,M]) => m=N, n=M, k=K, transa=T, transb=N, lda=K, ldb=K, ldc=N!
    for (const auto& s : shapes) {
        int M = s.M, N = s.N, K = s.K;
        double flops = 2.0 * M * N * K;

        // BF16
        for (int w = 0; w < 5; ++w) {
            CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                &alpha_f, d_B_bf16, CUDA_R_16BF, K, d_A_bf16, CUDA_R_16BF, K,
                &beta_f, d_C_bf16, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> t_bf16;
        int iters = (M <= 16) ? 30 : 20;
        for (int it = 0; it < iters; ++it) {
            stream_read_u4_kernel<1, 4><<<prop.multiProcessorCount * 8, 256>>>(d_flush, d_sink, flush_bytes / 16);
            CHECK_CUDA(cudaEventRecord(ev0));
            CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                &alpha_f, d_B_bf16, CUDA_R_16BF, K, d_A_bf16, CUDA_R_16BF, K,
                &beta_f, d_C_bf16, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            t_bf16.push_back(ms);
        }
        float us_bf16 = median_ms(t_bf16) * 1000.0f;
        double bytes_bf16 = (double)N * K * 2.0 + (double)M * K * 2.0 + (double)M * N * 2.0;
        double gbs_bf16 = bytes_bf16 / (us_bf16 * 1e3);
        double tflops_bf16 = flops / (us_bf16 * 1e6);

        // INT8
        for (int w = 0; w < 5; ++w) {
            CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                &alpha_i, d_B_s8, CUDA_R_8I, K, d_A_s8, CUDA_R_8I, K,
                &beta_i, d_C_s32, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> t_i8;
        for (int it = 0; it < iters; ++it) {
            stream_read_u4_kernel<1, 4><<<prop.multiProcessorCount * 8, 256>>>(d_flush, d_sink, flush_bytes / 16);
            CHECK_CUDA(cudaEventRecord(ev0));
            CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                &alpha_i, d_B_s8, CUDA_R_8I, K, d_A_s8, CUDA_R_8I, K,
                &beta_i, d_C_s32, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            t_i8.push_back(ms);
        }
        float us_i8 = median_ms(t_i8) * 1000.0f;
        double bytes_i8 = (double)N * K * 1.0 + (double)M * K * 1.0 + (double)M * N * 4.0;
        double gbs_i8 = bytes_i8 / (us_i8 * 1e3);
        double tops_i8 = flops / (us_i8 * 1e6);

        printf("%-15s (%4dx%5dx%5d) | BF16: %8.1f us (%6.1f GB/s, %6.2f TFLOPS) | INT8: %8.1f us (%6.1f GB/s, %6.2f TOPS)\n",
               s.name, M, N, K, us_bf16, gbs_bf16, tflops_bf16, us_i8, gbs_i8, tops_i8);
    }

    cublasDestroy(handle);
    return 0;
}
