#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

#include "s4x_v1p1_common.h"
#include "s4x_ref_decoder_v1p1.h"
#include "s4x_gemm_v1p1_sm86.h"
#include "s4x_fused_moe_v1p1_sm86.h"
#include "s4x_kv_v1_common.h"
#include "s4x_kv_v1_sm86.h"
#include "s4x_kv_v1_dsa_sm86.h"
#include "s4x_kv_ref_v1.h"

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

static uint32_t rng_next(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static s4x_v1p1_profile_t make_prof(s4x_v1p1_rate_t r) {
    s4x_v1p1_profile_t p{};
    p.v_dim = 4; p.n_steps = 256;
    p.k_c = (r == S4X_V1P1_RATE_2P5 || r == S4X_V1P1_RATE_3P5) ? 2u : 4u;
    p.f_bits = (r == S4X_V1P1_RATE_2P5 || r == S4X_V1P1_RATE_3P0) ? 2u : 3u;
    p.n_bins = (r == S4X_V1P1_RATE_4P0) ? 1024u : 256u;
    p.t_bytes = (p.k_c == 2u) ? 64u : 128u;
    p.f_bytes = (p.f_bits == 2u) ? 256u : 384u;
    p.strip_bytes = p.t_bytes + p.f_bytes;
    return p;
}

static bool verify_linear_sm121_modes() {
    printf("=== Extra Gate 1: Linear Mode 1/7/8 Exact INT32 0-Mismatch & CUDA Graph ===\n");
    s4x_v1p1_sm86_tables_t tbls{};
    CUDA_CHECK(s4x_v1p1_sm86_init_tables(&tbls));

    int8_t h_tbl256[256], h_tbl1024[1024];
    s4x_v1p1_init_s8_table_256(h_tbl256);
    s4x_v1p1_init_s8_table_1024(h_tbl1024);

    int N = 256, K = 512;
    s4x_v1p1_rate_t rates[4] = {S4X_V1P1_RATE_2P5, S4X_V1P1_RATE_3P0, S4X_V1P1_RATE_3P5, S4X_V1P1_RATE_4P0};
    int Ms[] = {1, 4, 8, 16, 128};
    uint32_t rng = 0x54581210u;
    bool all_ok = true;

    for (auto r : rates) {
        s4x_v1p1_profile_t prof = make_prof(r);
        size_t q_bytes = (size_t)(N / 16) * (K / 64) * prof.strip_bytes;
        std::vector<uint8_t> h_q(q_bytes);
        for (auto& b : h_q) b = (uint8_t)(rng_next(rng) & 0xFF);

        // Decode reference weights Q_s8[N, K]
        std::vector<int8_t> h_W(N * K);
        const int8_t* h_tbl = (prof.n_bins == 256) ? h_tbl256 : h_tbl1024;
        for (int nt = 0; nt < N / 16; ++nt) {
            for (int kt = 0; kt < K / 64; ++kt) {
                int8_t strip_out[16 * 64];
                s4x_v1p1_decode_strip_s8(
                    h_q.data() + ((size_t)nt * (K / 64) + kt) * prof.strip_bytes,
                    &prof, h_tbl, strip_out
                );
                for (int rr = 0; rr < 16; ++rr)
                    memcpy(&h_W[(nt * 16 + rr) * K + kt * 64], &strip_out[rr * 64], 64);
            }
        }

        uint8_t* d_q;
        CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_bytes, cudaMemcpyHostToDevice));

        for (int M : Ms) {
            std::vector<int8_t> h_A(M * K);
            for (auto& a : h_A) a = (int8_t)((int)(rng_next(rng) % 255) - 127);

            std::vector<int32_t> ref_C(M * N, 0);
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    int32_t s = 0;
                    for (int k = 0; k < K; ++k) s += (int32_t)h_A[m * K + k] * (int32_t)h_W[n * K + k];
                    ref_C[m * N + n] = s;
                }

            int8_t* d_A; int32_t* d_C; int32_t* d_C_g;
            CUDA_CHECK(cudaMalloc(&d_A, M * K));
            CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_C_g, M * N * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K, cudaMemcpyHostToDevice));

            // Auto dispatch (hits Mode 1 for M=1, Mode 8 smallm_tc for M=4/8/16, Mode 7/4 for M=128)
            CUDA_CHECK(s4x_v1p1_sm86_gemm_s32(d_A, d_q, &tbls, d_C, M, N, K, r, 0, 0, 0));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> got_C(M * N);
            CUDA_CHECK(cudaMemcpy(got_C.data(), d_C, M * N * sizeof(int32_t), cudaMemcpyDeviceToHost));
            int mismatches = 0;
            for (int i = 0; i < M * N; ++i) if (got_C[i] != ref_C[i]) ++mismatches;

            // CUDA Graph capture & replay bit-exact check
            cudaStream_t st;
            CUDA_CHECK(cudaStreamCreate(&st));
            cudaGraph_t graph; cudaGraphExec_t gexec;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            CUDA_CHECK(s4x_v1p1_sm86_gemm_s32(d_A, d_q, &tbls, d_C_g, M, N, K, r, 0, 0, st));
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(gexec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<int32_t> got_Cg(M * N);
            CUDA_CHECK(cudaMemcpy(got_Cg.data(), d_C_g, M * N * sizeof(int32_t), cudaMemcpyDeviceToHost));
            int g_diffs = 0;
            for (int i = 0; i < M * N; ++i) if (got_Cg[i] != got_C[i]) ++g_diffs;

            bool ok = (mismatches == 0 && g_diffs == 0);
            all_ok &= ok;
            printf("  rate=%d M=%3d: mismatches=%d graph_diffs=%d [%s]\n", (int)r, M, mismatches, g_diffs, ok ? "PASS" : "FAIL");

            cudaGraphExecDestroy(gexec); cudaGraphDestroy(graph); cudaStreamDestroy(st);
            cudaFree(d_A); cudaFree(d_C); cudaFree(d_C_g);
        }
        cudaFree(d_q);
    }

    CUDA_CHECK(s4x_v1p1_sm86_free_tables(&tbls));
    return all_ok;
}

static bool verify_kv_tc_mqa256() {
    printf("=== Extra Gate 2: S4X-KV TC MQA-256 (Hq=16, Hkv=1, D=256) Parity & CUDA Graph ===\n");
    const int B = 2, Hq = 16, Hkv = 1, D = 256, n_pages = 32, n_tail = 12;
    const float sm_scale = 1.0f / sqrtf((float)D);
    uint32_t rng = 0x25616001u;
    auto randf = [&]() { return ((float)(rng_next(rng) & 0xFFFF) / 32768.0f - 1.0f) * 0.5f; };

    bool all_ok = true;
    s4x_kv_v1_dtype_t dtypes[2] = {S4X_KV_DTYPE_F16, S4X_KV_DTYPE_BF16};

    for (auto dt : dtypes) {
        int total_pages = B * n_pages;
        std::vector<uint16_t> h_k_raw((size_t)total_pages * Hkv * 64 * D);
        std::vector<uint16_t> h_v_raw((size_t)total_pages * Hkv * 64 * D);
        std::vector<float> h_k_f32(h_k_raw.size()), h_v_f32(h_v_raw.size());
        for (size_t i = 0; i < h_k_raw.size(); ++i) {
            float fk = randf(), fv = randf();
            if (dt == S4X_KV_DTYPE_F16) {
                __half hk = __float2half_rn(fk), hv = __float2half_rn(fv);
                h_k_raw[i] = __half_as_ushort(hk); h_v_raw[i] = __half_as_ushort(hv);
                h_k_f32[i] = __half2float(hk); h_v_f32[i] = __half2float(hv);
            } else {
                __nv_bfloat16 bk = __float2bfloat16_rn(fk), bv = __float2bfloat16_rn(fv);
                h_k_raw[i] = __bfloat16_as_ushort(bk); h_v_raw[i] = __bfloat16_as_ushort(bv);
                h_k_f32[i] = __bfloat162float(bk); h_v_f32[i] = __bfloat162float(bv);
            }
        }

        // Seal on GPU
        s4x_kv_v1_pool_t p{};
        p.num_pages = total_pages; p.num_kv_heads = Hkv; p.head_dim = D; p.rot_v = 128;
        size_t nh = (size_t)total_pages * Hkv;
        CUDA_CHECK(cudaMalloc(&p.k_q, nh * D * 32));
        CUDA_CHECK(cudaMalloc(&p.k_mu, nh * D * 2));
        CUDA_CHECK(cudaMalloc(&p.k_rms, nh * D * 2));
        CUDA_CHECK(cudaMalloc(&p.v_q, nh * 64 * (D / 2)));
        CUDA_CHECK(cudaMalloc(&p.v_rms, nh * 64 * 2 * 2));

        uint16_t *d_k_in, *d_v_in;
        int32_t *d_pids;
        CUDA_CHECK(cudaMalloc(&d_k_in, h_k_raw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_v_in, h_v_raw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_pids, total_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_k_in, h_k_raw.data(), h_k_raw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_in, h_v_raw.data(), h_v_raw.size() * 2, cudaMemcpyHostToDevice));
        std::vector<int32_t> h_pids(total_pages);
        for (int i = 0; i < total_pages; ++i) h_pids[i] = i;
        CUDA_CHECK(cudaMemcpy(d_pids, h_pids.data(), total_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(s4x_kv_v1_sm86_seal_page64(d_k_in, d_v_in, d_pids, total_pages, &p, dt, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        // Copy sealed pool back to host to compute exact CPU reference over dequantized S4X-KV pages!
        std::vector<uint8_t>  h_kq(nh * D * 32), h_vq(nh * 64 * (D / 2));
        std::vector<uint16_t> h_kmu(nh * D), h_krms(nh * D), h_vrms(nh * 64 * 2);
        CUDA_CHECK(cudaMemcpy(h_kq.data(), p.k_q, h_kq.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_kmu.data(), p.k_mu, h_kmu.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_krms.data(), p.k_rms, h_krms.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vq.data(), p.v_q, h_vq.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vrms.data(), p.v_rms, h_vrms.size() * 2, cudaMemcpyDeviceToHost));

        // Dequantize sealed K and V via normative CPU ref
        std::vector<float> h_k_deq(nh * 64 * D), h_v_deq(nh * 64 * D);
        for (int pid = 0; pid < total_pages; ++pid) {
            s4x_kv_v1_ref_unseal_page64(
                &h_kq[(size_t)pid * D * 32], &h_kmu[(size_t)pid * D], &h_krms[(size_t)pid * D],
                &h_vq[(size_t)pid * 64 * (D / 2)], &h_vrms[(size_t)pid * 64 * 2],
                D, &h_k_deq[(size_t)pid * 64 * D], &h_v_deq[(size_t)pid * 64 * D]
            );
        }

        // Q & tail
        std::vector<uint16_t> h_q(B * Hq * D), h_kt(B * n_tail * Hkv * D), h_vt(B * n_tail * Hkv * D);
        std::vector<float> h_q_f32(h_q.size()), h_kt_f32(h_kt.size()), h_vt_f32(h_vt.size());
        auto fill_vec = [&](std::vector<uint16_t>& raw, std::vector<float>& f32) {
            for (size_t i = 0; i < raw.size(); ++i) {
                float v = randf();
                if (dt == S4X_KV_DTYPE_F16) { __half h = __float2half_rn(v); raw[i] = __half_as_ushort(h); f32[i] = __half2float(h); }
                else { __nv_bfloat16 b = __float2bfloat16_rn(v); raw[i] = __bfloat16_as_ushort(b); f32[i] = __bfloat162float(b); }
            }
        };
        fill_vec(h_q, h_q_f32); fill_vec(h_kt, h_kt_f32); fill_vec(h_vt, h_vt_f32);

        uint16_t *d_q, *d_kt, *d_vt, *d_out, *d_out_g;
        int32_t *d_nsp, *d_nt;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kt, h_kt.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_vt, h_vt.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_out_g, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_nsp, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_nt, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kt, h_kt.data(), h_kt.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vt, h_vt.data(), h_vt.size() * 2, cudaMemcpyHostToDevice));
        std::vector<int32_t> h_nsp(B, n_pages), h_nt(B, n_tail);
        CUDA_CHECK(cudaMemcpy(d_nsp, h_nsp.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nt, h_nt.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

        size_t ws_b = s4x_kv_v1_sm86_decode_workspace_bytes(B, Hq, Hkv, D, n_pages);
        void* d_ws = nullptr;
        if (ws_b > 0) CUDA_CHECK(cudaMalloc(&d_ws, ws_b));

        for (int with_tail = 0; with_tail <= 1; ++with_tail) {
            for (int v_skip = 0; v_skip <= 1; ++v_skip) {
                CUDA_CHECK(s4x_kv_v1_sm86_paged_decode(
                    d_q, &p, d_pids, d_nsp, n_pages,
                    with_tail ? d_kt : nullptr, with_tail ? d_vt : nullptr, with_tail ? d_nt : nullptr, with_tail ? n_tail : 0,
                    B, Hq, sm_scale, v_skip, dt, d_out, d_ws, ws_b, 0
                ));
                CUDA_CHECK(cudaDeviceSynchronize());

                // CUDA Graph replay test
                cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
                cudaGraph_t gr; cudaGraphExec_t ge;
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                CUDA_CHECK(s4x_kv_v1_sm86_paged_decode(
                    d_q, &p, d_pids, d_nsp, n_pages,
                    with_tail ? d_kt : nullptr, with_tail ? d_vt : nullptr, with_tail ? d_nt : nullptr, with_tail ? n_tail : 0,
                    B, Hq, sm_scale, v_skip, dt, d_out_g, d_ws, ws_b, st
                ));
                CUDA_CHECK(cudaStreamEndCapture(st, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge, st));
                CUDA_CHECK(cudaStreamSynchronize(st));

                std::vector<uint16_t> h_out(B * Hq * D), h_out_g(B * Hq * D);
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_out_g.data(), d_out_g, h_out_g.size() * 2, cudaMemcpyDeviceToHost));
                int g_diffs = 0;
                for (size_t i = 0; i < h_out.size(); ++i) if (h_out[i] != h_out_g[i]) ++g_diffs;

                // CPU reference over dequantized K/V + optional tail
                double dot_ab = 0, na = 0, nb = 0, max_abs = 0;
                for (int b = 0; b < B; ++b) {
                    int total_t = n_pages * 64 + (with_tail ? n_tail : 0);
                    for (int h = 0; h < Hq; ++h) {
                        const float* qv = &h_q_f32[(b * Hq + h) * D];
                        std::vector<double> sc(total_t);
                        double mx = -1e30;
                        for (int t = 0; t < total_t; ++t) {
                            const float* kv = (t < n_pages * 64)
                                ? &h_k_deq[(size_t)(b * n_pages) * 64 * D + (size_t)t * D]
                                : &h_kt_f32[(size_t)b * n_tail * D + (size_t)(t - n_pages * 64) * D];
                            double s = 0;
                            for (int d = 0; d < D; ++d) s += (double)qv[d] * (double)kv[d];
                            s *= sm_scale;
                            sc[t] = s;
                            if (s > mx) mx = s;
                        }
                        double sum_e = 0;
                        for (int t = 0; t < total_t; ++t) { sc[t] = exp(sc[t] - mx); sum_e += sc[t]; }
                        std::vector<float> ref_o(D, 0.f);
                        for (int t = 0; t < total_t; ++t) {
                            double w = sc[t] / sum_e;
                            const float* vv = (t < n_pages * 64)
                                ? &h_v_deq[(size_t)(b * n_pages) * 64 * D + (size_t)t * D]
                                : &h_vt_f32[(size_t)b * n_tail * D + (size_t)(t - n_pages * 64) * D];
                            for (int d = 0; d < D; ++d) ref_o[d] += (float)(w * vv[d]);
                        }
                        if (v_skip) {
                            float tmp[128];
                            s4x_kv_rht128_fwd(&ref_o[0], tmp, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
                            memcpy(&ref_o[0], tmp, 128 * sizeof(float));
                            s4x_kv_rht128_fwd(&ref_o[128], tmp, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
                            memcpy(&ref_o[128], tmp, 128 * sizeof(float));
                        }
                        for (int d = 0; d < D; ++d) {
                            uint16_t raw = h_out[(b * Hq + h) * D + d];
                            float gv = (dt == S4X_KV_DTYPE_F16) ? __half2float(__ushort_as_half(raw)) : __bfloat162float(__ushort_as_bfloat16(raw));
                            float rv = ref_o[d];
                            dot_ab += (double)gv * rv; na += (double)gv * gv; nb += (double)rv * rv;
                            max_abs = std::max(max_abs, (double)fabsf(gv - rv));
                        }
                    }
                }
                double cos_sim = dot_ab / (sqrt(na) * sqrt(nb) + 1e-30);
                bool ok = (cos_sim >= 0.9999 && g_diffs == 0);
                all_ok &= ok;
                printf("  dtype=%s tail=%d v_skip=%d: cos=%.7f max_abs=%.5f graph_diffs=%d [%s]\n",
                       dt == S4X_KV_DTYPE_F16 ? "FP16" : "BF16", with_tail, v_skip, cos_sim, max_abs, g_diffs, ok ? "PASS" : "FAIL");
                cudaGraphExecDestroy(ge); cudaGraphDestroy(gr); cudaStreamDestroy(st);
            }
        }
        if (d_ws) cudaFree(d_ws);
        cudaFree(d_q); cudaFree(d_kt); cudaFree(d_vt); cudaFree(d_out); cudaFree(d_out_g);
        cudaFree(d_nsp); cudaFree(d_nt); cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_pids);
        cudaFree(p.k_q); cudaFree(p.k_mu); cudaFree(p.k_rms); cudaFree(p.v_q); cudaFree(p.v_rms);
    }
    return all_ok;
}

int main() {
    bool ok1 = verify_linear_sm121_modes();
    bool ok2 = verify_kv_tc_mqa256();
    printf("\nEXTRA SM121 GATE: %s\n", (ok1 && ok2) ? "ALL PASSED" : "FAILED");
    return (ok1 && ok2) ? 0 : 1;
}
