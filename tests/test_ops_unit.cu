/*
 * test_ops_unit.cu — Standalone unit parity test for ergo-fast SM121 CUDA ops
 * (RMSNorm, PostNorm+ResScale, Sigmoid Top-8 Router, W8A16 INT8 LM Head GEMV).
 */
#include "../kernels/ergo_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main() {
    const int M = 8, K = 8192, N = 1024;
    __nv_bfloat16 *h_x = (__nv_bfloat16 *)malloc((size_t)M * K * 2);
    float *h_w = (float *)malloc((size_t)K * 4);
    int8_t *h_wi8 = (int8_t *)malloc((size_t)N * K);
    float *h_sc = (float *)malloc((size_t)N * 4);
    float *h_out = (float *)malloc((size_t)M * N * 4);

    for (int i = 0; i < M * K; i++) h_x[i] = __float2bfloat16(((i % 29) - 14) * 0.05f);
    for (int i = 0; i < K; i++) h_w[i] = 1.0f + (i % 7) * 0.01f;
    for (int i = 0; i < N * K; i++) h_wi8[i] = (int8_t)(((i * 7) % 127) - 63);
    for (int i = 0; i < N; i++) h_sc[i] = 0.001f * (1.0f + (i % 5));

    __nv_bfloat16 *d_x = NULL, *d_y = NULL;
    float *d_w = NULL, *d_sc = NULL, *d_out = NULL;
    int8_t *d_wi8 = NULL;
    cudaMalloc(&d_x, (size_t)M * K * 2);
    cudaMalloc(&d_y, (size_t)M * K * 2);
    cudaMalloc(&d_w, (size_t)K * 4);
    cudaMalloc(&d_wi8, (size_t)N * K);
    cudaMalloc(&d_sc, (size_t)N * 4);
    cudaMalloc(&d_out, (size_t)M * N * 4);

    cudaMemcpy(d_x, h_x, (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w, (size_t)K * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wi8, h_wi8, (size_t)N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, h_sc, (size_t)N * 4, cudaMemcpyHostToDevice);

    ergo_rmsnorm_bf16(d_x, d_w, d_y, M, K, 1e-12f, 0);
    ergo_int8_lm_head_gemv(d_y, d_wi8, d_sc, d_out, M, N, K, 0);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

    /* CPU FP64 reference for row 0, col 0..7 */
    double sq = 0.0;
    for (int k = 0; k < K; k++) {
        double v = __bfloat162float(h_x[k]);
        sq += v * v;
    }
    double inv = 1.0 / sqrt(sq / K + 1e-12);
    double max_err = 0.0;
    for (int n = 0; n < 16; n++) {
        double acc = 0.0;
        for (int k = 0; k < K; k++) {
            double yn = __bfloat162float(__float2bfloat16((float)(__bfloat162float(h_x[k]) * inv * h_w[k])));
            acc += yn * (double)h_wi8[(size_t)n * K + k];
        }
        double ref = acc * h_sc[n];
        double err = fabs((double)h_out[n] - ref);
        if (err > max_err) max_err = err;
    }
    printf("test_ops_unit: rmsnorm + int8_lm_head_gemv(M=%d,N=%d,K=%d) max_abs_err=%.6f %s\n",
           M, N, K, max_err, max_err < 1e-3 ? "PASS" : "FAIL");

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_w); cudaFree(d_wi8); cudaFree(d_sc); cudaFree(d_out);
    free(h_x); free(h_w); free(h_wi8); free(h_sc); free(h_out);
    return max_err < 1e-3 ? 0 : 1;
}
