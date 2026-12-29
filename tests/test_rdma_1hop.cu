/*
 * test_rdma_1hop.cu — 4-Spark standalone benchmark & correctness gate for ergo-fast
 * raw libibverbs 1-hop dual-rail switched collectives (TC=106, SL=3).
 */
#include "../comm/rdma_fabric.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_us() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <rank 0..3> [iters=500]\n", argv[0]);
        return 1;
    }
    int rank = atoi(argv[1]);
    int iters = (argc >= 3) ? atoi(argv[2]) : 500;

    ergo_rdma_cfg_t cfg = {};
    cfg.rank = rank;
    cfg.world_size = 4;
    cfg.peer_ips[0] = "10.0.0.1";
    cfg.peer_ips[1] = "10.0.0.2";
    cfg.peer_ips[2] = "10.0.0.3";
    cfg.peer_ips[3] = "10.0.0.4";
    cfg.tcp_port = 29650;
    cfg.num_rails = 2;
    cfg.hca_names[0] = "rocep1s0f1";
    cfg.hca_names[1] = "roceP2p1s0f1";
    cfg.rail_subnets[0] = "10.0.0.";
    cfg.rail_subnets[1] = "10.0.1.";
    cfg.max_bytes = 4 * 1024 * 1024;
    cfg.traffic_class = 106; /* DSCP 26 + ECT(0) */
    cfg.sl = 3;              /* PFC prio 3 */
    cfg.timeout_ms = 10000;

    char err[256] = {0};
    ergo_rdma_t *rdma = NULL;
    if (ergo_rdma_init(&cfg, &rdma, err, sizeof(err)) != 0) {
        fprintf(stderr, "[rank %d] init failed: %s\n", rank, err);
        return 1;
    }

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    /* Sizes matching Ergo-1.1T decode (hidden=8192 BF16):
     *   T=1:  16 KB  (8192 elems)
     *   T=8: 128 KB  (65536 elems, K=7 verify!)
     *   T=32: 512 KB (262144 elems, C4 verify!)
     *   T=64: 1024 KB (524288 elems, C8 verify!)
     */
    const size_t test_elems[] = {8192, 65536, 262144, 524288};
    __nv_bfloat16 *d_in = NULL, *d_out = NULL;
    cudaMalloc(&d_in, 4 * 1024 * 1024);
    cudaMalloc(&d_out, 4 * 1024 * 1024);

    __nv_bfloat16 *h_in = (__nv_bfloat16 *)malloc(4 * 1024 * 1024);
    __nv_bfloat16 *h_out = (__nv_bfloat16 *)malloc(4 * 1024 * 1024);
    for (size_t i = 0; i < 524288; i++) {
        h_in[i] = __float2bfloat16((float)(rank + 1) * 0.25f + (float)(i % 17) * 0.01f);
    }
    cudaMemcpy(d_in, h_in, 524288 * 2, cudaMemcpyHostToDevice);

    uint64_t oos0 = 0, seq0 = 0, oos1 = 0, seq1 = 0;
    ergo_rdma_read_hw_errors(rdma, &oos0, &seq0);

    for (int t = 0; t < 4; t++) {
        size_t n = test_elems[t];
        /* Correctness check */
        ergo_rdma_allreduce_bf16(rdma, d_in, d_out, n, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_out, d_out, n * 2, cudaMemcpyDeviceToHost);

        float max_err = 0.0f;
        for (size_t i = 0; i < n; i++) {
            float base = (float)(i % 17) * 0.01f;
            float exp = (0.25f + base) + (0.50f + base) + (0.75f + base) + (1.00f + base);
            float got = __bfloat162float(h_out[i]);
            float diff = fabsf(got - exp);
            if (diff > max_err) max_err = diff;
        }

        /* Warmup + timed loop */
        for (int w = 0; w < 20; w++) ergo_rdma_allreduce_bf16(rdma, d_in, d_out, n, stream);
        cudaStreamSynchronize(stream);
        double t0 = now_us();
        for (int it = 0; it < iters; it++) ergo_rdma_allreduce_bf16(rdma, d_in, d_out, n, stream);
        cudaStreamSynchronize(stream);
        double dt = (now_us() - t0) / iters;

        /* ReduceScatter timed loop */
        for (int w = 0; w < 20; w++) ergo_rdma_reducescatter_bf16(rdma, d_in, d_out, n, stream);
        cudaStreamSynchronize(stream);
        double t1 = now_us();
        for (int it = 0; it < iters; it++) ergo_rdma_reducescatter_bf16(rdma, d_in, d_out, n, stream);
        cudaStreamSynchronize(stream);
        double dt_rs = (now_us() - t1) / iters;

        if (rank == 0) {
            printf("AR/RS %6zu KB | max_err=%.5f | AR=%6.2f us (%5.1f GB/s alg) | RS=%6.2f us\n",
                   (n * 2) / 1024, max_err, dt, (double)(n * 2) / (dt * 1e3), dt_rs);
            fflush(stdout);
        }
    }

    ergo_rdma_read_hw_errors(rdma, &oos1, &seq1);
    if (rank == 0) {
        printf("RoCE HW error delta (TC=106, SL=3): OOS=+%llu SEQ=+%llu\n",
               (unsigned long long)(oos1 - oos0), (unsigned long long)(seq1 - seq0));
    }

    free(h_in);
    free(h_out);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaStreamDestroy(stream);
    ergo_rdma_destroy(rdma);
    return 0;
}
