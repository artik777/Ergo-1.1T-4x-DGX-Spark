// Standalone stock-v2 prefill microbenchmark. Run each env configuration in a fresh process.
// nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a --expt-relaxed-constexpr tests/bench_gp_v7_v2.cu -Llib -lgrouped_prefill_fp8_v7_v2 -lcuda -o /tmp/bench_gp
// LD_LIBRARY_PATH=$PWD/lib:$LD_LIBRARY_PATH /tmp/bench_gp [rows] [uniform|skew]
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include "../kernels/dense_fp8_fused_sm121.cuh"

extern "C" int64_t spark_ergo_grouped_prefill_fp8_v4_workspace_bytes(int,int,int,int,int,int,int);
extern "C" const char* spark_ergo_grouped_prefill_fp8_tp4_v4(
    const __nv_bfloat16*, const int32_t*, int,int,int,int,int,int,
    const uint16_t* const*, const half* const*, const half* const*, int,
    const uint16_t* const*, const half* const*, const half* const*, int,
    const float*, const uint8_t*, const float*, void*, int64_t, void*, int,
    const int32_t*, int, int,int,int,cudaStream_t);

#define CUDA(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); exit(1); } } while (0)

// All allocations live until process exit. Reuse 32 weight sets (240 MiB, > GB10 L2)
// across 256 logical experts to limit UMA usage on an already loaded node.
template<class T> T* alloc(size_t n) {
    T* p; CUDA(cudaMalloc(&p, n*sizeof(T))); return p;
}
template<class T> T* upload(const std::vector<T>& v) {
    T* p = alloc<T>(v.size());
    CUDA(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice)); return p;
}
template<class T> T** experts(size_t n, T value, std::mt19937* rng = nullptr) {
    std::vector<T> data(32*n, value);
    if (rng) for (auto& x : data) x = T(int((*rng)() & 65535));
    T* pool = upload(data);
    std::vector<T*> ptr(256);
    for (int i=0; i<256; ++i) ptr[i] = pool + (i%32)*n;
    return upload(ptr);
}
int main(int argc, char** argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 5456;
    const bool skew = argc > 2 && !strcmp(argv[2], "skew");
    if (rows < 16 || rows > 10944 || rows%16 || argc > 3 ||
        (argc > 2 && !skew && strcmp(argv[2], "uniform"))) return 2;
    constexpr int flags = 2194, h = 8192, k = 1024;
    const auto bytes = spark_ergo_grouped_prefill_fp8_v4_workspace_bytes(rows,8,256,h,k,128,flags);
    if (bytes <= 0) return 1;
    std::mt19937 rng(42);
    std::vector<int32_t> ids(rows*8);
    for (int i=0; i<rows; ++i) {
        auto first = ids.begin()+8*i;
        for (int j=0; j<8; ++j) {
            int id;
            do { id = rng() % (skew && rng()%3 == 0 ? 32 : 256); }
            while (std::find(first,first+j,id) != first+j);
            first[j] = id;
        }
    }
    auto route = upload(ids);
    auto up = experts<uint16_t>(h*k*5/32,0,&rng);
    auto down = experts<uint16_t>(h*k*5/32,0,&rng);
    auto suh = experts<half>(h, __float2half(1.f));
    if (getenv("ERGO_BENCH_VAR_SUH")) {
        std::mt19937 signs(17);
        std::vector<half> factors(256*h);
        for (auto& f : factors) f = __float2half((int(signs()%2049)-1024)/1024.f);
        half* pool = upload(factors);
        std::vector<half*> ptr(256);
        for (int i=0; i<256; ++i) ptr[i] = pool + i*h;
        suh = upload(ptr);
    }
    auto svh = experts<half>(k, __float2half(0.01f));
    auto dsuh = experts<half>(k, __float2half(1.f));
    auto dsvh = experts<half>(h, __float2half(0.01f));
    std::vector<uint8_t> x(rows*h);
    for (auto& v : x) v = (rng() & 0x80) | (rng()%57);
    auto input = upload(x);
    auto scale = upload(std::vector<float>(rows,1.f));
    auto inv = upload(std::vector<float>(256,1.f));
    const int channel = 2094;
    auto outlier = upload(std::vector<int32_t>(1,channel));
    auto ws = alloc<uint8_t>(bytes);
    const size_t out_bytes = size_t(rows)*9*4704;
    auto out = alloc<uint8_t>(out_bytes);
    CUDA(cudaMemset(out,0,out_bytes));
    auto run = [&](int mask) {
        const char* err = spark_ergo_grouped_prefill_fp8_tp4_v4(nullptr,route,rows,8,256,h,k,9,
            up,suh,svh,25,down,dsuh,dsvh,25,inv,(mask & 2) ? input : nullptr,scale,
            ws,bytes,out,4,outlier,1,flags,128,mask,nullptr);
        if (err) { fprintf(stderr,"stage %d: %s\n",mask,err); exit(1); }
    };
    cudaEvent_t ev[5];
    for (auto& e : ev) CUDA(cudaEventCreate(&e));
    std::vector<float> times[4];
    for (int it=-3; it<15; ++it) {
        CUDA(cudaEventRecord(ev[0]));
        run(1); CUDA(cudaEventRecord(ev[1])); // route prep
        run(6); CUDA(cudaEventRecord(ev[2])); // standalone ROT+UP resets work cursor
        run(8); CUDA(cudaEventRecord(ev[3])); // DOWN + output packing
        run(15); CUDA(cudaEventRecord(ev[4])); // production path without stage events
        CUDA(cudaEventSynchronize(ev[4]));
        if (it>=0) for (int j=0; j<4; ++j) {
            float ms; CUDA(cudaEventElapsedTime(&ms,ev[j],ev[j+1])); times[j].push_back(ms);
        }
    }
    printf("rows=%d routes=%s ws=%.1fMiB",rows,skew?"skew":"uniform",bytes/1048576.);
    const char* names[] = {"prep","rot_up","down","full"};
    for (int j=0; j<4; ++j) {
        auto& t = times[j]; std::sort(t.begin(),t.end());
        printf(" %s=%.3fms",names[j],t[t.size()/2]);
    }
    puts("");
    // Pipe the entire initialized wire buffer to a separate file for exact A/B.
    if (const char* path = getenv("ERGO_BENCH_DUMP")) {
        std::vector<uint8_t> data(out_bytes);
        CUDA(cudaMemcpy(data.data(), out, out_bytes, cudaMemcpyDeviceToHost));
        if (std::all_of(data.begin(), data.end(), [](uint8_t v){return v == 0;})) return 1;
        FILE* f = fopen(path, "wb");
        if (!f) return 1;
        const size_t written = fwrite(data.data(), 1, out_bytes, f);
        if (fclose(f) || written != out_bytes) return 1;
    }
    if (!getenv("ERGO_BENCH_SHARED")) return 0;

    // Exercise the real dense shared branch writing slot 0 alongside GP slots 1..8.
    // Synthetic input, resident weights, no network: compare schedules, not model TPS.
    using F8 = __nv_fp8_e4m3;
    std::vector<uint8_t> weights(2*h*2048);
    for (auto& v : weights) v = (rng() & 0x80) | (rng()%57);
    auto w = reinterpret_cast<F8*>(upload(weights));
    auto sc = upload(std::vector<float>(h,0.01f));
    auto sh_bf = alloc<__nv_bfloat16>(size_t(rows)*2048);
    auto sh_x = alloc<F8>(size_t(rows)*2048);
    auto sh_sc = alloc<float>(rows);
    cudaStream_t sh;
    CUDA(cudaStreamCreateWithFlags(&sh,cudaStreamNonBlocking));
    cudaEvent_t ready, done;
    CUDA(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    CUDA(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    auto shared = [&](cudaStream_t stream) {
        CUDA(ergo_dense_fp8::ergo_dense_fp8_shared_up_relu2_fp8(
            reinterpret_cast<F8*>(input),scale,w,sc,sh_bf,sh_x,sh_sc,rows,2048,h,stream));
        CUDA(ergo_dense_fp8::ergo_dense_fp8_shdn_nvfp4_slot0(
            sh_x,sh_sc,w+h*2048,sc,out,rows,h,2048,9,1,&channel,stream));
    };
    enum Mode { Overlap, PrepFirst, Serial, Modes };
    const char* labels[Modes] = {"overlap","prep_first","serial"};
    auto joint = [&](int mode) {
        if (mode == Serial) { shared(nullptr); run(15); return; }
        if (mode == PrepFirst) run(1);
        CUDA(cudaEventRecord(ready));
        CUDA(cudaStreamWaitEvent(sh,ready));
        shared(sh);
        CUDA(cudaEventRecord(done,sh));
        run(mode == PrepFirst ? 14 : 15);
        CUDA(cudaStreamWaitEvent(nullptr,done));
    };
    // Poison each output before the correctness run so a skipped store cannot
    // silently inherit a previous schedule's result. Check all nine slots.
    std::vector<uint8_t> ref(out_bytes), got(out_bytes);
    for (int i=0; i<Modes; ++i) {
        CUDA(cudaMemset(out,0x33+i,out_bytes));
        joint(i);
        CUDA(cudaMemcpy(got.data(),out,out_bytes,cudaMemcpyDeviceToHost));
        if (!i) ref = got;
        else if (got != ref) {
            fprintf(stderr,"%s mismatch at byte %zu\n",labels[i],
                size_t(std::mismatch(got.begin(),got.end(),ref.begin()).first-got.begin()));
            return 1;
        }
    }
    std::vector<float> joint_ms[Modes];
    for (int it=-3; it<21; ++it) for (int j=0; j<Modes; ++j) {
        int mode = (j+it+Modes)%Modes;
        CUDA(cudaEventRecord(ev[0]));
        joint(mode);
        CUDA(cudaEventRecord(ev[1]));
        CUDA(cudaEventSynchronize(ev[1]));
        float ms; CUDA(cudaEventElapsedTime(&ms,ev[0],ev[1]));
        if (it>=0) joint_ms[mode].push_back(ms);
    }
    printf("shared+GP parity=PASS (median [p10,p90] ms)");
    for (int i=0; i<Modes; ++i) {
        auto& t = joint_ms[i]; std::sort(t.begin(),t.end());
        printf(" %s=%.3f [%.3f,%.3f]",labels[i],t[10],t[2],t[18]);
    }
    puts("");
}
