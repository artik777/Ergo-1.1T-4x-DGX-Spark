// nvcc -std=c++17 -O3 -gencode=arch=compute_121a,code=sm_121a --expt-relaxed-constexpr tests/check_wo_fused.cu -lcuda -o /tmp/check_wo_fused
// Run with wo-rank0.bin. Test the actual fused TMA + wire epilogue, not the standalone add kernel.
#include "../kernels/wo_lora.cuh"
#include "../kernels/dense_fp8_fused_sm121.cuh"
#include <cstdio>
#include <random>
#define CHECK(x) do { cudaError_t rc=(x); if(rc!=cudaSuccess) {fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(rc)); exit(1);} } while(0)
template<class T> T* device(size_t n) {
    T* p; CHECK(cudaMallocManaged(&p,n*sizeof(T))); return p;
}
int main(int argc,char** argv) {
    std::vector<float> side; std::string err;
    if(argc!=2 || !ergo_wo::read_file(argv[1],0,"d65f7c24d5cd2e5aba89f29f1b164e38",side,err)) {
        fprintf(stderr,"Expected wo-rank0.bin: %s\n",err.c_str());return 2;
    }
    constexpr int M=144,N=8192,K=2048,LD=8320;
    float* coeff=nullptr;CHECK(ergo_wo::upload(side,&coeff));
    auto x=device<__nv_bfloat16>(M*K); auto z=device<float2>(M);
    auto act=device<__nv_fp8_e4m3>(M*K);auto w=device<__nv_fp8_e4m3>(N*K);
    auto xs=device<float>(M);auto ws=device<float>(N);auto dst=device<uint8_t>(M*LD);
    std::mt19937 rng(42);
    for(int i=0;i<M*K;i++)x[i]=__float2bfloat16((int(rng()%255)-127)/128.f);
    // Constant GEMM gives a known scaled base of 0.125 independent of summation order.
    CHECK(cudaMemset(act,0x38,M*K));CHECK(cudaMemset(w,0x38,N*K));CHECK(cudaDeviceSynchronize());
    for(int i=0;i<M;i++)xs[i]=1.f/128;
    for(int i=0;i<N;i++)ws[i]=1.f/128;
    for(int layer:{14,33,52})for(int tile:{0,1}) {
        const int offset=(layer-14)*ergo_wo::kStride;
        ergo_wo::Plan plan(coeff,z,M,layer,M,1.f);
        CHECK(plan.prepare(x,K,nullptr));
        CHECK(ergo_dense_fp8::ergo_dense_fp8_wo_fp8b128h(act,xs,w,ws,dst,M,N,K,nullptr,tile,z,
            reinterpret_cast<const float2*>(coeff+offset+2*K)));
        CHECK(cudaDeviceSynchronize());
        double err2=0,norm2=0;int changed=0;
        for(int i=0;i<M;i++) {
            double a=0,b=0;
            for(int j=0;j<K;j++) {double v=__bfloat162float(x[i*K+j]);a+=v*side[offset+j];b+=v*side[offset+K+j];}
            auto val=reinterpret_cast<__nv_fp8_e4m3*>(dst+i*LD);
            auto sc=reinterpret_cast<__half*>(dst+i*LD+N);
            for(int j=0;j<N;j++) {
                int p=offset+2*K+2*j;
                double ref=0.125+a*side[p]+b*side[p+1];
                double actual=float(val[j])*__half2float(sc[j/128]);
                err2+=(actual-ref)*(actual-ref);norm2+=ref*ref;
                changed+=fabs(actual-0.125)>0.01;
            }
        }
        printf("L%d BN%d relative L2 %.6g, changed=%d\n",layer,tile?128:256,sqrt(err2/norm2),changed);
        if(!(err2<0.0016*norm2) || !changed)return 1;
    }
    return 0;
}
