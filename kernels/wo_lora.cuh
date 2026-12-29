#pragma once
// Inference-only delta on a TP4 row-parallel WO before the SUM. No mutation of model weights.
// The caller owns the stream, the FP32 device coefficients and the per-stream workspace.
// Launch on the same stream as WO, or add explicit events at the dependencies.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "wo_file.hpp"
namespace ergo_wo {
namespace detail {
template<class T> struct Cast;
template<> struct Cast<float> {
    static __device__ __forceinline__ float read(float x) {return x;}
    static __device__ __forceinline__ float write(float x) {return x;}
};
template<> struct Cast<__half> {
    static __device__ __forceinline__ float read(__half x) {return __half2float(x);}
    static __device__ __forceinline__ __half write(float x) {return __float2half_rn(x);}
};
template<> struct Cast<__nv_bfloat16> {
    static __device__ __forceinline__ float read(__nv_bfloat16 x) {return __bfloat162float(x);}
    static __device__ __forceinline__ __nv_bfloat16 write(float x) {return __float2bfloat16_rn(x);}
};
constexpr int kBlock=256;

static __device__ __forceinline__ float2 sum_warp(float2 p) {
    #pragma unroll
    for (int d=16;d;d>>=1) {
        p.x += __shfl_down_sync(0xffffffffu,p.x,d);
        p.y += __shfl_down_sync(0xffffffffu,p.y,d);
    }
    return p;
}

template<class T>
__global__ void dot2(const T* __restrict__ x, int ldx, const float* __restrict__ a,
                     float2* __restrict__ z) {
    // One block per token. FP32 tree reduction with no atomics.
    __shared__ float2 warp_sums[kBlock/32];
    const unsigned tid=threadIdx.x, row=blockIdx.x;
    const T* in=x+std::size_t(row)*ldx;
    float2 p=make_float2(0.f,0.f);
    #pragma unroll
    for (int i=0;i<kLocal;i+=kBlock) {
        const unsigned j=i+tid;
        const float h=Cast<T>::read(in[j]);
        p.x=fmaf(h,a[j],p.x);
        p.y=fmaf(h,a[kLocal+j],p.y);
    }
    p=sum_warp(p);
    if ((tid&31u)==0) warp_sums[tid>>5]=p;
    __syncthreads();
    if (tid<32) {
        float2 s=tid<kBlock/32 ? warp_sums[tid] : make_float2(0.f,0.f);
        s=sum_warp(s);
        if (!tid) z[row]=s;
    }
}

template<class T>
__global__ void add2(T* __restrict__ y, int ldy, const float* __restrict__ b,
                     const float2* __restrict__ z, float scale) {
    const unsigned col=blockIdx.y*kBlock+threadIdx.x, row=blockIdx.x;
    static_assert(kOut%kBlock==0, "Output dimension must tile the grid");
    const std::size_t pos=std::size_t(row)*ldy+col;
    const float2 t=z[row];
    const float delta=fmaf(t.x,b[2*col],t.y*b[2*col+1]);
    y[pos]=Cast<T>::write(fmaf(scale,delta,Cast<T>::read(y[pos])));
}
} // namespace detail

// Create once at initialization, outside graph capture. The output must start null.
// On success the caller owns *out and must cudaFree it after the last stream/graph use.
inline cudaError_t upload(const std::vector<float>& coefficients, float** out) {
    if (!out || *out || coefficients.size()!=kCount) return cudaErrorInvalidValue;
    float* ptr=nullptr;
    auto err=cudaMalloc(reinterpret_cast<void**>(&ptr),kBytes);
    if (err!=cudaSuccess) return err;
    err=cudaMemcpy(ptr,coefficients.data(),kBytes,cudaMemcpyHostToDevice);
    if (err!=cudaSuccess) { cudaFree(ptr); return err; }
    *out=ptr;
    return cudaSuccess;
}

// Make a fresh Plan on the host for each WO invocation. All rows share the same adapter.
// Need tokens*sizeof(float2) scratch, per concurrent stream. Widths and strides count elements.
// Use prepare() before WO consumes x. Call add() on y AFTER logical WO and BEFORE TP SUM.
class Plan {
    const float* a_=nullptr;
    float2* z_=nullptr;
    float strength_=0.f;
    int rows_=0;
    bool valid_=false, prepared_=false, done_=false;
public:
    Plan(const float* device_coeff, float2* workspace, int capacity_rows, int layer,
         int tokens, float scale): z_(workspace), strength_(scale), rows_(tokens) {
        if (layer<0 || layer>=64 || tokens<0 || tokens>1048576 ||
            !(scale>=0.f && scale<=1.f)) return;
        if (tokens==0 || layer<kFirst || layer>=kFirst+kLayers || scale==0.f) {
            valid_=true;
            return;
        }
        if (!device_coeff || !workspace || tokens>capacity_rows) return;
        a_=device_coeff+(layer-kFirst)*kStride;
        valid_=true;
    }
    Plan(const Plan&)=delete;
    Plan& operator=(const Plan&)=delete;
    bool valid() const { return valid_; }
    bool enabled() const { return valid_ && a_!=nullptr; }

    template<class X> cudaError_t prepare(const X* x, int ldx, cudaStream_t stream) {
        if (!valid_ || prepared_) return cudaErrorInvalidValue;
        if (enabled()) {
            if (!x || ldx<kLocal) return cudaErrorInvalidValue;
            detail::dot2<<<rows_,detail::kBlock,0,stream>>>(x,ldx,a_,z_);
            const auto err=cudaPeekAtLastError();
            if (err!=cudaSuccess) return err;
        }
        prepared_=true;
        return cudaSuccess;
    }
    template<class Y> cudaError_t add(Y* y, int ldy, cudaStream_t stream) {
        if (!valid_ || !prepared_ || done_) return cudaErrorInvalidValue;
        if (enabled()) {
            if (!y || ldy<kOut) return cudaErrorInvalidValue;
            const dim3 grid(rows_, kOut/detail::kBlock);
            detail::add2<<<grid,detail::kBlock,0,stream>>>(y,ldy,a_+kLocal*kR,z_,strength_);
            const auto err=cudaPeekAtLastError();
            if (err!=cudaSuccess) return err;
        }
        done_=true;
        return cudaSuccess;
    }
};
} // namespace ergo_wo
