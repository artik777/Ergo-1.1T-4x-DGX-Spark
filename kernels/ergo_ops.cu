/*
 * ergo_ops.cu — High-bandwidth SM121 CUDA kernels for Ergo-1.1T (zero PyTorch).
 */
#include "ergo_ops.cuh"

#include <math.h>
#include <stdlib.h>

/* ==================== SM121 Programmatic Dependent Launch (PDL) ==================== */

static inline int ergo_target_pdl_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char *env = getenv("ERGO_TARGET_PDL");
        enabled = (env && env[0] != '\0') ? (atoi(env) != 0 ? 1 : 0) : 1;
    }
    return enabled;
}

template <typename... KArgs, typename... Args>
static inline void ergo_launch_pdl(
    void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, int pdl, Args... args
) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    if (pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

static __device__ __forceinline__ void ergo_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

static __device__ __forceinline__ void ergo_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float block_reduce_sum(float v, float *smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = blockDim.x >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_reduce_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__global__ void k_rmsnorm_bf16(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ w,
    __nv_bfloat16 *__restrict__ y,
    int hidden_size,
    float eps
) {
    __shared__ float smem[32];
    int tok = blockIdx.x;
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(x + (size_t)tok * hidden_size);
    __nv_bfloat162 *y2 = reinterpret_cast<__nv_bfloat162 *>(y + (size_t)tok * hidden_size);
    const float2 *w2 = reinterpret_cast<const float2 *>(w);
    int n2 = hidden_size >> 1;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 v = __bfloat1622float2(x2[i]);
        sum_sq += v.x * v.x + v.y * v.y;
    }
    float total = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total / (float)hidden_size + eps);

    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 v = __bfloat1622float2(x2[i]);
        float2 wt = w2[i];
        float2 o;
        o.x = v.x * inv_rms * wt.x;
        o.y = v.y * inv_rms * wt.y;
        y2[i] = __float22bfloat162_rn(o);
    }
}

void ergo_rmsnorm_bf16(
    const __nv_bfloat16 *x, const float *weight, __nv_bfloat16 *y,
    int num_tokens, int hidden_size, float eps, cudaStream_t stream
) {
    k_rmsnorm_bf16<<<num_tokens, 512, 0, stream>>>(x, weight, y, hidden_size, eps);
}

/* Exact 1.0f / pow(1000000.0, 2*i/128.0) LUT in constant memory (0 ULP IEEE-754 hex floats) */
static __constant__ float c_ergo_rope_inv_freq_1m[64] = {
    0x1.000000p+0f,  0x1.9c9758p-1f,  0x1.4c7bc0p-1f,  0x1.0beddcp-1f,
    0x1.afd136p-2f,  0x1.5bf9fep-2f,  0x1.186a08p-2f,  0x1.c3f06cp-3f,
    0x1.6c310ep-3f,  0x1.257b22p-3f,  0x1.d8ffaap-4f,  0x1.7d298ep-4f,
    0x1.33281cp-4f,  0x1.ef0a24p-5f,  0x1.8eec7ep-5f,  0x1.41783ap-5f,
    0x1.030dc4p-5f,  0x1.a18350p-6f,  0x1.507316p-6f,  0x1.0f2010p-6f,
    0x1.b4f7e2p-7f,  0x1.6020a4p-7f,  0x1.1bc25ap-7f,  0x1.c9548cp-8f,
    0x1.708938p-8f,  0x1.28fb5cp-8f,  0x1.dea41ap-9f,  0x1.81b58ap-9f,
    0x1.36d21ap-9f,  0x1.f4f1e2p-10f, 0x1.93aeb8p-10f, 0x1.454decp-10f,
    0x1.0624dep-10f, 0x1.a67e4ep-11f, 0x1.547686p-11f, 0x1.125c04p-11f,
    0x1.ba2e4cp-12f, 0x1.6453f6p-12f, 0x1.1f24e4p-12f, 0x1.cec922p-13f,
    0x1.74eea6p-13f, 0x1.2c8646p-13f, 0x1.e459c6p-14f, 0x1.864f6ap-14f,
    0x1.3a8748p-14f, 0x1.faebaap-15f, 0x1.987f7ap-15f, 0x1.492f56p-15f,
    0x1.094566p-15f, 0x1.ab8884p-16f, 0x1.58863ap-16f, 0x1.15a1dap-16f,
    0x1.bf749ep-17f, 0x1.68941cp-17f, 0x1.2291c4p-17f, 0x1.d44e62p-18f,
    0x1.796182p-18f, 0x1.301c04p-18f, 0x1.ea20e0p-19f, 0x1.8af756p-19f,
    0x1.3e47c8p-19f, 0x1.007bd8p-19f, 0x1.9d5ef2p-20f, 0x1.4d1c98p-20f
};

static __device__ __forceinline__ float warp_xor_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float block256_reduce_sum(float v, float *smem) {
    v = warp_xor_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) acc += smem[w];
    __syncthreads();
    return acc;
}

static __device__ __forceinline__ float bf16r(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

static __device__ __forceinline__ void unpack_bf16x8(uint4 u, float *o) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i + 0] = __uint_as_float(w[i] << 16);
        o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

static __device__ __forceinline__ uint4 pack_bf16x8(const float *f) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
    return make_uint4(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1),
        *reinterpret_cast<const uint32_t *>(&b2),
        *reinterpret_cast<const uint32_t *>(&b3));
}

static __device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out;
    /* PTX cvt.rn.satfinite.e4m3x2.f32 d, hi, lo packs lo -> bits[0..7], hi -> bits[8..15] */
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

/* Single-pass register-cached Ergo sublayer boundary in FP32 for H == 8192:
 *   256 threads x 32 elems (4 x uint4/float4) -> reads branch ONCE, reads residual ONCE,
 *   writes residual ONCE, computes norm_out straight from registers (0 re-reads!).
 */
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4) k_residual_norm_fp32_h8192(
    float *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ branch,
    const __nv_bfloat16 *__restrict__ shared,
    const float *__restrict__ shared_scale,
    const float *__restrict__ post_w,
    const float *__restrict__ branch_coef,
    const float *__restrict__ res_coef,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_out,
    float eps
) {
    constexpr int H = 8192;
    __shared__ float smem[8];
    const int tok = blockIdx.x;
    const int t   = threadIdx.x; /* 0..255 */
    const size_t off = (size_t)tok * H;

    const uint4 *b_u4 = reinterpret_cast<const uint4 *>(branch + off);
    float4 *r_f4      = reinterpret_cast<float4 *>(residual + off);
    const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
    const float4 *bc4 = reinterpret_cast<const float4 *>(branch_coef);
    const float4 *rc4 = reinterpret_cast<const float4 *>(res_coef);

    /* Wait for preceding kernel (e.g. AllReduce/GEMM) before reading dynamic branch/shared/residual */
    ergo_pdl_wait();

    float reg[4][8];
    float b_sq = 0.0f;

    if constexpr (HAS_SHARED) {
        const uint4 *s_u4 = reinterpret_cast<const uint4 *>(shared + off);
        const float4 *ss4 = reinterpret_cast<const float4 *>(shared_scale);
        float s_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            unpack_bf16x8(s_u4[idx], reg[k]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_sq += reg[k][j] * reg[k][j];
        }
        const float inv_s = rsqrtf(block256_reduce_sum(s_sq, smem) * (1.0f / (float)H) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            float bv_tmp[8];
            unpack_bf16x8(b_u4[idx], bv_tmp);
            const float4 sc0 = __ldg(ss4 + idx * 2 + 0);
            const float4 sc1 = __ldg(ss4 + idx * 2 + 1);
            const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float sn  = bf16r(reg[k][j] * inv_s * sc[j]);
                const float eff = bf16r(bv_tmp[j] + sn);
                reg[k][j] = eff;
                b_sq += eff * eff;
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            unpack_bf16x8(b_u4[idx], reg[k]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) b_sq += reg[k][j] * reg[k][j];
        }
    }

    const float inv_b = rsqrtf(block256_reduce_sum(b_sq, smem) * (1.0f / (float)H) + eps);

    /* Trigger dependent kernel (next GEMM/projection) to begin static weight prefetch while we finish */
    ergo_pdl_launch_dependents();

    /* Update FP32 residual in registers (1 read + 1 write of residual), accumulate residual RMS */
    float r_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = k * 256 + t;
        const float4 r0  = r_f4[idx * 2 + 0];
        const float4 r1  = r_f4[idx * 2 + 1];
        const float4 pw0 = __ldg(pw4 + idx * 2 + 0); const float4 pw1 = __ldg(pw4 + idx * 2 + 1);
        const float4 bc0 = __ldg(bc4 + idx * 2 + 0); const float4 bc1 = __ldg(bc4 + idx * 2 + 1);
        const float4 rc0 = __ldg(rc4 + idx * 2 + 0); const float4 rc1 = __ldg(rc4 + idx * 2 + 1);

        reg[k][0] = bc0.x * (reg[k][0] * inv_b * pw0.x) + rc0.x * r0.x;
        reg[k][1] = bc0.y * (reg[k][1] * inv_b * pw0.y) + rc0.y * r0.y;
        reg[k][2] = bc0.z * (reg[k][2] * inv_b * pw0.z) + rc0.z * r0.z;
        reg[k][3] = bc0.w * (reg[k][3] * inv_b * pw0.w) + rc0.w * r0.w;
        reg[k][4] = bc1.x * (reg[k][4] * inv_b * pw1.x) + rc1.x * r1.x;
        reg[k][5] = bc1.y * (reg[k][5] * inv_b * pw1.y) + rc1.y * r1.y;
        reg[k][6] = bc1.z * (reg[k][6] * inv_b * pw1.z) + rc1.z * r1.z;
        reg[k][7] = bc1.w * (reg[k][7] * inv_b * pw1.w) + rc1.w * r1.w;

        r_f4[idx * 2 + 0] = make_float4(reg[k][0], reg[k][1], reg[k][2], reg[k][3]);
        r_f4[idx * 2 + 1] = make_float4(reg[k][4], reg[k][5], reg[k][6], reg[k][7]);

        #pragma unroll
        for (int j = 0; j < 8; ++j) r_sq += reg[k][j] * reg[k][j];
    }

    if (norm_out && next_w) {
        const float inv_r = rsqrtf(block256_reduce_sum(r_sq, smem) * (1.0f / (float)H) + eps);
        uint4 *o_u4       = reinterpret_cast<uint4 *>(norm_out + off);
        const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 256 + t;
            const float4 nw0 = __ldg(nw4 + idx * 2 + 0);
            const float4 nw1 = __ldg(nw4 + idx * 2 + 1);
            float o[8] = {
                reg[k][0] * inv_r * nw0.x, reg[k][1] * inv_r * nw0.y,
                reg[k][2] * inv_r * nw0.z, reg[k][3] * inv_r * nw0.w,
                reg[k][4] * inv_r * nw1.x, reg[k][5] * inv_r * nw1.y,
                reg[k][6] * inv_r * nw1.z, reg[k][7] * inv_r * nw1.w
            };
            o_u4[idx] = pack_bf16x8(o);
        }
    }
}

/* Exact Ergo sublayer boundary in FP32 (generic fallback for arbitrary hidden_size) */
__global__ void k_residual_norm_fp32(
    float *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ branch,
    const __nv_bfloat16 *__restrict__ shared,
    const float *__restrict__ shared_scale,
    const float *__restrict__ post_w,
    const float *__restrict__ branch_coef,
    const float *__restrict__ res_coef,
    const float *__restrict__ next_w,
    __nv_bfloat16 *__restrict__ norm_out,
    int hidden_size,
    float eps
) {
    __shared__ float smem[32];
    int tok = blockIdx.x;
    size_t off = (size_t)tok * hidden_size;
    float2 *r2 = reinterpret_cast<float2 *>(residual + off);
    const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(branch + off);
    const float2 *pw2 = reinterpret_cast<const float2 *>(post_w);
    const float2 *bc2 = reinterpret_cast<const float2 *>(branch_coef);
    const float2 *rc2 = reinterpret_cast<const float2 *>(res_coef);
    int n2 = hidden_size >> 1;

    float inv_s = 0.0f;
    const __nv_bfloat162 *s2 = shared ? reinterpret_cast<const __nv_bfloat162 *>(shared + off) : nullptr;
    const float2 *ss2 = shared_scale ? reinterpret_cast<const float2 *>(shared_scale) : nullptr;
    if (s2 && ss2) {
        float s_sq = 0.0f;
        for (int i = threadIdx.x; i < n2; i += blockDim.x) {
            float2 sv = __bfloat1622float2(s2[i]);
            s_sq += sv.x * sv.x + sv.y * sv.y;
        }
        inv_s = rsqrtf(block_reduce_sum(s_sq, smem) / (float)hidden_size + eps);
    }

    /* Pass 1: RMS of effective branch */
    float b_sq = 0.0f;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 bv = __bfloat1622float2(b2[i]);
        if (s2 && ss2) {
            float2 sv = __bfloat1622float2(s2[i]);
            float2 sc = ss2[i];
            float2 sn;
            sn.x = __bfloat162float(__float2bfloat16(sv.x * inv_s * sc.x));
            sn.y = __bfloat162float(__float2bfloat16(sv.y * inv_s * sc.y));
            bv.x = __bfloat162float(__float2bfloat16(bv.x + sn.x));
            bv.y = __bfloat162float(__float2bfloat16(bv.y + sn.y));
        }
        b_sq += bv.x * bv.x + bv.y * bv.y;
    }
    float inv_b = rsqrtf(block_reduce_sum(b_sq, smem) / (float)hidden_size + eps);

    /* Pass 2: update FP32 residual + accumulate residual RMS */
    float r_sq = 0.0f;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 bv = __bfloat1622float2(b2[i]);
        if (s2 && ss2) {
            float2 sv = __bfloat1622float2(s2[i]);
            float2 sc = ss2[i];
            float2 sn;
            sn.x = __bfloat162float(__float2bfloat16(sv.x * inv_s * sc.x));
            sn.y = __bfloat162float(__float2bfloat16(sv.y * inv_s * sc.y));
            bv.x = __bfloat162float(__float2bfloat16(bv.x + sn.x));
            bv.y = __bfloat162float(__float2bfloat16(bv.y + sn.y));
        }
        float2 rv = r2[i];
        float2 pw = pw2[i];
        float2 bc = bc2[i];
        float2 rc = rc2[i];
        float2 nr;
        nr.x = bc.x * (bv.x * inv_b * pw.x) + rc.x * rv.x;
        nr.y = bc.y * (bv.y * inv_b * pw.y) + rc.y * rv.y;
        r2[i] = nr;
        r_sq += nr.x * nr.x + nr.y * nr.y;
    }

    if (norm_out && next_w) {
        float inv_r = rsqrtf(block_reduce_sum(r_sq, smem) / (float)hidden_size + eps);
        __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(norm_out + off);
        const float2 *nw2 = reinterpret_cast<const float2 *>(next_w);
        for (int i = threadIdx.x; i < n2; i += blockDim.x) {
            float2 rv = r2[i];
            float2 nw = nw2[i];
            float2 o;
            o.x = rv.x * inv_r * nw.x;
            o.y = rv.y * inv_r * nw.y;
            o2[i] = __float22bfloat162_rn(o);
        }
    }
}

void ergo_residual_norm_fp32(
    float *residual, const __nv_bfloat16 *branch,
    const __nv_bfloat16 *shared, const float *shared_scale,
    const float *post_norm_w, const float *branch_coef, const float *residual_coef,
    const float *next_norm_w, __nv_bfloat16 *norm_out,
    int num_tokens, int hidden_size, float eps, cudaStream_t stream
) {
    if (hidden_size == 8192) {
        const int pdl = ergo_target_pdl_enabled();
        if (shared && shared_scale) {
            ergo_launch_pdl(
                k_residual_norm_fp32_h8192<true>, dim3(num_tokens), dim3(256), 0, stream, pdl,
                residual, branch, shared, shared_scale, post_norm_w,
                branch_coef, residual_coef, next_norm_w, norm_out, eps);
        } else {
            ergo_launch_pdl(
                k_residual_norm_fp32_h8192<false>, dim3(num_tokens), dim3(256), 0, stream, pdl,
                residual, branch, (const __nv_bfloat16 *)nullptr, (const float *)nullptr, post_norm_w,
                branch_coef, residual_coef, next_norm_w, norm_out, eps);
        }
        return;
    }
    k_residual_norm_fp32<<<num_tokens, 512, 0, stream>>>(
        residual, branch, shared, shared_scale, post_norm_w,
        branch_coef, residual_coef, next_norm_w, norm_out, hidden_size, eps);
}

/* One warp (32 threads) per head (head_dim=128) with constant-memory RoPE LUT + packed e4m3x2 KV stores */
__global__ void k_qk_norm_rope_kv_fp8(
    const __nv_bfloat16 *__restrict__ qkv,
    const float *__restrict__ q_norm_w,
    const float *__restrict__ k_norm_w,
    const int32_t *__restrict__ positions,
    const int32_t *__restrict__ slot_ids,
    __nv_bfloat16 *__restrict__ q_out,
    __nv_fp8_e4m3 *__restrict__ k_cache,
    __nv_fp8_e4m3 *__restrict__ v_cache,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int use_rope,
    float rope_theta,
    float eps
) {
    const int tok = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int lane = threadIdx.x;
    const int total_heads = num_q_heads + 2 * num_kv_heads;
    const __nv_bfloat16 *src = qkv + ((size_t)tok * total_heads + head_idx) * head_dim;

    if (head_idx < num_q_heads) {
        /* Interleaved-pair RoPE (is_neox_style=False): preload static norm weights & RoPE inv_freq BEFORE PDL wait */
        const int i0 = lane * 2;
        const int i1 = (lane + 32) * 2;
        const float2 w0 = __ldg(reinterpret_cast<const float2 *>(q_norm_w + i0));
        const float2 w1 = __ldg(reinterpret_cast<const float2 *>(q_norm_w + i1));
        float inv_f0 = 0.0f, inv_f1 = 0.0f;
        if (use_rope) {
            if (rope_theta == 1000000.0f && head_dim == 128) {
                inv_f0 = c_ergo_rope_inv_freq_1m[lane];
                inv_f1 = c_ergo_rope_inv_freq_1m[lane + 32];
            } else {
                inv_f0 = 1.0f / powf(rope_theta, (2.0f * (float)lane) / (float)head_dim);
                inv_f1 = 1.0f / powf(rope_theta, (2.0f * (float)(lane + 32)) / (float)head_dim);
            }
        }
        ergo_pdl_wait();
        ergo_pdl_launch_dependents();

        const int pos = positions[tok];
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + i0));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + i1));
        float a0 = p0.x, b0 = p0.y, a1 = p1.x, b1 = p1.y;
        const float sq = warp_xor_sum(a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1);
        const float inv = rsqrtf(sq / (float)head_dim + eps);

        a0 *= inv * w0.x;
        b0 *= inv * w0.y;
        a1 *= inv * w1.x;
        b1 *= inv * w1.y;

        __nv_bfloat16 *dst = q_out + ((size_t)tok * num_q_heads + head_idx) * head_dim;
        if (use_rope) {
            const float freq0 = (float)pos * inv_f0;
            const float freq1 = (float)pos * inv_f1;
            float s0, c0, s1, c1;
            __sincosf(freq0, &s0, &c0);
            __sincosf(freq1, &s1, &c1);
            *reinterpret_cast<__nv_bfloat162 *>(dst + i0) = __floats2bfloat162_rn(a0 * c0 - b0 * s0, b0 * c0 + a0 * s0);
            *reinterpret_cast<__nv_bfloat162 *>(dst + i1) = __floats2bfloat162_rn(a1 * c1 - b1 * s1, b1 * c1 + a1 * s1);
        } else {
            *reinterpret_cast<__nv_bfloat162 *>(dst + i0) = __floats2bfloat162_rn(a0, b0);
            *reinterpret_cast<__nv_bfloat162 *>(dst + i1) = __floats2bfloat162_rn(a1, b1);
        }
    } else if (head_idx < num_q_heads + num_kv_heads) {
        const int kv_h = head_idx - num_q_heads;
        const int i0 = lane * 2;
        const int i1 = (lane + 32) * 2;
        const float2 w0 = __ldg(reinterpret_cast<const float2 *>(k_norm_w + i0));
        const float2 w1 = __ldg(reinterpret_cast<const float2 *>(k_norm_w + i1));
        float inv_f0 = 0.0f, inv_f1 = 0.0f;
        if (use_rope) {
            if (rope_theta == 1000000.0f && head_dim == 128) {
                inv_f0 = c_ergo_rope_inv_freq_1m[lane];
                inv_f1 = c_ergo_rope_inv_freq_1m[lane + 32];
            } else {
                inv_f0 = 1.0f / powf(rope_theta, (2.0f * (float)lane) / (float)head_dim);
                inv_f1 = 1.0f / powf(rope_theta, (2.0f * (float)(lane + 32)) / (float)head_dim);
            }
        }
        ergo_pdl_wait();
        ergo_pdl_launch_dependents();

        const int pos = positions[tok];
        const int slot = slot_ids[tok];
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + i0));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + i1));
        float a0 = p0.x, b0 = p0.y, a1 = p1.x, b1 = p1.y;
        const float sq = warp_xor_sum(a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1);
        const float inv = rsqrtf(sq / (float)head_dim + eps);

        a0 *= inv * w0.x;
        b0 *= inv * w0.y;
        a1 *= inv * w1.x;
        b1 *= inv * w1.y;

        __nv_fp8_e4m3 *dst = k_cache + ((size_t)slot * num_kv_heads + kv_h) * head_dim;
        if (use_rope) {
            const float freq0 = (float)pos * inv_f0;
            const float freq1 = (float)pos * inv_f1;
            float s0, c0, s1, c1;
            __sincosf(freq0, &s0, &c0);
            __sincosf(freq1, &s1, &c1);
            *reinterpret_cast<uint16_t *>(dst + i0) = cvt_f32x2_to_e4m3x2(a0 * c0 - b0 * s0, b0 * c0 + a0 * s0);
            *reinterpret_cast<uint16_t *>(dst + i1) = cvt_f32x2_to_e4m3x2(a1 * c1 - b1 * s1, b1 * c1 + a1 * s1);
        } else {
            *reinterpret_cast<uint16_t *>(dst + i0) = cvt_f32x2_to_e4m3x2(a0, b0);
            *reinterpret_cast<uint16_t *>(dst + i1) = cvt_f32x2_to_e4m3x2(a1, b1);
        }
    } else {
        const int kv_h = head_idx - (num_q_heads + num_kv_heads);
        ergo_pdl_wait();
        ergo_pdl_launch_dependents();

        const int slot = slot_ids[tok];
        __nv_fp8_e4m3 *dst = v_cache + ((size_t)slot * num_kv_heads + kv_h) * head_dim;
        if (head_dim == 128) {
            const int d0 = lane * 4;
            const __nv_bfloat162 *src2 = reinterpret_cast<const __nv_bfloat162 *>(src + d0);
            const float2 v0 = __bfloat1622float2(src2[0]);
            const float2 v1 = __bfloat1622float2(src2[1]);
            const uint16_t q0 = cvt_f32x2_to_e4m3x2(v0.x, v0.y);
            const uint16_t q1 = cvt_f32x2_to_e4m3x2(v1.x, v1.y);
            *reinterpret_cast<uint32_t *>(dst + d0) = (uint32_t)q0 | ((uint32_t)q1 << 16);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int d = lane + k * 32;
                if (d < head_dim) dst[d] = __nv_fp8_e4m3(__bfloat162float(src[d]));
            }
        }
    }
}

void ergo_qk_norm_rope_kv_fp8(
    const __nv_bfloat16 *qkv_in, const float *q_norm_w, const float *k_norm_w,
    const int32_t *positions, const int32_t *slot_ids,
    __nv_bfloat16 *q_out, __nv_fp8_e4m3 *k_cache, __nv_fp8_e4m3 *v_cache,
    int num_tokens, int num_q_heads, int num_kv_heads, int head_dim,
    int use_rope, float rope_theta, float eps, cudaStream_t stream
) {
    dim3 grid(num_tokens, num_q_heads + 2 * num_kv_heads);
    ergo_launch_pdl(
        k_qk_norm_rope_kv_fp8, grid, dim3(32), 0, stream, ergo_target_pdl_enabled(),
        qkv_in, q_norm_w, k_norm_w, positions, slot_ids,
        q_out, k_cache, v_cache, num_q_heads, num_kv_heads, head_dim, use_rope, rope_theta, eps);
}

/* 1-warp (32 threads x 8 experts/lane) warp-butterfly parallel sigmoid + bias + top-8!
 * Eliminates the 2,048-iter single-thread serial loop (~60x faster on prefill: -140 ms/chunk!).
 */
__global__ void k_router_sigmoid_topk8(
    const float *__restrict__ logits,
    const float *__restrict__ bias,
    int32_t *__restrict__ topk_ids,
    float *__restrict__ topk_w,
    int num_tokens,
    float routing_scale
) {
    int tok = blockIdx.x * 4 + (threadIdx.x >> 5); /* 4 warps = 4 tokens/CTA */
    int lane = threadIdx.x & 31;
    if (tok >= num_tokens) return;

    const float *row = logits + (size_t)tok * 256;
    float pr[8], sc[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int e = lane + j * 32;
        float p = 1.0f / (1.0f + expf(-row[e]));
        pr[j] = p;
        sc[j] = p + __ldg(bias + e);
    }

    int best_id[8];
    float best_p[8];
    float wsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float bv = -1e30f;
        int bj = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (sc[j] > bv) { bv = sc[j]; bj = j; }
        }
        int be = lane + bj * 32;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oe = __shfl_xor_sync(0xffffffffu, be, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        best_id[k] = be;
        float picked = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (lane + j * 32 == be) { picked = pr[j]; sc[j] = -1e30f; }
        }
        best_p[k] = __shfl_sync(0xffffffffu, picked, be & 31);
        wsum += best_p[k];
    }
    float inv = (wsum > 0.0f) ? (routing_scale / wsum) : 0.0f;
    if (lane < 8) {
        topk_ids[(size_t)tok * 8 + lane] = best_id[lane];
        topk_w[(size_t)tok * 8 + lane] = best_p[lane] * inv;
    }
}

void ergo_router_sigmoid_topk8(
    const float *logits, const float *bias,
    int32_t *topk_ids, float *topk_weights,
    int num_tokens, int num_experts, float routing_scale, cudaStream_t stream
) {
    (void)num_experts;
    int blocks = (num_tokens + 3) / 4;
    if (blocks > 0) {
        k_router_sigmoid_topk8<<<blocks, 128, 0, stream>>>(logits, bias, topk_ids, topk_weights, num_tokens, routing_scale);
    }
}

/* Per-expert RMSNorm * expert_out_norm[e] + weighted sum over k=0..7 */
__global__ void k_moe_rmsnorm_combine(
    const __nv_bfloat16 *__restrict__ exp_out,
    const float *__restrict__ exp_scale,
    const int32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_w,
    __nv_bfloat16 *__restrict__ out,
    int hidden_size,
    float eps
) {
    __shared__ float smem[32];
    __shared__ float s_inv[8];
    int tok = blockIdx.x;
    int n2 = hidden_size >> 1;

    /* Compute inv_rms for each of the 8 active experts */
    for (int k = 0; k < 8; k++) {
        const __nv_bfloat162 *e2 = reinterpret_cast<const __nv_bfloat162 *>(
            exp_out + ((size_t)tok * 8 + k) * hidden_size);
        float sq = 0.0f;
        for (int i = threadIdx.x; i < n2; i += blockDim.x) {
            float2 v = __bfloat1622float2(e2[i]);
            sq += v.x * v.x + v.y * v.y;
        }
        float tot = block_reduce_sum(sq, smem);
        if (threadIdx.x == 0) s_inv[k] = rsqrtf(tot / (float)hidden_size + eps);
        __syncthreads();
    }

    int ids[8];
    float ws[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        ids[k] = topk_ids[(size_t)tok * 8 + k];
        ws[k]  = topk_w[(size_t)tok * 8 + k];
    }

    __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(out + (size_t)tok * hidden_size);
    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 acc = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const __nv_bfloat162 *e2 = reinterpret_cast<const __nv_bfloat162 *>(
                exp_out + ((size_t)tok * 8 + k) * hidden_size);
            const float2 *sc2 = reinterpret_cast<const float2 *>(
                exp_scale + (size_t)ids[k] * hidden_size);
            float2 v = __bfloat1622float2(e2[i]);
            float2 sc = sc2[i];
            float fac = ws[k] * s_inv[k];
            acc.x += (v.x * fac) * sc.x;
            acc.y += (v.y * fac) * sc.y;
        }
        o2[i] = __float22bfloat162_rn(acc);
    }
}

void ergo_moe_rmsnorm_combine(
    const __nv_bfloat16 *reduced_experts, const float *expert_out_norm,
    const int32_t *topk_ids, const float *topk_weights,
    __nv_bfloat16 *out, int num_tokens, int hidden_size, float eps, cudaStream_t stream
) {
    k_moe_rmsnorm_combine<<<num_tokens, 512, 0, stream>>>(
        reduced_experts, expert_out_norm, topk_ids, topk_weights, out, hidden_size, eps);
}

/* Fused zero-copy combine directly from routes9 [M, 9, H] -> branch [M, H] BF16 */
__global__ void k_moe_routes9_combine_bf16(
    const __nv_bfloat16 *__restrict__ routes9,
    const float *__restrict__ shared_scale,
    const float *__restrict__ exp_scale,
    const int32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_w,
    __nv_bfloat16 *__restrict__ out,
    int hidden_size,
    float eps
) {
    __shared__ float smem[32];
    __shared__ float s_inv[9];
    int tok = blockIdx.x;
    int n2 = hidden_size >> 1;

    ergo_pdl_wait();

    /* Compute inv_rms for slot 0 (shared) and slots 1..8 (8 active experts) */
    for (int s = 0; s < 9; s++) {
        const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(
            routes9 + ((size_t)tok * 9 + s) * hidden_size);
        float sq = 0.0f;
        for (int i = threadIdx.x; i < n2; i += blockDim.x) {
            float2 v = __bfloat1622float2(p2[i]);
            sq += v.x * v.x + v.y * v.y;
        }
        float tot = block_reduce_sum(sq, smem);
        if (threadIdx.x == 0) s_inv[s] = rsqrtf(tot / (float)hidden_size + eps);
        __syncthreads();
    }

    int ids[8];
    float ws[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        ids[k] = topk_ids[(size_t)tok * 8 + k];
        ws[k]  = topk_w[(size_t)tok * 8 + k] * s_inv[k + 1];
    }
    float sh_inv = s_inv[0];
    ergo_pdl_launch_dependents();
    const __nv_bfloat162 *sh2 = reinterpret_cast<const __nv_bfloat162 *>(
        routes9 + ((size_t)tok * 9 + 0) * hidden_size);
    const float2 *sh_sc2 = reinterpret_cast<const float2 *>(shared_scale);
    __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(out + (size_t)tok * hidden_size);

    for (int i = threadIdx.x; i < n2; i += blockDim.x) {
        float2 acc = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const __nv_bfloat162 *e2 = reinterpret_cast<const __nv_bfloat162 *>(
                routes9 + ((size_t)tok * 9 + (k + 1)) * hidden_size);
            const float2 *sc2 = reinterpret_cast<const float2 *>(
                exp_scale + (size_t)ids[k] * hidden_size);
            float2 v = __bfloat1622float2(e2[i]);
            float2 sc = sc2[i];
            acc.x += (v.x * ws[k]) * sc.x;
            acc.y += (v.y * ws[k]) * sc.y;
        }
        /* Match exact BF16 rounding of moe_out + bf16(rms_norm(shared)*shared_scale) */
        __nv_bfloat162 moe_bf = __float22bfloat162_rn(acc);
        float2 sh_v = __bfloat1622float2(sh2[i]);
        float2 sh_s = sh_sc2[i];
        __nv_bfloat162 sh_bf = __float22bfloat162_rn(make_float2(sh_v.x * sh_inv * sh_s.x, sh_v.y * sh_inv * sh_s.y));
        float2 mf = __bfloat1622float2(moe_bf);
        float2 sf = __bfloat1622float2(sh_bf);
        o2[i] = __float22bfloat162_rn(make_float2(mf.x + sf.x, mf.y + sf.y));
    }
}

/* 32-SM vectorized uint4/float4 routes9 combine (M_loc <= 16, H=8192, 100% bit-exact & CUDA-Graph safe!) */
__device__ float g_r9_inv_rms[16][9];

__global__ void __launch_bounds__(256) k_r9_rms_parallel_h8192(
    const __nv_bfloat16 *__restrict__ routes9,
    float eps
) {
    __shared__ float smem[8];
    const int s   = blockIdx.x; /* 0..8 */
    const int tok = blockIdx.y; /* 0..M_loc-1 */
    const int t   = threadIdx.x; /* 0..255 */
    const uint4 *p4 = reinterpret_cast<const uint4 *>(routes9 + ((size_t)tok * 9 + s) * 8192);
    ergo_pdl_wait();
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float v[8];
        unpack_bf16x8(p4[k * 256 + t], v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sq += v[j] * v[j];
    }
    float tot = block256_reduce_sum(sq, smem);
    if (t == 0) g_r9_inv_rms[tok][s] = rsqrtf(tot * (1.0f / 8192.0f) + eps);
}

__global__ void __launch_bounds__(32) k_r9_combine_vec8_h8192(
    const __nv_bfloat16 *__restrict__ routes9,
    const float *__restrict__ shared_scale,
    const float *__restrict__ exp_scale,
    const int32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_w,
    __nv_bfloat16 *__restrict__ out
) {
    const int idx = blockIdx.x * 32 + threadIdx.x; /* 0..1023 -> 8 BF16 elements */
    const int tok = blockIdx.y;                    /* 0..M_loc-1 */

    int ids[8];
    float ws[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ids[k] = __ldg(topk_ids + (size_t)tok * 8 + k);
        ws[k]  = __ldg(topk_w + (size_t)tok * 8 + k) * g_r9_inv_rms[tok][k + 1];
    }
    const float sh_inv = g_r9_inv_rms[tok][0];

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint4 *e4 = reinterpret_cast<const uint4 *>(routes9 + ((size_t)tok * 9 + (k + 1)) * 8192);
        const float4 *sc4 = reinterpret_cast<const float4 *>(exp_scale + (size_t)ids[k] * 8192);
        float ev[8];
        unpack_bf16x8(e4[idx], ev);
        const float4 s0 = __ldg(sc4 + idx * 2 + 0);
        const float4 s1 = __ldg(sc4 + idx * 2 + 1);
        const float wk = ws[k];
        acc[0] += (ev[0] * wk) * s0.x; acc[1] += (ev[1] * wk) * s0.y;
        acc[2] += (ev[2] * wk) * s0.z; acc[3] += (ev[3] * wk) * s0.w;
        acc[4] += (ev[4] * wk) * s1.x; acc[5] += (ev[5] * wk) * s1.y;
        acc[6] += (ev[6] * wk) * s1.z; acc[7] += (ev[7] * wk) * s1.w;
    }

    const uint4 *sh4 = reinterpret_cast<const uint4 *>(routes9 + ((size_t)tok * 9 + 0) * 8192);
    const float4 *sh_sc4 = reinterpret_cast<const float4 *>(shared_scale);
    float shv[8];
    unpack_bf16x8(sh4[idx], shv);
    const float4 ss0 = __ldg(sh_sc4 + idx * 2 + 0);
    const float4 ss1 = __ldg(sh_sc4 + idx * 2 + 1);
    const float ss[8] = {ss0.x, ss0.y, ss0.z, ss0.w, ss1.x, ss1.y, ss1.z, ss1.w};

    float res[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float mf = bf16r(acc[j]);
        const float sf = bf16r(shv[j] * sh_inv * ss[j]);
        res[j] = mf + sf;
    }
    uint4 *o4 = reinterpret_cast<uint4 *>(out + (size_t)tok * 8192);
    o4[idx] = pack_bf16x8(res);
}

void ergo_moe_routes9_combine_bf16(
    const __nv_bfloat16 *routes9, const float *shared_out_norm, const float *expert_out_norm,
    const int32_t *topk_ids, const float *topk_weights,
    __nv_bfloat16 *out, int num_tokens, int hidden_size, float eps, cudaStream_t stream
) {
    const int pdl = ergo_target_pdl_enabled();
    if (hidden_size == 8192 && num_tokens > 0 && num_tokens <= 16) {
        /* Strict fence between RMS write to g_r9_inv_rms and combine read (no PDL overlap between them!) */
        k_r9_rms_parallel_h8192<<<dim3(9, num_tokens), dim3(256), 0, stream>>>(routes9, eps);
        k_r9_combine_vec8_h8192<<<dim3(32, num_tokens), dim3(32), 0, stream>>>(
            routes9, shared_out_norm, expert_out_norm, topk_ids, topk_weights, out);
        return;
    }
    ergo_launch_pdl(
        k_moe_routes9_combine_bf16, dim3(num_tokens), dim3(512), 0, stream, pdl,
        routes9, shared_out_norm, expert_out_norm, topk_ids, topk_weights, out, hidden_size, eps);
}

__global__ void k_relu2_bf16(__nv_bfloat162 *x, size_t n2) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    ergo_pdl_wait();
    ergo_pdl_launch_dependents();
    for (; i < n2; i += stride) {
        float2 v = __bfloat1622float2(x[i]);
        v.x = (v.x > 0.0f) ? (v.x * v.x) : 0.0f;
        v.y = (v.y > 0.0f) ? (v.y * v.y) : 0.0f;
        x[i] = __float22bfloat162_rn(v);
    }
}

void ergo_relu2_bf16(__nv_bfloat16 *x, size_t n_elems, cudaStream_t stream) {
    size_t n2 = n_elems >> 1;
    int blocks = (int)((n2 + 255) / 256);
    if (blocks > 512) blocks = 512;
    if (blocks > 0) {
        ergo_launch_pdl(
            k_relu2_bf16, dim3(blocks), dim3(256), 0, stream, ergo_target_pdl_enabled(),
            reinterpret_cast<__nv_bfloat162 *>(x), n2);
    }
}

template <int MAX_M>
__global__ void k_int8_lm_head_gemv(
    const __nv_bfloat16 *__restrict__ x,
    const int8_t *__restrict__ w_int8,
    const float *__restrict__ scale,
    float *__restrict__ out,
    int M,
    int N,
    int K
) {
    int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= N) return;

    int row = warp_global;
    const char4 *w4 = reinterpret_cast<const char4 *>(w_int8 + (size_t)row * K);
    int k4 = K >> 2;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; m++) acc[m] = 0.0f;

    for (int j = lane; j < k4; j += 32) {
        char4 wv = w4[j];
        float w0 = (float)wv.x, w1 = (float)wv.y, w2 = (float)wv.z, w3 = (float)wv.w;
        int col = j << 2;
        #pragma unroll
        for (int m = 0; m < MAX_M; m++) {
            if (m < M) {
                const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(x + (size_t)m * K + col);
                float2 a = __bfloat1622float2(xp[0]);
                float2 b = __bfloat1622float2(xp[1]);
                acc[m] += a.x * w0 + a.y * w1 + b.x * w2 + b.y * w3;
            }
        }
    }

    float sc = scale[row];
    #pragma unroll
    for (int m = 0; m < MAX_M; m++) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) out[(size_t)m * N + row] = sum * sc;
        }
    }
}

void ergo_int8_lm_head_gemv(
    const __nv_bfloat16 *x, const int8_t *w_int8, const float *scale, float *out,
    int M, int N, int K, cudaStream_t stream
) {
    int warps_per_block = 8;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    if (M <= 1)      k_int8_lm_head_gemv<1><<<blocks, warps_per_block * 32, 0, stream>>>(x, w_int8, scale, out, M, N, K);
    else if (M <= 4) k_int8_lm_head_gemv<4><<<blocks, warps_per_block * 32, 0, stream>>>(x, w_int8, scale, out, M, N, K);
    else             k_int8_lm_head_gemv<8><<<blocks, warps_per_block * 32, 0, stream>>>(x, w_int8, scale, out, M, N, K);
}

/* ==================== OPT-Tree Accepted Path Compaction (KV + Aux) ==================== */

/*
 * Single-launch 64-layer in-place FP8 KV compaction.
 * Grid: (64 layers, 2 kv_heads), Block: 32 threads (lanes 0..7 copy K 128B as 8x uint4, lanes 8..15 copy V 128B).
 * Because d_path_idx[i] is strictly increasing (path_idx[i] >= i), looping i = 0..n_emit-1 sequentially
 * per disjoint 16-byte column guarantees 100% in-place safety with zero race conditions and zero scratch.
 */
__global__ void k_kv_compact_accepted_64L(
    __nv_fp8_e4m3 *const *__restrict__ d_k_caches,
    __nv_fp8_e4m3 *const *__restrict__ d_v_caches,
    const int32_t *__restrict__ d_path_idx,
    int n_emit,
    int base_pos,
    int local_slots,
    int global_slots
) {
    const int lane = threadIdx.x;
    if (lane >= 16) return;

    const int L   = blockIdx.x;
    const int kvh = blockIdx.y;
    const bool is_v   = (lane >= 8);
    const int u4_idx  = lane & 7;

    __nv_fp8_e4m3 *cache = is_v ? d_v_caches[L] : d_k_caches[L];
    if (!cache) return;

    const bool is_local   = (((L + 1) & 3) != 0);
    const bool pow2_local = (local_slots > 0) && ((local_slots & (local_slots - 1)) == 0);
    const int local_mask  = local_slots - 1;

    for (int i = 0; i < n_emit; ++i) {
        const int pi = __ldg(d_path_idx + i);
        if (pi == i) continue;

        int src_slot, dst_slot;
        if (is_local) {
            src_slot = pow2_local ? ((base_pos + pi) & local_mask) : ((base_pos + pi) % local_slots);
            dst_slot = pow2_local ? ((base_pos + i)  & local_mask) : ((base_pos + i)  % local_slots);
        } else {
            src_slot = base_pos + pi;
            dst_slot = base_pos + i;
            if (src_slot < 0 || src_slot >= global_slots || dst_slot < 0 || dst_slot >= global_slots) continue;
        }
        if (src_slot == dst_slot) continue;

        const size_t src_off = ((size_t)src_slot * 2 + kvh) * 128 + (size_t)u4_idx * 16;
        const size_t dst_off = ((size_t)dst_slot * 2 + kvh) * 128 + (size_t)u4_idx * 16;
        *reinterpret_cast<uint4 *>(cache + dst_off) = *reinterpret_cast<const uint4 *>(cache + src_off);
    }
}

void ergo_kv_compact_accepted_64L(
    __nv_fp8_e4m3 *const *d_k_caches,
    __nv_fp8_e4m3 *const *d_v_caches,
    const int32_t *d_path_idx,
    int n_emit,
    int base_pos,
    int local_slots,
    int global_slots,
    cudaStream_t stream
) {
    if (n_emit <= 0 || !d_k_caches || !d_v_caches || !d_path_idx) return;
    dim3 grid(64, 2);
    k_kv_compact_accepted_64L<<<grid, 32, 0, stream>>>(
        d_k_caches, d_v_caches, d_path_idx, n_emit, base_pos, local_slots, global_slots);
}

/*
 * In-place compaction of tapped aux hidden states [M, 40960] BF16 (= 5120 uint4 per row).
 * Grid: 20 CTAs x 256 threads = 5120 threads (1 uint4 column per thread), looping i = 0..n_emit-1 sequentially.
 */
__global__ void k_aux_compact_accepted(
    __nv_bfloat16 *__restrict__ d_aux_5x8192,
    const int32_t *__restrict__ d_path_idx,
    int n_emit
) {
    constexpr size_t ROW_U4 = 40960 / 8; /* 5120 uint4 = 81920 bytes */
    const size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ROW_U4) return;

    uint4 *rows = reinterpret_cast<uint4 *>(d_aux_5x8192);
    for (int i = 0; i < n_emit; ++i) {
        const int src_row = __ldg(d_path_idx + i);
        if (src_row != i) {
            rows[(size_t)i * ROW_U4 + col] = rows[(size_t)src_row * ROW_U4 + col];
        }
    }
}

void ergo_aux_compact_accepted(
    __nv_bfloat16 *d_aux_5x8192,
    const int32_t *d_path_idx,
    int n_emit,
    cudaStream_t stream
) {
    if (n_emit <= 0 || !d_aux_5x8192 || !d_path_idx) return;
    k_aux_compact_accepted<<<20, 256, 0, stream>>>(d_aux_5x8192, d_path_idx, n_emit);
}
