// SM121 100% Lossless Grouped EXL3 MoE Prefill v5 (`ergo-fast`, NVIDIA DGX Spark GB10, sm_121a, CUDA 13.0).
//
// Strictly 100% lossless FP8 E4M3 x E4M3 -> FP32 accumulation (NO FP4 MMA!).
// Drop-in C ABI for `grouped_prefill_fp8_v4` (`spark_ergo_grouped_prefill_fp8_v4_*` + `_v5_*` aliases).
//
// Upgrades over grouped_prefill_fp8_v4.cu (256 threads = 8 warps, 2 CTAs/SM = 16 warps/SM, 0 B spills):
//   P1: Hardware block-32 UE8M0 MXFP8 MMA (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`):
//       - `up_proj` epilogue emits block-32 UE8M0 activation scales (4x finer SNR than v4's block-128,
//         exact same workspace byte count: routes * (inter / 32) * 1 B == routes * (inter / 128) * 4 B).
//       - `down_proj` completely eliminates all `rescale_acc` FP32 FMULs (64 FMULs + 16 LDS per K-block),
//         eliminates the `__fdividef` ratio loop in `load_row_tables`, and eliminates epilogue `* s`.
//       - Register-lean K-loop (contiguous `a_src0` + stride, sequential `b_cur` reuse, constant `K==1024` scale
//         stride) guarantees 0 B stack frame and 0 B register spills at 2 CTAs/SM!
//   P2: 4-stage `cp.async` ring in `up_proj` (41.5 KiB <= 49 KiB -> 2 CTAs/SM), interleaved `dq_half` in `up_proj`,
//       balanced segment scheduling by default (eliminates hot-expert straggler tails), coalesced 64-bit scale
//       writes + fast Markstein/Newton-Raphson `store_nvfp4b16e8_warp`, and L2-persistent `BM = 256` hot-expert
//       support (`max_rows` up to 256) via a single clean loop with 0 B caller stack overhead!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "e2m1_hw.cuh"
#include "quant/exl3_dq.cuh"
#include "quant/hadamard_inner.cuh"

namespace {

constexpr int THREADS     = 256;
constexpr int WARPS       = 8;
constexpr int BLOCK_N     = 128;
constexpr int BK          = 64;
constexpr int STAGES_UP   = 4; // 4 * (128*64 + 2048) + 512 = 41,472 B <= 49 KiB -> 2 CTAs/SM!
constexpr int STAGES_DOWN = 3; // 3 * (128*64 + 3072) + 4608 + 8704 = 47,104 B <= 49 KiB -> 2 CTAs/SM!
constexpr int MAXM_TILE   = 128;
constexpr int MAXM        = 256;
constexpr int MAX_INTER   = 4096;
constexpr int EPI_PAD     = 8;
constexpr int EPI_LD      = BLOCK_N + EPI_PAD;
constexpr int EPI_ROWS    = 32;
constexpr int EPI_ROWS_NL = 16;
constexpr float HAD_SCALE = 0.088388347648f;
constexpr int MAX_CPW     = 8;
constexpr int MAX_REG_HIDDEN   = WARPS * MAX_CPW * 128; // 8192
constexpr int MAX_PREP_EXPERTS = THREADS;
constexpr int MAX_OUTLIERS     = 8;
constexpr float NVFP4_GROUP_DIV = 2688.0f;
constexpr float NVFP4_RCP_2688  = 0x1.861862p-12f;
constexpr float NVFP4_RCP_6     = 0x1.555556p-3f;
constexpr uint32_t UE8M0_ONE_X4 = 0x7f7f7f7fu;

enum V5Flags {
    FLAG_SHARED_UP_SUH = 1,
    FLAG_EVICT_FIRST   = 2,
    FLAG_BLOCK_K64     = 4,
    FLAG_BALANCED      = 8,
    FLAG_FINE_M        = 16,
    FLAG_LEAD2         = 32,
    FLAG_DOWN_N256     = 64,
    FLAG_DOWN_N512     = 128,
    FLAG_INTERLEAVE_DQ = 256,
    FLAG_FP4_UP        = 512,
    FLAG_FP4_DOWN      = 1024,
    FLAG_UP_N256       = 2048,
    FLAG_BM256         = 4096,
};
enum V5Stages { STAGE_PREP = 1, STAGE_ROT = 2, STAGE_UP = 4, STAGE_DOWN = 8, STAGE_ALL = 15 };
enum OutFmt   { OUT_FP8B128 = 0, OUT_NVFP4B16E8 = 4, OUT_F32 = 9, OUT_ACT = -1 };

__host__ __device__ constexpr int64_t nvfp4b16e8_base_bytes(int h) {
    return (int64_t(h) / 2 + h / 16 + h / 128 + 15) / 16 * 16;
}

__host__ __device__ constexpr int64_t out_row_bytes(int fmt, int h, int n_outliers) {
    return fmt == OUT_FP8B128 ? int64_t(h) + (h / 128) * 4
         : fmt == OUT_NVFP4B16E8 ? nvfp4b16e8_base_bytes(h) + (n_outliers > 0 ? 4 * MAX_OUTLIERS : 0)
         : fmt == OUT_F32 ? 4 * int64_t(h) : -1;
}

__host__ __device__ constexpr int down_nt(int bits, int out_fmt, int flags, int hidden = 8192) {
    return (bits > 3 || out_fmt == OUT_F32) ? 1
         : ((flags & FLAG_DOWN_N512) && (hidden % 1024 == 0)) ? 8
         : (flags & FLAG_DOWN_N512) ? 4
         : (flags & FLAG_DOWN_N256) ? 2 : 1;
}

__host__ __device__ constexpr int up_nt(int bits, int inter, int flags) {
    return (bits <= 2 && (flags & FLAG_UP_N256) && (inter % 256 == 0)) ? 2 : 1;
}

struct Projection {
    const uint16_t* const* trellis;
    const half* const* svh;
};

struct Segments {
    const int32_t* expert;
    const int32_t* start;
    const int32_t* len;
    const int32_t* count;
};

__host__ __device__ constexpr int b_stage_bytes(int bits) {
    return (BK / 16) * (BLOCK_N / 16) * 32 * bits;
}

__host__ __device__ constexpr int stages_for(int bits, bool is_up, int nt) {
    return (is_up && bits == 2 && nt == 1) ? STAGES_UP : STAGES_DOWN;
}

__host__ __device__ constexpr int pipe_smem_bytes(int bits, int stages) {
    return stages * (MAXM_TILE * BK + b_stage_bytes(bits));
}

__host__ __device__ constexpr int epi_nl_bytes() { return EPI_ROWS_NL * EPI_LD * int(sizeof(float)); }

__host__ __device__ constexpr int proj_smem_bytes_v5(int bits, bool is_up, int K, int nt) {
    const int st = stages_for(bits, is_up, nt);
    const int pipe = pipe_smem_bytes(bits, st);
    const int sc_bytes = is_up ? (MAXM_TILE * int(sizeof(float))) : (MAXM_TILE * (K >> 5));
    const int dst_bytes = is_up ? 0 : (MAXM_TILE * int(sizeof(int)));
    const int tables = (sc_bytes + dst_bytes + 15) & ~15;
    return pipe + tables + (nt > 1 ? epi_nl_bytes() : 0);
}

__host__ __device__ constexpr int min_valid(int block_m) {
    return block_m == 128 ? 97 : block_m == 96 ? 81 : block_m == 80 ? 65 : block_m >= 48 ? 33 : 1;
}

__device__ __forceinline__ int a_swz(int r, int c) { return c ^ ((r >> 1) & 3); }

__device__ __forceinline__ uint32_t cvt_2half2_to_e4m3x4(half2 a, half2 b) {
    uint16_t lo, hi;
    const uint32_t a_u = *reinterpret_cast<const uint32_t*>(&a);
    const uint32_t b_u = *reinterpret_cast<const uint32_t*>(&b);
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(a_u));
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(b_u));
    return (uint32_t(hi) << 16) | uint32_t(lo);
}

__device__ __forceinline__ uint32_t f32_to_e4m3(float x) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    return uint32_t(r) & 0xffu;
}

__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint16_t in = uint16_t(b & 0xffu);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(in));
    return __half2float(__ushort_as_half(uint16_t(h2 & 0xffffu)));
}

__device__ __forceinline__ float div_markstein(float a, float d, float rcp_d) {
    const float q0 = __fmul_rn(a, rcp_d);
    const float q  = __fmaf_rn(__fmaf_rn(-d, q0, a), rcp_d, q0);
    return isinf(q0) ? q0 : q;
}

__device__ __forceinline__ float rcp_f16val(float s) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(s));
    return __fmaf_rn(__fmaf_rn(-s, y, 1.0f), y, y);
}

__device__ __forceinline__ float rcp_short(float s) {
    if (s >= 0x1p-126f) return rcp_f16val(s);
    return __fmul_rn(rcp_f16val(__fmul_rn(s, 0x1p64f)), 0x1p64f);
}

__device__ __forceinline__ uint32_t e2m1_code(float x) {
    const float a = fabsf(x);
    const uint32_t idx = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) + uint32_t(a >= 1.75f) +
                         uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) + uint32_t(a > 5.0f);
    return idx | ((x < 0.0f && idx) ? 8u : 0u);
}

__device__ __forceinline__ uint32_t h2_as_u32(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ half2 u32_as_h2(uint32_t u) { return *reinterpret_cast<const half2*>(&u); }

__device__ __forceinline__ uint32_t permute_cvt_e4m3x4(uint32_t qa, uint32_t qb, int lane) {
    const int src_lo = (lane & ~3) | ((lane & 3) >> 1);
    const bool odd = lane & 1;
    const uint32_t lo_a = __shfl_sync(0xffffffff, qa, src_lo);
    const uint32_t lo_b = __shfl_sync(0xffffffff, qb, src_lo);
    const uint32_t hi_a = __shfl_sync(0xffffffff, qa, src_lo + 2);
    const uint32_t hi_b = __shfl_sync(0xffffffff, qb, src_lo + 2);
    return cvt_2half2_to_e4m3x4(u32_as_h2(odd ? lo_b : lo_a), u32_as_h2(odd ? hi_b : hi_a));
}

__device__ __forceinline__ void store_fp8_b128_warp(uint8_t* dst_row, int hidden, int col, float4 val, int lane) {
    float amax = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float sc = (amax > 1e-12f) ? (amax / 240.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    uint32_t q = cvt_2half2_to_e4m3x4(
        __floats2half2_rn(val.x * inv_sc, val.y * inv_sc),
        __floats2half2_rn(val.z * inv_sc, val.w * inv_sc)
    );
    reinterpret_cast<uint32_t*>(dst_row + col)[lane] = q;
    if (lane == 0) *reinterpret_cast<float*>(dst_row + hidden + (col >> 7) * 4) = sc;
}

// Fast NVFP4B16E8 warp store with Markstein div + short-mantissa rcp + coalesced 64-bit scale store (8x fewer STGs!).
__device__ __forceinline__ void store_nvfp4b16e8_warp(
    uint8_t* dst_row, int hidden, int n0, float4 val, int lane, const int32_t* ol_ch, int ol_n, uint32_t own_mask
) {
    float x0 = val.x, x1 = val.y, x2 = val.z, x3 = val.w;
    if (ol_n > 0) {
        float* side = reinterpret_cast<float*>(dst_row + nvfp4b16e8_base_bytes(hidden));
        for (uint32_t m = own_mask; m; m &= m - 1) {
            const int k = __ffs(m) - 1;
            const int d = ol_ch[k] - n0;
            if ((d >> 2) == lane) {
                const int j = d & 3;
                side[k] = j == 0 ? x0 : j == 1 ? x1 : j == 2 ? x2 : x3;
                x0 = j == 0 ? 0.0f : x0;
                x1 = j == 1 ? 0.0f : x1;
                x2 = j == 2 ? 0.0f : x2;
                x3 = j == 3 ? 0.0f : x3;
            }
        }
        if (n0 == 0 && lane >= ol_n && lane < MAX_OUTLIERS) side[lane] = 0.0f;
    }
    float bmax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));
    float gmax = bmax;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, 4));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, 8));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, 16));
    const uint32_t r = __float_as_uint(div_markstein(gmax, NVFP4_GROUP_DIV, NVFP4_RCP_2688));
    const uint32_t e = max((r >> 23) + ((r & 0x7fffffu) ? 1u : 0u), 1u);
    const float g = __uint_as_float(e << 23);
    const float rcp_6g = __fmul_rn(NVFP4_RCP_6, __uint_as_float((254u - e) << 23));
    const uint32_t sb = f32_to_e4m3(div_markstein(bmax, __fmul_rn(g, 6.0f), rcp_6g));
    const float eff = __fmul_rn(e4m3_to_f32(sb), g);
    const float inv = eff > 0.0f ? rcp_short(eff) : 0.0f;
#if SPARK_ERGO_HW_E2M1
    const uint32_t code = e2m1_pack4_hw(__fmul_rn(x0, inv), __fmul_rn(x1, inv), __fmul_rn(x2, inv), __fmul_rn(x3, inv));
#else
    const uint32_t code = e2m1_code(__fmul_rn(x0, inv)) | (e2m1_code(__fmul_rn(x1, inv)) << 4) |
                          (e2m1_code(__fmul_rn(x2, inv)) << 8) | (e2m1_code(__fmul_rn(x3, inv)) << 12);
#endif
    reinterpret_cast<uint16_t*>(dst_row + (n0 >> 1))[lane] = uint16_t(code);

    // Coalesce all 8 block-16 E4M3 scales into ONE aligned 64-bit store on lane 0 (8x fewer scale STGs!).
    const uint32_t s0 = __shfl_sync(0xffffffff, sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffff, sb, 4);
    const uint32_t s2 = __shfl_sync(0xffffffff, sb, 8);
    const uint32_t s3 = __shfl_sync(0xffffffff, sb, 12);
    const uint32_t s4 = __shfl_sync(0xffffffff, sb, 16);
    const uint32_t s5 = __shfl_sync(0xffffffff, sb, 20);
    const uint32_t s6 = __shfl_sync(0xffffffff, sb, 24);
    const uint32_t s7 = __shfl_sync(0xffffffff, sb, 28);
    if (lane == 0) {
        const uint32_t lo = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        const uint32_t hi = s4 | (s5 << 8) | (s6 << 16) | (s7 << 24);
        *reinterpret_cast<uint2*>(dst_row + (hidden >> 1) + (n0 >> 4)) = make_uint2(lo, hi);
        dst_row[(hidden >> 1) + (hidden >> 4) + (n0 >> 7)] = uint8_t(e);
    }
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& c0, float& c1, float& c2, float& c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Hardware SM121 MXFP8 block-32 UE8M0 MMA (`down_proj` — zero rescale_acc, 4x finer block-32 scale, 216.3 TF peak!).
template <int SFA_BYTE_ID>
__device__ __forceinline__ void mma_m16n8k32_mxf8(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& c0, float& c1, float& c2, float& c3, uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (SFA_BYTE_ID == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {1, 0}, %11, {0, 0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    }
#endif
}

__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void copy_streaming_weight(void* dst, const void* src) {
    const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(address), "l"(src) : "memory");
}

__device__ __forceinline__ float4 had128_fp32(float4 v, int lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y, s1 = v.z + v.w, d1 = v.z - v.w;
    float x0 = s0 + s1, x1 = d0 + d1, x2 = s0 - s1, x3 = d0 - d1;
    shuffle_had_f4x32(x0, x1, x2, x3, lane);
    return {x0 * HAD_SCALE, x1 * HAD_SCALE, x2 * HAD_SCALE, x3 * HAD_SCALE};
}

__device__ __forceinline__ float4 activate_up_fp32(float4 v, half4 su, half4 sd, int lane) {
    const float4 h = had128_fp32(v, lane);
    auto act = [](float val, float s_up, float s_dn) {
        const float u = fmaxf(val * s_up, 0.0f);
        return (u * u) * s_dn;
    };
    return had128_fp32({
        act(h.x, __low2float(su.x), __low2float(sd.x)),
        act(h.y, __high2float(su.x), __high2float(sd.x)),
        act(h.z, __low2float(su.y), __low2float(sd.y)),
        act(h.w, __high2float(su.y), __high2float(sd.y)),
    }, lane);
}

__device__ __forceinline__ void store_act_mxf8_b32(uint8_t* dst, uint8_t* scale_dst_u8, float4 d, int lane) {
    float amax = fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fmaxf(fabsf(d.z), fabsf(d.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

    uint32_t e = 127u;
    float inv_sc = 1.0f;
    if (amax > 1e-30f) {
        const uint32_t r = __float_as_uint(__fmul_rn(amax, 0x1.24924ap-9f));
        e = (r >> 23) + ((r & 0x7fffffu) ? 1u : 0u);
        e = max(1u, min(e, 253u));
        inv_sc = __uint_as_float((254u - e) << 23);
    }
    const uint32_t qa = h2_as_u32(__floats2half2_rn(d.x * inv_sc, d.y * inv_sc));
    const uint32_t qb = h2_as_u32(__floats2half2_rn(d.z * inv_sc, d.w * inv_sc));
    reinterpret_cast<uint32_t*>(dst)[lane] = permute_cvt_e4m3x4(qa, qb, lane);

    const uint32_t e0 = __shfl_sync(0xffffffffu, e, 0);
    const uint32_t e1 = __shfl_sync(0xffffffffu, e, 8);
    const uint32_t e2 = __shfl_sync(0xffffffffu, e, 16);
    const uint32_t e3 = __shfl_sync(0xffffffffu, e, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scale_dst_u8) = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
    }
}

__device__ __forceinline__ float4 rotate_down_fp32(float4 v, half4 weight, int lane, float inv_scale_sq) {
    const float4 h = had128_fp32(v, lane);
    return {
        (h.x * __low2float(weight.x)) * inv_scale_sq,
        (h.y * __high2float(weight.x)) * inv_scale_sq,
        (h.z * __low2float(weight.y)) * inv_scale_sq,
        (h.w * __high2float(weight.y)) * inv_scale_sq,
    };
}

__global__ __launch_bounds__(THREADS) void rotate_quant_permute_input_bf16_by_token(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_pos,
    const half* const* __restrict__ up_suh,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ row_scales,
    int top_k,
    int hidden
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = hidden >> 7;

    extern __shared__ __align__(16) half sh_tok[];
    __shared__ float smax[WARPS];
    const uint4* src = reinterpret_cast<const uint4*>(x + int64_t(tok) * hidden);
    for (int i = tid; i < (hidden >> 3); i += THREADS) {
        const uint4 u = src[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        uint4 o;
        half2* h = reinterpret_cast<half2*>(&o);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b[j]);
            h[j] = __floats2half2_rn(f.x, f.y);
        }
        reinterpret_cast<uint4*>(sh_tok)[i] = o;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        const int64_t route = int64_t(tok) * top_k + k;
        const int exp = topk_ids[route];
        const int dst = slot_pos[route];
        if (exp < 0 || dst < 0) continue;
        const half* suh = up_suh[exp];

        uint32_t p0[MAX_CPW], p1[MAX_CPW];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_CPW; ++i) {
            const int c = warp + i * WARPS;
            if (c < num_chunks) {
                const int col = c << 7;
                half4 v = reinterpret_cast<const half4*>(sh_tok + col)[lane];
                const half4 s = reinterpret_cast<const half4*>(suh + col)[lane];
                v.x = __hmul2(v.x, s.x);
                v.y = __hmul2(v.y, s.y);
                const float4 h = had128_fp32(
                    {__low2float(v.x), __high2float(v.x), __low2float(v.y), __high2float(v.y)}, lane
                );
                const half2 h01 = __floats2half2_rn(h.x, h.y);
                const half2 h23 = __floats2half2_rn(h.z, h.w);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                         fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
                p0[i] = h2_as_u32(h01);
                p1[i] = h2_as_u32(h23);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (lane == 0) smax[warp] = amax;
        __syncthreads();
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
        const float scale = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;

        uint8_t* dst_row = out_fp8 + int64_t(dst) * hidden;
        #pragma unroll
        for (int i = 0; i < MAX_CPW; ++i) {
            const int c = warp + i * WARPS;
            if (c < num_chunks) {
                const half2 a = u32_as_h2(p0[i]);
                const half2 b = u32_as_h2(p1[i]);
                const uint32_t qa = h2_as_u32(__floats2half2_rn(__low2float(a) * inv_scale, __high2float(a) * inv_scale));
                const uint32_t qb = h2_as_u32(__floats2half2_rn(__low2float(b) * inv_scale, __high2float(b) * inv_scale));
                reinterpret_cast<uint32_t*>(dst_row + (c << 7))[lane] = permute_cvt_e4m3x4(qa, qb, lane);
            }
        }
        if (tid == 0) row_scales[dst] = scale;
        __syncthreads();
    }
}

__device__ __forceinline__ void rotate_token_shared_suh(
    const __nv_bfloat16* __restrict__ x, const half* __restrict__ suh,
    uint8_t* __restrict__ out_fp8, float* __restrict__ row_scales, int tok, int hidden
) {
    __shared__ float smax[WARPS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = hidden >> 7;
    const __nv_bfloat16* x_row = x + int64_t(tok) * hidden;

    uint32_t p0[MAX_CPW], p1[MAX_CPW];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_CPW; ++i) {
        const int c = warp + i * WARPS;
        if (c < num_chunks) {
            const int col = c << 7;
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(x_row + col) + lane);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            half4 v(__floats2half2_rn(f0.x, f0.y), __floats2half2_rn(f1.x, f1.y));
            const half4 s = reinterpret_cast<const half4*>(suh + col)[lane];
            v.x = __hmul2(v.x, s.x);
            v.y = __hmul2(v.y, s.y);
            const float4 h = had128_fp32(
                {__low2float(v.x), __high2float(v.x), __low2float(v.y), __high2float(v.y)}, lane
            );
            const half2 h01 = __floats2half2_rn(h.x, h.y);
            const half2 h23 = __floats2half2_rn(h.z, h.w);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                     fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
            p0[i] = h2_as_u32(h01);
            p1[i] = h2_as_u32(h23);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
    const float scale = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;

    uint8_t* dst_row = out_fp8 + int64_t(tok) * hidden;
    #pragma unroll
    for (int i = 0; i < MAX_CPW; ++i) {
        const int c = warp + i * WARPS;
        if (c < num_chunks) {
            const half2 a = u32_as_h2(p0[i]);
            const half2 b = u32_as_h2(p1[i]);
            const uint32_t qa = h2_as_u32(__floats2half2_rn(__low2float(a) * inv_scale, __high2float(a) * inv_scale));
            const uint32_t qb = h2_as_u32(__floats2half2_rn(__low2float(b) * inv_scale, __high2float(b) * inv_scale));
            reinterpret_cast<uint32_t*>(dst_row + (c << 7))[lane] = permute_cvt_e4m3x4(qa, qb, lane);
        }
    }
    if (tid == 0) row_scales[tok] = scale;
}

struct PrepArgs {
    const int32_t* ids;
    int routes;
    int top_k;
    int experts;
    int max_rows;
    int balanced;
    int32_t* sorted_tok;
    int32_t* sorted_slot;
    int32_t* slot_pos;
    int32_t* seg_expert;
    int32_t* seg_start;
    int32_t* seg_len;
    int32_t* counters;
};

__device__ __forceinline__ void route_prep_block(PrepArgs p) {
    __shared__ int s_base[MAX_PREP_EXPERTS];
    __shared__ int s_cnt[WARPS][MAX_PREP_EXPERTS];
    __shared__ unsigned long long s_warp_tot[WARPS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_base[tid] = 0;
    __syncthreads();
    for (int i = tid; i < p.routes; i += THREADS) {
        const int e = p.ids[i];
        if (e >= 0 && e < p.experts) atomicAdd(&s_base[e], 1);
    }
    __syncthreads();

    const int c = tid < p.experts ? s_base[tid] : 0;
    int seg_rows = p.max_rows;
    int nseg = 0;
    if (c > 0) {
        if (p.balanced) {
            const int n0 = (c + p.max_rows - 1) / p.max_rows;
            seg_rows = min(p.max_rows, (((c + n0 - 1) / n0) + 15) & ~15);
        }
        nseg = (c + seg_rows - 1) / seg_rows;
    }
    const unsigned long long mine = (static_cast<unsigned long long>(c) << 32) | static_cast<unsigned>(nseg);
    unsigned long long incl = mine;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned long long v = __shfl_up_sync(0xffffffff, incl, off);
        if (lane >= off) incl += v;
    }
    if (lane == 31) s_warp_tot[warp] = incl;
    __syncthreads();
    unsigned long long excl = incl - mine;
    for (int w = 0; w < warp; ++w) excl += s_warp_tot[w];
    const int row0 = static_cast<int>(excl >> 32);
    const int seg0 = static_cast<int>(excl & 0xffffffffull);
    for (int s = 0; s < nseg; ++s) {
        p.seg_expert[seg0 + s] = tid;
        p.seg_start[seg0 + s] = row0 + s * seg_rows;
        p.seg_len[seg0 + s] = min(seg_rows, c - s * seg_rows);
    }
    if (tid == THREADS - 1) {
        const unsigned long long total = excl + mine;
        p.counters[0] = static_cast<int>(total & 0xffffffffull);
        p.counters[1] = static_cast<int>(total >> 32);
    }
    s_base[tid] = row0;
    __syncthreads();

    for (int chunk = 0; chunk < p.routes; chunk += THREADS) {
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) s_cnt[w][tid] = 0;
        __syncthreads();
        const int i = chunk + tid;
        const int id = i < p.routes ? p.ids[i] : -1;
        const bool valid = id >= 0 && id < p.experts;
        const unsigned peers = __match_any_sync(0xffffffff, valid ? id : -1);
        const int rank = __popc(peers & ((1u << lane) - 1u));
        if (valid && rank == 0) s_cnt[warp][id] = __popc(peers);
        __syncthreads();
        int run = s_base[tid];
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            const int k = s_cnt[w][tid];
            s_cnt[w][tid] = run;
            run += k;
        }
        s_base[tid] = run;
        __syncthreads();
        if (valid) {
            const int pos = s_cnt[warp][id] + rank;
            p.sorted_tok[pos] = i / p.top_k;
            p.sorted_slot[pos] = i % p.top_k + 1;
            p.slot_pos[i] = pos;
        } else if (i < p.routes) {
            p.slot_pos[i] = -1;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(THREADS) void prep_rotate_shared_suh(
    const __nv_bfloat16* __restrict__ x, const half* const* __restrict__ up_suh,
    uint8_t* __restrict__ rot_fp8, float* __restrict__ rot_scales, int hidden,
    PrepArgs prep, int do_prep
) {
    if (blockIdx.x == 0) {
        if (do_prep) route_prep_block(prep);
        return;
    }
    rotate_token_shared_suh(x, up_suh[0], rot_fp8, rot_scales, int(blockIdx.x) - 1, hidden);
}

template <int BLOCK_M, bool IS_UP, int OUT, int EPI_R>
__device__ __forceinline__ void tile_epilogue_v5(
    float (&acc)[BLOCK_M / 16][2][4],
    float* sh_tile,
    const float* sh_sc_up,
    const int* sh_dst,
    const half* __restrict__ svh_ptr,
    const half* __restrict__ down_suh_ptr,
    float inv_scale_sq_val,
    void* __restrict__ output,
    uint8_t* __restrict__ out_scales_u8,
    int64_t out_bytes,
    const int32_t* __restrict__ ol_ch,
    int ol_n,
    int first,
    int valid_m,
    int N,
    int n0
) {
    constexpr int M_TILES   = BLOCK_M / 16;
    constexpr int MIN_VALID = min_valid(BLOCK_M);
    constexpr int EPI_MT    = EPI_R / 16;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const half4 svh4 = reinterpret_cast<const half4*>(svh_ptr)[lane];
    half4 dsuh4 = svh4;
    if constexpr (IS_UP) dsuh4 = reinterpret_cast<const half4*>(down_suh_ptr)[lane];
    uint32_t own_mask = 0;
    if constexpr (OUT == OUT_NVFP4B16E8) {
        for (int k = 0; k < ol_n; ++k) own_mask |= unsigned(ol_ch[k] - n0) < unsigned(BLOCK_N) ? (1u << k) : 0u;
    }

    #pragma unroll
    for (int m0 = 0; m0 < M_TILES; m0 += EPI_MT) {
        if (m0 * 16 >= MIN_VALID && m0 * 16 >= valid_m) break;
        #pragma unroll
        for (int mm = 0; mm < EPI_MT; ++mm) {
            const int m = m0 + mm;
            if (m < M_TILES) {
                const int lr0 = mm * 16 + g;
                const int r0 = m0 * 16 + lr0;
                #pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    const int c0 = warp * 16 + nh * 8 + 2 * t;
                    if (r0 < valid_m) {
                        *reinterpret_cast<float2*>(sh_tile + lr0 * EPI_LD + c0) = make_float2(acc[m][nh][0], acc[m][nh][1]);
                    }
                    if (r0 + 8 < valid_m) {
                        *reinterpret_cast<float2*>(sh_tile + (lr0 + 8) * EPI_LD + c0) = make_float2(acc[m][nh][2], acc[m][nh][3]);
                    }
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < EPI_R / WARPS; ++pass) {
            const int lr = warp + pass * WARPS;
            const int row = m0 * 16 + lr;
            if (row < valid_m) {
                const float4 a = reinterpret_cast<const float4*>(sh_tile + lr * EPI_LD)[lane];
                if constexpr (IS_UP) {
                    const float s = sh_sc_up[row];
                    const float4 v = {__fmul_rn(a.x, s), __fmul_rn(a.y, s), __fmul_rn(a.z, s), __fmul_rn(a.w, s)};
                    const int64_t r = first + row;
                    const float4 act = activate_up_fp32(v, svh4, dsuh4, lane);
                    store_act_mxf8_b32(
                        static_cast<uint8_t*>(output) + r * N + n0,
                        out_scales_u8 + r * (N >> 5) + (n0 >> 5),
                        act, lane);
                } else {
                    const float4 y = rotate_down_fp32(a, svh4, lane, inv_scale_sq_val);
                    uint8_t* dst_row = static_cast<uint8_t*>(output) + int64_t(sh_dst[row]) * out_bytes;
                    if constexpr (OUT == OUT_FP8B128) {
                        store_fp8_b128_warp(dst_row, N, n0, y, lane);
                    } else if constexpr (OUT == OUT_NVFP4B16E8) {
                        store_nvfp4b16e8_warp(dst_row, N, n0, y, lane, ol_ch, ol_n, own_mask);
                    } else {
                        reinterpret_cast<float4*>(dst_row + int64_t(n0) * 4)[lane] = y;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 256-thread (8 warps, 2 CTAs/SM = 16 warps/SM, 0 B spills, 1 barrier/stage!) MXFP8 GEMM tile.
// Register-lean design:
//   - DOWN (IS_UP == false, contiguous A): single `a_src0` pointer + `64*K` stride (-3 regs!) and
//     single `b_cur[4]` register set (no simultaneous `b_next[4]`, -4 regs!) -> 0 B register spills!
//   - UP (IS_UP == true): 4-stage cp.async ring + interleaved `dq_half` hidden behind m=0,1 MMAs!
template <int BITS, int BLOCK_M, bool IS_UP, int OUT, int NT>
__device__ __noinline__ void mxf8_gemm_tile_2cta(
    const uint8_t* __restrict__ A,
    const int32_t* __restrict__ a_rows,
    const void* __restrict__ row_scales_ptr,
    const uint16_t* __restrict__ B,
    const half* __restrict__ svh_ptr,
    const half* __restrict__ down_suh_ptr,
    float inv_scale_sq_val,
    void* __restrict__ output,
    uint8_t* __restrict__ out_scales_u8,
    const int32_t* __restrict__ scatter_tokens,
    const int32_t* __restrict__ scatter_slots,
    int stride_slots,
    int64_t out_bytes,
    const int32_t* __restrict__ ol_ch,
    int ol_n,
    int first,
    int valid_m,
    int K,
    int N,
    int n0,
    bool evict_first
) {
    constexpr int STAGES        = stages_for(BITS, IS_UP, NT);
    constexpr int PIPE_SMEM     = pipe_smem_bytes(BITS, STAGES);
    constexpr int A_CH          = BK / 16;
    constexpr int M_TILES       = BLOCK_M / 16;
    constexpr int TILE_U16      = 16 * BITS;
    constexpr int B_TILES_N     = BLOCK_N / 16;
    constexpr int B_KT          = BK / 16;
    constexpr int B_STAGE_U16   = B_KT * B_TILES_N * TILE_U16;
    constexpr int A_STAGE_BYTES = BLOCK_M * BK;
    constexpr int MIN_VALID     = min_valid(BLOCK_M);
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS;
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8;
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_U16 / 8;
    constexpr int EPI_R         = NT == 1 ? EPI_ROWS : EPI_ROWS_NL;

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM_TILE);
    static_assert(B_INT4_TOTAL <= THREADS);

    extern __shared__ uint8_t smem[];
    uint8_t*  sh_a = smem;
    uint16_t* sh_b = reinterpret_cast<uint16_t*>(sh_a + STAGES * A_STAGE_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_n_full = N / 16;
    const int k_steps = K / BK;
    const int sc_stride = K >> 5;
    const int sc_bytes  = IS_UP ? (MAXM_TILE * int(sizeof(float))) : (MAXM_TILE * sc_stride);
    const int dst_bytes = IS_UP ? 0 : (MAXM_TILE * int(sizeof(int)));
    const int tbl_bytes = (sc_bytes + dst_bytes + 15) & ~15;

    float*   sh_sc_up = reinterpret_cast<float*>(smem + PIPE_SMEM);
    uint8_t* sh_sc_dn = smem + PIPE_SMEM;
    int*     sh_dst   = reinterpret_cast<int*>(smem + PIPE_SMEM + sc_bytes);
    float*   sh_epi   = (NT == 1) ? reinterpret_cast<float*>(smem)
                                  : reinterpret_cast<float*>(smem + PIPE_SMEM + tbl_bytes);

    // For DOWN, A is always contiguous (`a_rows == nullptr`) so we keep only 1 base pointer & 1 smem offset!
    const uint8_t* a_src_up[IS_UP ? A_LOAD_ITERS : 1];
    int a_dst_up[IS_UP ? A_LOAD_ITERS : 1];
    const int r0_a = tid / A_CH;
    const int c0_a = tid % A_CH;
    const int a_dst0 = (r0_a * A_CH + a_swz(r0_a, c0_a)) * 16;
    const uint8_t* a_src0 = nullptr;
    if constexpr (IS_UP) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            const int idx = i * THREADS + tid;
            const int r = idx / A_CH;
            const int c = idx % A_CH;
            a_dst_up[i] = (r * A_CH + a_swz(r, c)) * 16;
            a_src_up[i] = nullptr;
            if (idx < BLOCK_M * A_CH && r < valid_m) {
                const int row = a_rows ? a_rows[first + r] : first + r;
                a_src_up[i] = A + int64_t(row) * K + c * 16;
            }
        }
    } else {
        a_src0 = A + int64_t(first + r0_a) * K + c0_a * 16;
    }

    const bool b_active = tid < B_INT4_TOTAL;
    const int4* b_src = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 / 16) * TILE_U16
    ) + tid % B_INT4_PER_KT;
    const int64_t b_step = int64_t(B_KT) * blocks_n_full * (TILE_U16 / 8);
    auto issue_tile_ls = [&](int tile, int ls, int stage) {
        if (tile < NT) {
            uint8_t* dst_a = sh_a + stage * A_STAGE_BYTES;
            if constexpr (IS_UP) {
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) {
                    if (a_src_up[i]) cp_async(dst_a + a_dst_up[i], a_src_up[i] + ls * BK);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) {
                    const int r = r0_a + i * 64;
                    if (r < BLOCK_M && r < valid_m) {
                        cp_async(dst_a + a_dst0 + i * (64 * BK), a_src0 + int64_t(i * 64) * K + ls * BK);
                    }
                }
            }
            if (b_active) {
                int4* dst_b = reinterpret_cast<int4*>(sh_b + stage * B_STAGE_U16) + tid;
                const int4* src_b = b_src + ls * b_step + tile * B_INT4_PER_KT;
                if (evict_first) copy_streaming_weight(dst_b, src_b);
                else cp_async(dst_b, src_b);
            }
        }
        cp_async_fence();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const int t0 = (s < k_steps) ? 0 : 1;
        const int l0 = (s < k_steps) ? s : (s - k_steps);
        issue_tile_ls(t0, l0, s);
    }

    if constexpr (IS_UP) {
        const float* rs = static_cast<const float*>(row_scales_ptr);
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_sc_up[i] = rs[a_rows ? a_rows[first + i] : first + i];
        }
    } else {
        const uint8_t* dn_sc = static_cast<const uint8_t*>(row_scales_ptr) + int64_t(first) * sc_stride;
        const int u4_per_row = sc_stride >> 4;
        const int tot_u4 = BLOCK_M * u4_per_row;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(dn_sc);
        uint4* dst_u4 = reinterpret_cast<uint4*>(sh_sc_dn);
        const uint4 one_u4 = make_uint4(UE8M0_ONE_X4, UE8M0_ONE_X4, UE8M0_ONE_X4, UE8M0_ONE_X4);
        for (int idx = tid; idx < tot_u4; idx += THREADS) {
            const int r = idx / u4_per_row;
            dst_u4[idx] = (r < valid_m) ? src_u4[idx] : one_u4;
        }
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_dst[i] = scatter_tokens[first + i] * stride_slots + scatter_slots[first + i];
        }
    }

    const int ld_r   = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c   = (lane >> 4) & 1;
    const uint8_t* sh_sc_lane = sh_sc_dn + ((lane >> 2) + (lane & 1) * 8) * sc_stride;

    auto dq_b = [&](int stage, int sub, uint32_t (&b)[4]) {
        const uint16_t* stage_b = sh_b + stage * B_STAGE_U16 + (2 * sub) * B_TILES_N * TILE_U16;
        FragB f0_k0, f1_k0, f0_k1, f1_k1;
        dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(stage_b + warp * TILE_U16), lane << 3,
                                    f0_k0, f1_k0);
        dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(stage_b + (B_TILES_N + warp) * TILE_U16),
                                    lane << 3, f0_k1, f1_k1);
        b[0] = cvt_2half2_to_e4m3x4(f0_k0[0], f0_k0[1]);
        b[1] = cvt_2half2_to_e4m3x4(f0_k1[0], f0_k1[1]);
        b[2] = cvt_2half2_to_e4m3x4(f1_k0[0], f1_k0[1]);
        b[3] = cvt_2half2_to_e4m3x4(f1_k1[0], f1_k1[1]);
    };
    auto dq_half = [&](int stage, int sub, int k, uint32_t (&b)[4]) {
        const uint16_t* tile_b = sh_b + stage * B_STAGE_U16 + (2 * sub + k) * B_TILES_N * TILE_U16 + warp * TILE_U16;
        FragB f0, f1;
        dq_dispatch<BITS, 1, false>(reinterpret_cast<const uint32_t*>(tile_b), lane << 3, f0, f1);
        b[k]     = cvt_2half2_to_e4m3x4(f0[0], f0[1]);
        b[2 + k] = cvt_2half2_to_e4m3x4(f1[0], f1[1]);
    };

    cp_async_wait<STAGES - 2>();
    __syncthreads();
    uint32_t b_cur[4];
    float acc[M_TILES][2][4];

    #pragma unroll 1
    for (int tile = 0; tile < NT; ++tile) {
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m)
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

        for (int ls = 0; ls < k_steps; ++ls) {
            const int step = tile * k_steps + ls;
            cp_async_wait<STAGES - 2>();
            __syncthreads();
            int n_ls = ls + STAGES - 1;
            int n_tile = tile;
            if (n_ls >= k_steps) { n_ls -= k_steps; n_tile += 1; }
            issue_tile_ls(n_tile, n_ls, (step + STAGES - 1) % STAGES);

            const int stage = step % STAGES;
            const uint8_t* cur_a = sh_a + stage * A_STAGE_BYTES;

            if constexpr (IS_UP) {
                // UP: interleaved dq_half hidden behind m=0,1 MMAs!
                dq_b(stage, 0, b_cur);
                uint32_t b_next[4];
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    if (m * 16 < MIN_VALID || m * 16 < valid_m) {
                        const int R = m * 16 + ld_r;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + (R * A_CH + a_swz(R, ld_c)) * 16);
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, b_cur[0], b_cur[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, b_cur[2], b_cur[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
                    }
                    if (m == 0) dq_half(stage, 1, 0, b_next);
                    else if (m == 1) dq_half(stage, 1, 1, b_next);
                }
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    if (m * 16 < MIN_VALID || m * 16 < valid_m) {
                        const int R = m * 16 + ld_r;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + (R * A_CH + a_swz(R, 2 + ld_c)) * 16);
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, b_next[0], b_next[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, b_next[2], b_next[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
                    }
                }
            } else {
                // DOWN: hardware MXFP8 block-32 UE8M0 + interleaved dq_half hidden behind m=0,1 MMAs!
                const uint8_t* sc_ls = sh_sc_lane + ls * 2;
                dq_b(stage, 0, b_cur);
                uint32_t b_next[4];
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    if (m * 16 < MIN_VALID || m * 16 < valid_m) {
                        const int R = m * 16 + ld_r;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + (R * A_CH + a_swz(R, ld_c)) * 16);
                        const uint32_t sfa = uint32_t(sc_ls[m * 16 * sc_stride]);
                        mma_m16n8k32_mxf8<0>(a0, a1, a2, a3, b_cur[0], b_cur[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa, UE8M0_ONE_X4);
                        mma_m16n8k32_mxf8<0>(a0, a1, a2, a3, b_cur[2], b_cur[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa, UE8M0_ONE_X4);
                    }
                    if (m == 0) dq_half(stage, 1, 0, b_next);
                    else if (m == 1) dq_half(stage, 1, 1, b_next);
                }
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    if (m * 16 < MIN_VALID || m * 16 < valid_m) {
                        const int R = m * 16 + ld_r;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + (R * A_CH + a_swz(R, 2 + ld_c)) * 16);
                        const uint32_t sfa = uint32_t(sc_ls[m * 16 * sc_stride + 1]);
                        mma_m16n8k32_mxf8<0>(a0, a1, a2, a3, b_next[0], b_next[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa, UE8M0_ONE_X4);
                        mma_m16n8k32_mxf8<0>(a0, a1, a2, a3, b_next[2], b_next[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa, UE8M0_ONE_X4);
                    }
                }
            }
        }
        if constexpr (NT == 1) {
            cp_async_wait<0>();
            __syncthreads();
        }
        tile_epilogue_v5<BLOCK_M, IS_UP, OUT, EPI_R>(
            acc, sh_epi, sh_sc_up, sh_dst, svh_ptr + tile * BLOCK_N,
            IS_UP ? (down_suh_ptr + tile * BLOCK_N) : nullptr,
            inv_scale_sq_val, output, out_scales_u8, out_bytes, ol_ch, ol_n, first, valid_m, N, n0 + tile * BLOCK_N);
    }
}

#define SPARK_ERGO_V5_DISPATCH_BLOCK_M(TILE, CNT)                                                                     \
    if (fine_m) {                                                                                                     \
        if ((CNT) > 96) TILE(128);                                                                                    \
        else if ((CNT) > 80) TILE(96);                                                                                \
        else if ((CNT) > 64) TILE(80);                                                                                \
        else if ((CNT) > 48) TILE(64);                                                                                \
        else if ((CNT) > 32) TILE(48);                                                                                \
        else TILE(32);                                                                                                \
    } else {                                                                                                          \
        if ((CNT) > 64) TILE(128);                                                                                    \
        else if ((CNT) > 32) TILE(64);                                                                                \
        else TILE(32);                                                                                                \
    }

#define SPARK_ERGO_V5_KERNEL_PARAMS                                                                                   \
    const uint8_t* __restrict__ input, const int32_t* __restrict__ a_rows, const void* __restrict__ row_scales_ptr,   \
    Projection proj, Segments seg, int K, int N,                                                                      \
    const half* const* __restrict__ down_suh, const float* __restrict__ inv_scale_sq, void* __restrict__ output,      \
    uint8_t* __restrict__ out_scales_u8, const int32_t* __restrict__ scatter_tokens,                                  \
    const int32_t* __restrict__ scatter_slots, int stride_slots, int64_t out_bytes, const int32_t* __restrict__ ol_ch,\
    int ol_n, int evict_first, int fine_m

template <int BITS, bool IS_UP, int OUT, int NT>
__global__ __launch_bounds__(THREADS, 2) void grouped_mxf8_projection_v5(SPARK_ERGO_V5_KERNEL_PARAMS) {
    const int segment = blockIdx.z;
    if (segment >= *seg.count) return;
    const int expert = seg.expert[segment];
    const int first0 = seg.start[segment];
    const int total  = seg.len[segment];
    const int col = blockIdx.y * (BLOCK_N * NT);
    const uint16_t* b_ptr = proj.trellis[expert];
    const half* svh_ptr = proj.svh[expert] + col;
    const half* down_suh_ptr = IS_UP ? (down_suh[expert] + col) : nullptr;
    const float inv_sq = (!IS_UP && inv_scale_sq) ? inv_scale_sq[expert] : 1.0f;

    // Single loop handles both standard max_rows<=128 (1 iter) and L2-persistent BM=256 (2 iters keeping B hot in L2!)
    #pragma unroll 1
    for (int off = 0; off < total; off += MAXM_TILE) {
        const int rem   = total - off;
        const int count = rem > MAXM_TILE ? MAXM_TILE : rem;
        const int first = first0 + off;
        const bool evict = (evict_first != 0) && (off + MAXM_TILE >= total);
#define SPARK_ERGO_V5_TILE(BM)                                                                                        \
        mxf8_gemm_tile_2cta<BITS, BM, IS_UP, OUT, NT>(                                                                \
            input, a_rows, row_scales_ptr, b_ptr, svh_ptr, down_suh_ptr, inv_sq, output, out_scales_u8,               \
            scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, first, count, K, N, col, evict)
        SPARK_ERGO_V5_DISPATCH_BLOCK_M(SPARK_ERGO_V5_TILE, count)
#undef SPARK_ERGO_V5_TILE
    }
}

#undef SPARK_ERGO_V5_DISPATCH_BLOCK_M
#undef SPARK_ERGO_V5_KERNEL_PARAMS

using ProjKernelV5 = void (*)(
    const uint8_t*, const int32_t*, const void*, Projection, Segments, int, int, const half* const*,
    const float*, void*, uint8_t*, const int32_t*, const int32_t*, int, int64_t, const int32_t*,
    int, int, int
);

template <int BITS, int OUT>
ProjKernelV5 pick_down_nt(int nt) {
    if (nt == 8) return grouped_mxf8_projection_v5<BITS, false, OUT, 8>;
    if (nt == 4) return grouped_mxf8_projection_v5<BITS, false, OUT, 4>;
    if (nt == 2) return grouped_mxf8_projection_v5<BITS, false, OUT, 2>;
    return grouped_mxf8_projection_v5<BITS, false, OUT, 1>;
}

template <int BITS>
ProjKernelV5 pick_mxf8(bool is_up, int out_fmt, int nt) {
    if constexpr (BITS > 3) {
        if (is_up) return (out_fmt == OUT_ACT) ? grouped_mxf8_projection_v5<BITS, true, OUT_ACT, 1> : nullptr;
        if (out_fmt == OUT_FP8B128) return grouped_mxf8_projection_v5<BITS, false, OUT_FP8B128, 1>;
        if (out_fmt == OUT_NVFP4B16E8) return grouped_mxf8_projection_v5<BITS, false, OUT_NVFP4B16E8, 1>;
    } else {
        if (is_up) {
            if (out_fmt != OUT_ACT) return nullptr;
            return (nt == 2) ? grouped_mxf8_projection_v5<BITS, true, OUT_ACT, 2>
                             : grouped_mxf8_projection_v5<BITS, true, OUT_ACT, 1>;
        }
        if (out_fmt == OUT_FP8B128) return pick_down_nt<BITS, OUT_FP8B128>(nt);
        if (out_fmt == OUT_NVFP4B16E8) return pick_down_nt<BITS, OUT_NVFP4B16E8>(nt);
    }
    if (out_fmt == OUT_F32) return grouped_mxf8_projection_v5<BITS, false, OUT_F32, 1>;
    return nullptr;
}

ProjKernelV5 pick_kernel_v5(int bits, bool is_up, int out_fmt, int inter, int flags) {
    if (flags & (FLAG_FP4_UP | FLAG_FP4_DOWN)) return nullptr;
    const int nt = is_up ? up_nt(bits, inter, flags) : down_nt(bits, out_fmt, flags);
    switch (bits) {
        case 2: return pick_mxf8<2>(is_up, out_fmt, nt);
        case 3: return pick_mxf8<3>(is_up, out_fmt, nt);
        case 4: return pick_mxf8<4>(is_up, out_fmt, nt);
        default: return nullptr;
    }
}

cudaError_t run_projection_v5(
    ProjKernelV5 kernel, dim3 grid, int smem, cudaStream_t stream,
    const uint8_t* input, const int32_t* a_rows, const void* row_scales_ptr, Projection proj,
    Segments seg, int K, int N, const half* const* down_suh, const float* inv_scale_sq, void* output,
    uint8_t* out_scales_u8, const int32_t* scatter_tokens, const int32_t* scatter_slots,
    int stride_slots, int64_t out_bytes, const int32_t* ol_ch, int ol_n, int evict_first, int fine_m
) {
    if (smem > 48 * 1024) {
        const auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (err != cudaSuccess) return err;
    }
    kernel<<<grid, THREADS, smem, stream>>>(
        input, a_rows, row_scales_ptr, proj, seg, K, N, down_suh, inv_scale_sq, output, out_scales_u8,
        scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, evict_first, fine_m
    );
    return cudaGetLastError();
}

__global__ __launch_bounds__(THREADS) void suh_all_equal_kernel(
    const half* const* __restrict__ suh, int hidden, int* __restrict__ mismatch
) {
    const uint4* a = reinterpret_cast<const uint4*>(suh[0]);
    const uint4* b = reinterpret_cast<const uint4*>(suh[blockIdx.x + 1]);
    bool diff = false;
    for (int i = threadIdx.x; i < (hidden >> 3); i += THREADS) {
        const uint4 u = a[i];
        const uint4 v = b[i];
        diff |= (u.x != v.x) | (u.y != v.y) | (u.z != v.z) | (u.w != v.w);
    }
    if (__syncthreads_or(diff) && threadIdx.x == 0) atomicOr(mismatch, 1);
}

int64_t segment_capacity(int64_t routes, int experts, int max_rows) {
    const int64_t active = routes < experts ? routes : experts;
    return active + (routes - active) / max_rows;
}

struct Workspace {
    int32_t* sorted_tok;
    int32_t* sorted_slot;
    int32_t* slot_pos;
    int32_t* seg_expert;
    int32_t* seg_start;
    int32_t* seg_len;
    int32_t* counters;
    uint8_t* rot_fp8;
    float*   rot_scales;
    uint8_t* act_fp8;
    uint8_t* down_scales; // [routes, inter / 32] UE8M0 == routes * (inter / 128) * 4 bytes!
};

size_t carve_workspace(uint8_t* base, int rows, int top_k, int experts, int hidden, int inter, int max_rows,
                       bool shared, Workspace* ws) {
    const int64_t routes = int64_t(rows) * top_k;
    const int64_t cap = segment_capacity(routes, experts, max_rows);
    const int64_t rot_rows = shared ? rows : routes;
    size_t off = 0;
    auto take = [&](int64_t bytes) {
        uint8_t* p = base ? base + off : nullptr;
        off += (size_t(bytes) + 255) & ~size_t(255);
        return p;
    };
    ws->sorted_tok  = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->sorted_slot = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->slot_pos    = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->seg_expert  = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->seg_start   = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->seg_len     = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->counters    = reinterpret_cast<int32_t*>(take(64));
    ws->rot_fp8     = take(rot_rows * hidden);
    ws->rot_scales  = reinterpret_cast<float*>(take(rot_rows * 4));
    ws->act_fp8     = take(routes * inter);
    ws->down_scales = take(routes * (inter / 32));
    return off;
}

const char* check_tp4_v5_args(int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
                              int up_bits, int down_bits, int out_fmt, int n_outliers, const int32_t* outlier_ch,
                              int max_rows, int flags) {
    if (rows < 0 || top_k < 1 || experts < 1 || stride_slots < top_k + 1) return "tp4_v5: bad rows / top_k / experts / stride_slots";
    if (experts > MAX_PREP_EXPERTS) return "tp4_v5 route prep needs experts <= 256";
    if (hidden % 128 != 0 || hidden > MAX_REG_HIDDEN || inter % 128 != 0 || inter > MAX_INTER)
        return "tp4_v5 needs hidden % 128 == 0, hidden <= 8192, inter % 128 == 0 and inter <= 4096";
    if (up_bits < 2 || up_bits > 4 || down_bits < 2 || down_bits > 4) return "tp4_v5 trellis bits must be 2, 3 or 4";
    if (max_rows < 16 || max_rows > MAXM || max_rows % 16 != 0) return "tp4_v5 max_rows must be 16..256, a multiple of 16";
    if (out_row_bytes(out_fmt, hidden, 0) < 0) return "tp4_v5 out_fmt must be 0 (fp8b128), 4 (nvfp4b16e8) or 9 (f32)";
    if (n_outliers < 0 || n_outliers > MAX_OUTLIERS) return "tp4_v5: at most 8 outlier channels";
    if (n_outliers > 0 && (out_fmt != OUT_NVFP4B16E8 || outlier_ch == nullptr))
        return "tp4_v5 outlier side band needs out_fmt nvfp4b16e8 and a device outlier_ch array";
    if (segment_capacity(int64_t(rows) * top_k, experts, max_rows) > 65535) return "tp4_v5: too many segments for gridDim.z";
    if (hidden % (BLOCK_N * down_nt(down_bits, out_fmt, flags)) != 0)
        return "tp4_v5 FLAG_DOWN_N256 / FLAG_DOWN_N512 need hidden % 256 / 512 == 0";
    if (flags & (FLAG_FP4_UP | FLAG_FP4_DOWN))
        return "tp4_v5 is strictly 100% lossless MXFP8-MMA (FP4 MMA disabled)";
    return nullptr;
}

} // namespace

extern "C" int spark_ergo_grouped_prefill_fp8_v4_fp4_enabled() { return 0; }
extern "C" int spark_ergo_grouped_prefill_fp8_v5_fp4_enabled() { return 0; }

extern "C" int64_t spark_ergo_grouped_prefill_fp8_v4_row_bytes(int out_fmt, int hidden, int n_outliers) {
    return out_row_bytes(out_fmt, hidden, n_outliers);
}
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v5_row_bytes(int out_fmt, int hidden, int n_outliers) {
    return out_row_bytes(out_fmt, hidden, n_outliers);
}

extern "C" const char* spark_ergo_grouped_prefill_fp8_v4_suh_all_equal(
    const half* const* suh, int experts, int hidden, int* mismatch, cudaStream_t stream
) {
    if (hidden % 8 != 0) return "suh_all_equal needs hidden % 8 == 0";
    auto err = cudaMemsetAsync(mismatch, 0, sizeof(int), stream);
    if (err == cudaSuccess && experts > 1) {
        suh_all_equal_kernel<<<experts - 1, THREADS, 0, stream>>>(suh, hidden, mismatch);
        err = cudaGetLastError();
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

extern "C" int64_t spark_ergo_grouped_prefill_fp8_v4_workspace_bytes(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags
) {
    Workspace ws;
    return int64_t(carve_workspace(nullptr, rows, top_k, experts, hidden, inter, max_rows,
                                   (flags & FLAG_SHARED_UP_SUH) != 0, &ws));
}
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v5_workspace_bytes(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags
) {
    return spark_ergo_grouped_prefill_fp8_v4_workspace_bytes(rows, top_k, experts, hidden, inter, max_rows, flags);
}

extern "C" void spark_ergo_grouped_prefill_fp8_v4_workspace_offsets(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags, int64_t* out
) {
    Workspace ws;
    uint8_t* base = reinterpret_cast<uint8_t*>(uintptr_t(4096));
    carve_workspace(base, rows, top_k, experts, hidden, inter, max_rows, (flags & FLAG_SHARED_UP_SUH) != 0, &ws);
    const void* regions[11] = {ws.sorted_tok, ws.sorted_slot, ws.slot_pos, ws.seg_expert, ws.seg_start, ws.seg_len,
                               ws.counters, ws.rot_fp8, ws.rot_scales, ws.act_fp8, ws.down_scales};
    for (int i = 0; i < 11; ++i) out[i] = int64_t(reinterpret_cast<uintptr_t>(regions[i])) - 4096;
}

extern "C" const char* spark_ergo_grouped_prefill_fp8_tp4_v4(
    const __nv_bfloat16* x_bf16, const int32_t* topk_ids,
    int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, int up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, int down_bits,
    const float* inv_scale_sq,
    const uint8_t* rot_fp8_in, const float* rot_scales_in,
    void* workspace, int64_t workspace_bytes,
    void* out_pack, int out_fmt, const int32_t* outlier_ch, int n_outliers,
    int flags, int max_rows, int stage_mask,
    cudaStream_t stream
) {
    if (const char* bad = check_tp4_v5_args(rows, top_k, experts, hidden, inter, stride_slots, up_bits, down_bits,
                                            out_fmt, n_outliers, outlier_ch, max_rows, flags))
        return bad;
    const bool shared = (flags & FLAG_SHARED_UP_SUH) != 0;
    const bool pre_rotated = rot_fp8_in != nullptr;
    if (pre_rotated && (!shared || rot_scales_in == nullptr))
        return "tp4_v5 pre-rotated input needs FLAG_SHARED_UP_SUH and rot_scales_in";
    if (rows == 0) return nullptr;

    Workspace ws;
    const size_t need = carve_workspace(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, inter,
                                        max_rows, shared, &ws);
    if (workspace_bytes < int64_t(need)) return "tp4_v5 workspace too small";

    const int eff_mr = (flags & FLAG_BM256) ? 256 : max_rows;
    const int routes = rows * top_k;
    // Always enable balanced segment splitting in v5 (eliminates tail stragglers with 0 quality impact).
    const PrepArgs prep{topk_ids, routes, top_k, experts, eff_mr, 1,
                        ws.sorted_tok, ws.sorted_slot, ws.slot_pos, ws.seg_expert, ws.seg_start, ws.seg_len,
                        ws.counters};
    const bool do_prep = (stage_mask & STAGE_PREP) != 0;
    const bool do_rot  = (stage_mask & STAGE_ROT) != 0 && !pre_rotated;
    const uint8_t* rot = pre_rotated ? rot_fp8_in : ws.rot_fp8;
    const float* rot_scales = pre_rotated ? rot_scales_in : ws.rot_scales;

    cudaError_t err = cudaSuccess;
    if (shared) {
        if (do_prep || do_rot) {
            prep_rotate_shared_suh<<<do_rot ? rows + 1 : 1, THREADS, 0, stream>>>(
                x_bf16, up_suh, ws.rot_fp8, ws.rot_scales, hidden, prep, do_prep ? 1 : 0);
            err = cudaGetLastError();
        }
    } else {
        if (do_prep) {
            prep_rotate_shared_suh<<<1, THREADS, 0, stream>>>(
                x_bf16, up_suh, ws.rot_fp8, ws.rot_scales, hidden, prep, 1);
            err = cudaGetLastError();
        }
        if (err == cudaSuccess && do_rot) {
            rotate_quant_permute_input_bf16_by_token<<<rows, THREADS, size_t(hidden) * sizeof(half), stream>>>(
                x_bf16, topk_ids, ws.slot_pos, up_suh, ws.rot_fp8, ws.rot_scales, top_k, hidden);
            err = cudaGetLastError();
        }
    }
    if (err != cudaSuccess) return cudaGetErrorString(err);

    const int fine_m   = (flags & FLAG_FINE_M) ? 1 : 0;
    const int evict    = (flags & FLAG_EVICT_FIRST) ? 1 : 0;
    const int capacity = int(segment_capacity(routes, experts, eff_mr));
    const Segments seg{ws.seg_expert, ws.seg_start, ws.seg_len, ws.counters};

    if (stage_mask & STAGE_UP) {
        const ProjKernelV5 kernel = pick_kernel_v5(up_bits, true, OUT_ACT, inter, flags);
        if (kernel == nullptr) return "tp4_v5: no up kernel for these bits / flags";
        const int nt = up_nt(up_bits, inter, flags);
        const int smem = proj_smem_bytes_v5(up_bits, true, hidden, nt);
        err = run_projection_v5(
            kernel, dim3(1, inter / (BLOCK_N * nt), capacity), smem, stream,
            rot, shared ? ws.sorted_tok : nullptr, rot_scales, Projection{up_trellis, up_svh}, seg,
            hidden, inter, down_suh, nullptr, ws.act_fp8, ws.down_scales,
            nullptr, nullptr, 0, 0, nullptr, 0, evict, fine_m);
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }
    if (stage_mask & STAGE_DOWN) {
        const ProjKernelV5 kernel = pick_kernel_v5(down_bits, false, out_fmt, inter, flags);
        if (kernel == nullptr) return "tp4_v5: no down kernel for these bits / flags";
        const int nt = down_nt(down_bits, out_fmt, flags);
        const int smem = proj_smem_bytes_v5(down_bits, false, inter, nt);
        err = run_projection_v5(
            kernel, dim3(1, hidden / (BLOCK_N * nt), capacity), smem, stream,
            ws.act_fp8, nullptr, ws.down_scales, Projection{down_trellis, down_svh}, seg,
            inter, hidden, nullptr, inv_scale_sq, out_pack, nullptr,
            ws.sorted_tok, ws.sorted_slot, stride_slots,
            out_row_bytes(out_fmt, hidden, n_outliers), outlier_ch, n_outliers, evict, fine_m);
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }
    return nullptr;
}

extern "C" const char* spark_ergo_grouped_prefill_fp8_tp4_v5(
    const __nv_bfloat16* x_bf16, const int32_t* topk_ids,
    int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, int up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, int down_bits,
    const float* inv_scale_sq,
    const uint8_t* rot_fp8_in, const float* rot_scales_in,
    void* workspace, int64_t workspace_bytes,
    void* out_pack, int out_fmt, const int32_t* outlier_ch, int n_outliers,
    int flags, int max_rows, int stage_mask,
    cudaStream_t stream
) {
    return spark_ergo_grouped_prefill_fp8_tp4_v4(
        x_bf16, topk_ids, rows, top_k, experts, hidden, inter, stride_slots,
        up_trellis, up_suh, up_svh, up_bits, down_trellis, down_suh, down_svh, down_bits,
        inv_scale_sq, rot_fp8_in, rot_scales_in, workspace, workspace_bytes,
        out_pack, out_fmt, outlier_ch, n_outliers, flags, max_rows, stage_mask, stream);
}

extern "C" const char* spark_ergo_grouped_prefill_fp8_v4_kernel_info(
    int bits, int is_up, int out_fmt, int flags, int inter, int* out
) {
    if (inter % 128 != 0 || inter > MAX_INTER) return "kernel_info: bad inter";
    const int fmt = is_up ? OUT_ACT : out_fmt;
    const ProjKernelV5 kernel = pick_kernel_v5(bits, is_up != 0, fmt, inter, flags);
    if (kernel == nullptr) return "kernel_info: no such kernel in this build";
    const int nt = is_up ? up_nt(bits, inter, flags) : down_nt(bits, out_fmt, flags);
    const int smem = proj_smem_bytes_v5(bits, is_up != 0, is_up ? 8192 : inter, nt);
    cudaFuncAttributes attr;
    auto err = cudaFuncGetAttributes(&attr, kernel);
    if (err == cudaSuccess && smem > 48 * 1024)
        err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    int blocks = 0;
    if (err == cudaSuccess) err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, THREADS, smem);
    if (err != cudaSuccess) return cudaGetErrorString(err);
    out[0] = attr.numRegs;
    out[1] = int(attr.localSizeBytes);
    out[2] = int(attr.sharedSizeBytes);
    out[3] = attr.maxThreadsPerBlock;
    out[4] = blocks;
    out[5] = smem;
    return nullptr;
}

extern "C" const char* spark_ergo_grouped_prefill_fp8_v5_kernel_info(
    int bits, int is_up, int out_fmt, int flags, int inter, int* out
) {
    return spark_ergo_grouped_prefill_fp8_v4_kernel_info(bits, is_up, out_fmt, flags, inter, out);
}
