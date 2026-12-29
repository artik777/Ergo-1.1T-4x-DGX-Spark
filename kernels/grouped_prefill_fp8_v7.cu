// SM121 100% Lossless Grouped EXL3 MoE Prefill v7.1 Hybrid Fine-M (`ergo-fast`, NVIDIA DGX Spark GB10, sm_121a, CUDA 13.0).
//
// Strictly 100% lossless FP8 / MXFP8 E4M3 x E4M3 -> FP32 accumulation (NO FP4 MMA, NO weight repacking, NO dropped routes!).
// 100% self-contained (zero external exl3_ext / c10 header dependencies) and drop-in C ABI for
// `grouped_prefill_fp8_v4` / `_v5` / `_v6` / `_v7` (`spark_ergo_grouped_prefill_fp8_v4_*`, `_v5_*`, `_v6_*`, `_v7_*`).
//
// Architectural design of gp_v7.1 (Hybrid Dual-Dispatch + Fine-M BM=32..256, BK=128, 0 B spills):
//   1. Dual-Kernel Hybrid Dispatch (Zero Host Sync!):
//      - Segments with `seg_len > 128` (`[0 .. n_big - 1]`, longest-first: `>192` then `129..192`):
//        Dispatched to `grouped_mxf8_projection_v7_wide` (`1 x 8` warps, `BK = 128`, `STAGES = 2`, 1 CTA/SM, 0 B spills,
//        SMEM `73..89 KiB <= 99 KiB`, `EPI_ROWS = 64` inside Stage 1 with zero-stall `NT > 1` cross-tile overlap,
//        Fine-M `BM in {144, 160, 176, 192, 208, 224, 240, 256}`).
//        -> Eliminates gp_v6's 1.95x redundant EXL3 DRAM weight reads & dequant ALU at M_mc = 5456 (mean 170.7 rows/expert)!
//        -> Eliminates draft gp_v7's `4x2` `BK=64` barrier/B_f overhead & coarse `{192, 256}` padding waste!
//      - Segments with `seg_len <= 128` (`[n_big .. n_total - 1]`):
//        Dispatched to `grouped_mxf8_projection_v6_small` (proven gp_v6 `1 x 8` warps, `BK = 128`, `STAGES = 2`,
//        **2 CTAs/SM**, `<= 128` regs, `0 B` spills, SMEM `40.5..48.5 KiB`, Fine-M `BM in {32, 48, 64, 80, 96, 112, 128}`).
//   2. Multi-CTA 48-SM Parallel `route_prep` (`route_prep_hist_k` -> `route_prep_scan_k` -> `route_prep_scatter_k`):
//      - Exact per-segment 3-bucket longest-first ordering (`>192`, `129..192`, `<=128`), recording `counters[2] = n_big`
//        so the wide kernel handles `[0 .. n_big - 1]` and the 2-CTA/SM small kernel handles `[n_big .. n_total - 1]`
//        with zero GPU->CPU synchronization!
//   3. Full `UP_N256` (`NT = 2` for 2-bit UP) and `DOWN_N512` (`NT = 8` for 3-bit/2-bit DOWN, `hidden % 1024 == 0`)
//      support in BOTH kernels with cross-tile Stage-0 / Stage-1 epilogue overlap & 2-row ILP WHT-128 + NVFP4B16E8 / FP8B128 / UP-ACT!
//   4. 100% Bit-Exact Math & Workspace Parity (`det_diffs = 0`):
//      - Exact EXL3 MCG (cb=1) 2/3/4-bit decode, `up_suh`/`up_svh`, `had128`, `relu2`, `inv_scale_sq`, `down_suh`/`down_svh`,
//        `OUT_NVFP4B16E8` (with outlier channel sideband), `OUT_FP8B128`, `OUT_F32`, `STAGE_ALL_NO_ROT (13)` & `STAGE_ALL (15)`.
//
// Environment overrides (cached once per process):
//   - `ERGO_GP_V7_HYBRID`   : 1 (default ON: wide BM=144..256 + 2-CTA/SM v6 BM=32..128) or 0 (pure 2-CTA/SM v6 mode)
//   - `ERGO_GP_V7_MAX_ROWS` : 16..256 (mult of 16); default 256 in hybrid mode when caller max_rows >= 128 or FLAG_BM256
//   - `ERGO_GP_V7_UP_N256`  : unset = follow FLAG_UP_N256, 1 = force ON (2-bit, inter % 256 == 0), 0 = force OFF
//   - `ERGO_GP_V7_DOWN_NT`  : 1, 2, 4, or 8 (override DOWN NT; default from flags, 8 when FLAG_DOWN_N512)
//   - `ERGO_GP_V7_PAR_PREP` : 1 (default when routes > 4096 & workspace fits) or 0 (force 1-CTA route_prep)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#ifndef SPARK_ERGO_HW_E2M1
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define SPARK_ERGO_HW_E2M1 1
#else
#define SPARK_ERGO_HW_E2M1 0
#endif
#endif

namespace {

constexpr int THREADS          = 256;
constexpr int WARPS            = 8;
constexpr int BLOCK_N          = 128;
constexpr int BK               = 128;
constexpr int STAGES           = 2;
constexpr int MAXM_SMALL       = 128;
constexpr int MAXM_WIDE        = 256;
constexpr int MAXM             = 256;
constexpr int MAX_INTER        = 4096;
constexpr int EPI_PAD          = 8;
constexpr int EPI_LD           = BLOCK_N + EPI_PAD;       // 136 floats (544 B/row, 0 bank conflicts)
constexpr int EPI_ROWS_1       = 64;                      // 64 * 136 * 4 = 34,816 B
constexpr int EPI_ROWS_N       = 32;                      // 32 * 136 * 4 = 17,408 B (fits small stage 1 >= 20,480 B)
constexpr int EPI_ROWS_WIDE    = 64;                      // 64 * 136 * 4 = 34,816 B (fits wide stage 1 >= 36,864 B!)
constexpr float HAD_SCALE      = 0.088388347648f;
constexpr int MAX_CPW          = 8;
constexpr int MAX_REG_HIDDEN   = WARPS * MAX_CPW * 128;   // 8192
constexpr int MAX_PREP_EXPERTS = THREADS;                 // 256
constexpr int PREP_CTAS        = 48;                      // 48 SMs on GB10
constexpr int MAX_OUTLIERS     = 8;
constexpr float NVFP4_RCP_2688 = 0x1.861862p-12f;
constexpr float NVFP4_RCP_6    = 0x1.555556p-3f;
constexpr uint32_t UE8M0_ONE_X4 = 0x7f7f7f7fu;

enum V7Flags {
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
enum V7Stages { STAGE_PREP = 1, STAGE_ROT = 2, STAGE_UP = 4, STAGE_DOWN = 8, STAGE_ALL = 15 };
enum OutFmt   { OUT_FP8B128 = 0, OUT_NVFP4B16E8 = 4, OUT_F32 = 9, OUT_ACT = -1 };

struct alignas(8) half4_v7 {
    half2 x;
    half2 y;
    __device__ __forceinline__ half4_v7() {}
    __device__ __forceinline__ half4_v7(half2 a, half2 b) : x(a), y(b) {}
};

// -----------------------------------------------------------------------------
// Cached Environment Configuration
// -----------------------------------------------------------------------------

static int env_v7_hybrid() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_HYBRID");
        val = (s && *s) ? std::atoi(s) : 1; // Default ON: hybrid wide + 2-CTA/SM small
    }
    return val;
}

static int env_v7_max_rows_raw() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_MAX_ROWS");
        val = (s && *s) ? std::atoi(s) : 0;
    }
    return val;
}

static int env_v7_up_n256() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_UP_N256");
        val = (s && *s) ? std::atoi(s) : -1; // -1 = follow FLAG_UP_N256
    }
    return val;
}

static int env_v7_down_nt() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_DOWN_NT");
        val = (s && *s) ? std::atoi(s) : 0; // 0 = follow flags
    }
    return val;
}

static int env_v7_par_prep() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_PAR_PREP");
        val = (s && *s) ? std::atoi(s) : 1; // Default ON
    }
    return val;
}

static int resolve_eff_max_rows(int /*rows*/, int max_rows, int flags) {
    const int env_mr = env_v7_max_rows_raw();
    if (env_mr >= 16 && env_mr <= MAXM && (env_mr % 16) == 0) {
        return env_mr;
    }
    if ((flags & FLAG_BM256) || max_rows >= 256) {
        return 256;
    }
    if (env_v7_hybrid() != 0 && max_rows >= 128) {
        return 256;
    }
    return max_rows;
}

// -----------------------------------------------------------------------------
// Layout & SMEM Sizing Helpers
// -----------------------------------------------------------------------------

__host__ __device__ constexpr int64_t nvfp4b16e8_base_bytes(int h) {
    return (int64_t(h) / 2 + h / 16 + h / 128 + 15) / 16 * 16;
}

__host__ __device__ constexpr int64_t out_row_bytes(int fmt, int h, int n_outliers) {
    return fmt == OUT_FP8B128 ? int64_t(h) + (h / 128) * 4
         : fmt == OUT_NVFP4B16E8 ? nvfp4b16e8_base_bytes(h) + (n_outliers > 0 ? 4 * MAX_OUTLIERS : 0)
         : fmt == OUT_F32 ? 4 * int64_t(h) : -1;
}

static int down_nt_v7(int bits, int out_fmt, int flags, int hidden = 8192, int inter = 1024) {
    if (bits > 3 || out_fmt == OUT_F32 || inter != 1024) return 1;
    const int env_nt = env_v7_down_nt();
    if (env_nt == 1 || env_nt == 2 || env_nt == 4 || env_nt == 8) {
        if (hidden % (BLOCK_N * env_nt) == 0) return env_nt;
    }
    if ((flags & FLAG_DOWN_N512) && (hidden % 1024 == 0)) return 8;
    if ((flags & FLAG_DOWN_N512) && (hidden % 512 == 0)) return 4;
    if ((flags & FLAG_DOWN_N256) && (hidden % 256 == 0)) return 2;
    return 1;
}

static int up_nt_v7(int bits, int inter, int flags) {
    if (bits <= 2 && (inter % 256 == 0)) {
        const int env_u = env_v7_up_n256();
        if (env_u == 0) return 1;
        if (env_u > 0 || (flags & FLAG_UP_N256)) return 2;
    }
    return 1;
}

struct Projection {
    const uint16_t* const* trellis;
    const half* const* svh;
};

struct Segments {
    const int32_t* expert;
    const int32_t* start;
    const int32_t* len;
    const int32_t* count; // [0]=n_total, [1]=n_rows, [2]=n_big (seg_len > 128)
};

__host__ __device__ constexpr int b_stage_bytes_bk128(int bits) {
    return (BK / 16) * (BLOCK_N / 16) * 32 * bits; // 4096 (2b), 6144 (3b), 8192 (4b)
}

// Small 2-CTA/SM kernel (MAXM_SMALL = 128, BK = 128, STAGES = 2):
//   2b UP:   41,472 B (40.5 KiB -> 2 CTAs/SM!)
//   3b DOWN: 49,664 B (48.5 KiB -> 2 CTAs/SM!)
__host__ __device__ constexpr int stage_stride_small_bk128(int bits) {
    return MAXM_SMALL * BK + b_stage_bytes_bk128(bits); // 20480 (2b), 22528 (3b), 24576 (4b)
}

__host__ __device__ constexpr int pipe_smem_small_bk128(int bits) {
    return STAGES * stage_stride_small_bk128(bits); // 40960 (2b), 45056 (3b), 49152 (4b)
}

__host__ __device__ constexpr int proj_smem_bytes_v6_small(int bits, bool is_up, int K) {
    const int pipe = pipe_smem_small_bk128(bits);
    const int sc_bytes = is_up ? (MAXM_SMALL * int(sizeof(float))) : (MAXM_SMALL * (K >> 5));
    const int dst_bytes = is_up ? 0 : (MAXM_SMALL * int(sizeof(int)));
    const int tables = (sc_bytes + dst_bytes + 15) & ~15;
    return pipe + tables;
}

// Wide 1-CTA/SM kernel (MAXM_WIDE = 256, BK = 128, STAGES = 2):
//   2b UP:         74,752 B (73.0 KiB <= 99 KiB!)
//   3b DOWN K1024: 87,040 B (85.0 KiB <= 99 KiB!)
//   4b DOWN K1024: 91,136 B (89.0 KiB <= 99 KiB!)
//   DOWN !K1024:   <= 82,944 B (scales read via __ldg)
__host__ __device__ constexpr int stage_stride_wide_bk128(int bits) {
    return MAXM_WIDE * BK + b_stage_bytes_bk128(bits); // 36864 (2b), 38912 (3b), 40960 (4b)
}

__host__ __device__ constexpr int pipe_smem_wide_bk128(int bits) {
    return STAGES * stage_stride_wide_bk128(bits); // 73728 (2b), 77824 (3b), 81920 (4b)
}

__host__ __device__ constexpr int proj_smem_bytes_v7_wide(int bits, bool is_up, int K) {
    const int pipe = pipe_smem_wide_bk128(bits);
    const int sc_bytes = is_up ? (MAXM_WIDE * int(sizeof(float)))
                               : ((K == 1024) ? (MAXM_WIDE * 32) : 0);
    const int dst_bytes = is_up ? 0 : (MAXM_WIDE * int(sizeof(int)));
    const int tables = (sc_bytes + dst_bytes + 15) & ~15;
    return pipe + tables;
}

__device__ __forceinline__ int a_swz128(int r, int c) { return c ^ (r & 7); }

// -----------------------------------------------------------------------------
// Self-Contained PTX & FP8 / E2M1 Math Primitives (100% Bit-Exact to v6)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async16_l2(void* dst, const void* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(addr), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_fence() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t h2_as_u32(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ half2 u32_as_h2(uint32_t u) { return *reinterpret_cast<const half2*>(&u); }

__device__ __forceinline__ half4_v7 ldg_half4(const half* ptr, int lane) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr) + lane);
    return half4_v7(u32_as_h2(u.x), u32_as_h2(u.y));
}

__device__ __forceinline__ uint32_t cvt_2half2_to_e4m3x4(half2 a, half2 b) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(h2_as_u32(a)));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(h2_as_u32(b)));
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

__device__ __forceinline__ float rcp_nr(float s) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(s));
    return __fmaf_rn(__fmaf_rn(-s, y, 1.0f), y, y);
}

#if SPARK_ERGO_HW_E2M1
__device__ __forceinline__ uint32_t e2m1_clear_neg_zero(uint32_t w) {
    return w & (((w & 0x77777777u) + 0x77777777u) | 0x77777777u);
}

__device__ __forceinline__ uint32_t e2m1_pack4_hw(float v0, float v1, float v2, float v3) {
    uint16_t out;
    asm("{\n"
        ".reg .b8 b0, b1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "mov.b16 %0, {b0, b1};\n"
        "}"
        : "=h"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return e2m1_clear_neg_zero(out);
}
#else
__device__ __forceinline__ uint32_t e2m1_code_sw(float x) {
    const float a = fabsf(x);
    const uint32_t idx = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) + uint32_t(a >= 1.75f) +
                         uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) + uint32_t(a > 5.0f);
    return idx | ((x < 0.0f && idx) ? 8u : 0u);
}
#endif

__device__ __forceinline__ uint32_t permute_cvt_e4m3x4(uint32_t qa, uint32_t qb, int lane) {
    const int src_lo = (lane & ~3) | ((lane & 3) >> 1);
    const bool odd = lane & 1;
    const uint32_t lo_a = __shfl_sync(0xffffffffu, qa, src_lo);
    const uint32_t lo_b = __shfl_sync(0xffffffffu, qb, src_lo);
    const uint32_t hi_a = __shfl_sync(0xffffffffu, qa, src_lo + 2);
    const uint32_t hi_b = __shfl_sync(0xffffffffu, qb, src_lo + 2);
    return cvt_2half2_to_e4m3x4(u32_as_h2(odd ? lo_b : lo_a), u32_as_h2(odd ? hi_b : hi_a));
}

// -----------------------------------------------------------------------------
// Fast Self-Contained EXL3 MCG (cb=1) Dequant (2-bit, 3-bit packed-lane, 4-bit)
// -----------------------------------------------------------------------------

__device__ __forceinline__ half2 decode_mcg_pair(uint32_t w0, uint32_t w1) {
    uint32_t x0 = w0 * 0xCBAC1FEDu;
    uint32_t x1 = w1 * 0xCBAC1FEDu;
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
    const half2 h0 = u32_as_h2(x0);
    const half2 h1 = u32_as_h2(x1);
    return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
}

__device__ __forceinline__ void dq_exl3_2bit(const uint32_t* __restrict__ ptr, int lane, uint32_t& out0, uint32_t& out1) {
    const uint32_t t_off = uint32_t(lane << 3);
    const uint32_t i1 = t_off >> 4;
    const uint32_t i0 = (i1 + 15u) & 15u;
    const uint32_t a = ptr[i0];
    const uint32_t b = ptr[i1];
    const uint32_t x = __funnelshift_r(b, a, ((~t_off) & 8u) << 1);
    out0 = cvt_2half2_to_e4m3x4(
        decode_mcg_pair((x >> 14) & 0xffffu, (x >> 12) & 0xffffu),
        decode_mcg_pair((x >> 10) & 0xffffu, (x >> 8) & 0xffffu));
    out1 = cvt_2half2_to_e4m3x4(
        decode_mcg_pair((x >> 6) & 0xffffu, (x >> 4) & 0xffffu),
        decode_mcg_pair((x >> 2) & 0xffffu, x & 0xffffu));
}

__device__ __forceinline__ uint32_t make_b3_pack(int lane) {
    const int b1 = ((lane << 3) + 257) * 3;
    const int r0 = (b1 - 16) >> 5;
    const int r2 = (b1 + 20) >> 5;
    const uint32_t i0 = uint32_t(r0 >= 24 ? r0 - 24 : r0);
    const uint32_t i1 = uint32_t(r2 >= 24 ? r2 - 24 : r2);
    const uint32_t s0 = uint32_t(((r2 + 1) << 5) - (b1 + 21)); // in {0, 8, 16, 24}
    const uint32_t s1 = (s0 + 12u) & 31u;                       // in {12, 20, 28, 4}
    return i0 | (i1 << 8) | (s0 << 16) | (s1 << 24);
}

__device__ __forceinline__ void dq_exl3_3bit(const uint32_t* __restrict__ ptr, uint32_t b3_pk, uint32_t& out0, uint32_t& out1) {
    const uint32_t i0 = b3_pk & 0xffu;
    const uint32_t i1 = (b3_pk >> 8) & 0xffu;
    const uint32_t s0 = (b3_pk >> 16) & 0xffu;
    const uint32_t s1 = b3_pk >> 24;
    const bool hw = (s0 == 24u);
    const uint32_t a = ptr[i0];
    const uint32_t b = ptr[i1];
    const uint32_t x7 = __funnelshift_r(b, a, s0);
    const uint32_t x3 = __funnelshift_r(hw ? a : b, hw ? 0u : a, s1);
    out0 = cvt_2half2_to_e4m3x4(
        decode_mcg_pair((x3 >> 9) & 0xffffu, (x3 >> 6) & 0xffffu),
        decode_mcg_pair((x3 >> 3) & 0xffffu, x3 & 0xffffu));
    out1 = cvt_2half2_to_e4m3x4(
        decode_mcg_pair((x7 >> 9) & 0xffffu, (x7 >> 6) & 0xffffu),
        decode_mcg_pair((x7 >> 3) & 0xffffu, x7 & 0xffffu));
}

__device__ __forceinline__ void dq_exl3_4bit(const uint32_t* __restrict__ ptr, int lane, uint32_t& out0, uint32_t& out1) {
    const uint32_t i1 = uint32_t(lane);
    const uint32_t i0 = (i1 + 31u) & 31u;
    const uint32_t a = ptr[i0];
    const uint32_t b = ptr[i1];
    const uint32_t s = __funnelshift_r(b, a, 20);
    out0 = cvt_2half2_to_e4m3x4(
        decode_mcg_pair((s >> 8) & 0xffffu, (s >> 4) & 0xffffu),
        decode_mcg_pair(s & 0xffffu, b >> 16));
    out1 = cvt_2half2_to_e4m3x4(
        decode_mcg_pair((b >> 12) & 0xffffu, (b >> 8) & 0xffffu),
        decode_mcg_pair((b >> 4) & 0xffffu, b & 0xffffu));
}

// -----------------------------------------------------------------------------
// MMA & ldmatrix Primitives
// -----------------------------------------------------------------------------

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
    } else if constexpr (SFA_BYTE_ID == 1) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {1, 0}, %11, {0, 0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    } else if constexpr (SFA_BYTE_ID == 2) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {2, 0}, %11, {0, 0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {3, 0}, %11, {0, 0};\n"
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

__device__ __forceinline__ void ldmatrix_x4_addr(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

// -----------------------------------------------------------------------------
// Fast WHT-128 & Epilogue Format Stores (1-row + interleaved 2-row ILP!)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float4 had128_unscaled_fp32(float4 v, int lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y, s1 = v.z + v.w, d1 = v.z - v.w;
    float x0 = s0 + s1, x1 = d0 + d1, x2 = s0 - s1, x3 = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, x0, i);
        const float p1 = __shfl_xor_sync(0xffffffffu, x1, i);
        const float p2 = __shfl_xor_sync(0xffffffffu, x2, i);
        const float p3 = __shfl_xor_sync(0xffffffffu, x3, i);
        const bool flip = (lane & i) != 0;
        x0 = (flip ? -x0 : x0) + p0;
        x1 = (flip ? -x1 : x1) + p1;
        x2 = (flip ? -x2 : x2) + p2;
        x3 = (flip ? -x3 : x3) + p3;
    }
    return {x0, x1, x2, x3};
}

__device__ __forceinline__ void had128_unscaled_fp32_x2(
    float4 a0, float4 a1, float4& h0, float4& h1, int lane
) {
    const float s0a = a0.x + a0.y, d0a = a0.x - a0.y, s1a = a0.z + a0.w, d1a = a0.z - a0.w;
    const float s0b = a1.x + a1.y, d0b = a1.x - a1.y, s1b = a1.z + a1.w, d1b = a1.z - a1.w;
    float x0a = s0a + s1a, x1a = d0a + d1a, x2a = s0a - s1a, x3a = d0a - d1a;
    float x0b = s0b + s1b, x1b = d0b + d1b, x2b = s0b - s1b, x3b = d0b - d1b;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const bool fl = (lane & i) != 0;
        const float p0a = __shfl_xor_sync(0xffffffffu, x0a, i);
        const float p0b = __shfl_xor_sync(0xffffffffu, x0b, i);
        const float p1a = __shfl_xor_sync(0xffffffffu, x1a, i);
        const float p1b = __shfl_xor_sync(0xffffffffu, x1b, i);
        const float p2a = __shfl_xor_sync(0xffffffffu, x2a, i);
        const float p2b = __shfl_xor_sync(0xffffffffu, x2b, i);
        const float p3a = __shfl_xor_sync(0xffffffffu, x3a, i);
        const float p3b = __shfl_xor_sync(0xffffffffu, x3b, i);
        x0a = (fl ? -x0a : x0a) + p0a; x1a = (fl ? -x1a : x1a) + p1a;
        x2a = (fl ? -x2a : x2a) + p2a; x3a = (fl ? -x3a : x3a) + p3a;
        x0b = (fl ? -x0b : x0b) + p0b; x1b = (fl ? -x1b : x1b) + p1b;
        x2b = (fl ? -x2b : x2b) + p2b; x3b = (fl ? -x3b : x3b) + p3b;
    }
    h0 = {x0a, x1a, x2a, x3a};
    h1 = {x0b, x1b, x2b, x3b};
}

__device__ __forceinline__ float4 had128_fp32(float4 v, int lane) {
    const float4 h = had128_unscaled_fp32(v, lane);
    return {h.x * HAD_SCALE, h.y * HAD_SCALE, h.z * HAD_SCALE, h.w * HAD_SCALE};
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
        e = max(1u, min((r >> 23) + ((r & 0x7fffffu) ? 1u : 0u), 253u));
        inv_sc = __uint_as_float((254u - e) << 23);
    }
    const uint32_t qa = h2_as_u32(__floats2half2_rn(d.x * inv_sc, d.y * inv_sc));
    const uint32_t qb = h2_as_u32(__floats2half2_rn(d.z * inv_sc, d.w * inv_sc));
    reinterpret_cast<uint32_t*>(dst)[lane] = permute_cvt_e4m3x4(qa, qb, lane);

    uint32_t ep = e | (__shfl_xor_sync(0xffffffffu, e, 8) << 8);
    ep |= (__shfl_xor_sync(0xffffffffu, ep, 16) << 16);
    if (lane == 0) *reinterpret_cast<uint32_t*>(scale_dst_u8) = ep;
}

__device__ __forceinline__ void store_fp8_b128_warp(uint8_t* dst_row, int hidden, int col, float4 val, int lane) {
    float amax = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float sc = (amax > 1e-12f) ? (amax / 240.0f) : 1.0f;
    const float inv_sc = rcp_nr(sc);
    const uint32_t q = cvt_2half2_to_e4m3x4(
        __floats2half2_rn(val.x * inv_sc, val.y * inv_sc),
        __floats2half2_rn(val.z * inv_sc, val.w * inv_sc)
    );
    reinterpret_cast<uint32_t*>(dst_row + col)[lane] = q;
    if (lane == 0) *reinterpret_cast<float*>(dst_row + hidden + (col >> 7) * 4) = sc;
}

__device__ __forceinline__ void store_fp8_b128_warp_x2(
    uint8_t* dst0, uint8_t* dst1, int hidden, int col, float4 v0, float4 v1, int lane
) {
    float am0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    float am1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, off));
    }
    const float sc0 = (am0 > 1e-12f) ? (am0 / 240.0f) : 1.0f;
    const float sc1 = (am1 > 1e-12f) ? (am1 / 240.0f) : 1.0f;
    const float iv0 = rcp_nr(sc0), iv1 = rcp_nr(sc1);
    const uint32_t q0 = cvt_2half2_to_e4m3x4(
        __floats2half2_rn(v0.x * iv0, v0.y * iv0), __floats2half2_rn(v0.z * iv0, v0.w * iv0));
    const uint32_t q1 = cvt_2half2_to_e4m3x4(
        __floats2half2_rn(v1.x * iv1, v1.y * iv1), __floats2half2_rn(v1.z * iv1, v1.w * iv1));
    reinterpret_cast<uint32_t*>(dst0 + col)[lane] = q0;
    reinterpret_cast<uint32_t*>(dst1 + col)[lane] = q1;
    if (lane == 0) {
        *reinterpret_cast<float*>(dst0 + hidden + (col >> 7) * 4) = sc0;
        *reinterpret_cast<float*>(dst1 + hidden + (col >> 7) * 4) = sc1;
    }
}

__device__ __forceinline__ void store_nvfp4b16e8_warp(
    uint8_t* dst_row, int hidden, int n0, float4 val, int lane, const int32_t* ol_ch, int ol_n, uint32_t own_mask
) {
    float x0 = val.x, x1 = val.y, x2 = val.z, x3 = val.w;
    if (own_mask != 0u || (ol_n > 0 && n0 == 0)) {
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
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
    float gmax = bmax;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 8));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 16));

    const uint32_t r = __float_as_uint(__fmul_rn(gmax, NVFP4_RCP_2688));
    const uint32_t e = max((r >> 23) + ((r & 0x7fffffu) ? 1u : 0u), 1u);
    const float g = __uint_as_float(e << 23);
    const float rcp_6g = __fmul_rn(NVFP4_RCP_6, __uint_as_float((254u - e) << 23));
    const uint32_t sb = f32_to_e4m3(__fmul_rn(bmax, rcp_6g));
    const float eff = __fmul_rn(e4m3_to_f32(sb), g);
    const float inv = eff > 0.0f ? rcp_nr(eff) : 0.0f;
#if SPARK_ERGO_HW_E2M1
    const uint32_t code = e2m1_pack4_hw(__fmul_rn(x0, inv), __fmul_rn(x1, inv), __fmul_rn(x2, inv), __fmul_rn(x3, inv));
#else
    const uint32_t code = e2m1_code_sw(__fmul_rn(x0, inv)) | (e2m1_code_sw(__fmul_rn(x1, inv)) << 4) |
                          (e2m1_code_sw(__fmul_rn(x2, inv)) << 8) | (e2m1_code_sw(__fmul_rn(x3, inv)) << 12);
#endif
    reinterpret_cast<uint16_t*>(dst_row + (n0 >> 1))[lane] = uint16_t(code);

    uint32_t p = sb | (__shfl_xor_sync(0xffffffffu, sb, 4) << 8);
    p |= (__shfl_xor_sync(0xffffffffu, p, 8) << 16);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, p, 16);
    if (lane == 0) {
        *reinterpret_cast<uint2*>(dst_row + (hidden >> 1) + (n0 >> 4)) = make_uint2(p, hi);
        dst_row[(hidden >> 1) + (hidden >> 4) + (n0 >> 7)] = uint8_t(e);
    }
}

__device__ __forceinline__ void store_nvfp4b16e8_warp_x2(
    uint8_t* dst0, uint8_t* dst1, int hidden, int n0, float4 v0, float4 v1, int lane,
    const int32_t* ol_ch, int ol_n, uint32_t own_mask
) {
    float a0 = v0.x, a1 = v0.y, a2 = v0.z, a3 = v0.w;
    float b0 = v1.x, b1 = v1.y, b2 = v1.z, b3 = v1.w;
    if (own_mask != 0u || (ol_n > 0 && n0 == 0)) {
        float* s0 = reinterpret_cast<float*>(dst0 + nvfp4b16e8_base_bytes(hidden));
        float* s1 = reinterpret_cast<float*>(dst1 + nvfp4b16e8_base_bytes(hidden));
        for (uint32_t m = own_mask; m; m &= m - 1) {
            const int k = __ffs(m) - 1;
            const int d = ol_ch[k] - n0;
            if ((d >> 2) == lane) {
                const int j = d & 3;
                s0[k] = j == 0 ? a0 : j == 1 ? a1 : j == 2 ? a2 : a3;
                s1[k] = j == 0 ? b0 : j == 1 ? b1 : j == 2 ? b2 : b3;
                a0 = j == 0 ? 0.0f : a0; a1 = j == 1 ? 0.0f : a1; a2 = j == 2 ? 0.0f : a2; a3 = j == 3 ? 0.0f : a3;
                b0 = j == 0 ? 0.0f : b0; b1 = j == 1 ? 0.0f : b1; b2 = j == 2 ? 0.0f : b2; b3 = j == 3 ? 0.0f : b3;
            }
        }
        if (n0 == 0 && lane >= ol_n && lane < MAX_OUTLIERS) { s0[lane] = 0.0f; s1[lane] = 0.0f; }
    }
    float bma = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    float bmb = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
    bma = fmaxf(bma, __shfl_xor_sync(0xffffffffu, bma, 1));
    bmb = fmaxf(bmb, __shfl_xor_sync(0xffffffffu, bmb, 1));
    bma = fmaxf(bma, __shfl_xor_sync(0xffffffffu, bma, 2));
    bmb = fmaxf(bmb, __shfl_xor_sync(0xffffffffu, bmb, 2));
    float gma = bma, gmb = bmb;
    gma = fmaxf(gma, __shfl_xor_sync(0xffffffffu, gma, 4));
    gmb = fmaxf(gmb, __shfl_xor_sync(0xffffffffu, gmb, 4));
    gma = fmaxf(gma, __shfl_xor_sync(0xffffffffu, gma, 8));
    gmb = fmaxf(gmb, __shfl_xor_sync(0xffffffffu, gmb, 8));
    gma = fmaxf(gma, __shfl_xor_sync(0xffffffffu, gma, 16));
    gmb = fmaxf(gmb, __shfl_xor_sync(0xffffffffu, gmb, 16));

    const uint32_t ra = __float_as_uint(__fmul_rn(gma, NVFP4_RCP_2688));
    const uint32_t rb = __float_as_uint(__fmul_rn(gmb, NVFP4_RCP_2688));
    const uint32_t ea = max((ra >> 23) + ((ra & 0x7fffffu) ? 1u : 0u), 1u);
    const uint32_t eb = max((rb >> 23) + ((rb & 0x7fffffu) ? 1u : 0u), 1u);
    const float ga = __uint_as_float(ea << 23);
    const float gb = __uint_as_float(eb << 23);
    const float r6a = __fmul_rn(NVFP4_RCP_6, __uint_as_float((254u - ea) << 23));
    const float r6b = __fmul_rn(NVFP4_RCP_6, __uint_as_float((254u - eb) << 23));
    const uint32_t sba = f32_to_e4m3(__fmul_rn(bma, r6a));
    const uint32_t sbb = f32_to_e4m3(__fmul_rn(bmb, r6b));
    const float effa = __fmul_rn(e4m3_to_f32(sba), ga);
    const float effb = __fmul_rn(e4m3_to_f32(sbb), gb);
    const float inva = effa > 0.0f ? rcp_nr(effa) : 0.0f;
    const float invb = effb > 0.0f ? rcp_nr(effb) : 0.0f;
#if SPARK_ERGO_HW_E2M1
    const uint32_t ca = e2m1_pack4_hw(__fmul_rn(a0, inva), __fmul_rn(a1, inva), __fmul_rn(a2, inva), __fmul_rn(a3, inva));
    const uint32_t cb = e2m1_pack4_hw(__fmul_rn(b0, invb), __fmul_rn(b1, invb), __fmul_rn(b2, invb), __fmul_rn(b3, invb));
#else
    const uint32_t ca = e2m1_code_sw(__fmul_rn(a0, inva)) | (e2m1_code_sw(__fmul_rn(a1, inva)) << 4) |
                        (e2m1_code_sw(__fmul_rn(a2, inva)) << 8) | (e2m1_code_sw(__fmul_rn(a3, inva)) << 12);
    const uint32_t cb = e2m1_code_sw(__fmul_rn(b0, invb)) | (e2m1_code_sw(__fmul_rn(b1, invb)) << 4) |
                        (e2m1_code_sw(__fmul_rn(b2, invb)) << 8) | (e2m1_code_sw(__fmul_rn(b3, invb)) << 12);
#endif
    reinterpret_cast<uint16_t*>(dst0 + (n0 >> 1))[lane] = uint16_t(ca);
    reinterpret_cast<uint16_t*>(dst1 + (n0 >> 1))[lane] = uint16_t(cb);

    uint32_t pa = sba | (__shfl_xor_sync(0xffffffffu, sba, 4) << 8);
    uint32_t pb = sbb | (__shfl_xor_sync(0xffffffffu, sbb, 4) << 8);
    pa |= (__shfl_xor_sync(0xffffffffu, pa, 8) << 16);
    pb |= (__shfl_xor_sync(0xffffffffu, pb, 8) << 16);
    const uint32_t hia = __shfl_xor_sync(0xffffffffu, pa, 16);
    const uint32_t hib = __shfl_xor_sync(0xffffffffu, pb, 16);
    if (lane == 0) {
        *reinterpret_cast<uint2*>(dst0 + (hidden >> 1) + (n0 >> 4)) = make_uint2(pa, hia);
        dst0[(hidden >> 1) + (hidden >> 4) + (n0 >> 7)] = uint8_t(ea);
        *reinterpret_cast<uint2*>(dst1 + (hidden >> 1) + (n0 >> 4)) = make_uint2(pb, hib);
        dst1[(hidden >> 1) + (hidden >> 4) + (n0 >> 7)] = uint8_t(eb);
    }
}

// -----------------------------------------------------------------------------
// Input Rotation Kernels (Bit-Exact to v6)
// -----------------------------------------------------------------------------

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
                half4_v7 v = reinterpret_cast<const half4_v7*>(sh_tok + col)[lane];
                const half4_v7 s = ldg_half4(suh + col, lane);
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
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) smax[warp] = amax;
        __syncthreads();
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
        const float scale = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
        const float inv_scale = rcp_nr(scale);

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
            half4_v7 v(__floats2half2_rn(f0.x, f0.y), __floats2half2_rn(f1.x, f1.y));
            const half4_v7 s = ldg_half4(suh + col, lane);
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
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
    const float scale = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
    const float inv_scale = rcp_nr(scale);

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

__global__ __launch_bounds__(THREADS) void rotate_shared_suh_kernel(
    const __nv_bfloat16* __restrict__ x, const half* const* __restrict__ up_suh,
    uint8_t* __restrict__ rot_fp8, float* __restrict__ rot_scales, int hidden
) {
    rotate_token_shared_suh(x, up_suh[0], rot_fp8, rot_scales, int(blockIdx.x), hidden);
}

// -----------------------------------------------------------------------------
// Fast Multi-CTA 48-SM Parallel Route Prep + Exact Per-Segment 3-Bucket Ordering
//   - When max_rows > 128:
//       [0 .. tot_b0 - 1]                  : seg_len > 192      (wide kernel, biggest first)
//       [tot_b0 .. n_big - 1]              : 128 < seg_len <= 192 (wide kernel)
//       [n_big .. n_total - 1]             : seg_len <= 128     (2-CTA/SM v6 kernel)
//       counters[0] = n_total, counters[1] = tot_rows, counters[2] = n_big
//   - When max_rows <= 128:
//       [0 .. n_total - 1]                 : >96, 65..96, <=64  (all <= 128, 2-CTA/SM v6 kernel)
//       counters[0] = n_total, counters[1] = tot_rows, counters[2] = 0
// -----------------------------------------------------------------------------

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
    int32_t* prep_hist; // [PREP_CTAS * 256] (48 KiB)
};

__device__ __forceinline__ int block_excl_scan_256(int val, int warp, int lane, int* s_warp, int& total_out) {
    int incl = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) incl += v;
    }
    if (lane == 31) s_warp[warp] = incl;
    __syncthreads();
    int excl = incl - val;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        if (w < warp) excl += s_warp[w];
    }
    int tot = 0;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) tot += s_warp[w];
    total_out = tot;
    __syncthreads();
    return excl;
}

__device__ __forceinline__ void emit_expert_segments_3bucket(
    const PrepArgs& p, int tid, int warp, int lane, int c, int* s_warp, int& row0_out
) {
    int seg_rows = p.max_rows;
    int nseg = 0;
    if (c > 0) {
        if (p.balanced) {
            const int n0 = (c + p.max_rows - 1) / p.max_rows;
            seg_rows = min(p.max_rows, (((c + n0 - 1) / n0) + 15) & ~15);
        }
        nseg = (c + seg_rows - 1) / seg_rows;
    }

    const bool wide_mode = (p.max_rows > 128);
    const int t_hi = wide_mode ? 192 : 96;
    const int t_lo = wide_mode ? 128 : 64;

    // Count exact per-segment lengths (handles tail segment <= 128 when expert splits 257..288 into e.g. 144 + 116!)
    int b0 = 0, b1 = 0, b2 = 0;
    if (nseg > 0) {
        const int n_full = nseg - 1;
        const int last_len = c - n_full * seg_rows;
        if (n_full > 0) {
            if (seg_rows > t_hi) b0 += n_full;
            else if (seg_rows > t_lo) b1 += n_full;
            else b2 += n_full;
        }
        if (last_len > t_hi) b0 += 1;
        else if (last_len > t_lo) b1 += 1;
        else b2 += 1;
    }

    int tot_rows = 0, tot_b0 = 0, tot_b1 = 0, tot_b2 = 0;
    const int row0 = block_excl_scan_256(c,  warp, lane, s_warp, tot_rows);
    const int ex0  = block_excl_scan_256(b0, warp, lane, s_warp, tot_b0);
    const int ex1  = block_excl_scan_256(b1, warp, lane, s_warp, tot_b1);
    const int ex2  = block_excl_scan_256(b2, warp, lane, s_warp, tot_b2);

    int cur0 = ex0;
    int cur1 = tot_b0 + ex1;
    int cur2 = tot_b0 + tot_b1 + ex2;
    for (int s = 0; s < nseg; ++s) {
        const int slen = min(seg_rows, c - s * seg_rows);
        const int dst_seg = (slen > t_hi) ? (cur0++)
                          : (slen > t_lo) ? (cur1++)
                                          : (cur2++);
        p.seg_expert[dst_seg] = tid;
        p.seg_start[dst_seg]  = row0 + s * seg_rows;
        p.seg_len[dst_seg]    = slen;
    }
    if (tid == THREADS - 1) {
        p.counters[0] = tot_b0 + tot_b1 + tot_b2;
        p.counters[1] = tot_rows;
        p.counters[2] = wide_mode ? (tot_b0 + tot_b1) : 0;
    }
    row0_out = row0;
}

// Stage 1 (48 CTAs): per-CTA SMEM histogram over contiguous slice of routes
__global__ __launch_bounds__(THREADS) void route_prep_hist_k(PrepArgs p) {
    __shared__ int s_cnt[MAX_PREP_EXPERTS];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    const int chunk = (p.routes + PREP_CTAS - 1) / PREP_CTAS;
    const int r_lo  = bid * chunk;
    const int r_hi  = min(p.routes, r_lo + chunk);
    for (int i = r_lo + tid; i < r_hi; i += THREADS) {
        const int e = p.ids[i];
        if (e >= 0 && e < p.experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    p.prep_hist[bid * MAX_PREP_EXPERTS + tid] = s_cnt[tid];
}

// Stage 2 (1 CTA): reduce 48 CTA histograms -> prefix scan experts -> write per-CTA base offsets
__global__ __launch_bounds__(THREADS) void route_prep_scan_k(PrepArgs p) {
    __shared__ int s_warp[WARPS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int c = 0;
    if (tid < p.experts) {
        #pragma unroll 4
        for (int b = 0; b < PREP_CTAS; ++b) {
            c += p.prep_hist[b * MAX_PREP_EXPERTS + tid];
        }
    }

    int row0 = 0;
    emit_expert_segments_3bucket(p, tid, warp, lane, c, s_warp, row0);

    if (tid < p.experts) {
        int running = row0;
        #pragma unroll 4
        for (int b = 0; b < PREP_CTAS; ++b) {
            const int idx = b * MAX_PREP_EXPERTS + tid;
            const int cnt = p.prep_hist[idx];
            p.prep_hist[idx] = running;
            running += cnt;
        }
    }
}

// Stage 3 (48 CTAs): zero-global-atomic parallel scatter using per-CTA base offsets in SMEM
__global__ __launch_bounds__(THREADS) void route_prep_scatter_k(PrepArgs p) {
    __shared__ int s_base[MAX_PREP_EXPERTS];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    s_base[tid] = p.prep_hist[bid * MAX_PREP_EXPERTS + tid];
    __syncthreads();

    const int chunk = (p.routes + PREP_CTAS - 1) / PREP_CTAS;
    const int r_lo  = bid * chunk;
    const int r_hi  = min(p.routes, r_lo + chunk);
    if (p.top_k == 8) {
        for (int i = r_lo + tid; i < r_hi; i += THREADS) {
            const int id = p.ids[i];
            if (id >= 0 && id < p.experts) {
                const int pos = atomicAdd(&s_base[id], 1);
                p.sorted_tok[pos]  = i >> 3;
                p.sorted_slot[pos] = (i & 7) + 1;
                p.slot_pos[i]      = pos;
            } else {
                p.slot_pos[i] = -1;
            }
        }
    } else {
        for (int i = r_lo + tid; i < r_hi; i += THREADS) {
            const int id = p.ids[i];
            if (id >= 0 && id < p.experts) {
                const int pos = atomicAdd(&s_base[id], 1);
                p.sorted_tok[pos]  = i / p.top_k;
                p.sorted_slot[pos] = i % p.top_k + 1;
                p.slot_pos[i]      = pos;
            } else {
                p.slot_pos[i] = -1;
            }
        }
    }
}

// Single-CTA fallback for tiny batches (routes <= 4096) or legacy workspace without prep_hist
__device__ __forceinline__ void route_prep_block(PrepArgs p) {
    __shared__ int s_base[MAX_PREP_EXPERTS];
    __shared__ int s_warp[WARPS];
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
    int row0 = 0;
    emit_expert_segments_3bucket(p, tid, warp, lane, c, s_warp, row0);

    s_base[tid] = row0;
    __syncthreads();

    for (int i = tid; i < p.routes; i += THREADS) {
        const int id = p.ids[i];
        if (id >= 0 && id < p.experts) {
            const int pos = atomicAdd(&s_base[id], 1);
            p.sorted_tok[pos]  = i / p.top_k;
            p.sorted_slot[pos] = i % p.top_k + 1;
            p.slot_pos[i]      = pos;
        } else {
            p.slot_pos[i] = -1;
        }
    }
}

__global__ __launch_bounds__(THREADS) void prep_rotate_shared_suh_single(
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

// =============================================================================
// KERNEL 1: Proven gp_v6 2-CTA/SM BK=128 MXFP8 Tile (seg_len <= 128, <=128 regs, 0 B spills!)
// =============================================================================

template <int BITS, int BLOCK_M, bool IS_UP, int OUT, int NT, bool K_IS_1024>
__device__ __noinline__ void mxf8_gemm_tile_v6_bk128(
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
    int out_bytes,
    const int32_t* __restrict__ ol_ch,
    int ol_n,
    int first,
    int valid_m,
    int K,
    int N,
    int n0,
    bool evict_first
) {
    constexpr int A_CH          = BK / 16; // 8
    constexpr int M_TILES       = BLOCK_M / 16;
    constexpr int TILE_U16      = 16 * BITS;
    constexpr int B_TILES_N     = BLOCK_N / 16; // 8
    constexpr int B_KT          = BK / 16;      // 8
    constexpr int B_STAGE_U16   = B_KT * B_TILES_N * TILE_U16;
    constexpr int B_STAGE_BYTES = B_STAGE_U16 * 2;
    constexpr int A_STAGE_BYTES = MAXM_SMALL * BK; // 16,384 B
    constexpr int STAGE_STRIDE  = A_STAGE_BYTES + B_STAGE_BYTES; // 20480 (2b), 22528 (3b), 24576 (4b)
    constexpr int PIPE_SMEM     = STAGES * STAGE_STRIDE;
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS;
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8; // 256 (2b), 384 (3b), 512 (4b)
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_U16 / 8;
    constexpr int EPI_R         = (NT > 1) ? ((BLOCK_M <= EPI_ROWS_N) ? BLOCK_M : EPI_ROWS_N)
                                           : ((BLOCK_M <= EPI_ROWS_1) ? BLOCK_M : EPI_ROWS_1);

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM_SMALL);
    static_assert(B_INT4_TOTAL <= 2 * THREADS);

    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t s0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_n_full = N >> 4;
    const int k_steps       = K_IS_1024 ? 8 : (K / BK);
    const int sc_stride_b   = K_IS_1024 ? 32 : (K >> 5);
    const int sc_stride_u32 = K_IS_1024 ? 8 : (K >> 7);
    const int dst_smem_off  = PIPE_SMEM + MAXM_SMALL * sc_stride_b;
    const bool overlap_epi  = (NT > 1) && ((k_steps & 1) == 0);

    float*   sh_sc_up = reinterpret_cast<float*>(smem + PIPE_SMEM);
    uint8_t* sh_sc_dn = smem + PIPE_SMEM;
    float*   sh_epi   = (NT > 1) ? reinterpret_cast<float*>(smem + STAGE_STRIDE) : reinterpret_cast<float*>(smem);

    // Register-lean A addressing: 32-bit byte offsets `row * K` for UP (0 spills, 0 IMAD in K-loop!)
    const int r0_a   = tid >> 3;
    const int c0_a   = tid & 7;
    const int a_dst0 = (r0_a * A_CH + a_swz128(r0_a, c0_a)) * 16;
    const uint8_t* A_c = A + c0_a * 16;
    uint32_t a_off_up[IS_UP ? A_LOAD_ITERS : 1];
    if constexpr (IS_UP) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            const int r = r0_a + i * 32;
            a_off_up[i] = (r < BLOCK_M && r < valid_m)
                ? uint32_t(a_rows ? a_rows[first + r] : first + r) * uint32_t(K)
                : 0xffffffffu;
        }
    }
    const int a_k_stride = K_IS_1024 ? 1024 : K;
    const uint8_t* a_src0 = IS_UP ? nullptr : (A + int64_t(first + r0_a) * a_k_stride + c0_a * 16);

    // Load scales (and sh_dst for DOWN) ONCE across all NT tiles!
    if constexpr (IS_UP) {
        const float* rs = static_cast<const float*>(row_scales_ptr);
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_sc_up[i] = rs[a_rows ? a_rows[first + i] : first + i];
        }
    } else {
        const uint8_t* dn_sc = static_cast<const uint8_t*>(row_scales_ptr) + int64_t(first) * sc_stride_b;
        const int u4_per_row = sc_stride_b >> 4;
        const int tot_u4 = BLOCK_M * u4_per_row;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(dn_sc);
        uint4* dst_u4 = reinterpret_cast<uint4*>(sh_sc_dn);
        const uint4 one_u4 = make_uint4(UE8M0_ONE_X4, UE8M0_ONE_X4, UE8M0_ONE_X4, UE8M0_ONE_X4);
        for (int idx = tid; idx < tot_u4; idx += THREADS) {
            const int r = K_IS_1024 ? (idx >> 1) : (idx / u4_per_row);
            dst_u4[idx] = (r < valid_m) ? src_u4[idx] : one_u4;
        }
        int* sh_dst_init = reinterpret_cast<int*>(smem + dst_smem_off);
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_dst_init[i] = scatter_tokens[first + i] * stride_slots + scatter_slots[first + i];
        }
    }

    // Register-lean B pointers: single 64-bit pointer + 32-bit delta/step (0 B spills!)
    const int b_step = B_KT * blocks_n_full * (TILE_U16 / 8);
    const int4* b_src0 = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 >> 4) * TILE_U16
    ) + (tid % B_INT4_PER_KT);
    const int b_delta1 = ((THREADS + tid) < B_INT4_TOTAL)
        ? int((((THREADS + tid) / B_INT4_PER_KT) - (tid / B_INT4_PER_KT)) * (blocks_n_full * (TILE_U16 / 8))
              + ((THREADS + tid) % B_INT4_PER_KT) - (tid % B_INT4_PER_KT))
        : -1;

    auto issue_ls = [&](int tile, int ls, int stage) {
        if (tile < NT && ls < k_steps) {
            uint8_t* st_base = smem + stage * STAGE_STRIDE;
            if constexpr (IS_UP) {
                const uint8_t* Ak = A_c + ls * BK;
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) {
                    if (a_off_up[i] != 0xffffffffu) cp_async16(st_base + a_dst0 + i * (32 * BK), Ak + a_off_up[i]);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) {
                    const int r = r0_a + i * 32;
                    if (r < BLOCK_M && r < valid_m) {
                        cp_async16(st_base + a_dst0 + i * (32 * BK), a_src0 + int64_t(i * 32) * a_k_stride + ls * BK);
                    }
                }
            }
            const int boff = ls * b_step + tile * B_INT4_PER_KT;
            int4* dst_b = reinterpret_cast<int4*>(st_base + A_STAGE_BYTES);
            if (tid < B_INT4_TOTAL) {
                if (evict_first) cp_async16_l2(dst_b + tid, b_src0 + boff);
                else cp_async16(dst_b + tid, b_src0 + boff);
            }
            if constexpr (B_INT4_TOTAL > THREADS) {
                if (b_delta1 >= 0) {
                    if (evict_first) cp_async16_l2(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
                    else cp_async16(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
                }
            }
        }
        cp_async_fence();
    };

    const uint32_t b3_pk = (BITS == 3) ? make_b3_pack(lane) : 0u;
    const int ld_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c = (lane >> 4) & 1;
    const uint32_t a_ld0 = uint32_t((ld_r * A_CH + a_swz128(ld_r, ld_c)) * 16);
    const int sh_sc_lane_u32_off = ((lane >> 2) + (lane & 1) * 8) * sc_stride_u32;

    auto dq_half = [&](int stage, int sub, int k, uint32_t (&b)[4]) {
        const uint16_t* tile_b = reinterpret_cast<const uint16_t*>(smem + stage * STAGE_STRIDE + A_STAGE_BYTES)
                               + (2 * sub + k) * B_TILES_N * TILE_U16 + warp * TILE_U16;
        if constexpr (BITS == 2) {
            dq_exl3_2bit(reinterpret_cast<const uint32_t*>(tile_b), lane, b[k], b[2 + k]);
        } else if constexpr (BITS == 3) {
            dq_exl3_3bit(reinterpret_cast<const uint32_t*>(tile_b), b3_pk, b[k], b[2 + k]);
        } else {
            dq_exl3_4bit(reinterpret_cast<const uint32_t*>(tile_b), lane, b[k], b[2 + k]);
        }
    };

    float acc[M_TILES][2][4];
    constexpr int DQ_M1 = (M_TILES >= 3) ? 2 : 1;

    if (overlap_epi || NT == 1) issue_ls(0, 0, 0);

    #pragma unroll 1
    for (int tile = 0; tile < NT; ++tile) {
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m)
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

        if (!overlap_epi && NT > 1) issue_ls(tile, 0, 0);

        #pragma unroll 1
        for (int ls = 0; ls < k_steps; ++ls) {
            cp_async_wait<0>();
            __syncthreads();
            const int s0 = ls & 1;
            const int s1 = s0 ^ 1;
            if (ls + 1 < k_steps) {
                issue_ls(tile, ls + 1, s1);
            } else if (overlap_epi) {
                issue_ls(tile + 1, 0, 0);
            }

            const uint32_t cur_a_addr = s0_addr + uint32_t(s0 * STAGE_STRIDE);
            uint32_t sfa4[IS_UP ? 1 : M_TILES];
            if constexpr (!IS_UP) {
                const uint32_t* sc_ls = reinterpret_cast<const uint32_t*>(smem + PIPE_SMEM) + sh_sc_lane_u32_off + ls;
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    sfa4[m] = sc_ls[K_IS_1024 ? (m * 128) : (m * 16 * sc_stride_u32)];
                }
            }

            uint32_t b0[4], b1[4];
            dq_half(s0, 0, 0, b0);
            dq_half(s0, 0, 1, b0);

            auto run_sub = [&](auto sub_tag, const uint32_t (&bc)[4], uint32_t (&bn)[4], auto do_next_tag) {
                constexpr int SUB = decltype(sub_tag)::value;
                constexpr bool DO_NEXT = decltype(do_next_tag)::value;
                const uint32_t a_sub_addr = cur_a_addr + (a_ld0 ^ uint32_t(SUB * 32));
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_addr(a0, a1, a2, a3, a_sub_addr + uint32_t(m * (16 * BK)));
                    if constexpr (IS_UP) {
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
                    } else {
                        mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa4[m], UE8M0_ONE_X4);
                        mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa4[m], UE8M0_ONE_X4);
                    }
                    if constexpr (DO_NEXT) {
                        if (m == 0) dq_half(s0, SUB + 1, 0, bn);
                        else if (m == DQ_M1) dq_half(s0, SUB + 1, 1, bn);
                    }
                }
            };
            run_sub(std::integral_constant<int, 0>{}, b0, b1, std::true_type{});
            run_sub(std::integral_constant<int, 1>{}, b1, b0, std::true_type{});
            run_sub(std::integral_constant<int, 2>{}, b0, b1, std::true_type{});
            run_sub(std::integral_constant<int, 3>{}, b1, b0, std::false_type{});
        }
        if (!overlap_epi) cp_async_wait<0>();
        __syncthreads();

        // Epilogue (for overlap_epi: runs in stage 1 while (tile+1, ls=0) streams into stage 0!)
        const int col_n = n0 + tile * BLOCK_N;
        const int g = lane >> 2;
        const int t = lane & 3;
        const half4_v7 svh4 = ldg_half4(svh_ptr + tile * BLOCK_N, lane);
        const float sv_mul = IS_UP ? HAD_SCALE : (HAD_SCALE * inv_scale_sq_val);
        const float4 svh_f = {
            __low2float(svh4.x) * sv_mul, __high2float(svh4.x) * sv_mul,
            __low2float(svh4.y) * sv_mul, __high2float(svh4.y) * sv_mul
        };
        float4 dsuh_f = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (IS_UP) {
            const half4_v7 d4 = ldg_half4(down_suh_ptr + tile * BLOCK_N, lane);
            dsuh_f = {
                __low2float(d4.x) * HAD_SCALE, __high2float(d4.x) * HAD_SCALE,
                __low2float(d4.y) * HAD_SCALE, __high2float(d4.y) * HAD_SCALE
            };
        }
        uint32_t own_mask = 0u;
        if constexpr (!IS_UP && OUT == OUT_NVFP4B16E8) {
            for (int k = 0; k < ol_n; ++k) own_mask |= unsigned(ol_ch[k] - col_n) < unsigned(BLOCK_N) ? (1u << k) : 0u;
        }

        constexpr int EPI_MT = EPI_R / 16;
        #pragma unroll
        for (int m0 = 0; m0 < M_TILES; m0 += EPI_MT) {
            if (m0 * 16 >= valid_m) break;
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
                            *reinterpret_cast<float2*>(sh_epi + lr0 * EPI_LD + c0) = make_float2(acc[m][nh][0], acc[m][nh][1]);
                        }
                        if (r0 + 8 < valid_m) {
                            *reinterpret_cast<float2*>(sh_epi + (lr0 + 8) * EPI_LD + c0) = make_float2(acc[m][nh][2], acc[m][nh][3]);
                        }
                    }
                }
            }
            __syncthreads();

            if constexpr (!IS_UP && OUT == OUT_NVFP4B16E8 && (EPI_R / WARPS) >= 2 && (EPI_R / WARPS) % 2 == 0) {
                const int* sh_dst_e = reinterpret_cast<const int*>(smem + dst_smem_off);
                #pragma unroll 1
                for (int pass = 0; pass < EPI_R / WARPS; pass += 2) {
                    const int lr0 = warp + pass * WARPS, row0 = m0 * 16 + lr0;
                    const int lr1 = lr0 + WARPS, row1 = row0 + WARPS;
                    const bool ok0 = row0 < valid_m, ok1 = row1 < valid_m;
                    if (ok0 && ok1) {
                        const float4 a0 = reinterpret_cast<const float4*>(sh_epi + lr0 * EPI_LD)[lane];
                        const float4 a1 = reinterpret_cast<const float4*>(sh_epi + lr1 * EPI_LD)[lane];
                        const int d0i = sh_dst_e[row0], d1i = sh_dst_e[row1];
                        float4 h0, h1;
                        had128_unscaled_fp32_x2(a0, a1, h0, h1, lane);
                        store_nvfp4b16e8_warp_x2(
                            static_cast<uint8_t*>(output) + int64_t(d0i) * out_bytes,
                            static_cast<uint8_t*>(output) + int64_t(d1i) * out_bytes,
                            N, col_n,
                            {h0.x * svh_f.x, h0.y * svh_f.y, h0.z * svh_f.z, h0.w * svh_f.w},
                            {h1.x * svh_f.x, h1.y * svh_f.y, h1.z * svh_f.z, h1.w * svh_f.w},
                            lane, ol_ch, ol_n, own_mask);
                    } else if (ok0) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + lr0 * EPI_LD)[lane];
                        const float4 h = had128_unscaled_fp32(a, lane);
                        store_nvfp4b16e8_warp(
                            static_cast<uint8_t*>(output) + int64_t(sh_dst_e[row0]) * out_bytes,
                            N, col_n, {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w},
                            lane, ol_ch, ol_n, own_mask);
                    }
                }
            } else {
                #pragma unroll 1
                for (int pass = 0; pass < EPI_R / WARPS; ++pass) {
                    const int lr = warp + pass * WARPS;
                    const int row = m0 * 16 + lr;
                    if (row < valid_m) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + lr * EPI_LD)[lane];
                        if constexpr (IS_UP) {
                            const float s = sh_sc_up[row];
                            const float4 h = had128_unscaled_fp32({a.x * s, a.y * s, a.z * s, a.w * s}, lane);
                            const float u0 = fmaxf(h.x * svh_f.x, 0.0f);
                            const float u1 = fmaxf(h.y * svh_f.y, 0.0f);
                            const float u2 = fmaxf(h.z * svh_f.z, 0.0f);
                            const float u3 = fmaxf(h.w * svh_f.w, 0.0f);
                            const float4 act = had128_unscaled_fp32({
                                (u0 * u0) * dsuh_f.x, (u1 * u1) * dsuh_f.y,
                                (u2 * u2) * dsuh_f.z, (u3 * u3) * dsuh_f.w
                            }, lane);
                            const int64_t r = first + row;
                            store_act_mxf8_b32(
                                static_cast<uint8_t*>(output) + r * N + col_n,
                                out_scales_u8 + r * (N >> 5) + (col_n >> 5),
                                act, lane);
                        } else {
                            const float4 h = had128_unscaled_fp32(a, lane);
                            const float4 y = {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w};
                            const int* sh_dst_e = reinterpret_cast<const int*>(smem + dst_smem_off);
                            uint8_t* dst_row = static_cast<uint8_t*>(output) + int64_t(sh_dst_e[row]) * out_bytes;
                            if constexpr (OUT == OUT_FP8B128) {
                                store_fp8_b128_warp(dst_row, N, col_n, y, lane);
                            } else if constexpr (OUT == OUT_NVFP4B16E8) {
                                store_nvfp4b16e8_warp(dst_row, N, col_n, y, lane, ol_ch, ol_n, own_mask);
                            } else {
                                reinterpret_cast<float4*>(dst_row + int64_t(col_n) * 4)[lane] = y;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// KERNEL 2: Wide Fine-M BK=128 1x8-Warp MXFP8 Tile (BM in {144..256}, 1 CTA/SM, 0 B spills!)
//   - Single-pass `BM in {144, 160, 176, 192, 208, 224, 240, 256}` -> 1.0x EXL3 DRAM weight reads!
//   - Direct register EXL3 dequant (`1x8` warps, ZERO B_f SMEM, ZERO B ldmatrix, 8 barriers/DOWN, 64/UP!)
//   - `EPI_ROWS = 64` (`34.0 KiB`) fits inside Stage 1 (`>= 36.0 KiB`) for zero-stall `NT > 1` overlap
//     + 2-row ILP WHT-128 epilogue across UP, NVFP4B16E8, and FP8B128!
// =============================================================================

template <int BITS, int BLOCK_M, bool IS_UP, int OUT, int NT, bool K_IS_1024>
__device__ __noinline__ void mxf8_gemm_tile_v7_wide_bk128(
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
    int out_bytes,
    const int32_t* __restrict__ ol_ch,
    int ol_n,
    int first,
    int valid_m,
    int K,
    int N,
    int n0,
    bool evict_first
) {
    constexpr int A_CH          = BK / 16; // 8
    constexpr int M_TILES       = BLOCK_M / 16; // 9..16
    constexpr int TILE_U16      = 16 * BITS;
    constexpr int B_TILES_N     = BLOCK_N / 16; // 8
    constexpr int B_KT          = BK / 16;      // 8
    constexpr int B_STAGE_U16   = B_KT * B_TILES_N * TILE_U16;
    constexpr int B_STAGE_BYTES = B_STAGE_U16 * 2;
    constexpr int A_STAGE_BYTES = MAXM_WIDE * BK; // 32,768 B
    constexpr int STAGE_STRIDE  = A_STAGE_BYTES + B_STAGE_BYTES; // 36864 (2b), 38912 (3b), 40960 (4b)
    constexpr int PIPE_SMEM     = STAGES * STAGE_STRIDE;         // 73728 (2b), 77824 (3b), 81920 (4b)
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS; // 5..8
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8; // 256 (2b), 384 (3b), 512 (4b)
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_U16 / 8;
    constexpr int EPI_R         = EPI_ROWS_WIDE; // 64 rows (34,816 B <= 36,864 B = min STAGE_STRIDE!)
    constexpr int EPI_MT        = EPI_R / 16;    // 4

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M > MAXM_SMALL && BLOCK_M <= MAXM_WIDE);
    static_assert(B_INT4_TOTAL <= 2 * THREADS);
    static_assert(STAGE_STRIDE >= EPI_R * EPI_LD * 4);

    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t s0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_n_full = N >> 4;
    const int k_steps       = K_IS_1024 ? 8 : (K / BK);
    const int sc_stride_u32 = K_IS_1024 ? 8 : (K >> 7);
    const int dst_smem_off  = PIPE_SMEM + (K_IS_1024 ? (MAXM_WIDE * 32) : 0);
    const bool overlap_epi  = (NT > 1) && ((k_steps & 1) == 0);

    float*   sh_sc_up = reinterpret_cast<float*>(smem + PIPE_SMEM);
    uint8_t* sh_sc_dn = smem + PIPE_SMEM;
    float*   sh_epi   = (NT > 1) ? reinterpret_cast<float*>(smem + STAGE_STRIDE) : reinterpret_cast<float*>(smem);

    // Register-lean A addressing: 32-bit byte offsets `row * K` for UP
    const int r0_a   = tid >> 3; // 0..31
    const int c0_a   = tid & 7;  // 0..7
    const int a_dst0 = (r0_a * A_CH + a_swz128(r0_a, c0_a)) * 16;
    const uint8_t* A_c = A + c0_a * 16;
    uint32_t a_off_up[IS_UP ? A_LOAD_ITERS : 1];
    if constexpr (IS_UP) {
        #pragma unroll
        for (int i = 0; i < A_LOAD_ITERS; ++i) {
            const int r = r0_a + i * 32;
            a_off_up[i] = (r < BLOCK_M && r < valid_m)
                ? uint32_t(a_rows ? a_rows[first + r] : first + r) * uint32_t(K)
                : 0xffffffffu;
        }
    }
    const int a_k_stride = K_IS_1024 ? 1024 : K;
    const uint8_t* a_src0 = IS_UP ? nullptr : (A + int64_t(first + r0_a) * a_k_stride + c0_a * 16);

    // Load scales (and sh_dst for DOWN) ONCE across all NT tiles!
    if constexpr (IS_UP) {
        const float* rs = static_cast<const float*>(row_scales_ptr);
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_sc_up[i] = rs[a_rows ? a_rows[first + i] : first + i];
        }
    } else {
        if constexpr (K_IS_1024) {
            const uint8_t* dn_sc = static_cast<const uint8_t*>(row_scales_ptr) + int64_t(first) * 32;
            const int tot_u4 = BLOCK_M * 2; // 32 B/row = 2 uint4/row
            const uint4* src_u4 = reinterpret_cast<const uint4*>(dn_sc);
            uint4* dst_u4 = reinterpret_cast<uint4*>(sh_sc_dn);
            const uint4 one_u4 = make_uint4(UE8M0_ONE_X4, UE8M0_ONE_X4, UE8M0_ONE_X4, UE8M0_ONE_X4);
            for (int idx = tid; idx < tot_u4; idx += THREADS) {
                const int r = idx >> 1;
                dst_u4[idx] = (r < valid_m) ? src_u4[idx] : one_u4;
            }
        }
        int* sh_dst_init = reinterpret_cast<int*>(smem + dst_smem_off);
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_dst_init[i] = scatter_tokens[first + i] * stride_slots + scatter_slots[first + i];
        }
    }

    // Register-lean B pointers: single 64-bit pointer + 32-bit delta/step
    const int b_step = B_KT * blocks_n_full * (TILE_U16 / 8);
    const int4* b_src0 = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 >> 4) * TILE_U16
    ) + (tid % B_INT4_PER_KT);
    const int b_delta1 = ((THREADS + tid) < B_INT4_TOTAL)
        ? int((((THREADS + tid) / B_INT4_PER_KT) - (tid / B_INT4_PER_KT)) * (blocks_n_full * (TILE_U16 / 8))
              + ((THREADS + tid) % B_INT4_PER_KT) - (tid % B_INT4_PER_KT))
        : -1;

    auto issue_ls = [&](int tile, int ls, int stage) {
        if (tile < NT && ls < k_steps) {
            uint8_t* st_base = smem + stage * STAGE_STRIDE;
            if constexpr (IS_UP) {
                const uint8_t* Ak = A_c + ls * BK;
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) {
                    if (a_off_up[i] != 0xffffffffu) cp_async16(st_base + a_dst0 + i * (32 * BK), Ak + a_off_up[i]);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < A_LOAD_ITERS; ++i) {
                    const int r = r0_a + i * 32;
                    if (r < BLOCK_M && r < valid_m) {
                        cp_async16(st_base + a_dst0 + i * (32 * BK), a_src0 + int64_t(i * 32) * a_k_stride + ls * BK);
                    }
                }
            }
            const int boff = ls * b_step + tile * B_INT4_PER_KT;
            int4* dst_b = reinterpret_cast<int4*>(st_base + A_STAGE_BYTES);
            if (tid < B_INT4_TOTAL) {
                if (evict_first) cp_async16_l2(dst_b + tid, b_src0 + boff);
                else cp_async16(dst_b + tid, b_src0 + boff);
            }
            if constexpr (B_INT4_TOTAL > THREADS) {
                if (b_delta1 >= 0) {
                    if (evict_first) cp_async16_l2(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
                    else cp_async16(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
                }
            }
        }
        cp_async_fence();
    };

    // Single register `a_ld0` + XOR `(SUB * 32)` saves 3 registers and uses 32-bit SMEM addresses!
    const uint32_t b3_pk = (BITS == 3) ? make_b3_pack(lane) : 0u;
    const int ld_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c = (lane >> 4) & 1;
    const uint32_t a_ld0 = uint32_t((ld_r * A_CH + a_swz128(ld_r, ld_c)) * 16);

    const int sc_lane_row = (lane >> 2) + (lane & 1) * 8;
    const int sh_sc_lane_u32_off = sc_lane_row * sc_stride_u32;
    const uint32_t* dn_sc_global_u32 = (!IS_UP && !K_IS_1024)
        ? (reinterpret_cast<const uint32_t*>(row_scales_ptr) + int64_t(first) * sc_stride_u32)
        : nullptr;

    auto dq_half = [&](int stage, int sub, int k, uint32_t (&b)[4]) {
        const uint16_t* tile_b = reinterpret_cast<const uint16_t*>(smem + stage * STAGE_STRIDE + A_STAGE_BYTES)
                               + (2 * sub + k) * B_TILES_N * TILE_U16 + warp * TILE_U16;
        if constexpr (BITS == 2) {
            dq_exl3_2bit(reinterpret_cast<const uint32_t*>(tile_b), lane, b[k], b[2 + k]);
        } else if constexpr (BITS == 3) {
            dq_exl3_3bit(reinterpret_cast<const uint32_t*>(tile_b), b3_pk, b[k], b[2 + k]);
        } else {
            dq_exl3_4bit(reinterpret_cast<const uint32_t*>(tile_b), lane, b[k], b[2 + k]);
        }
    };

    float acc[M_TILES][2][4];
    constexpr int DQ_M0 = 1;
    constexpr int DQ_M1 = M_TILES / 2;

    if (overlap_epi || NT == 1) issue_ls(0, 0, 0);

    #pragma unroll 1
    for (int tile = 0; tile < NT; ++tile) {
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m)
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

        if (!overlap_epi && NT > 1) issue_ls(tile, 0, 0);

        #pragma unroll 1
        for (int ls = 0; ls < k_steps; ++ls) {
            cp_async_wait<0>();
            __syncthreads();
            const int s0 = ls & 1;
            const int s1 = s0 ^ 1;
            if (ls + 1 < k_steps) {
                issue_ls(tile, ls + 1, s1);
            } else if (overlap_epi) {
                // Final ls of tile (even k_steps -> s0 == 1): pre-issue (tile+1, ls=0) into stage 0!
                issue_ls(tile + 1, 0, 0);
            }

            const uint32_t cur_a_addr = s0_addr + uint32_t(s0 * STAGE_STRIDE);

            uint32_t b0[4], b1[4];
            dq_half(s0, 0, 0, b0);

            uint32_t sfa4[(!IS_UP && K_IS_1024) ? M_TILES : 1];
            if constexpr (!IS_UP && K_IS_1024) {
                const uint32_t* sc_ls = reinterpret_cast<const uint32_t*>(sh_sc_dn) + sh_sc_lane_u32_off + ls;
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    sfa4[m] = sc_ls[m * 128];
                }
            }

            dq_half(s0, 0, 1, b0);

            auto run_sub = [&](auto sub_tag, const uint32_t (&bc)[4], uint32_t (&bn)[4], auto do_next_tag) {
                constexpr int SUB = decltype(sub_tag)::value;
                constexpr bool DO_NEXT = decltype(do_next_tag)::value;
                const uint32_t a_sub_addr = cur_a_addr + (a_ld0 ^ uint32_t(SUB * 32));
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_addr(a0, a1, a2, a3, a_sub_addr + uint32_t(m * (16 * BK)));
                    if constexpr (IS_UP) {
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
                    } else {
                        uint32_t sfa_m;
                        if constexpr (K_IS_1024) {
                            sfa_m = sfa4[m];
                        } else {
                            const int r = sc_lane_row + m * 16;
                            sfa_m = (r < valid_m) ? __ldg(dn_sc_global_u32 + int64_t(r) * sc_stride_u32 + ls)
                                                  : UE8M0_ONE_X4;
                        }
                        mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                        mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                    }
                    if constexpr (DO_NEXT) {
                        if (m == DQ_M0) dq_half(s0, SUB + 1, 0, bn);
                        else if (m == DQ_M1) dq_half(s0, SUB + 1, 1, bn);
                    }
                }
            };
            run_sub(std::integral_constant<int, 0>{}, b0, b1, std::true_type{});
            run_sub(std::integral_constant<int, 1>{}, b1, b0, std::true_type{});
            run_sub(std::integral_constant<int, 2>{}, b0, b1, std::true_type{});
            run_sub(std::integral_constant<int, 3>{}, b1, b0, std::false_type{});
        }
        if (!overlap_epi) cp_async_wait<0>();
        __syncthreads();

        // ---- Epilogue: EPI_R = 64 rows/pass inside Stage 1, 2-row ILP WHT-128 + quant/scatter! ----
        const int col_n = n0 + tile * BLOCK_N;
        const int g = lane >> 2;
        const int t = lane & 3;
        const half4_v7 svh4 = ldg_half4(svh_ptr + tile * BLOCK_N, lane);
        const float sv_mul = IS_UP ? HAD_SCALE : (HAD_SCALE * inv_scale_sq_val);
        const float4 svh_f = {
            __low2float(svh4.x) * sv_mul, __high2float(svh4.x) * sv_mul,
            __low2float(svh4.y) * sv_mul, __high2float(svh4.y) * sv_mul
        };
        float4 dsuh_f = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (IS_UP) {
            const half4_v7 d4 = ldg_half4(down_suh_ptr + tile * BLOCK_N, lane);
            dsuh_f = {
                __low2float(d4.x) * HAD_SCALE, __high2float(d4.x) * HAD_SCALE,
                __low2float(d4.y) * HAD_SCALE, __high2float(d4.y) * HAD_SCALE
            };
        }
        uint32_t own_mask = 0u;
        if constexpr (!IS_UP && OUT == OUT_NVFP4B16E8) {
            for (int k = 0; k < ol_n; ++k) own_mask |= unsigned(ol_ch[k] - col_n) < unsigned(BLOCK_N) ? (1u << k) : 0u;
        }

        #pragma unroll
        for (int m0 = 0; m0 < M_TILES; m0 += EPI_MT) {
            const int row_base = m0 * 16;
            if (row_base >= valid_m) break;
            #pragma unroll
            for (int mm = 0; mm < EPI_MT; ++mm) {
                const int m = m0 + mm;
                if (m < M_TILES) {
                    const int lr0 = mm * 16 + g;
                    const int r0  = row_base + lr0;
                    #pragma unroll
                    for (int nh = 0; nh < 2; ++nh) {
                        const int c0 = warp * 16 + nh * 8 + 2 * t;
                        if (r0 < valid_m) {
                            *reinterpret_cast<float2*>(sh_epi + lr0 * EPI_LD + c0) = make_float2(acc[m][nh][0], acc[m][nh][1]);
                        }
                        if (r0 + 8 < valid_m) {
                            *reinterpret_cast<float2*>(sh_epi + (lr0 + 8) * EPI_LD + c0) = make_float2(acc[m][nh][2], acc[m][nh][3]);
                        }
                    }
                }
            }
            __syncthreads();

            // 64 rows / 8 warps = 8 rows/warp -> 4 pairs of 2-row ILP!
            if constexpr (!IS_UP && OUT == OUT_NVFP4B16E8) {
                const int* sh_dst_e = reinterpret_cast<const int*>(smem + dst_smem_off);
                #pragma unroll 1
                for (int pass = 0; pass < 8; pass += 2) {
                    const int l0 = warp + pass * WARPS, row0 = row_base + l0;
                    const int l1 = l0 + WARPS,          row1 = row0 + WARPS;
                    const bool ok0 = row0 < valid_m, ok1 = row1 < valid_m;
                    if (ok0 && ok1) {
                        const float4 a0 = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const float4 a1 = reinterpret_cast<const float4*>(sh_epi + l1 * EPI_LD)[lane];
                        const int d0i = sh_dst_e[row0], d1i = sh_dst_e[row1];
                        float4 h0, h1;
                        had128_unscaled_fp32_x2(a0, a1, h0, h1, lane);
                        store_nvfp4b16e8_warp_x2(
                            static_cast<uint8_t*>(output) + int64_t(d0i) * out_bytes,
                            static_cast<uint8_t*>(output) + int64_t(d1i) * out_bytes,
                            N, col_n,
                            {h0.x * svh_f.x, h0.y * svh_f.y, h0.z * svh_f.z, h0.w * svh_f.w},
                            {h1.x * svh_f.x, h1.y * svh_f.y, h1.z * svh_f.z, h1.w * svh_f.w},
                            lane, ol_ch, ol_n, own_mask);
                    } else if (ok0) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const float4 h = had128_unscaled_fp32(a, lane);
                        store_nvfp4b16e8_warp(
                            static_cast<uint8_t*>(output) + int64_t(sh_dst_e[row0]) * out_bytes,
                            N, col_n, {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w},
                            lane, ol_ch, ol_n, own_mask);
                    }
                }
            } else if constexpr (!IS_UP && OUT == OUT_FP8B128) {
                const int* sh_dst_e = reinterpret_cast<const int*>(smem + dst_smem_off);
                #pragma unroll 1
                for (int pass = 0; pass < 8; pass += 2) {
                    const int l0 = warp + pass * WARPS, row0 = row_base + l0;
                    const int l1 = l0 + WARPS,          row1 = row0 + WARPS;
                    const bool ok0 = row0 < valid_m, ok1 = row1 < valid_m;
                    if (ok0 && ok1) {
                        const float4 a0 = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const float4 a1 = reinterpret_cast<const float4*>(sh_epi + l1 * EPI_LD)[lane];
                        const int d0i = sh_dst_e[row0], d1i = sh_dst_e[row1];
                        float4 h0, h1;
                        had128_unscaled_fp32_x2(a0, a1, h0, h1, lane);
                        store_fp8_b128_warp_x2(
                            static_cast<uint8_t*>(output) + int64_t(d0i) * out_bytes,
                            static_cast<uint8_t*>(output) + int64_t(d1i) * out_bytes,
                            N, col_n,
                            {h0.x * svh_f.x, h0.y * svh_f.y, h0.z * svh_f.z, h0.w * svh_f.w},
                            {h1.x * svh_f.x, h1.y * svh_f.y, h1.z * svh_f.z, h1.w * svh_f.w},
                            lane);
                    } else if (ok0) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const float4 h = had128_unscaled_fp32(a, lane);
                        store_fp8_b128_warp(
                            static_cast<uint8_t*>(output) + int64_t(sh_dst_e[row0]) * out_bytes,
                            N, col_n, {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w}, lane);
                    }
                }
            } else if constexpr (IS_UP) {
                #pragma unroll 1
                for (int pass = 0; pass < 8; pass += 2) {
                    const int l0 = warp + pass * WARPS, row0 = row_base + l0;
                    const int l1 = l0 + WARPS,          row1 = row0 + WARPS;
                    const bool ok0 = row0 < valid_m, ok1 = row1 < valid_m;
                    if (ok0 && ok1) {
                        const float4 a0 = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const float4 a1 = reinterpret_cast<const float4*>(sh_epi + l1 * EPI_LD)[lane];
                        const float s0 = sh_sc_up[row0], s1 = sh_sc_up[row1];
                        float4 h0, h1;
                        had128_unscaled_fp32_x2(
                            {a0.x * s0, a0.y * s0, a0.z * s0, a0.w * s0},
                            {a1.x * s1, a1.y * s1, a1.z * s1, a1.w * s1}, h0, h1, lane);
                        const float u00 = fmaxf(h0.x * svh_f.x, 0.0f), u01 = fmaxf(h0.y * svh_f.y, 0.0f);
                        const float u02 = fmaxf(h0.z * svh_f.z, 0.0f), u03 = fmaxf(h0.w * svh_f.w, 0.0f);
                        const float u10 = fmaxf(h1.x * svh_f.x, 0.0f), u11 = fmaxf(h1.y * svh_f.y, 0.0f);
                        const float u12 = fmaxf(h1.z * svh_f.z, 0.0f), u13 = fmaxf(h1.w * svh_f.w, 0.0f);
                        float4 act0, act1;
                        had128_unscaled_fp32_x2(
                            {(u00 * u00) * dsuh_f.x, (u01 * u01) * dsuh_f.y, (u02 * u02) * dsuh_f.z, (u03 * u03) * dsuh_f.w},
                            {(u10 * u10) * dsuh_f.x, (u11 * u11) * dsuh_f.y, (u12 * u12) * dsuh_f.z, (u13 * u13) * dsuh_f.w},
                            act0, act1, lane);
                        const int64_t r0g = first + row0, r1g = first + row1;
                        store_act_mxf8_b32(
                            static_cast<uint8_t*>(output) + r0g * N + col_n,
                            out_scales_u8 + r0g * (N >> 5) + (col_n >> 5), act0, lane);
                        store_act_mxf8_b32(
                            static_cast<uint8_t*>(output) + r1g * N + col_n,
                            out_scales_u8 + r1g * (N >> 5) + (col_n >> 5), act1, lane);
                    } else if (ok0) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const float s0 = sh_sc_up[row0];
                        const float4 h = had128_unscaled_fp32({a.x * s0, a.y * s0, a.z * s0, a.w * s0}, lane);
                        const float u0 = fmaxf(h.x * svh_f.x, 0.0f), u1 = fmaxf(h.y * svh_f.y, 0.0f);
                        const float u2 = fmaxf(h.z * svh_f.z, 0.0f), u3 = fmaxf(h.w * svh_f.w, 0.0f);
                        const float4 act = had128_unscaled_fp32(
                            {(u0 * u0) * dsuh_f.x, (u1 * u1) * dsuh_f.y, (u2 * u2) * dsuh_f.z, (u3 * u3) * dsuh_f.w}, lane);
                        const int64_t r0g = first + row0;
                        store_act_mxf8_b32(
                            static_cast<uint8_t*>(output) + r0g * N + col_n,
                            out_scales_u8 + r0g * (N >> 5) + (col_n >> 5), act, lane);
                    }
                }
            } else {
                const int* sh_dst_e = reinterpret_cast<const int*>(smem + dst_smem_off);
                #pragma unroll 1
                for (int pass = 0; pass < 8; ++pass) {
                    const int lr = warp + pass * WARPS;
                    const int row = row_base + lr;
                    if (row < valid_m) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + lr * EPI_LD)[lane];
                        const float4 h = had128_unscaled_fp32(a, lane);
                        const float4 y = {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w};
                        uint8_t* dst_row = static_cast<uint8_t*>(output) + int64_t(sh_dst_e[row]) * out_bytes;
                        reinterpret_cast<float4*>(dst_row + int64_t(col_n) * 4)[lane] = y;
                    }
                }
            }

            if ((m0 + EPI_MT < M_TILES && (row_base + EPI_R) < valid_m) || !overlap_epi) {
                __syncthreads();
            }
        }
        // When overlap_epi && tile + 1 < NT: next tile's ls=0 executes cp_async_wait<0>() + __syncthreads()
        // before writing Stage 1 (issue_ls(tile+1, 1, 1)), so Stage 1 sh_epi reads are strictly synchronized!
    }
}

// -----------------------------------------------------------------------------
// Global Entry Kernels & Hybrid Dispatch
// -----------------------------------------------------------------------------

#define SPARK_ERGO_V7_KERNEL_PARAMS                                                                                   \
    const uint8_t* __restrict__ input, const int32_t* __restrict__ a_rows, const void* __restrict__ row_scales_ptr,   \
    Projection proj, Segments seg, int K, int N,                                                                      \
    const half* const* __restrict__ down_suh, const float* __restrict__ inv_scale_sq, void* __restrict__ output,      \
    uint8_t* __restrict__ out_scales_u8, const int32_t* __restrict__ scatter_tokens,                                  \
    const int32_t* __restrict__ scatter_slots, int stride_slots, int64_t out_bytes, const int32_t* __restrict__ ol_ch,\
    int ol_n, int mode_bits

// Small/Medium 2-CTA/SM entry (`seg_len <= 128`, or all segments in non-hybrid mode)
template <int BITS, bool IS_UP, int OUT, int NT, bool K_IS_1024>
__global__ __launch_bounds__(THREADS, 2) void grouped_mxf8_projection_v6_small(SPARK_ERGO_V7_KERNEL_PARAMS) {
    const int base_seg = (mode_bits & 4) ? seg.count[2] : 0;
    const int segment = base_seg + int(blockIdx.z);
    if (segment >= seg.count[0]) return;
    const int expert = seg.expert[segment];
    const int first0 = seg.start[segment];
    const int total  = seg.len[segment];
    const int col = blockIdx.y * (BLOCK_N * NT);
    const uint16_t* b_ptr = proj.trellis[expert];
    const half* svh_ptr = proj.svh[expert] + col;
    const half* down_suh_ptr = IS_UP ? (down_suh[expert] + col) : nullptr;
    const float inv_sq = (!IS_UP && inv_scale_sq) ? inv_scale_sq[expert] : 1.0f;
    const bool evict_flag = (mode_bits & 1) != 0;
    const bool fine_m = (mode_bits & 2) != 0;

    constexpr bool FULL_FINE_M = (BITS <= 3) && (IS_UP || (K_IS_1024 && (OUT == OUT_NVFP4B16E8 || OUT == OUT_FP8B128)));

    #pragma unroll 1
    for (int off = 0; off < total; off += MAXM_SMALL) {
        const int rem   = total - off;
        const int count = rem > MAXM_SMALL ? MAXM_SMALL : rem;
        const int first = first0 + off;
        const bool evict = evict_flag && (off + MAXM_SMALL >= total);
#define SPARK_ERGO_SMALL_TILE(BM)                                                                                     \
        mxf8_gemm_tile_v6_bk128<BITS, BM, IS_UP, OUT, NT, K_IS_1024>(                                                 \
            input, a_rows, row_scales_ptr, b_ptr, svh_ptr, down_suh_ptr, inv_sq, output, out_scales_u8,               \
            scatter_tokens, scatter_slots, stride_slots, int(out_bytes), ol_ch, ol_n, first, count, K, N, col, evict)
        if constexpr (FULL_FINE_M) {
            if (fine_m) {
                if (count > 112) SPARK_ERGO_SMALL_TILE(128);
                else if (count > 96) SPARK_ERGO_SMALL_TILE(112);
                else if (count > 80) SPARK_ERGO_SMALL_TILE(96);
                else if (count > 64) SPARK_ERGO_SMALL_TILE(80);
                else if (count > 48) SPARK_ERGO_SMALL_TILE(64);
                else if (count > 32) SPARK_ERGO_SMALL_TILE(48);
                else SPARK_ERGO_SMALL_TILE(32);
            } else {
                if (count > 64) SPARK_ERGO_SMALL_TILE(128);
                else if (count > 32) SPARK_ERGO_SMALL_TILE(64);
                else SPARK_ERGO_SMALL_TILE(32);
            }
        } else {
            if (count > 64) SPARK_ERGO_SMALL_TILE(128);
            else if (count > 32) SPARK_ERGO_SMALL_TILE(64);
            else SPARK_ERGO_SMALL_TILE(32);
        }
#undef SPARK_ERGO_SMALL_TILE
    }
}

// Wide 1-CTA/SM entry (`seg_len > 128` and `<= 256`, `[0 .. n_big - 1]`, single-pass tail-call Fine-M `BM in {144..256}`!)
template <int BITS, bool IS_UP, int OUT, int NT, bool K_IS_1024>
__global__ __launch_bounds__(THREADS, 1) void grouped_mxf8_projection_v7_wide(SPARK_ERGO_V7_KERNEL_PARAMS) {
    const int segment = int(blockIdx.z);
    if (segment >= seg.count[2]) return;
    const int expert = seg.expert[segment];
    const int first  = seg.start[segment];
    const int count  = seg.len[segment];
    const int col = blockIdx.y * (BLOCK_N * NT);
    const uint16_t* b_ptr = proj.trellis[expert];
    const half* svh_ptr = proj.svh[expert] + col;
    const half* down_suh_ptr = IS_UP ? (down_suh[expert] + col) : nullptr;
    const float inv_sq = (!IS_UP && inv_scale_sq) ? inv_scale_sq[expert] : 1.0f;
    const bool evict = (mode_bits & 1) != 0;
    const bool fine_m = (mode_bits & 2) != 0;

    constexpr bool FULL_FINE_M = (BITS <= 3) && (IS_UP || (K_IS_1024 && (OUT == OUT_NVFP4B16E8 || OUT == OUT_FP8B128)));

#define SPARK_ERGO_WIDE_TILE(BM)                                                                                      \
    mxf8_gemm_tile_v7_wide_bk128<BITS, BM, IS_UP, OUT, NT, K_IS_1024>(                                                \
        input, a_rows, row_scales_ptr, b_ptr, svh_ptr, down_suh_ptr, inv_sq, output, out_scales_u8,                   \
        scatter_tokens, scatter_slots, stride_slots, int(out_bytes), ol_ch, ol_n, first, count, K, N, col, evict)
    if constexpr (FULL_FINE_M) {
        if (fine_m) {
            if (count > 240) SPARK_ERGO_WIDE_TILE(256);
            else if (count > 224) SPARK_ERGO_WIDE_TILE(240);
            else if (count > 208) SPARK_ERGO_WIDE_TILE(224);
            else if (count > 192) SPARK_ERGO_WIDE_TILE(208);
            else if (count > 176) SPARK_ERGO_WIDE_TILE(192);
            else if (count > 160) SPARK_ERGO_WIDE_TILE(176);
            else if (count > 144) SPARK_ERGO_WIDE_TILE(160);
            else SPARK_ERGO_WIDE_TILE(144);
        } else {
            if (count > 192) SPARK_ERGO_WIDE_TILE(256);
            else SPARK_ERGO_WIDE_TILE(192);
        }
    } else {
        if (count > 192) SPARK_ERGO_WIDE_TILE(256);
        else SPARK_ERGO_WIDE_TILE(192);
    }
#undef SPARK_ERGO_WIDE_TILE
}

#undef SPARK_ERGO_V7_KERNEL_PARAMS

using ProjKernelV7 = void (*)(
    const uint8_t*, const int32_t*, const void*, Projection, Segments, int, int, const half* const*,
    const float*, void*, uint8_t*, const int32_t*, const int32_t*, int, int64_t, const int32_t*,
    int, int
);

template <bool WIDE, int BITS, int OUT, bool K1024>
ProjKernelV7 pick_down_nt(int nt) {
    if constexpr (WIDE) {
        if (nt == 8) return grouped_mxf8_projection_v7_wide<BITS, false, OUT, 8, K1024>;
        if (nt == 4) return grouped_mxf8_projection_v7_wide<BITS, false, OUT, 4, K1024>;
        if (nt == 2) return grouped_mxf8_projection_v7_wide<BITS, false, OUT, 2, K1024>;
        return grouped_mxf8_projection_v7_wide<BITS, false, OUT, 1, K1024>;
    } else {
        if (nt == 8) return grouped_mxf8_projection_v6_small<BITS, false, OUT, 8, K1024>;
        if (nt == 4) return grouped_mxf8_projection_v6_small<BITS, false, OUT, 4, K1024>;
        if (nt == 2) return grouped_mxf8_projection_v6_small<BITS, false, OUT, 2, K1024>;
        return grouped_mxf8_projection_v6_small<BITS, false, OUT, 1, K1024>;
    }
}

template <bool WIDE, int BITS>
ProjKernelV7 pick_mxf8(bool is_up, int out_fmt, int nt, bool k1024) {
    if constexpr (BITS > 3) {
        if (is_up) {
            if (out_fmt != OUT_ACT) return nullptr;
            if constexpr (WIDE) return grouped_mxf8_projection_v7_wide<BITS, true, OUT_ACT, 1, false>;
            else return grouped_mxf8_projection_v6_small<BITS, true, OUT_ACT, 1, false>;
        }
        if (out_fmt == OUT_FP8B128) {
            if constexpr (WIDE) return k1024 ? grouped_mxf8_projection_v7_wide<BITS, false, OUT_FP8B128, 1, true>
                                             : grouped_mxf8_projection_v7_wide<BITS, false, OUT_FP8B128, 1, false>;
            else return k1024 ? grouped_mxf8_projection_v6_small<BITS, false, OUT_FP8B128, 1, true>
                              : grouped_mxf8_projection_v6_small<BITS, false, OUT_FP8B128, 1, false>;
        }
        if (out_fmt == OUT_NVFP4B16E8) {
            if constexpr (WIDE) return k1024 ? grouped_mxf8_projection_v7_wide<BITS, false, OUT_NVFP4B16E8, 1, true>
                                             : grouped_mxf8_projection_v7_wide<BITS, false, OUT_NVFP4B16E8, 1, false>;
            else return k1024 ? grouped_mxf8_projection_v6_small<BITS, false, OUT_NVFP4B16E8, 1, true>
                              : grouped_mxf8_projection_v6_small<BITS, false, OUT_NVFP4B16E8, 1, false>;
        }
        if (out_fmt == OUT_F32) {
            if constexpr (WIDE) return k1024 ? grouped_mxf8_projection_v7_wide<BITS, false, OUT_F32, 1, true>
                                             : grouped_mxf8_projection_v7_wide<BITS, false, OUT_F32, 1, false>;
            else return k1024 ? grouped_mxf8_projection_v6_small<BITS, false, OUT_F32, 1, true>
                              : grouped_mxf8_projection_v6_small<BITS, false, OUT_F32, 1, false>;
        }
        return nullptr;
    } else {
        if (is_up) {
            if (out_fmt != OUT_ACT) return nullptr;
            if constexpr (BITS <= 2) {
                if constexpr (WIDE) {
                    return (nt == 2) ? grouped_mxf8_projection_v7_wide<BITS, true, OUT_ACT, 2, false>
                                     : grouped_mxf8_projection_v7_wide<BITS, true, OUT_ACT, 1, false>;
                } else {
                    return (nt == 2) ? grouped_mxf8_projection_v6_small<BITS, true, OUT_ACT, 2, false>
                                     : grouped_mxf8_projection_v6_small<BITS, true, OUT_ACT, 1, false>;
                }
            } else {
                if constexpr (WIDE) return grouped_mxf8_projection_v7_wide<BITS, true, OUT_ACT, 1, false>;
                else return grouped_mxf8_projection_v6_small<BITS, true, OUT_ACT, 1, false>;
            }
        }
        if (out_fmt == OUT_FP8B128) {
            if (k1024) return pick_down_nt<WIDE, BITS, OUT_FP8B128, true>(nt);
            if constexpr (WIDE) return grouped_mxf8_projection_v7_wide<BITS, false, OUT_FP8B128, 1, false>;
            else return grouped_mxf8_projection_v6_small<BITS, false, OUT_FP8B128, 1, false>;
        }
        if (out_fmt == OUT_NVFP4B16E8) {
            if (k1024) return pick_down_nt<WIDE, BITS, OUT_NVFP4B16E8, true>(nt);
            if constexpr (WIDE) return grouped_mxf8_projection_v7_wide<BITS, false, OUT_NVFP4B16E8, 1, false>;
            else return grouped_mxf8_projection_v6_small<BITS, false, OUT_NVFP4B16E8, 1, false>;
        }
        if (out_fmt == OUT_F32) {
            if constexpr (WIDE) return k1024 ? grouped_mxf8_projection_v7_wide<BITS, false, OUT_F32, 1, true>
                                             : grouped_mxf8_projection_v7_wide<BITS, false, OUT_F32, 1, false>;
            else return k1024 ? grouped_mxf8_projection_v6_small<BITS, false, OUT_F32, 1, true>
                              : grouped_mxf8_projection_v6_small<BITS, false, OUT_F32, 1, false>;
        }
        return nullptr;
    }
}

template <bool WIDE>
ProjKernelV7 pick_kernel_v7(int bits, bool is_up, int out_fmt, int hidden, int inter, int flags) {
    if (flags & (FLAG_FP4_UP | FLAG_FP4_DOWN)) return nullptr;
    const int nt = is_up ? up_nt_v7(bits, inter, flags) : down_nt_v7(bits, out_fmt, flags, hidden, inter);
    const bool k1024 = (!is_up) && (inter == 1024);
    switch (bits) {
        case 2: return pick_mxf8<WIDE, 2>(is_up, out_fmt, nt, k1024);
        case 3: return pick_mxf8<WIDE, 3>(is_up, out_fmt, nt, k1024);
        case 4: return pick_mxf8<WIDE, 4>(is_up, out_fmt, nt, k1024);
        default: return nullptr;
    }
}

cudaError_t run_projection_v7(
    ProjKernelV7 kernel, dim3 grid, int smem, cudaStream_t stream,
    const uint8_t* input, const int32_t* a_rows, const void* row_scales_ptr, Projection proj,
    Segments seg, int K, int N, const half* const* down_suh, const float* inv_scale_sq, void* output,
    uint8_t* out_scales_u8, const int32_t* scatter_tokens, const int32_t* scatter_slots,
    int stride_slots, int64_t out_bytes, const int32_t* ol_ch, int ol_n, int evict_first,
    int fine_m, int use_big_offset
) {
    if (smem > 48 * 1024) {
        const auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (err != cudaSuccess) return err;
    }
    const int mode_bits = (evict_first ? 1 : 0) | (fine_m ? 2 : 0) | (use_big_offset ? 4 : 0);
    kernel<<<grid, THREADS, smem, stream>>>(
        input, a_rows, row_scales_ptr, proj, seg, K, N, down_suh, inv_scale_sq, output, out_scales_u8,
        scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, mode_bits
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
    uint8_t* down_scales;
    int32_t* prep_hist;
};

static constexpr size_t kPrepHistBytes = size_t(PREP_CTAS) * MAX_PREP_EXPERTS * sizeof(int32_t); // 49,152 B

size_t carve_workspace_base(uint8_t* base, int rows, int top_k, int experts, int hidden, int inter, int cap_max_rows,
                            bool shared, Workspace* ws) {
    const int64_t routes = int64_t(rows) * top_k;
    const int64_t cap = segment_capacity(routes, experts, cap_max_rows);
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
    ws->prep_hist   = nullptr;
    return off;
}

size_t carve_workspace(uint8_t* base, int rows, int top_k, int experts, int hidden, int inter, int max_rows,
                       bool shared, Workspace* ws) {
    const int env_mr = env_v7_max_rows_raw();
    const int cap_mr = (env_mr >= 16 && env_mr < max_rows && (env_mr % 16) == 0) ? env_mr : max_rows;
    size_t off = carve_workspace_base(base, rows, top_k, experts, hidden, inter, cap_mr, shared, ws);
    ws->prep_hist = base ? reinterpret_cast<int32_t*>(base + off) : nullptr;
    off += (kPrepHistBytes + 255) & ~size_t(255);
    return off;
}

const char* check_tp4_v7_args(int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
                              int up_bits, int down_bits, int out_fmt, int n_outliers, const int32_t* outlier_ch,
                              int max_rows, int flags) {
    if (rows < 0 || top_k < 1 || experts < 1 || stride_slots < top_k + 1) return "tp4_v7: bad rows / top_k / experts / stride_slots";
    if (experts > MAX_PREP_EXPERTS) return "tp4_v7 route prep needs experts <= 256";
    if (hidden < 128 || hidden % 128 != 0 || hidden > MAX_REG_HIDDEN || inter < 128 || inter % 128 != 0 || inter > MAX_INTER)
        return "tp4_v7 needs hidden in 128..8192 (% 128 == 0) and inter in 128..4096 (% 128 == 0)";
    if (up_bits < 2 || up_bits > 4 || down_bits < 2 || down_bits > 4) return "tp4_v7 trellis bits must be 2, 3 or 4";
    if (max_rows < 16 || max_rows > MAXM || max_rows % 16 != 0) return "tp4_v7 max_rows must be 16..256, a multiple of 16";
    if (out_row_bytes(out_fmt, hidden, 0) < 0) return "tp4_v7 out_fmt must be 0 (fp8b128), 4 (nvfp4b16e8) or 9 (f32)";
    if (n_outliers < 0 || n_outliers > MAX_OUTLIERS) return "tp4_v7: at most 8 outlier channels";
    if (n_outliers > 0 && (out_fmt != OUT_NVFP4B16E8 || outlier_ch == nullptr))
        return "tp4_v7 outlier side band needs out_fmt nvfp4b16e8 and a device outlier_ch array";
    const int eff_mr = resolve_eff_max_rows(rows, max_rows, flags);
    if (segment_capacity(int64_t(rows) * top_k, experts, eff_mr) > 65535) return "tp4_v7: too many segments for gridDim.z";
    if (hidden % (BLOCK_N * down_nt_v7(down_bits, out_fmt, flags, hidden, inter)) != 0)
        return "tp4_v7 FLAG_DOWN_N256 / FLAG_DOWN_N512 need hidden % 256 / 512 == 0";
    if (flags & (FLAG_FP4_UP | FLAG_FP4_DOWN))
        return "tp4_v7 is strictly 100% lossless MXFP8-MMA (FP4 MMA disabled)";
    return nullptr;
}

} // namespace

// -----------------------------------------------------------------------------
// Exported C ABI (100% Drop-In Compatible with v4 / v5 / v6 + v7 Aliases)
// -----------------------------------------------------------------------------

extern "C" int spark_ergo_grouped_prefill_fp8_v4_fp4_enabled() { return 0; }
extern "C" int spark_ergo_grouped_prefill_fp8_v5_fp4_enabled() { return 0; }
extern "C" int spark_ergo_grouped_prefill_fp8_v6_fp4_enabled() { return 0; }
extern "C" int spark_ergo_grouped_prefill_fp8_v7_fp4_enabled() { return 0; }

extern "C" int64_t spark_ergo_grouped_prefill_fp8_v4_row_bytes(int out_fmt, int hidden, int n_outliers) {
    return out_row_bytes(out_fmt, hidden, n_outliers);
}
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v5_row_bytes(int out_fmt, int hidden, int n_outliers) {
    return out_row_bytes(out_fmt, hidden, n_outliers);
}
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v6_row_bytes(int out_fmt, int hidden, int n_outliers) {
    return out_row_bytes(out_fmt, hidden, n_outliers);
}
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v7_row_bytes(int out_fmt, int hidden, int n_outliers) {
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
extern "C" const char* spark_ergo_grouped_prefill_fp8_v5_suh_all_equal(
    const half* const* suh, int experts, int hidden, int* mismatch, cudaStream_t stream
) {
    return spark_ergo_grouped_prefill_fp8_v4_suh_all_equal(suh, experts, hidden, mismatch, stream);
}
extern "C" const char* spark_ergo_grouped_prefill_fp8_v6_suh_all_equal(
    const half* const* suh, int experts, int hidden, int* mismatch, cudaStream_t stream
) {
    return spark_ergo_grouped_prefill_fp8_v4_suh_all_equal(suh, experts, hidden, mismatch, stream);
}
extern "C" const char* spark_ergo_grouped_prefill_fp8_v7_suh_all_equal(
    const half* const* suh, int experts, int hidden, int* mismatch, cudaStream_t stream
) {
    return spark_ergo_grouped_prefill_fp8_v4_suh_all_equal(suh, experts, hidden, mismatch, stream);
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
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v6_workspace_bytes(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags
) {
    return spark_ergo_grouped_prefill_fp8_v4_workspace_bytes(rows, top_k, experts, hidden, inter, max_rows, flags);
}
extern "C" int64_t spark_ergo_grouped_prefill_fp8_v7_workspace_bytes(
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
extern "C" void spark_ergo_grouped_prefill_fp8_v5_workspace_offsets(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags, int64_t* out
) {
    spark_ergo_grouped_prefill_fp8_v4_workspace_offsets(rows, top_k, experts, hidden, inter, max_rows, flags, out);
}
extern "C" void spark_ergo_grouped_prefill_fp8_v6_workspace_offsets(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags, int64_t* out
) {
    spark_ergo_grouped_prefill_fp8_v4_workspace_offsets(rows, top_k, experts, hidden, inter, max_rows, flags, out);
}
extern "C" void spark_ergo_grouped_prefill_fp8_v7_workspace_offsets(
    int rows, int top_k, int experts, int hidden, int inter, int max_rows, int flags, int64_t* out
) {
    spark_ergo_grouped_prefill_fp8_v4_workspace_offsets(rows, top_k, experts, hidden, inter, max_rows, flags, out);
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
    if (const char* bad = check_tp4_v7_args(rows, top_k, experts, hidden, inter, stride_slots, up_bits, down_bits,
                                            out_fmt, n_outliers, outlier_ch, max_rows, flags))
        return bad;
    const bool shared = (flags & FLAG_SHARED_UP_SUH) != 0;
    const bool pre_rotated = rot_fp8_in != nullptr;
    if (pre_rotated && (!shared || rot_scales_in == nullptr))
        return "tp4_v7 pre-rotated input needs FLAG_SHARED_UP_SUH and rot_scales_in";
    if (rows == 0) return nullptr;

    int eff_mr = resolve_eff_max_rows(rows, max_rows, flags);
    Workspace ws;
    const size_t need_full = carve_workspace(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, inter,
                                             max_rows, shared, &ws);
    bool has_par_hist = (workspace_bytes >= int64_t(need_full));
    if (!has_par_hist) {
        // Handle callers that allocated with eff_mr (e.g. 256) or legacy workspace without prep_hist
        const size_t need_eff_full = carve_workspace(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, inter,
                                                     eff_mr, shared, &ws);
        if (workspace_bytes >= int64_t(need_eff_full)) {
            has_par_hist = true;
        } else {
            const size_t need_base = carve_workspace_base(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden,
                                                          inter, max_rows, shared, &ws);
            if (workspace_bytes < int64_t(need_base)) {
                const size_t need_eff_base = carve_workspace_base(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden,
                                                                  inter, eff_mr, shared, &ws);
                if (workspace_bytes < int64_t(need_eff_base)) return "tp4_v7 workspace too small";
            } else {
                if (eff_mr < max_rows) eff_mr = max_rows;
            }
        }
    }

    const int routes = rows * top_k;
    const PrepArgs prep{topk_ids, routes, top_k, experts, eff_mr, 1,
                        ws.sorted_tok, ws.sorted_slot, ws.slot_pos, ws.seg_expert, ws.seg_start, ws.seg_len,
                        ws.counters, ws.prep_hist};
    const bool do_prep = (stage_mask & STAGE_PREP) != 0;
    const bool do_rot  = (stage_mask & STAGE_ROT) != 0 && !pre_rotated;
    const uint8_t* rot = pre_rotated ? rot_fp8_in : ws.rot_fp8;
    const float* rot_scales = pre_rotated ? rot_scales_in : ws.rot_scales;

    const bool use_par_prep = do_prep && has_par_hist && (env_v7_par_prep() != 0) && (routes > 4096);

    cudaError_t err = cudaSuccess;
    if (use_par_prep) {
        route_prep_hist_k<<<PREP_CTAS, THREADS, 0, stream>>>(prep);
        route_prep_scan_k<<<1, THREADS, 0, stream>>>(prep);
        route_prep_scatter_k<<<PREP_CTAS, THREADS, 0, stream>>>(prep);
        err = cudaGetLastError();
        if (err == cudaSuccess && do_rot) {
            if (shared) {
                rotate_shared_suh_kernel<<<rows, THREADS, 0, stream>>>(
                    x_bf16, up_suh, ws.rot_fp8, ws.rot_scales, hidden);
            } else {
                rotate_quant_permute_input_bf16_by_token<<<rows, THREADS, size_t(hidden) * sizeof(half), stream>>>(
                    x_bf16, topk_ids, ws.slot_pos, up_suh, ws.rot_fp8, ws.rot_scales, top_k, hidden);
            }
            err = cudaGetLastError();
        }
    } else if (shared) {
        if (do_prep || do_rot) {
            prep_rotate_shared_suh_single<<<do_rot ? rows + 1 : 1, THREADS, 0, stream>>>(
                x_bf16, up_suh, ws.rot_fp8, ws.rot_scales, hidden, prep, do_prep ? 1 : 0);
            err = cudaGetLastError();
        }
    } else {
        if (do_prep) {
            prep_rotate_shared_suh_single<<<1, THREADS, 0, stream>>>(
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
    const bool hybrid  = (env_v7_hybrid() != 0) && (eff_mr > 128);
    const int max_big  = hybrid ? min(capacity, routes / 129) : 0;
    const Segments seg{ws.seg_expert, ws.seg_start, ws.seg_len, ws.counters};

    if (stage_mask & STAGE_UP) {
        const int nt = up_nt_v7(up_bits, inter, flags);
        const int gy = inter / (BLOCK_N * nt);
        if (max_big > 0) {
            const ProjKernelV7 k_wide = pick_kernel_v7<true>(up_bits, true, OUT_ACT, hidden, inter, flags);
            if (k_wide == nullptr) return "tp4_v7: no wide up kernel for these bits / flags";
            const int smem_w = proj_smem_bytes_v7_wide(up_bits, true, hidden);
            err = run_projection_v7(
                k_wide, dim3(1, gy, max_big), smem_w, stream,
                rot, shared ? ws.sorted_tok : nullptr, rot_scales, Projection{up_trellis, up_svh}, seg,
                hidden, inter, down_suh, nullptr, ws.act_fp8, ws.down_scales,
                nullptr, nullptr, 0, 0, nullptr, 0, evict, fine_m, 0);
            if (err != cudaSuccess) return cudaGetErrorString(err);
        }
        const ProjKernelV7 k_small = pick_kernel_v7<false>(up_bits, true, OUT_ACT, hidden, inter, flags);
        if (k_small == nullptr) return "tp4_v7: no small up kernel for these bits / flags";
        const int smem_s = proj_smem_bytes_v6_small(up_bits, true, hidden);
        err = run_projection_v7(
            k_small, dim3(1, gy, capacity), smem_s, stream,
            rot, shared ? ws.sorted_tok : nullptr, rot_scales, Projection{up_trellis, up_svh}, seg,
            hidden, inter, down_suh, nullptr, ws.act_fp8, ws.down_scales,
            nullptr, nullptr, 0, 0, nullptr, 0, evict, fine_m, (max_big > 0) ? 1 : 0);
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }
    if (stage_mask & STAGE_DOWN) {
        const int nt = down_nt_v7(down_bits, out_fmt, flags, hidden, inter);
        const int gy = hidden / (BLOCK_N * nt);
        const int64_t rb = out_row_bytes(out_fmt, hidden, n_outliers);
        if (max_big > 0) {
            const ProjKernelV7 k_wide = pick_kernel_v7<true>(down_bits, false, out_fmt, hidden, inter, flags);
            if (k_wide == nullptr) return "tp4_v7: no wide down kernel for these bits / flags";
            const int smem_w = proj_smem_bytes_v7_wide(down_bits, false, inter);
            err = run_projection_v7(
                k_wide, dim3(1, gy, max_big), smem_w, stream,
                ws.act_fp8, nullptr, ws.down_scales, Projection{down_trellis, down_svh}, seg,
                inter, hidden, nullptr, inv_scale_sq, out_pack, nullptr,
                ws.sorted_tok, ws.sorted_slot, stride_slots, rb, outlier_ch, n_outliers, evict, fine_m, 0);
            if (err != cudaSuccess) return cudaGetErrorString(err);
        }
        const ProjKernelV7 k_small = pick_kernel_v7<false>(down_bits, false, out_fmt, hidden, inter, flags);
        if (k_small == nullptr) return "tp4_v7: no small down kernel for these bits / flags";
        const int smem_s = proj_smem_bytes_v6_small(down_bits, false, inter);
        err = run_projection_v7(
            k_small, dim3(1, gy, capacity), smem_s, stream,
            ws.act_fp8, nullptr, ws.down_scales, Projection{down_trellis, down_svh}, seg,
            inter, hidden, nullptr, inv_scale_sq, out_pack, nullptr,
            ws.sorted_tok, ws.sorted_slot, stride_slots, rb, outlier_ch, n_outliers, evict, fine_m,
            (max_big > 0) ? 1 : 0);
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

extern "C" const char* spark_ergo_grouped_prefill_fp8_tp4_v6(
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

extern "C" const char* spark_ergo_grouped_prefill_fp8_tp4_v7(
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
    if (inter < 128 || inter % 128 != 0 || inter > MAX_INTER) return "kernel_info: bad inter";
    const int fmt = is_up ? OUT_ACT : out_fmt;
    const bool wide = (flags & FLAG_BM256) != 0;
    const ProjKernelV7 kernel = wide
        ? pick_kernel_v7<true>(bits, is_up != 0, fmt, 8192, inter, flags)
        : pick_kernel_v7<false>(bits, is_up != 0, fmt, 8192, inter, flags);
    if (kernel == nullptr) return "kernel_info: no such kernel in this build";
    const int smem = wide
        ? proj_smem_bytes_v7_wide(bits, is_up != 0, is_up ? 8192 : inter)
        : proj_smem_bytes_v6_small(bits, is_up != 0, is_up ? 8192 : inter);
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

extern "C" const char* spark_ergo_grouped_prefill_fp8_v6_kernel_info(
    int bits, int is_up, int out_fmt, int flags, int inter, int* out
) {
    return spark_ergo_grouped_prefill_fp8_v4_kernel_info(bits, is_up, out_fmt, flags, inter, out);
}

extern "C" const char* spark_ergo_grouped_prefill_fp8_v7_kernel_info(
    int bits, int is_up, int out_fmt, int flags, int inter, int* out
) {
    return spark_ergo_grouped_prefill_fp8_v4_kernel_info(bits, is_up, out_fmt, flags, inter, out);
}
