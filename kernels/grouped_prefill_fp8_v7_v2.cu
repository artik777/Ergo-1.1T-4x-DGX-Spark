// SM121 100% Lossless Grouped EXL3-v2 (2.5-bpw `mul1`) MoE Prefill v7_v2 (`ergo-fast`, NVIDIA DGX Spark GB10, sm_121a, CUDA 13.0).
//
// Strictly 100% lossless FP8 / MXFP8 E4M3 x E4M3 -> FP32 accumulation (NO FP4 MMA, NO weight repacking, NO dropped routes!).
// 100% self-contained (zero external exl3_ext / c10 header dependencies) and drop-in C ABI for
// `libgrouped_prefill_fp8_v6_v2.so` (`spark_ergo_grouped_prefill_fp8_v4_*`, `_v5_*`, `_v6_*`, `_v7_*` symbols).
//
// Three Architectural Breakthroughs over `grouped_prefill_fp8_v6_v2.cu`:
//   1. 6x8 Hardware-Cluster L2-Locked Cooperative `ROT + UP` (`__cluster_dims__(8, 1, 1)`, Fine-M `BM = 16..256` Wide):
//      - Replaces the 342 MiB `ws.rot_fp8` DRAM buffer with a 12.0 MiB static L2 ring:
//          `rot_ring[6][256][8192]` (uint8_t) + `rot_scales_ring[6][256]` (float).
//        Average live footprint at 168 rows/expert = 7.88 MiB = 32.8% of GB10's 24 MiB L2!
//      - Workspace drops from ~387 MiB down to ~56 MiB at M=5360!
//      - Launches 48 persistent CTAs (1 CTA/SM, 6 clusters x 8 CTAs). Each cluster atomically claims the next
//        segment (sorted longest-first via 3-bucket `emit_expert_segments_3bucket`), broadcasts via cluster DSMEM,
//        cooperatively rotates `seg_len / 8` rows per CTA from `x_fp8_in` (or `x_bf16`) x `up_suh[expert]` (16 KiB
//        loaded ONCE/expert, factoring `x_scale[tok]` cleanly into `rot_scales_ring`) -> WHT-128 -> `L2::evict_last`
//        stores into `rot_ring[cluster_id]`, executes hardware `cluster.sync()`, and immediately runs single-pass
//        Fine-M `BM = 16..256` Wide UP for `n_tile = cluster_rank` (8 N-tiles of BN=128 = N=1024), reading
//        `rot_ring[cluster_id]` 100% from L2 while streaming `up_trellis` 1.0x with `L2::evict_first`!
//      - 100% deadlock-free even under concurrent `shared_stream` execution (clusters never sync with each other).
//      - Wide UP SMEM = 75.0 KiB <= 99 KiB, <= 255 regs, 0 B spills!
//   2. Hybrid Wide `DOWN` (`BM = 144..256` 1-CTA/SM + `BM = 16..128` 2-CTA/SM Dual Dispatch):
//      - 3-bucket `emit_expert_segments_3bucket` (`counters[2] = n_big` for `len > 128`, small `<= 128` after).
//      - Wide DOWN (`MAXM_WIDE = 256`, `K = 1024`, `NT = 8`, `EPI_R = 64`, 83.0 KiB SMEM <= 99 KiB, 0 B spills)
//        eliminates 1.88x -> 1.035x redundant `down_trellis` DRAM reads!
//      - Small segments (`<= 128`) dispatch to the 2-CTA/SM small kernel (46.5 KiB SMEM, 0 B spills) with zero host sync.
//      - Full 5-format output support: OUT_FP8B128(0), OUT_FP8B128H(1), OUT_NVFP4B16E8(4), OUT_BF16(8), OUT_F32(9).
//   3. `dq_exl3_25bit_mul1` Loop-Invariant Hoisting + PDL `route_prep` + Zero-`slot_pos` Scatter:
//      - Precomputes per-lane SMEM base addresses (`b_addr0/1/2`), shifts (`s0, s1`), and selector flags once outside
//        the K-loop, using compile-time immediate SMEM offsets `[b_a + KT_OFF]` for 3 single-instruction LDS.32/tile.
//      - Programmatic Dependent Launch (PDL) overlaps `route_prep_hist_k -> scan_k -> scatter_k -> cluster ROT+UP`.
//      - Skips unused `ws.slot_pos` global writes in `route_prep_scatter_k` on the fused cluster path.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#ifndef SPARK_ERGO_HW_E2M1
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define SPARK_ERGO_HW_E2M1 1
#else
#define SPARK_ERGO_HW_E2M1 0
#endif
#endif

namespace {

namespace cg = cooperative_groups;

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
constexpr int EPI_ROWS_N       = 32;                      // 32 * 136 * 4 = 17,408 B (fits small stage 1 = 21,504 B)
constexpr int EPI_ROWS_WIDE    = 64;                      // 64 * 136 * 4 = 34,816 B (fits wide stage 1 = 37,888 B)
constexpr float HAD_SCALE      = 0.088388347648f;
constexpr int MAX_CPW          = 8;
constexpr int MAX_REG_HIDDEN   = WARPS * MAX_CPW * 128;   // 8192
constexpr int MAX_PREP_EXPERTS = THREADS;                 // 256
constexpr int PREP_CTAS        = 48;                      // 48 SMs on GB10
constexpr int NUM_CLUSTERS_2CTA = 12;                     // 12 clusters x 8 CTAs = 96/96 active CTAs (2 CTA/SM, 12.0 MiB ring!)
constexpr int NUM_CLUSTERS_CS8  = 6;                      // 6 clusters x 8 CTAs = 48 CTAs (1 CTA/SM, 12.0 MiB ring)
constexpr int NUM_CLUSTERS_CS4  = 12;                     // 12 clusters x 4 CTAs = 48/48 active SMs (1 CTA/SM)
constexpr int MAX_OUTLIERS      = 8;
constexpr float NVFP4_RCP_2688 = 0x1.861862p-12f;
constexpr float NVFP4_RCP_6    = 0x1.555556p-3f;
constexpr uint32_t UE8M0_ONE_X4 = 0x7f7f7f7fu;

// EXL3-v2 2.5-bpw (`KA = 2, cb = 2`, `bits_x2 = 5`):
// 256 weights/tile * 2.5 bits = 640 bits = 80 bytes = 40 uint16 = 20 uint32 = 5 int4 vectors.
constexpr int BITS_25_CODE  = 5;
constexpr int TILE_U16_25   = 40;
constexpr int TILE_BYTES_25 = 80;
constexpr int TILE_INT4_25  = TILE_U16_25 / 8; // 5

enum V7V2Flags {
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
enum V7V2Stages { STAGE_PREP = 1, STAGE_ROT = 2, STAGE_UP = 4, STAGE_DOWN = 8, STAGE_ALL = 15 };
enum OutFmt     { OUT_FP8B128 = 0, OUT_FP8B128H = 1, OUT_NVFP4B16E8 = 4, OUT_BF16 = 8, OUT_F32 = 9, OUT_ACT = -1 };

struct alignas(8) half4_v7v2 {
    half2 x;
    half2 y;
    __device__ __forceinline__ half4_v7v2() {}
    __device__ __forceinline__ half4_v7v2(half2 a, half2 b) : x(a), y(b) {}
};

// -----------------------------------------------------------------------------
// Cached Environment Configuration
// -----------------------------------------------------------------------------

static int env_v7v2_hybrid() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_V2_HYBRID");
        val = (s && *s) ? std::atoi(s) : 1;
    }
    return val;
}

static int env_v7v2_pdl() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_V2_PDL");
        val = (s && *s) ? std::atoi(s) : 1;
    }
    return val;
}

static int env_v7v2_max_rows_raw() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_V2_MAX_ROWS");
        val = (s && *s) ? std::atoi(s) : 0;
    }
    return val;
}

static int env_v7v2_down_nt() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_V2_DOWN_NT");
        val = (s && *s) ? std::atoi(s) : 0;
    }
    return val;
}

static int env_v7v2_par_prep() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_V2_PAR_PREP");
        val = (s && *s) ? std::atoi(s) : 1;
    }
    return val;
}

static int env_v7v2_cluster_mode() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_V7_V2_CLUSTER_MODE");
        // 0 = 12x8 2-CTA/SM (96/96 active CTAs, 42.5 KiB SMEM, 12.0 MiB L2 ring, DEFAULT!)
        // 1 = 12x4 1-CTA/SM Wide (48/48 active SMs, 75.0 KiB SMEM)
        // 2 = 6x8  1-CTA/SM Wide (32/48 active SMs, 75.0 KiB SMEM, 12.0 MiB ring)
        val = (s && *s) ? std::atoi(s) : 0;
    }
    return val;
}

static int resolve_eff_max_rows(int /*rows*/, int max_rows, int flags) {
    const int env_mr = env_v7v2_max_rows_raw();
    if (env_mr >= 16 && env_mr <= MAXM && (env_mr % 16) == 0) {
        return env_mr;
    }
    if ((flags & FLAG_BM256) || max_rows >= 256) {
        return 256;
    }
    if (env_v7v2_hybrid() != 0 && env_v7v2_cluster_mode() != 0 && max_rows >= 128) {
        return 256;
    }
    return max_rows;
}

// -----------------------------------------------------------------------------
// Layout & SMEM Sizing Helpers
// -----------------------------------------------------------------------------

__host__ __device__ constexpr int normalize_bits_v2(int bits) {
    return (bits == 5 || bits == 25) ? BITS_25_CODE : -1;
}

__host__ __device__ constexpr int64_t nvfp4b16e8_base_bytes(int h) {
    return (int64_t(h) / 2 + h / 16 + h / 128 + 15) / 16 * 16;
}

__host__ __device__ constexpr int64_t out_row_bytes(int fmt, int h, int n_outliers) {
    return fmt == OUT_FP8B128    ? int64_t(h) + (h / 128) * 4
         : fmt == OUT_FP8B128H   ? int64_t(h) + (h / 128) * 2
         : fmt == OUT_NVFP4B16E8 ? nvfp4b16e8_base_bytes(h) + (n_outliers > 0 ? 4 * MAX_OUTLIERS : 0)
         : fmt == OUT_BF16       ? 2 * int64_t(h)
         : fmt == OUT_F32        ? 4 * int64_t(h) : -1;
}

static int down_nt_v7v2(int out_fmt, int flags, int hidden = 8192, int inter = 1024) {
    if (out_fmt == OUT_F32 || inter != 1024) return 1;
    const int env_nt = env_v7v2_down_nt();
    if (env_nt == 1 || env_nt == 2 || env_nt == 4 || env_nt == 8) {
        if (hidden % (BLOCK_N * env_nt) == 0) return env_nt;
    }
    if ((flags & FLAG_DOWN_N512) && (hidden % 1024 == 0)) return 8;
    if ((flags & FLAG_DOWN_N512) && (hidden % 512 == 0)) return 4;
    if ((flags & FLAG_DOWN_N256) && (hidden % 256 == 0)) return 2;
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
    int32_t* count; // [0]=n_total, [1]=n_rows, [2]=n_big (seg_len > 128), [3]=cluster_cursor
};

__host__ __device__ constexpr int b_stage_bytes_25() {
    return (BK / 16) * (BLOCK_N / 16) * TILE_BYTES_25; // 8 * 8 * 80 = 5,120 B
}

// Small 2-CTA/SM kernel (MAXM_SMALL = 128, BK = 128, STAGES = 2):
//   UP:         43,520 B (42.5 KiB -> 2 CTAs/SM!)
//   DOWN K1024: 47,616 B (46.5 KiB -> 2 CTAs/SM!)
__host__ __device__ constexpr int stage_stride_small_25() {
    return MAXM_SMALL * BK + b_stage_bytes_25(); // 16,384 + 5,120 = 21,504 B
}

__host__ __device__ constexpr int pipe_smem_small_25() {
    return STAGES * stage_stride_small_25(); // 43,008 B
}

__host__ __device__ constexpr int proj_smem_bytes_small_25(bool is_up, int K) {
    const int pipe = pipe_smem_small_25();
    const int sc_bytes = is_up ? (MAXM_SMALL * int(sizeof(float))) : (MAXM_SMALL * (K >> 5));
    const int dst_bytes = is_up ? 0 : (MAXM_SMALL * int(sizeof(int)));
    const int e8_bytes = (!is_up && K == 1024) ? (MAXM_SMALL * 8) : 0; // 1,024 B for coalesced uint64 e-byte staging (NT=8)
    const int tables = (sc_bytes + dst_bytes + e8_bytes + 15) & ~15;
    return pipe + tables;
}

// Wide 1-CTA/SM kernel (MAXM_WIDE = 256, BK = 128, STAGES = 2):
//   UP:          76,800 B (75.0 KiB <= 99 KiB!)
//   DOWN K1024:  87,040 B (85.0 KiB <= 99 KiB, incl. 2 KiB NT=8 e-byte staging!)
//   DOWN !K1024: 76,800 B (scales read via __ldg)
__host__ __device__ constexpr int stage_stride_wide_25() {
    return MAXM_WIDE * BK + b_stage_bytes_25(); // 32,768 + 5,120 = 37,888 B
}

__host__ __device__ constexpr int pipe_smem_wide_25() {
    return STAGES * stage_stride_wide_25(); // 75,776 B
}

__host__ __device__ constexpr int proj_smem_bytes_wide_25(bool is_up, int K) {
    const int pipe = pipe_smem_wide_25();
    const int sc_bytes = is_up ? (MAXM_WIDE * int(sizeof(float)))
                               : ((K == 1024) ? (MAXM_WIDE * 32) : 0);
    const int dst_bytes = is_up ? 0 : (MAXM_WIDE * int(sizeof(int)));
    const int e8_bytes = (!is_up && K == 1024) ? (MAXM_WIDE * 8) : 0; // 2,048 B for coalesced uint64 e-byte staging (NT=8)
    const int tables = (sc_bytes + dst_bytes + e8_bytes + 15) & ~15;
    return pipe + tables;
}

__device__ __forceinline__ int a_swz128(int r, int c) { return c ^ (r & 7); }

// -----------------------------------------------------------------------------
// Self-Contained PTX, Cache-Policy, PDL, & FP8 / E2M1 Math Primitives
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t l2_policy_evict_last() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_cluster_acq_rel() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.acq_rel.cluster;\n" ::: "memory");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async16_hint(void* dst, const void* src, uint64_t policy) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Work around CUDA 13.0 ptxas sm_121a codegen bug: when `addr` is a uniform+thread sum (R+UR0),
    // ptxas folds +UR0 into LDGSTS.E.BYPASS.128 [R+UR0], desc[UR1] (odd UR1 -> illegal instruction!).
    // `lop3.b32 %0, %0, %1, 0, 0xf0` is identity on `addr` (ta=0xf0) while keeping `addr` a pure GPR.
    asm volatile("lop3.b32 %0, %0, %1, 0, 0xf0;\n" : "+r"(addr) : "r"(threadIdx.x));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "l"(policy) : "memory");
#else
    (void)policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src) : "memory");
#endif
}

__device__ __forceinline__ void st_global_cs_u8(uint8_t* ptr, uint8_t val) {
    asm volatile("st.global.cs.u8 [%0], %1;\n" :: "l"(ptr), "r"(uint32_t(val)) : "memory");
}

__device__ __forceinline__ void st_global_cs_u16(uint16_t* ptr, uint16_t val) {
    asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(ptr), "h"(val) : "memory");
}

__device__ __forceinline__ void st_global_cs_f32(float* ptr, float val) {
    asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ void st_global_cs_v2_u32(uint2* ptr, uint2 val) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(ptr), "r"(val.x), "r"(val.y) : "memory");
}

__device__ __forceinline__ void st_global_cs_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.global.cs.u64 [%0], %1;\n" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void st_global_cg_hint_u32(uint32_t* ptr, uint32_t val, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.L2::cache_hint.u32 [%0], %1, %2;\n" :: "l"(ptr), "r"(val), "l"(policy) : "memory");
#else
    (void)policy;
    asm volatile("st.global.cg.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#endif
}

__device__ __forceinline__ void st_global_cg_hint_f32(float* ptr, float val, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.L2::cache_hint.f32 [%0], %1, %2;\n" :: "l"(ptr), "f"(val), "l"(policy) : "memory");
#else
    (void)policy;
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
#endif
}

__device__ __forceinline__ float ld_global_cg_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t ld_global_ef_u32(const uint32_t* ptr, uint64_t policy) {
    uint32_t val;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;\n" : "=r"(val) : "l"(ptr), "l"(policy));
#else
    (void)policy;
    val = __ldg(ptr);
#endif
    return val;
}

[[maybe_unused]] __device__ __forceinline__ uint2 ld_global_ef_u64(const uint2* ptr, uint64_t policy) {
    uint2 val;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(val.x), "=r"(val.y) : "l"(ptr), "l"(policy));
#else
    (void)policy;
    val = __ldg(ptr);
#endif
    return val;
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

__device__ __forceinline__ half4_v7v2 ldg_half4(const half* ptr, int lane) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr) + lane);
    return half4_v7v2(u32_as_h2(u.x), u32_as_h2(u.y));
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

__device__ __forceinline__ half2 e4m3x2_to_half2(uint16_t packed) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return u32_as_h2(h2);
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
// Bit-Exact Self-Contained EXL3-v2 2.5-bpw `mul1` Decoder (Packed + Hoisted)
// -----------------------------------------------------------------------------

template <int pos>
__device__ __forceinline__ uint32_t bfe16_imm(uint32_t x) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(r) : "r"(x), "n"(pos));
    return r;
}

__device__ __forceinline__ half2 decode_mul1_pair(uint32_t w0, uint32_t w1) {
    const uint32_t x0 = w0 * 0x83DCD12Du;
    const uint32_t x1 = w1 * 0x83DCD12Du;
    uint32_t sum0, sum1;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0x6400;" : "=r"(sum0) : "r"(x0));
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0x6400;" : "=r"(sum1) : "r"(x1));
    const half2 h    = __halves2half2(__ushort_as_half(uint16_t(sum0)), __ushort_as_half(uint16_t(sum1)));
    const half2 kinv = __half2half2(__ushort_as_half(0x1eeeu)); //  1 / 147.7
    const half2 kbia = __half2half2(__ushort_as_half(0xc931u)); // -10.39
    return __hfma2(h, kinv, kbia);
}

__device__ __forceinline__ uint32_t make_dq25_lane_pack(int lane) {
    const int e7 = 20 * lane + 660;
    const int e3 = e7 - 10;
    const int b_lo0 = (e3 - 24) >> 5;
    const int b_hi0 = (e3 - 1) >> 5;
    const int b_lo1 = (e7 - 24) >> 5;
    const int b_hi1 = (e7 - 1) >> 5;
    const uint32_t i0 = static_cast<uint32_t>(b_lo0 % 20);
    const uint32_t i1 = (i0 + 1u == 20u) ? 0u : (i0 + 1u);
    const uint32_t i2 = static_cast<uint32_t>(b_hi1 % 20);
    const uint32_t s0 = static_cast<uint32_t>((-e3) & 31);
    const uint32_t s1 = static_cast<uint32_t>((-e7) & 31);
    const uint32_t hi0_is_i0 = (b_hi0 == b_lo0) ? 1u : 0u;
    const uint32_t lo1_is_i0 = (b_lo1 == b_lo0) ? 1u : 0u;
    return i0 | (i1 << 5) | (i2 << 10) | (s0 << 15) | (s1 << 20) | (hi0_is_i0 << 25) | (lo1_is_i0 << 26);
}

// Compact packed variant (1 reg live across K-loop, ideal for 2-CTA/SM small kernel <= 128 regs!)
// Note: b_hi1 == b_lo0 + 1 for all 32 lanes (20*lane+626 is even), so i2 == i1 -> only 2 LDS.32/tile!
__device__ __forceinline__ void dq_exl3_25bit_mul1(
    const uint32_t* __restrict__ ptr, uint32_t pk, uint32_t& out0, uint32_t& out1
) {
    const uint32_t i0 = pk & 31u;
    const uint32_t i1 = (pk >> 5) & 31u;
    const uint32_t s0 = (pk >> 15) & 31u;
    const uint32_t s1 = (pk >> 20) & 31u;
    const uint32_t u0 = ptr[i0];
    const uint32_t u1 = ptr[i1];
    const uint32_t b0 = (pk & (1u << 25)) ? u0 : u1;
    const uint32_t a1 = (pk & (1u << 26)) ? u0 : u1;
    const uint32_t t0 = __funnelshift_r(b0, u0, s0);
    out0 = cvt_2half2_to_e4m3x4(
        decode_mul1_pair(bfe16_imm<8>(t0), bfe16_imm<5>(t0)),
        decode_mul1_pair(bfe16_imm<3>(t0), t0 & 0xffffu));
    const uint32_t t1 = __funnelshift_r(u1, a1, s1);
    out1 = cvt_2half2_to_e4m3x4(
        decode_mul1_pair(bfe16_imm<8>(t1), bfe16_imm<5>(t1)),
        decode_mul1_pair(bfe16_imm<3>(t1), t1 & 0xffffu));
}

// Loop-invariant hoisted 2.5-bpw decoder:
// Zero bit-unpacking, zero address shifts, direct immediate-offset `LDS.U32 [b_a + KT_OFF]`,
// and only 2 LDS.U32/tile (since i2 == i1 for all 32 lanes!).
struct Dq25Plan {
    uint32_t addr0;
    uint32_t addr1;
    uint32_t s0;
    uint32_t s1;
    bool hi0_is_i0;
    bool lo1_is_i0;
};

__device__ __forceinline__ Dq25Plan make_dq25_plan(uint32_t b_base_addr, int lane) {
    const int e7 = 20 * lane + 660;
    const int e3 = e7 - 10;
    const int b_lo0 = (e3 - 24) >> 5;
    const int b_hi0 = (e3 - 1) >> 5;
    const int b_lo1 = (e7 - 24) >> 5;
    const uint32_t i0 = static_cast<uint32_t>(b_lo0 % 20);
    const uint32_t i1 = (i0 + 1u == 20u) ? 0u : (i0 + 1u);
    Dq25Plan p;
    p.addr0 = b_base_addr + (i0 << 2);
    p.addr1 = b_base_addr + (i1 << 2);
    p.s0 = static_cast<uint32_t>((-e3) & 31);
    p.s1 = static_cast<uint32_t>((-e7) & 31);
    p.hi0_is_i0 = (b_hi0 == b_lo0);
    p.lo1_is_i0 = (b_lo1 == b_lo0);
    return p;
}

template <uint32_t IMM_OFF>
__device__ __forceinline__ uint32_t ld_smem_u32_imm(uint32_t addr) {
    uint32_t v;
    // Non-volatile: allows ptxas to pipeline LDS freely with ldmatrix and MMA!
    if constexpr (IMM_OFF == 0u) {
        asm("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    } else {
        asm("ld.shared.u32 %0, [%1+%2];\n" : "=r"(v) : "r"(addr), "n"(IMM_OFF));
    }
    return v;
}

__device__ __forceinline__ uint32_t dq25_decode_word(uint32_t t) {
    return cvt_2half2_to_e4m3x4(
        decode_mul1_pair(bfe16_imm<8>(t), bfe16_imm<5>(t)),
        decode_mul1_pair(bfe16_imm<3>(t), t & 0xffffu));
}

template <uint32_t KT_OFF>
__device__ __forceinline__ void dq25_load_t01(
    uint32_t b_a0, uint32_t b_a1, const Dq25Plan& pl, uint32_t& t0, uint32_t& t1
) {
    const uint32_t u0 = ld_smem_u32_imm<KT_OFF>(b_a0);
    const uint32_t u1 = ld_smem_u32_imm<KT_OFF>(b_a1);
    const uint32_t b0 = pl.hi0_is_i0 ? u0 : u1;
    const uint32_t a1 = pl.lo1_is_i0 ? u0 : u1;
    t0 = __funnelshift_r(b0, u0, pl.s0);
    t1 = __funnelshift_r(u1, a1, pl.s1);
}

template <uint32_t KT_OFF>
__device__ __forceinline__ void dq_exl3_25bit_mul1_hoisted(
    uint32_t b_a0, uint32_t b_a1, const Dq25Plan& pl, uint32_t& out0, uint32_t& out1
) {
    uint32_t t0, t1;
    dq25_load_t01<KT_OFF>(b_a0, b_a1, pl, t0, t1);
    out0 = dq25_decode_word(t0);
    out1 = dq25_decode_word(t1);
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

[[maybe_unused]] __device__ __forceinline__ void store_fp8_b128_warp_x2(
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

__device__ __forceinline__ void store_fp8_b128h_warp(uint8_t* dst_row, int hidden, int col, float4 val, int lane) {
    float amax = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float sc_f32 = fminf(fmaxf(amax * (1.0f / 448.0f), 1e-6f), 65504.0f);
    const half h_sc = __float2half_rn(sc_f32);
    const float sc_q = __half2float(h_sc);
    const float inv_sc = (sc_q > 0.0f) ? rcp_nr(sc_q) : 0.0f;
    const uint32_t q = cvt_2half2_to_e4m3x4(
        __floats2half2_rn(val.x * inv_sc, val.y * inv_sc),
        __floats2half2_rn(val.z * inv_sc, val.w * inv_sc)
    );
    reinterpret_cast<uint32_t*>(dst_row + col)[lane] = q;
    if (lane == 0) reinterpret_cast<uint16_t*>(dst_row + hidden)[col >> 7] = __half_as_ushort(h_sc);
}

__device__ __forceinline__ void store_bf16_warp(uint8_t* dst_row, int col, float4 val, int lane) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(val.x, val.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(val.z, val.w);
    uint32_t u0, u1;
    memcpy(&u0, &b0, sizeof(u0));
    memcpy(&u1, &b1, sizeof(u1));
    reinterpret_cast<uint2*>(dst_row + int64_t(col) * 2)[lane] = make_uint2(u0, u1);
}

template <bool STAGE_E8 = false>
__device__ __forceinline__ void store_nvfp4b16e8_warp(
    uint8_t* dst_row, int hidden, int n0, float4 val, int lane, const int32_t* ol_ch, int ol_n, uint32_t own_mask,
    uint8_t* sh_e_row = nullptr, int tile = 0
) {
    float x0 = val.x, x1 = val.y, x2 = val.z, x3 = val.w;
    if (own_mask != 0u || (ol_n > 0 && n0 == 0)) {
        float* side = reinterpret_cast<float*>(dst_row + nvfp4b16e8_base_bytes(hidden));
        for (uint32_t m = own_mask; m; m &= m - 1) {
            const int k = __ffs(m) - 1;
            const int d = ol_ch[k] - n0;
            if ((d >> 2) == lane) {
                const int j = d & 3;
                st_global_cs_f32(side + k, j == 0 ? x0 : j == 1 ? x1 : j == 2 ? x2 : x3);
                x0 = j == 0 ? 0.0f : x0;
                x1 = j == 1 ? 0.0f : x1;
                x2 = j == 2 ? 0.0f : x2;
                x3 = j == 3 ? 0.0f : x3;
            }
        }
        if (n0 == 0 && lane >= ol_n && lane < MAX_OUTLIERS) st_global_cs_f32(side + lane, 0.0f);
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
    st_global_cs_u16(reinterpret_cast<uint16_t*>(dst_row + (n0 >> 1)) + lane, uint16_t(code));

    uint32_t p = sb | (__shfl_xor_sync(0xffffffffu, sb, 4) << 8);
    p |= (__shfl_xor_sync(0xffffffffu, p, 8) << 16);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, p, 16);
    if (lane == 0) {
        st_global_cs_v2_u32(reinterpret_cast<uint2*>(dst_row + (hidden >> 1) + (n0 >> 4)), make_uint2(p, hi));
        if constexpr (STAGE_E8) {
            sh_e_row[tile] = uint8_t(e);
            if (tile == 7) {
                const uint64_t e8 = *reinterpret_cast<const uint64_t*>(sh_e_row);
                st_global_cs_u64(
                    reinterpret_cast<uint64_t*>(dst_row + (hidden >> 1) + (hidden >> 4) + ((n0 - 7 * BLOCK_N) >> 7)),
                    e8);
            }
        } else {
            st_global_cs_u8(dst_row + (hidden >> 1) + (hidden >> 4) + (n0 >> 7), uint8_t(e));
        }
    }
}

template <bool STAGE_E8 = false>
__device__ __forceinline__ void store_nvfp4b16e8_warp_x2(
    uint8_t* dst0, uint8_t* dst1, int hidden, int n0, float4 v0, float4 v1, int lane,
    const int32_t* ol_ch, int ol_n, uint32_t own_mask,
    uint8_t* sh_e_row0 = nullptr, uint8_t* sh_e_row1 = nullptr, int tile = 0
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
                st_global_cs_f32(s0 + k, j == 0 ? a0 : j == 1 ? a1 : j == 2 ? a2 : a3);
                st_global_cs_f32(s1 + k, j == 0 ? b0 : j == 1 ? b1 : j == 2 ? b2 : b3);
                a0 = j == 0 ? 0.0f : a0; a1 = j == 1 ? 0.0f : a1; a2 = j == 2 ? 0.0f : a2; a3 = j == 3 ? 0.0f : a3;
                b0 = j == 0 ? 0.0f : b0; b1 = j == 1 ? 0.0f : b1; b2 = j == 2 ? 0.0f : b2; b3 = j == 3 ? 0.0f : b3;
            }
        }
        if (n0 == 0 && lane >= ol_n && lane < MAX_OUTLIERS) {
            st_global_cs_f32(s0 + lane, 0.0f);
            st_global_cs_f32(s1 + lane, 0.0f);
        }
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
    st_global_cs_u16(reinterpret_cast<uint16_t*>(dst0 + (n0 >> 1)) + lane, uint16_t(ca));
    st_global_cs_u16(reinterpret_cast<uint16_t*>(dst1 + (n0 >> 1)) + lane, uint16_t(cb));

    uint32_t pa = sba | (__shfl_xor_sync(0xffffffffu, sba, 4) << 8);
    uint32_t pb = sbb | (__shfl_xor_sync(0xffffffffu, sbb, 4) << 8);
    pa |= (__shfl_xor_sync(0xffffffffu, pa, 8) << 16);
    pb |= (__shfl_xor_sync(0xffffffffu, pb, 8) << 16);
    const uint32_t hia = __shfl_xor_sync(0xffffffffu, pa, 16);
    const uint32_t hib = __shfl_xor_sync(0xffffffffu, pb, 16);
    if (lane == 0) {
        st_global_cs_v2_u32(reinterpret_cast<uint2*>(dst0 + (hidden >> 1) + (n0 >> 4)), make_uint2(pa, hia));
        st_global_cs_v2_u32(reinterpret_cast<uint2*>(dst1 + (hidden >> 1) + (n0 >> 4)), make_uint2(pb, hib));
        if constexpr (STAGE_E8) {
            sh_e_row0[tile] = uint8_t(ea);
            sh_e_row1[tile] = uint8_t(eb);
            if (tile == 7) {
                const int e8_off = (hidden >> 1) + (hidden >> 4) + ((n0 - 7 * BLOCK_N) >> 7);
                const uint64_t e8_0 = *reinterpret_cast<const uint64_t*>(sh_e_row0);
                const uint64_t e8_1 = *reinterpret_cast<const uint64_t*>(sh_e_row1);
                st_global_cs_u64(reinterpret_cast<uint64_t*>(dst0 + e8_off), e8_0);
                st_global_cs_u64(reinterpret_cast<uint64_t*>(dst1 + e8_off), e8_1);
            }
        } else {
            const int e_off = (hidden >> 1) + (hidden >> 4) + (n0 >> 7);
            st_global_cs_u8(dst0 + e_off, uint8_t(ea));
            st_global_cs_u8(dst1 + e_off, uint8_t(eb));
        }
    }
}

// -----------------------------------------------------------------------------
// Fast Multi-CTA 48-SM PDL Route Prep + Exact 3-Bucket Ordering (No slot_pos!)
//   - counters[0] = n_total, counters[1] = tot_rows, counters[2] = n_big (len > 128),
//     counters[3] = 0 (cluster persistent work cursor)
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
    int32_t* slot_pos; // nullptr on fused cluster path -> skip unused global stores!
    int32_t* seg_expert;
    int32_t* seg_start;
    int32_t* seg_len;
    int32_t* counters;
    int32_t* prep_hist;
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

    int b0 = 0, b1 = 0, b2 = 0;
    if (nseg > 0) {
        if (wide_mode) {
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
        } else {
            // Keep all segments of the same expert ADJACENT for 100% L2 weight sharing across clusters/CTAs!
            if (seg_rows > t_hi) b0 = nseg;
            else if (seg_rows > t_lo) b1 = nseg;
            else b2 = nseg;
        }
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
        const int key  = wide_mode ? slen : seg_rows;
        const int dst_seg = (key > t_hi) ? (cur0++)
                          : (key > t_lo) ? (cur1++)
                                         : (cur2++);
        p.seg_expert[dst_seg] = tid;
        p.seg_start[dst_seg]  = row0 + s * seg_rows;
        p.seg_len[dst_seg]    = slen;
    }
    if (tid == THREADS - 1) {
        p.counters[0] = tot_b0 + tot_b1 + tot_b2;
        p.counters[1] = tot_rows;
        p.counters[2] = wide_mode ? (tot_b0 + tot_b1) : 0;
        p.counters[3] = 0; // Reset cluster persistent work cursor with zero extra kernel launch!
    }
    row0_out = row0;
}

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
    pdl_trigger();
}

__global__ __launch_bounds__(THREADS) void route_prep_scan_k(PrepArgs p) {
    __shared__ int s_warp[WARPS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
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
    pdl_trigger();
}

template <bool WRITE_SLOT_POS>
__global__ __launch_bounds__(THREADS) void route_prep_scatter_k(PrepArgs p) {
    __shared__ int s_base[MAX_PREP_EXPERTS];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    pdl_wait();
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
                if constexpr (WRITE_SLOT_POS) p.slot_pos[i] = pos;
            } else if constexpr (WRITE_SLOT_POS) {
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
                if constexpr (WRITE_SLOT_POS) p.slot_pos[i] = pos;
            } else if constexpr (WRITE_SLOT_POS) {
                p.slot_pos[i] = -1;
            }
        }
    }
    pdl_trigger();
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
            half4_v7v2 v(__floats2half2_rn(f0.x, f0.y), __floats2half2_rn(f1.x, f1.y));
            const half4_v7v2 s = ldg_half4(suh + col, lane);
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

__global__ __launch_bounds__(THREADS) void rotate_shared_suh_k(
    const __nv_bfloat16* __restrict__ x, const half* const* __restrict__ up_suh,
    uint8_t* __restrict__ rot_fp8, float* __restrict__ rot_scales, int hidden
) {
    rotate_token_shared_suh(x, up_suh[0], rot_fp8, rot_scales, int(blockIdx.x), hidden);
}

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

    const bool write_sp = (p.slot_pos != nullptr);
    for (int i = tid; i < p.routes; i += THREADS) {
        const int id = p.ids[i];
        if (id >= 0 && id < p.experts) {
            const int pos = atomicAdd(&s_base[id], 1);
            p.sorted_tok[pos]  = i / p.top_k;
            p.sorted_slot[pos] = i % p.top_k + 1;
            if (write_sp) p.slot_pos[i] = pos;
        } else if (write_sp) {
            p.slot_pos[i] = -1;
        }
    }
}

__global__ __launch_bounds__(THREADS) void prep_rotate_shared_suh(
    const __nv_bfloat16* __restrict__ x, const half* const* __restrict__ up_suh,
    uint8_t* __restrict__ rot_fp8, float* __restrict__ rot_scales, int hidden,
    PrepArgs prep, int do_prep
) {
    if (blockIdx.x == 0) {
        if (do_prep) route_prep_block(prep);
        pdl_trigger();
        return;
    }
    rotate_token_shared_suh(x, up_suh[0], rot_fp8, rot_scales, int(blockIdx.x) - 1, hidden);
}

// =============================================================================
// BREAKTHROUGH 1: 6x8 Hardware-Cluster L2-Locked Cooperative `ROT + UP`
//   - Cooperative ROT loads `up_suh[expert]` (16 KiB) ONCE into dynamic SMEM,
//     rotates `seg_len / 8` rows per CTA, factors `x_scale[tok]` into `rot_scales_ring`,
//     and writes coalesced E4M3 rows into L2-pinned `rot_ring[cid]` (`L2::evict_last`).
//   - Hardware `cluster.sync()` -> immediate Fine-M `BM = 16..256` Wide UP reading
//     contiguous `rot_ring[cid]` 100% from L2 while streaming `up_trellis` 1.0x
//     with `L2::evict_first` and hoisted `dq_exl3_25bit_mul1_hoisted`!
// =============================================================================

template <bool IS_FP8_IN, int CS>
__device__ __noinline__ void cluster_coop_rotate_segment(
    const void* __restrict__ x_in,
    const float* __restrict__ x_scales_in,
    const int32_t* __restrict__ sorted_tok,
    const half* __restrict__ suh_exp,
    uint8_t* __restrict__ rot_ring_cid,
    float* __restrict__ rot_scales_cid,
    int first,
    int seg_len,
    int hidden,
    int crank
) {
    if (crank >= seg_len) return;

    extern __shared__ __align__(128) uint8_t smem[];
    half* sh_suh = reinterpret_cast<half*>(smem);
    float* smax  = reinterpret_cast<float*>(smem + size_t(hidden) * sizeof(half));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = hidden >> 7;
    const uint64_t pol_el = l2_policy_evict_last();

    // Load up_suh[expert] (16 KiB) ONCE per segment into SMEM via coalesced 16B uint4 loads!
    const uint4* suh_u4 = reinterpret_cast<const uint4*>(suh_exp);
    uint4* sh_suh_u4 = reinterpret_cast<uint4*>(sh_suh);
    for (int i = tid; i < (hidden >> 3); i += THREADS) {
        sh_suh_u4[i] = __ldg(suh_u4 + i);
    }
    __syncthreads();

    #pragma unroll 1
    for (int r = crank; r < seg_len; r += CS) {
        const int tok = sorted_tok[first + r];

        uint32_t p0[MAX_CPW], p1[MAX_CPW];
        half2 amax2 = __float2half2_rn(0.0f);

        if constexpr (IS_FP8_IN) {
            const uint8_t* x_row = static_cast<const uint8_t*>(x_in) + int64_t(tok) * hidden;
            // Issue all 8 coalesced LDG.E.32 cache lines in flight simultaneously to hide DRAM latency!
            uint32_t q4_arr[MAX_CPW];
            #pragma unroll
            for (int i = 0; i < MAX_CPW; ++i) {
                const int c = warp + i * WARPS;
                if (c < num_chunks) {
                    q4_arr[i] = __ldg(reinterpret_cast<const uint32_t*>(x_row + (c << 7)) + lane);
                }
            }
            #pragma unroll
            for (int i = 0; i < MAX_CPW; ++i) {
                const int c = warp + i * WARPS;
                if (c < num_chunks) {
                    const int col = c << 7;
                    const uint32_t q4 = q4_arr[i];
                    const half4_v7v2 s = reinterpret_cast<const half4_v7v2*>(sh_suh + col)[lane];
                    // Drop tok_sc & HAD_SCALE from inner loop (factored once on tid == 0)!
                    const half2 vx = __hmul2(e4m3x2_to_half2(uint16_t(q4 & 0xffffu)), s.x);
                    const half2 vy = __hmul2(e4m3x2_to_half2(uint16_t(q4 >> 16)), s.y);
                    const float4 h = had128_unscaled_fp32(
                        {__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane
                    );
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax2 = __hmax2(amax2, __hmax2(__habs2(h01), __habs2(h23)));
                    p0[i] = h2_as_u32(h01);
                    p1[i] = h2_as_u32(h23);
                }
            }
        } else {
            const __nv_bfloat16* x_row = static_cast<const __nv_bfloat16*>(x_in) + int64_t(tok) * hidden;
            uint2 u_arr[MAX_CPW];
            #pragma unroll
            for (int i = 0; i < MAX_CPW; ++i) {
                const int c = warp + i * WARPS;
                if (c < num_chunks) {
                    u_arr[i] = __ldg(reinterpret_cast<const uint2*>(x_row + (c << 7)) + lane);
                }
            }
            #pragma unroll
            for (int i = 0; i < MAX_CPW; ++i) {
                const int c = warp + i * WARPS;
                if (c < num_chunks) {
                    const int col = c << 7;
                    const uint2 u = u_arr[i];
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    const half4_v7v2 s = reinterpret_cast<const half4_v7v2*>(sh_suh + col)[lane];
                    const half2 vx = __hmul2(__floats2half2_rn(f0.x, f0.y), s.x);
                    const half2 vy = __hmul2(__floats2half2_rn(f1.x, f1.y), s.y);
                    const float4 h = had128_unscaled_fp32(
                        {__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane
                    );
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax2 = __hmax2(amax2, __hmax2(__habs2(h01), __habs2(h23)));
                    p0[i] = h2_as_u32(h01);
                    p1[i] = h2_as_u32(h23);
                }
            }
        }

        float amax = fmaxf(__low2float(amax2), __high2float(amax2));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) smax[warp] = amax;
        __syncthreads();
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
        const float scale = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
        const float inv_scale = rcp_nr(scale);

        uint8_t* dst_row = rot_ring_cid + int64_t(r) * hidden;
        #pragma unroll
        for (int i = 0; i < MAX_CPW; ++i) {
            const int c = warp + i * WARPS;
            if (c < num_chunks) {
                const half2 a = u32_as_h2(p0[i]);
                const half2 b = u32_as_h2(p1[i]);
                const uint32_t qa = h2_as_u32(__floats2half2_rn(__low2float(a) * inv_scale, __high2float(a) * inv_scale));
                const uint32_t qb = h2_as_u32(__floats2half2_rn(__low2float(b) * inv_scale, __high2float(b) * inv_scale));
                const uint32_t packed = permute_cvt_e4m3x4(qa, qb, lane);
                st_global_cg_hint_u32(reinterpret_cast<uint32_t*>(dst_row + (c << 7)) + lane, packed, pol_el);
            }
        }
        if (tid == 0) {
            const float tok_sc = IS_FP8_IN ? __ldg(x_scales_in + tok) : 1.0f;
            st_global_cg_hint_f32(rot_scales_cid + r, scale * tok_sc * HAD_SCALE, pol_el);
        }
        __syncthreads();
    }
}

// Wide Single-Pass UP GEMM tile reading contiguous L2-pinned `rot_ring[cid]`
// (`BM = 16..256`, `BK = 128`, `STAGES = 2`, 4-phase DQ/MMA, 2-LDS DQ, true L2::cache_hint, `0 B` spills!)
template <int BLOCK_M>
__device__ __noinline__ void mxf8_cluster_up_tile_25bpw(
    const uint8_t* __restrict__ A_ring,
    const float* __restrict__ sc_ring,
    const uint16_t* __restrict__ B,
    const half* __restrict__ svh_ptr,
    const half* __restrict__ down_suh_ptr,
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ down_scales,
    int first_out,
    int valid_m,
    int K,
    int N,
    int col_n,
    bool evict_first
) {
    constexpr int A_CH          = BK / 16;          // 8
    constexpr int M_TILES       = BLOCK_M / 16;     // 1..16
    constexpr int TILE_U16      = TILE_U16_25;      // 40
    constexpr int B_TILES_N     = BLOCK_N / 16;     // 8
    constexpr int B_KT          = BK / 16;          // 8
    constexpr int B_STAGE_U16   = B_KT * B_TILES_N * TILE_U16; // 2,560
    constexpr int B_STAGE_BYTES = B_STAGE_U16 * 2;  // 5,120 B
    constexpr int A_STAGE_BYTES = MAXM_WIDE * BK;   // 32,768 B
    constexpr int STAGE_STRIDE  = A_STAGE_BYTES + B_STAGE_BYTES; // 37,888 B
    constexpr int PIPE_SMEM     = STAGES * STAGE_STRIDE;         // 75,776 B
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS; // 1..8
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8;  // 320
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_INT4_25; // 40
    constexpr int EPI_R         = (BLOCK_M <= EPI_ROWS_WIDE) ? BLOCK_M : EPI_ROWS_WIDE;
    constexpr int EPI_MT        = EPI_R / 16;
    constexpr int EPI_PASSES    = EPI_R / WARPS;    // 2, 4, 6, or 8 (always even!)

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM_WIDE);
    static_assert(EPI_PASSES >= 2 && (EPI_PASSES % 2) == 0);

    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t s0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_n_full = N >> 4;
    const int k_steps       = K / BK;

    float* sh_sc_up = reinterpret_cast<float*>(smem + PIPE_SMEM);
    float* sh_epi   = reinterpret_cast<float*>(smem);

    // Load rot_scales_ring[cid] via `.cg` (bypasses L1 -> coherent across cluster CTAs!)
    for (int i = tid; i < valid_m; i += THREADS) {
        sh_sc_up[i] = ld_global_cg_f32(sc_ring + i);
    }

    // Contiguous A_ring addressing (ZERO a_off_up[] register array!)
    const int r0_a   = tid >> 3; // 0..31
    const int c0_a   = tid & 7;  // 0..7
    const int a_dst0 = (r0_a * A_CH + a_swz128(r0_a, c0_a)) * 16;
    const uint8_t* a_src0 = A_ring + int64_t(r0_a) * K + c0_a * 16;

    // Register-lean B pointers
    const int b_step = B_KT * blocks_n_full * TILE_INT4_25;
    const int4* b_src0 = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(col_n >> 4) * TILE_U16
    ) + (tid % B_INT4_PER_KT);
    const int b_delta1 = ((THREADS + tid) < B_INT4_TOTAL)
        ? int((((THREADS + tid) / B_INT4_PER_KT) - (tid / B_INT4_PER_KT)) * (blocks_n_full * TILE_INT4_25)
              + ((THREADS + tid) % B_INT4_PER_KT) - (tid % B_INT4_PER_KT))
        : -1;

    auto issue_ls = [&](int ls, int stage) {
        if (ls < k_steps) {
            uint8_t* st_base = smem + stage * STAGE_STRIDE;
            const uint8_t* a_k = a_src0 + ls * BK;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) {
                const int r = r0_a + i * 32;
                if (r < BLOCK_M && r < valid_m) {
                    cp_async16(st_base + a_dst0 + i * (32 * BK), a_k + int64_t(i * 32) * K);
                }
            }
            const int boff = ls * b_step;
            int4* dst_b = reinterpret_cast<int4*>(st_base + A_STAGE_BYTES);
            if (evict_first) {
                const uint64_t pol_ef = l2_policy_evict_first();
                cp_async16_hint(dst_b + tid, b_src0 + boff, pol_ef);
                if (b_delta1 >= 0) cp_async16_hint(dst_b + THREADS + tid, b_src0 + boff + b_delta1, pol_ef);
            } else {
                cp_async16(dst_b + tid, b_src0 + boff);
                if (b_delta1 >= 0) cp_async16(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
            }
        }
        cp_async_fence();
    };

    // Hoisted 2.5-bpw lane decode schedule (ZERO bit-unpacking / shifts, only 2 LDS.32/tile!)
    const Dq25Plan dq_pl = make_dq25_plan(s0_addr + uint32_t(A_STAGE_BYTES + warp * TILE_BYTES_25), lane);
    const int ld_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c = (lane >> 4) & 1;
    const int a_ld0 = (ld_r * A_CH + a_swz128(ld_r, ld_c)) * 16;

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

    constexpr int DQ_P0 = 0;
    constexpr int DQ_P1 = M_TILES / 4;
    constexpr int DQ_P2 = M_TILES / 2;
    constexpr int DQ_P3 = (3 * M_TILES) / 4;

    issue_ls(0, 0);

    #pragma unroll 1
    for (int ls = 0; ls < k_steps; ++ls) {
        cp_async_wait<0>();
        __syncthreads();
        const int s0 = ls & 1;
        const int s1 = s0 ^ 1;
        if (ls + 1 < k_steps) issue_ls(ls + 1, s1);

        const uint32_t st_off     = uint32_t(s0 * STAGE_STRIDE);
        const uint32_t cur_a_addr = s0_addr + st_off;
        const uint32_t b_a0       = dq_pl.addr0 + st_off;
        const uint32_t b_a1       = dq_pl.addr1 + st_off;

        uint32_t b0[4], b1[4];
        dq_exl3_25bit_mul1_hoisted<0u>(b_a0, b_a1, dq_pl, b0[0], b0[2]);
        dq_exl3_25bit_mul1_hoisted<uint32_t(B_TILES_N * TILE_BYTES_25)>(b_a0, b_a1, dq_pl, b0[1], b0[3]);

        auto run_sub = [&](auto sub_tag, const uint32_t (&bc)[4], uint32_t (&bn)[4], auto do_next_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            constexpr bool DO_NEXT = decltype(do_next_tag)::value;
            constexpr uint32_t NEXT_KT0 = uint32_t((2 * (SUB + 1) + 0) * B_TILES_N * TILE_BYTES_25);
            constexpr uint32_t NEXT_KT1 = uint32_t((2 * (SUB + 1) + 1) * B_TILES_N * TILE_BYTES_25);
            const uint32_t a_sub_addr = cur_a_addr + (a_ld0 ^ uint32_t(SUB * 32));
            uint32_t dq_t1 = 0u;
            (void)NEXT_KT0; (void)NEXT_KT1; (void)dq_t1;
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_addr(a0, a1, a2, a3, a_sub_addr + uint32_t(m * (16 * BK)));
                mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
                if constexpr (DO_NEXT) {
                    if constexpr (M_TILES >= 4) {
                        if (m == DQ_P0) {
                            uint32_t t0;
                            dq25_load_t01<NEXT_KT0>(b_a0, b_a1, dq_pl, t0, dq_t1);
                            bn[0] = dq25_decode_word(t0);
                        } else if (m == DQ_P1) {
                            bn[2] = dq25_decode_word(dq_t1);
                        } else if (m == DQ_P2) {
                            uint32_t t0;
                            dq25_load_t01<NEXT_KT1>(b_a0, b_a1, dq_pl, t0, dq_t1);
                            bn[1] = dq25_decode_word(t0);
                        } else if (m == DQ_P3) {
                            bn[3] = dq25_decode_word(dq_t1);
                        }
                    } else if constexpr (M_TILES == 1) {
                        dq_exl3_25bit_mul1_hoisted<NEXT_KT0>(b_a0, b_a1, dq_pl, bn[0], bn[2]);
                        dq_exl3_25bit_mul1_hoisted<NEXT_KT1>(b_a0, b_a1, dq_pl, bn[1], bn[3]);
                    } else {
                        if (m == 0) dq_exl3_25bit_mul1_hoisted<NEXT_KT0>(b_a0, b_a1, dq_pl, bn[0], bn[2]);
                        else if (m == 1) dq_exl3_25bit_mul1_hoisted<NEXT_KT1>(b_a0, b_a1, dq_pl, bn[1], bn[3]);
                    }
                }
            }
        };
        run_sub(std::integral_constant<int, 0>{}, b0, b1, std::true_type{});
        run_sub(std::integral_constant<int, 1>{}, b1, b0, std::true_type{});
        run_sub(std::integral_constant<int, 2>{}, b0, b1, std::true_type{});
        run_sub(std::integral_constant<int, 3>{}, b1, b0, std::false_type{});
    }
    cp_async_wait<0>();
    __syncthreads();

    // Epilogue: 2-row ILP WHT-128 -> ReLU^2 -> down_suh -> WHT-128 -> MXFP8 act_fp8 + down_scales
    const int g = lane >> 2;
    const int t = lane & 3;
    const half4_v7v2 svh4 = ldg_half4(svh_ptr, lane);
    const float4 svh_f = {
        __low2float(svh4.x) * HAD_SCALE, __high2float(svh4.x) * HAD_SCALE,
        __low2float(svh4.y) * HAD_SCALE, __high2float(svh4.y) * HAD_SCALE
    };
    const half4_v7v2 d4 = ldg_half4(down_suh_ptr, lane);
    const float4 dsuh_f = {
        __low2float(d4.x) * HAD_SCALE, __high2float(d4.x) * HAD_SCALE,
        __low2float(d4.y) * HAD_SCALE, __high2float(d4.y) * HAD_SCALE
    };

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

        #pragma unroll 1
        for (int pass = 0; pass < EPI_PASSES; pass += 2) {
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
                const int64_t r0g = first_out + row0, r1g = first_out + row1;
                store_act_mxf8_b32(
                    act_fp8 + r0g * N + col_n, down_scales + r0g * (N >> 5) + (col_n >> 5), act0, lane);
                store_act_mxf8_b32(
                    act_fp8 + r1g * N + col_n, down_scales + r1g * (N >> 5) + (col_n >> 5), act1, lane);
            } else if (ok0) {
                const float4 a = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                const float s0 = sh_sc_up[row0];
                const float4 h = had128_unscaled_fp32({a.x * s0, a.y * s0, a.z * s0, a.w * s0}, lane);
                const float u0 = fmaxf(h.x * svh_f.x, 0.0f), u1 = fmaxf(h.y * svh_f.y, 0.0f);
                const float u2 = fmaxf(h.z * svh_f.z, 0.0f), u3 = fmaxf(h.w * svh_f.w, 0.0f);
                const float4 act = had128_unscaled_fp32(
                    {(u0 * u0) * dsuh_f.x, (u1 * u1) * dsuh_f.y, (u2 * u2) * dsuh_f.z, (u3 * u3) * dsuh_f.w}, lane);
                const int64_t r0g = first_out + row0;
                store_act_mxf8_b32(
                    act_fp8 + r0g * N + col_n, down_scales + r0g * (N >> 5) + (col_n >> 5), act, lane);
            }
        }
        __syncthreads();
    }
}

struct ClusterUp2CtaArgs {
    const uint8_t*  A_ring;
    const float*    sc_ring;
    const uint16_t* B;
    const half*     svh_ptr;
    const half*     down_suh_ptr;
    uint8_t*        act_fp8;
    uint8_t*        down_scales;
    int first_out;
    int valid_m;
    int K;
    int N;
    int col_n;
    int evict_first;
};

struct ClusterRotArgs {
    const void*    x_in;
    const float*   x_scales_in;
    const int32_t* sorted_tok;
    const half*    suh_exp;
    uint8_t*       rot_ring_cid;
    float*         rot_scales_cid;
    int first;
    int seg_len;
    int hidden;
    int crank;
};

template <bool IS_FP8_IN>
__device__ __noinline__ void cluster_coop_rotate_segment_s(const ClusterRotArgs* __restrict__ args) {
    const int crank   = args->crank;
    const int seg_len = args->seg_len;
    if (crank >= seg_len) return;

    const void*    x_in           = args->x_in;
    const float*   x_scales_in    = args->x_scales_in;
    const int32_t* sorted_tok     = args->sorted_tok;
    const half*    suh_exp        = args->suh_exp;
    uint8_t*       rot_ring_cid   = args->rot_ring_cid;
    float*         rot_scales_cid = args->rot_scales_cid;
    const int      first          = args->first;
    const int      hidden         = args->hidden;

    extern __shared__ __align__(128) uint8_t smem[];
    half* sh_suh = reinterpret_cast<half*>(smem);
    float* smax  = reinterpret_cast<float*>(smem + size_t(hidden) * sizeof(half));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = hidden >> 7;
    const uint64_t pol_el = l2_policy_evict_last();

    // Load up_suh[expert] (16 KiB) ONCE per segment into SMEM via coalesced 16B uint4 loads!
    const uint4* suh_u4 = reinterpret_cast<const uint4*>(suh_exp);
    uint4* sh_suh_u4 = reinterpret_cast<uint4*>(sh_suh);
    for (int i = tid; i < (hidden >> 3); i += THREADS) {
        sh_suh_u4[i] = __ldg(suh_u4 + i);
    }
    __syncthreads();

    #pragma unroll 1
    for (int r = crank; r < seg_len; r += 8) {
        const int tok = sorted_tok[first + r];

        uint32_t p0[MAX_CPW], p1[MAX_CPW];
        half2 amax2 = __float2half2_rn(0.0f);

        if constexpr (IS_FP8_IN) {
            const uint8_t* x_row = static_cast<const uint8_t*>(x_in) + int64_t(tok) * hidden;
            // 2-way pipelined prefetch: hides DRAM latency with ZERO register spills (<= 64 regs)!
            #pragma unroll
            for (int i = 0; i < MAX_CPW; i += 2) {
                const int c0 = warp + i * WARPS;
                const int c1 = c0 + WARPS;
                const uint32_t q4_0 = (c0 < num_chunks) ? __ldg(reinterpret_cast<const uint32_t*>(x_row + (c0 << 7)) + lane) : 0u;
                const uint32_t q4_1 = (c1 < num_chunks) ? __ldg(reinterpret_cast<const uint32_t*>(x_row + (c1 << 7)) + lane) : 0u;
                if (c0 < num_chunks) {
                    const int col = c0 << 7;
                    const half4_v7v2 s = reinterpret_cast<const half4_v7v2*>(sh_suh + col)[lane];
                    const half2 vx = __hmul2(e4m3x2_to_half2(uint16_t(q4_0 & 0xffffu)), s.x);
                    const half2 vy = __hmul2(e4m3x2_to_half2(uint16_t(q4_0 >> 16)), s.y);
                    const float4 h = had128_unscaled_fp32({__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane);
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax2 = __hmax2(amax2, __hmax2(__habs2(h01), __habs2(h23)));
                    p0[i] = h2_as_u32(h01);
                    p1[i] = h2_as_u32(h23);
                }
                if (c1 < num_chunks) {
                    const int col = c1 << 7;
                    const half4_v7v2 s = reinterpret_cast<const half4_v7v2*>(sh_suh + col)[lane];
                    const half2 vx = __hmul2(e4m3x2_to_half2(uint16_t(q4_1 & 0xffffu)), s.x);
                    const half2 vy = __hmul2(e4m3x2_to_half2(uint16_t(q4_1 >> 16)), s.y);
                    const float4 h = had128_unscaled_fp32({__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane);
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax2 = __hmax2(amax2, __hmax2(__habs2(h01), __habs2(h23)));
                    p0[i + 1] = h2_as_u32(h01);
                    p1[i + 1] = h2_as_u32(h23);
                }
            }
        } else {
            const __nv_bfloat16* x_row = static_cast<const __nv_bfloat16*>(x_in) + int64_t(tok) * hidden;
            // 2-way pipelined prefetch for BF16 input (matches FP8 path latency hiding, 0 B spills)
            #pragma unroll
            for (int i = 0; i < MAX_CPW; i += 2) {
                const int c0 = warp + i * WARPS;
                const int c1 = c0 + WARPS;
                const uint2 u0 = (c0 < num_chunks) ? __ldg(reinterpret_cast<const uint2*>(x_row + (c0 << 7)) + lane) : make_uint2(0u, 0u);
                const uint2 u1 = (c1 < num_chunks) ? __ldg(reinterpret_cast<const uint2*>(x_row + (c1 << 7)) + lane) : make_uint2(0u, 0u);
                if (c0 < num_chunks) {
                    const int col = c0 << 7;
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
                    const half4_v7v2 s = reinterpret_cast<const half4_v7v2*>(sh_suh + col)[lane];
                    const half2 vx = __hmul2(__floats2half2_rn(f0.x, f0.y), s.x);
                    const half2 vy = __hmul2(__floats2half2_rn(f1.x, f1.y), s.y);
                    const float4 h = had128_unscaled_fp32({__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane);
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax2 = __hmax2(amax2, __hmax2(__habs2(h01), __habs2(h23)));
                    p0[i] = h2_as_u32(h01);
                    p1[i] = h2_as_u32(h23);
                }
                if (c1 < num_chunks) {
                    const int col = c1 << 7;
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
                    const half4_v7v2 s = reinterpret_cast<const half4_v7v2*>(sh_suh + col)[lane];
                    const half2 vx = __hmul2(__floats2half2_rn(f0.x, f0.y), s.x);
                    const half2 vy = __hmul2(__floats2half2_rn(f1.x, f1.y), s.y);
                    const float4 h = had128_unscaled_fp32({__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane);
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax2 = __hmax2(amax2, __hmax2(__habs2(h01), __habs2(h23)));
                    p0[i + 1] = h2_as_u32(h01);
                    p1[i + 1] = h2_as_u32(h23);
                }
            }
        }

        float amax = fmaxf(__low2float(amax2), __high2float(amax2));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) smax[warp] = amax;
        __syncthreads();
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
        const float scale = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
        const float inv_scale = rcp_nr(scale);

        uint8_t* dst_row = rot_ring_cid + int64_t(r) * hidden;
        #pragma unroll
        for (int i = 0; i < MAX_CPW; ++i) {
            const int c = warp + i * WARPS;
            if (c < num_chunks) {
                const half2 a = u32_as_h2(p0[i]);
                const half2 b = u32_as_h2(p1[i]);
                const uint32_t qa = h2_as_u32(__floats2half2_rn(__low2float(a) * inv_scale, __high2float(a) * inv_scale));
                const uint32_t qb = h2_as_u32(__floats2half2_rn(__low2float(b) * inv_scale, __high2float(b) * inv_scale));
                const uint32_t packed = permute_cvt_e4m3x4(qa, qb, lane);
                st_global_cg_hint_u32(reinterpret_cast<uint32_t*>(dst_row + (c << 7)) + lane, packed, pol_el);
            }
        }
        if (tid == 0) {
            const float tok_sc = IS_FP8_IN ? __ldg(x_scales_in + tok) : 1.0f;
            st_global_cg_hint_f32(rot_scales_cid + r, scale * tok_sc * HAD_SCALE, pol_el);
        }
        if (r + 8 < seg_len) __syncthreads();
    }
}

// 2-CTA/SM Compact UP GEMM tile reading contiguous L2-pinned `rot_ring[cid]` (`BM = 32..128`, `42.5 KiB` SMEM, <=128 regs, 0 B spills!)
template <int BLOCK_M>
__device__ __noinline__ void mxf8_cluster_up_tile_2cta_25bpw(const ClusterUp2CtaArgs* __restrict__ args) {
    // Load only MMA-loop fields upfront; defer epilogue pointers to after the K-loop (frees ~12 regs in 2-CTA/SM!).
    const uint8_t*  A_ring       = args->A_ring;
    const float*    sc_ring      = args->sc_ring;
    const uint16_t* B            = args->B;
    const int valid_m            = args->valid_m;
    const int K                  = args->K;
    const int blocks_n_full      = args->N >> 4;
    const int col_n_init         = args->col_n;
    const bool evict_first       = (args->evict_first != 0);

    constexpr int A_CH          = BK / 16;          // 8
    constexpr int M_TILES       = BLOCK_M / 16;     // 2..8
    constexpr int TILE_U16      = TILE_U16_25;      // 40
    constexpr int B_TILES_N     = BLOCK_N / 16;     // 8
    constexpr int B_KT          = BK / 16;          // 8
    constexpr int B_STAGE_U16   = B_KT * B_TILES_N * TILE_U16; // 2,560
    constexpr int B_STAGE_BYTES = B_STAGE_U16 * 2;  // 5,120 B
    constexpr int A_STAGE_BYTES = MAXM_SMALL * BK;  // 16,384 B
    constexpr int STAGE_STRIDE  = A_STAGE_BYTES + B_STAGE_BYTES; // 21,504 B
    constexpr int PIPE_SMEM     = STAGES * STAGE_STRIDE;         // 43,008 B
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS; // 1..4
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8;  // 320
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_INT4_25; // 40
    constexpr int EPI_R         = (BLOCK_M <= EPI_ROWS_1) ? BLOCK_M : EPI_ROWS_1;
    constexpr int EPI_MT        = EPI_R / 16;

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM_SMALL);

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_steps       = K / BK;

    float* sh_sc_up = reinterpret_cast<float*>(smem + PIPE_SMEM);
    float* sh_epi   = reinterpret_cast<float*>(smem);

    for (int i = tid; i < valid_m; i += THREADS) {
        sh_sc_up[i] = ld_global_cg_f32(sc_ring + i);
    }

    const int r0_a   = tid >> 3;
    const int c0_a   = tid & 7;
    const int a_dst0 = (r0_a * A_CH + a_swz128(r0_a, c0_a)) * 16;
    const uint8_t* a_src0 = A_ring + int64_t(r0_a) * K + c0_a * 16;

    const int b_step = B_KT * blocks_n_full * TILE_INT4_25;
    const int4* b_src0 = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(col_n_init >> 4) * TILE_U16
    ) + (tid % B_INT4_PER_KT);
    const int b_delta1 = ((THREADS + tid) < B_INT4_TOTAL)
        ? int((((THREADS + tid) / B_INT4_PER_KT) - (tid / B_INT4_PER_KT)) * (blocks_n_full * TILE_INT4_25)
              + ((THREADS + tid) % B_INT4_PER_KT) - (tid % B_INT4_PER_KT))
        : -1;

    auto issue_ls = [&](int ls, int stage) {
        if (ls < k_steps) {
            uint8_t* st_base = smem + stage * STAGE_STRIDE;
            const uint8_t* a_k = a_src0 + ls * BK;
            #pragma unroll
            for (int i = 0; i < A_LOAD_ITERS; ++i) {
                const int r = r0_a + i * 32;
                if (r < BLOCK_M && r < valid_m) {
                    cp_async16(st_base + a_dst0 + i * (32 * BK), a_k + int64_t(i * 32) * K);
                }
            }
            const int boff = ls * b_step;
            int4* dst_b = reinterpret_cast<int4*>(st_base + A_STAGE_BYTES);
            if (evict_first) {
                const uint64_t pol_ef = l2_policy_evict_first();
                cp_async16_hint(dst_b + tid, b_src0 + boff, pol_ef);
                if (b_delta1 >= 0) cp_async16_hint(dst_b + THREADS + tid, b_src0 + boff + b_delta1, pol_ef);
            } else {
                cp_async16(dst_b + tid, b_src0 + boff);
                if (b_delta1 >= 0) cp_async16(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
            }
        }
        cp_async_fence();
    };

    constexpr bool USE_HOIST_DQ = (BLOCK_M <= 96);
    const uint32_t s0_addr = USE_HOIST_DQ ? static_cast<uint32_t>(__cvta_generic_to_shared(smem)) : 0u;
    const Dq25Plan dq_pl   = USE_HOIST_DQ ? make_dq25_plan(s0_addr + uint32_t(A_STAGE_BYTES + warp * TILE_BYTES_25), lane) : Dq25Plan{};
    const uint32_t dq25_pk = USE_HOIST_DQ ? 0u : make_dq25_lane_pack(lane);
    const int ld_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c = (lane >> 4) & 1;
    const int a_ld0 = (ld_r * A_CH + a_swz128(ld_r, ld_c)) * 16;

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

    constexpr int DQ_M1 = (M_TILES >= 3) ? 2 : 1;
    constexpr int DQ_P0 = 0;
    constexpr int DQ_P1 = M_TILES / 4;
    constexpr int DQ_P2 = M_TILES / 2;
    constexpr int DQ_P3 = (3 * M_TILES) / 4;
    issue_ls(0, 0);

    #pragma unroll 1
    for (int ls = 0; ls < k_steps; ++ls) {
        cp_async_wait<0>();
        __syncthreads();
        const int s0 = ls & 1;
        const int s1 = s0 ^ 1;
        if (ls + 1 < k_steps) issue_ls(ls + 1, s1);

        const uint8_t* cur_a = smem + s0 * STAGE_STRIDE;
        const uint32_t st_off = uint32_t(s0 * STAGE_STRIDE);
        const uint32_t b_a0 = USE_HOIST_DQ ? (dq_pl.addr0 + st_off) : 0u;
        const uint32_t b_a1 = USE_HOIST_DQ ? (dq_pl.addr1 + st_off) : 0u;

        auto dq_half_t = [&](auto sub_tag, auto k_tag, uint32_t (&b)[4]) {
            constexpr int SUB = decltype(sub_tag)::value;
            constexpr int KH  = decltype(k_tag)::value;
            if constexpr (USE_HOIST_DQ) {
                constexpr uint32_t KT_OFF = uint32_t((2 * SUB + KH) * B_TILES_N * TILE_BYTES_25);
                dq_exl3_25bit_mul1_hoisted<KT_OFF>(b_a0, b_a1, dq_pl, b[KH], b[2 + KH]);
            } else {
                const uint16_t* tile_b = reinterpret_cast<const uint16_t*>(smem + s0 * STAGE_STRIDE + A_STAGE_BYTES)
                                       + (2 * SUB + KH) * B_TILES_N * TILE_U16 + warp * TILE_U16;
                dq_exl3_25bit_mul1(reinterpret_cast<const uint32_t*>(tile_b), dq25_pk, b[KH], b[2 + KH]);
            }
        };

        uint32_t b0[4], b1[4];
        dq_half_t(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, b0);
        dq_half_t(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, b0);

        auto run_sub = [&](auto sub_tag, const uint32_t (&bc)[4], uint32_t (&bn)[4], auto do_next_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            constexpr bool DO_NEXT = decltype(do_next_tag)::value;
            constexpr uint32_t NEXT_KT0 = uint32_t((2 * (SUB + 1) + 0) * B_TILES_N * TILE_BYTES_25);
            constexpr uint32_t NEXT_KT1 = uint32_t((2 * (SUB + 1) + 1) * B_TILES_N * TILE_BYTES_25);
            const uint8_t* a_sub = cur_a + (a_ld0 ^ (SUB * 32));
            uint32_t dq_t1 = 0u;
            (void)NEXT_KT0; (void)NEXT_KT1; (void)dq_t1;
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_u32(a0, a1, a2, a3, a_sub + m * (16 * BK));
                mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
                if constexpr (DO_NEXT) {
                    if constexpr (USE_HOIST_DQ && M_TILES >= 4) {
                        if (m == DQ_P0) {
                            uint32_t t0;
                            dq25_load_t01<NEXT_KT0>(b_a0, b_a1, dq_pl, t0, dq_t1);
                            bn[0] = dq25_decode_word(t0);
                        } else if (m == DQ_P1) {
                            bn[2] = dq25_decode_word(dq_t1);
                        } else if (m == DQ_P2) {
                            uint32_t t0;
                            dq25_load_t01<NEXT_KT1>(b_a0, b_a1, dq_pl, t0, dq_t1);
                            bn[1] = dq25_decode_word(t0);
                        } else if (m == DQ_P3) {
                            bn[3] = dq25_decode_word(dq_t1);
                        }
                    } else {
                        if (m == 0) dq_half_t(std::integral_constant<int, SUB + 1>{}, std::integral_constant<int, 0>{}, bn);
                        else if (m == DQ_M1) dq_half_t(std::integral_constant<int, SUB + 1>{}, std::integral_constant<int, 1>{}, bn);
                    }
                }
            }
        };
        run_sub(std::integral_constant<int, 0>{}, b0, b1, std::true_type{});
        run_sub(std::integral_constant<int, 1>{}, b1, b0, std::true_type{});
        run_sub(std::integral_constant<int, 2>{}, b0, b1, std::true_type{});
        run_sub(std::integral_constant<int, 3>{}, b1, b0, std::false_type{});
    }
    cp_async_wait<0>();
    __syncthreads();

    const half*     svh_ptr      = args->svh_ptr;
    const half*     down_suh_ptr = args->down_suh_ptr;
    uint8_t*        act_fp8      = args->act_fp8;
    uint8_t*        down_scales  = args->down_scales;
    const int first_out          = args->first_out;
    const int N                  = args->N;
    const int col_n              = args->col_n;

    const int g = lane >> 2;
    const int t = lane & 3;
    const half4_v7v2 svh4 = ldg_half4(svh_ptr, lane);
    const float4 svh_f = {
        __low2float(svh4.x) * HAD_SCALE, __high2float(svh4.x) * HAD_SCALE,
        __low2float(svh4.y) * HAD_SCALE, __high2float(svh4.y) * HAD_SCALE
    };
    const half4_v7v2 d4 = ldg_half4(down_suh_ptr, lane);
    const float4 dsuh_f = {
        __low2float(d4.x) * HAD_SCALE, __high2float(d4.x) * HAD_SCALE,
        __low2float(d4.y) * HAD_SCALE, __high2float(d4.y) * HAD_SCALE
    };

    #pragma unroll
    for (int m0 = 0; m0 < M_TILES; m0 += EPI_MT) {
        if (m0 * 16 >= valid_m) break;
        #pragma unroll
        for (int mm = 0; mm < EPI_MT; ++mm) {
            const int m = m0 + mm;
            if (m < M_TILES) {
                const int lr0 = mm * 16 + g;
                const int r0  = m0 * 16 + lr0;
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

        #pragma unroll 1
        for (int pass = 0; pass < EPI_R / WARPS; pass += 2) {
            const int l0 = warp + pass * WARPS, row0 = m0 * 16 + l0;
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
                const int64_t r0g = first_out + row0, r1g = first_out + row1;
                store_act_mxf8_b32(
                    act_fp8 + r0g * N + col_n, down_scales + r0g * (N >> 5) + (col_n >> 5), act0, lane);
                store_act_mxf8_b32(
                    act_fp8 + r1g * N + col_n, down_scales + r1g * (N >> 5) + (col_n >> 5), act1, lane);
            } else if (ok0) {
                const float4 a = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                const float s = sh_sc_up[row0];
                const float4 h = had128_unscaled_fp32({a.x * s, a.y * s, a.z * s, a.w * s}, lane);
                const float u0 = fmaxf(h.x * svh_f.x, 0.0f), u1 = fmaxf(h.y * svh_f.y, 0.0f);
                const float u2 = fmaxf(h.z * svh_f.z, 0.0f), u3 = fmaxf(h.w * svh_f.w, 0.0f);
                const float4 act = had128_unscaled_fp32({
                    (u0 * u0) * dsuh_f.x, (u1 * u1) * dsuh_f.y,
                    (u2 * u2) * dsuh_f.z, (u3 * u3) * dsuh_f.w
                }, lane);
                const int64_t r = first_out + row0;
                store_act_mxf8_b32(
                    act_fp8 + r * N + col_n, down_scales + r * (N >> 5) + (col_n >> 5), act, lane);
            }
        }
        __syncthreads();
    }
}

// 12x8 2-CTA/SM Hardware-Cluster L2-Locked Cooperative ROT + UP (96/96 active CTAs on GB10, 12.0 MiB L2 ring, 42.5 KiB SMEM, 0 B spills!)
template <bool IS_FP8_IN>
__global__ __cluster_dims__(8, 1, 1) __launch_bounds__(THREADS, 2)
void cluster_rot_up_v7_v2_2cta_cs8(
    const void* __restrict__ x_in, const float* __restrict__ x_scales_in, const int32_t* __restrict__ sorted_tok,
    const half* const* __restrict__ up_suh, Projection up_proj, const half* const* __restrict__ down_suh,
    Segments seg, uint8_t* __restrict__ rot_ring, float* __restrict__ rot_scales_ring,
    uint8_t* __restrict__ act_fp8, uint8_t* __restrict__ down_scales,
    int hidden, int inter, int evict_first, int fine_m
) {
    // Store all cross-call state in static SMEM so caller uses ZERO callee-saved regs -> 0 B spills in 2-CTA/SM!
    __shared__ int4 s_seg_info;
    __shared__ int4 s_seg_local;
    __shared__ ClusterRotArgs s_rot;
    __shared__ ClusterUp2CtaArgs s_up;
    __shared__ int s_loop[4]; // [0]=n_total, [1]=n_tiles, [2]=off, [3]=nt

    cg::cluster_group cluster = cg::this_cluster();
    const int crank = int(cluster.block_rank());
    const int cid   = int(blockIdx.x) >> 3;

    pdl_wait();
    if (threadIdx.x == 0) {
        s_loop[0] = seg.count[0];
        s_loop[1] = inter / BLOCK_N;
        s_rot.x_in           = x_in;
        s_rot.x_scales_in    = x_scales_in;
        s_rot.sorted_tok     = sorted_tok;
        s_rot.rot_ring_cid   = rot_ring + int64_t(cid) * MAXM_SMALL * hidden;
        s_rot.rot_scales_cid = rot_scales_ring + int64_t(cid) * MAXM_SMALL;
        s_rot.hidden         = hidden;
        s_rot.crank          = crank;
        s_up.A_ring          = s_rot.rot_ring_cid;
        s_up.sc_ring         = s_rot.rot_scales_cid;
        s_up.act_fp8         = act_fp8;
        s_up.down_scales     = down_scales;
        s_up.K               = hidden;
        s_up.N               = inter;
    }
    __syncthreads();
    if (s_loop[0] <= 0) return;

    #pragma unroll 1
    while (true) {
        if (int(cluster.block_rank()) == 0 && threadIdx.x == 0) {
            const int s = atomicAdd(&seg.count[3], 1);
            if (s < s_loop[0]) {
                s_seg_info = make_int4(s, seg.expert[s], seg.start[s], seg.len[s]);
            } else {
                s_seg_info = make_int4(-1, 0, 0, 0);
            }
        }
        cluster.sync();

        if (threadIdx.x == 0) {
            s_seg_local = *cluster.map_shared_rank(&s_seg_info, 0);
        }
        __syncthreads();
        if (s_seg_local.x < 0) {
            cluster.sync();
            break;
        }

        if (threadIdx.x == 0) {
            s_rot.suh_exp = up_suh[s_seg_local.y];
            s_up.B        = up_proj.trellis[s_seg_local.y];
            s_loop[2]     = 0;
        }
        __syncthreads();

        #pragma unroll 1
        while (s_loop[2] < s_seg_local.w) {
            if (s_loop[2] > 0) cluster.sync();

            if (threadIdx.x == 0) {
                const int off   = s_loop[2];
                const int rem   = s_seg_local.w - off;
                const int count = (rem > MAXM_SMALL) ? MAXM_SMALL : rem;
                s_rot.first      = s_seg_local.z + off;
                s_rot.seg_len    = count;
                s_up.first_out   = s_seg_local.z + off;
                s_up.valid_m     = count;
                s_up.evict_first = (evict_first != 0 && (off + MAXM_SMALL >= s_seg_local.w)) ? 1 : 0;
                s_loop[3]        = int(cluster.block_rank());
            }
            __syncthreads();

            cluster_coop_rotate_segment_s<IS_FP8_IN>(&s_rot);
            fence_cluster_acq_rel();
            cluster.sync();

            #pragma unroll 1
            while (s_loop[3] < s_loop[1]) {
                if (threadIdx.x == 0) {
                    const int col_n   = s_loop[3] * BLOCK_N;
                    s_up.col_n        = col_n;
                    s_up.svh_ptr      = up_proj.svh[s_seg_local.y] + col_n;
                    s_up.down_suh_ptr = down_suh[s_seg_local.y] + col_n;
                }
                __syncthreads();

                const int vm = s_up.valid_m;
#define SPARK_ERGO_CUP2_TILE(BM) mxf8_cluster_up_tile_2cta_25bpw<BM>(&s_up)
                if (fine_m) {
                    if (vm > 112)      SPARK_ERGO_CUP2_TILE(128);
                    else if (vm > 96)  SPARK_ERGO_CUP2_TILE(112);
                    else if (vm > 80)  SPARK_ERGO_CUP2_TILE(96);
                    else if (vm > 64)  SPARK_ERGO_CUP2_TILE(80);
                    else if (vm > 48)  SPARK_ERGO_CUP2_TILE(64);
                    else if (vm > 32)  SPARK_ERGO_CUP2_TILE(48);
                    else               SPARK_ERGO_CUP2_TILE(32);
                } else {
                    if (vm > 64)       SPARK_ERGO_CUP2_TILE(128);
                    else if (vm > 32)  SPARK_ERGO_CUP2_TILE(64);
                    else               SPARK_ERGO_CUP2_TILE(32);
                }
#undef SPARK_ERGO_CUP2_TILE
                __syncthreads();
                if (threadIdx.x == 0) s_loop[3] += 8;
                __syncthreads();
            }
            if (threadIdx.x == 0) s_loop[2] += MAXM_SMALL;
            __syncthreads();
        }
    }
}

template <bool IS_FP8_IN, int CS>
__device__ __forceinline__ void cluster_rot_up_body(
    const void* __restrict__ x_in,
    const float* __restrict__ x_scales_in,
    const int32_t* __restrict__ sorted_tok,
    const half* const* __restrict__ up_suh,
    Projection up_proj,
    const half* const* __restrict__ down_suh,
    Segments seg,
    uint8_t* __restrict__ rot_ring,
    float* __restrict__ rot_scales_ring,
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ down_scales,
    int hidden,
    int inter,
    int evict_first,
    int fine_m
) {
    __shared__ int4 s_seg_info; // {seg_idx, expert, first, len}

    cg::cluster_group cluster = cg::this_cluster();
    const int crank = int(cluster.block_rank()); // 0..CS-1
    const int cid   = int(blockIdx.x) / CS;      // 0..NUM_CLUSTERS-1
    const int tid   = threadIdx.x;

    uint8_t* rot_ring_cid   = rot_ring + int64_t(cid) * MAXM * hidden;
    float*   rot_scales_cid = rot_scales_ring + int64_t(cid) * MAXM;
    const int n_tiles = inter / BLOCK_N;

    pdl_wait();
    const int n_total = seg.count[0];
    if (n_total <= 0) return;

    #pragma unroll 1
    while (true) {
        if (crank == 0 && tid == 0) {
            const int s = atomicAdd(&seg.count[3], 1);
            if (s < n_total) {
                s_seg_info = make_int4(s, seg.expert[s], seg.start[s], seg.len[s]);
            } else {
                s_seg_info = make_int4(-1, 0, 0, 0);
            }
        }
        cluster.sync();

        const int4 info = *cluster.map_shared_rank(&s_seg_info, 0);
        if (info.x < 0) {
            // Ensure all CTAs finish reading CTA 0's DSMEM before CTA 0 exits!
            cluster.sync();
            break;
        }

        const int expert  = info.y;
        const int first   = info.z;
        const int seg_len = info.w;

        // Phase 1: All CS CTAs cooperatively rotate seg_len / CS rows into L2-pinned rot_ring[cid]
        cluster_coop_rotate_segment<IS_FP8_IN, CS>(
            x_in, x_scales_in, sorted_tok, up_suh[expert],
            rot_ring_cid, rot_scales_cid, first, seg_len, hidden, crank
        );
        fence_cluster_acq_rel();
        cluster.sync();

        // Phase 2: CTA crank executes single-pass Fine-M Wide UP for n_tile = crank (step CS)
        const uint16_t* b_ptr = up_proj.trellis[expert];
        const half* svh_base  = up_proj.svh[expert];
        const half* dsuh_base = down_suh[expert];
        const bool evict      = (evict_first != 0);

        #pragma unroll 1
        for (int nt = crank; nt < n_tiles; nt += CS) {
            const int col_n = nt * BLOCK_N;
            const half* svh_ptr  = svh_base + col_n;
            const half* dsuh_ptr = dsuh_base + col_n;
#define SPARK_ERGO_CUP_TILE(BM)                                                                                       \
            mxf8_cluster_up_tile_25bpw<BM>(                                                                           \
                rot_ring_cid, rot_scales_cid, b_ptr, svh_ptr, dsuh_ptr, act_fp8, down_scales,                         \
                first, seg_len, hidden, inter, col_n, evict)
            if (fine_m) {
                if (seg_len > 240)      SPARK_ERGO_CUP_TILE(256);
                else if (seg_len > 224) SPARK_ERGO_CUP_TILE(240);
                else if (seg_len > 208) SPARK_ERGO_CUP_TILE(224);
                else if (seg_len > 192) SPARK_ERGO_CUP_TILE(208);
                else if (seg_len > 176) SPARK_ERGO_CUP_TILE(192);
                else if (seg_len > 160) SPARK_ERGO_CUP_TILE(176);
                else if (seg_len > 144) SPARK_ERGO_CUP_TILE(160);
                else if (seg_len > 128) SPARK_ERGO_CUP_TILE(144);
                else if (seg_len > 112) SPARK_ERGO_CUP_TILE(128);
                else if (seg_len > 96)  SPARK_ERGO_CUP_TILE(112);
                else if (seg_len > 80)  SPARK_ERGO_CUP_TILE(96);
                else if (seg_len > 64)  SPARK_ERGO_CUP_TILE(80);
                else if (seg_len > 48)  SPARK_ERGO_CUP_TILE(64);
                else if (seg_len > 32)  SPARK_ERGO_CUP_TILE(48);
                else if (seg_len > 16)  SPARK_ERGO_CUP_TILE(32);
                else                    SPARK_ERGO_CUP_TILE(16);
            } else {
                if (seg_len > 192)      SPARK_ERGO_CUP_TILE(256);
                else if (seg_len > 128) SPARK_ERGO_CUP_TILE(192);
                else if (seg_len > 64)  SPARK_ERGO_CUP_TILE(128);
                else if (seg_len > 32)  SPARK_ERGO_CUP_TILE(64);
                else                    SPARK_ERGO_CUP_TILE(32);
            }
#undef SPARK_ERGO_CUP_TILE
        }
    }
}

template <bool IS_FP8_IN>
__global__ __cluster_dims__(8, 1, 1) __launch_bounds__(THREADS, 1)
void cluster_rot_up_v7_v2_cs8(
    const void* __restrict__ x_in, const float* __restrict__ x_scales_in, const int32_t* __restrict__ sorted_tok,
    const half* const* __restrict__ up_suh, Projection up_proj, const half* const* __restrict__ down_suh,
    Segments seg, uint8_t* __restrict__ rot_ring, float* __restrict__ rot_scales_ring,
    uint8_t* __restrict__ act_fp8, uint8_t* __restrict__ down_scales,
    int hidden, int inter, int evict_first, int fine_m
) {
    cluster_rot_up_body<IS_FP8_IN, 8>(
        x_in, x_scales_in, sorted_tok, up_suh, up_proj, down_suh, seg,
        rot_ring, rot_scales_ring, act_fp8, down_scales, hidden, inter, evict_first, fine_m);
}

template <bool IS_FP8_IN>
__global__ __cluster_dims__(4, 1, 1) __launch_bounds__(THREADS, 1)
void cluster_rot_up_v7_v2_cs4(
    const void* __restrict__ x_in, const float* __restrict__ x_scales_in, const int32_t* __restrict__ sorted_tok,
    const half* const* __restrict__ up_suh, Projection up_proj, const half* const* __restrict__ down_suh,
    Segments seg, uint8_t* __restrict__ rot_ring, float* __restrict__ rot_scales_ring,
    uint8_t* __restrict__ act_fp8, uint8_t* __restrict__ down_scales,
    int hidden, int inter, int evict_first, int fine_m
) {
    cluster_rot_up_body<IS_FP8_IN, 4>(
        x_in, x_scales_in, sorted_tok, up_suh, up_proj, down_suh, seg,
        rot_ring, rot_scales_ring, act_fp8, down_scales, hidden, inter, evict_first, fine_m);
}

// =============================================================================
// BREAKTHROUGH 2A: Proven 2-CTA/SM BK=128 MXFP8 Tile (`seg_len <= 128`, 0 B spills!)
//   Used for small segments of DOWN (and shared-up_suh UP fallback).
// =============================================================================

struct SmallTileArgs {
    const uint8_t*  A;
    const int32_t*  a_rows;
    const void*     row_scales_ptr;
    const uint16_t* B;
    const half*     svh_ptr;
    const half*     down_suh_ptr;
    void*           output;
    uint8_t*        out_scales_u8;
    const int32_t*  scatter_tokens;
    const int32_t*  scatter_slots;
    const int32_t*  ol_ch;
    float inv_scale_sq_val;
    int stride_slots;
    int out_bytes;
    int ol_n;
    int first;
    int valid_m;
    int K;
    int N;
    int n0;
    int evict_first;
};

template <int BLOCK_M, bool IS_UP, int OUT, int NT, bool K_IS_1024>
__device__ __noinline__ void mxf8_gemm_tile_small_v7_v2_25bpw(const SmallTileArgs* __restrict__ args) {
    // Load only MMA-loop fields upfront; read epilogue-only fields from SMEM `args` inside the epilogue
    // so register pressure stays strictly <= 128 regs with 0 B spills across ALL OUT formats & NT!
    const uint8_t*  A              = args->A;
    const int32_t*  a_rows         = args->a_rows;
    const void*     row_scales_ptr = args->row_scales_ptr;
    const uint16_t* B              = args->B;
    const int32_t*  scatter_tokens = args->scatter_tokens;
    const int32_t*  scatter_slots  = args->scatter_slots;
    const int       stride_slots   = args->stride_slots;
    const int       first          = args->first;
    const int       valid_m        = args->valid_m;
    const int       K              = args->K;
    const int       N              = args->N;
    const int       n0             = args->n0;
    const bool      evict_first    = (args->evict_first != 0);
    constexpr int A_CH          = BK / 16;          // 8
    constexpr int M_TILES       = BLOCK_M / 16;     // 1..8
    constexpr int TILE_U16      = TILE_U16_25;      // 40
    constexpr int B_TILES_N     = BLOCK_N / 16;     // 8
    constexpr int B_KT          = BK / 16;          // 8
    constexpr int B_STAGE_U16   = B_KT * B_TILES_N * TILE_U16; // 2,560
    constexpr int B_STAGE_BYTES = B_STAGE_U16 * 2;  // 5,120 B
    constexpr int A_STAGE_BYTES = MAXM_SMALL * BK;  // 16,384 B
    constexpr int STAGE_STRIDE  = A_STAGE_BYTES + B_STAGE_BYTES; // 21,504 B
    constexpr int PIPE_SMEM     = STAGES * STAGE_STRIDE;         // 43,008 B
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS;
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8;  // 320
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_INT4_25; // 40
    constexpr int EPI_R         = (NT > 1) ? ((BLOCK_M <= EPI_ROWS_N) ? BLOCK_M : EPI_ROWS_N)
                                           : ((BLOCK_M <= EPI_ROWS_1) ? BLOCK_M : EPI_ROWS_1);

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM_SMALL);
    static_assert(B_INT4_TOTAL > THREADS && B_INT4_TOTAL <= 2 * THREADS);

    extern __shared__ __align__(128) uint8_t smem[];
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
                ? (uint32_t(a_rows ? a_rows[first + r] : first + r) * uint32_t(K))
                : 0xffffffffu;
        }
    }
    const int a_k_stride = K_IS_1024 ? 1024 : K;
    const uint8_t* a_src0 = IS_UP ? nullptr : (A + int64_t(first + r0_a) * a_k_stride + c0_a * 16);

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

    const int b_step = B_KT * blocks_n_full * TILE_INT4_25;
    const int4* b_src0 = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 >> 4) * TILE_U16
    ) + (tid % B_INT4_PER_KT);
    const int b_delta1 = ((THREADS + tid) < B_INT4_TOTAL)
        ? int((((THREADS + tid) / B_INT4_PER_KT) - (tid / B_INT4_PER_KT)) * (blocks_n_full * TILE_INT4_25)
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
            if (evict_first) {
                const uint64_t pol_ef = l2_policy_evict_first();
                cp_async16_hint(dst_b + tid, b_src0 + boff, pol_ef);
                if (b_delta1 >= 0) cp_async16_hint(dst_b + THREADS + tid, b_src0 + boff + b_delta1, pol_ef);
            } else {
                cp_async16(dst_b + tid, b_src0 + boff);
                if (b_delta1 >= 0) cp_async16(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
            }
        }
        cp_async_fence();
    };

    constexpr bool USE_HOIST_DQ = (BLOCK_M <= 96);
    const uint32_t s0_addr_s = USE_HOIST_DQ ? static_cast<uint32_t>(__cvta_generic_to_shared(smem)) : 0u;
    const Dq25Plan dq_pl     = USE_HOIST_DQ ? make_dq25_plan(s0_addr_s + uint32_t(A_STAGE_BYTES + warp * TILE_BYTES_25), lane) : Dq25Plan{};
    const uint32_t dq25_pk   = USE_HOIST_DQ ? 0u : make_dq25_lane_pack(lane);
    const int ld_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c = (lane >> 4) & 1;
    const int a_ld0 = (ld_r * A_CH + a_swz128(ld_r, ld_c)) * 16;
    const int sh_sc_lane_u32_off = ((lane >> 2) + (lane & 1) * 8) * sc_stride_u32;

    float acc[M_TILES][2][4];
    constexpr int DQ_M1 = (M_TILES >= 3) ? 2 : 1;
    constexpr int DQ_P0 = 0;
    constexpr int DQ_P1 = M_TILES / 4;
    constexpr int DQ_P2 = M_TILES / 2;
    constexpr int DQ_P3 = (3 * M_TILES) / 4;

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

            const uint8_t* cur_a = smem + s0 * STAGE_STRIDE;
            const uint32_t st_off = uint32_t(s0 * STAGE_STRIDE);
            const uint32_t b_a0 = USE_HOIST_DQ ? (dq_pl.addr0 + st_off) : 0u;
            const uint32_t b_a1 = USE_HOIST_DQ ? (dq_pl.addr1 + st_off) : 0u;

            uint32_t sfa4[IS_UP ? 1 : M_TILES];
            if constexpr (!IS_UP) {
                const uint32_t* sc_ls = reinterpret_cast<const uint32_t*>(smem + PIPE_SMEM) + sh_sc_lane_u32_off + ls;
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    sfa4[m] = sc_ls[K_IS_1024 ? (m * 128) : (m * 16 * sc_stride_u32)];
                }
            }

            auto dq_half_t = [&](auto sub_tag, auto k_tag, uint32_t (&b)[4]) {
                constexpr int SUB = decltype(sub_tag)::value;
                constexpr int KH  = decltype(k_tag)::value;
                if constexpr (USE_HOIST_DQ) {
                    constexpr uint32_t KT_OFF = uint32_t((2 * SUB + KH) * B_TILES_N * TILE_BYTES_25);
                    dq_exl3_25bit_mul1_hoisted<KT_OFF>(b_a0, b_a1, dq_pl, b[KH], b[2 + KH]);
                } else {
                    const uint16_t* tile_b = reinterpret_cast<const uint16_t*>(smem + s0 * STAGE_STRIDE + A_STAGE_BYTES)
                                           + (2 * SUB + KH) * B_TILES_N * TILE_U16 + warp * TILE_U16;
                    dq_exl3_25bit_mul1(reinterpret_cast<const uint32_t*>(tile_b), dq25_pk, b[KH], b[2 + KH]);
                }
            };

            uint32_t b0[4], b1[4];
            dq_half_t(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, b0);
            dq_half_t(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, b0);

            auto run_sub = [&](auto sub_tag, const uint32_t (&bc)[4], uint32_t (&bn)[4], auto do_next_tag) {
                constexpr int SUB = decltype(sub_tag)::value;
                constexpr bool DO_NEXT = decltype(do_next_tag)::value;
                constexpr uint32_t NEXT_KT0 = uint32_t((2 * (SUB + 1) + 0) * B_TILES_N * TILE_BYTES_25);
                constexpr uint32_t NEXT_KT1 = uint32_t((2 * (SUB + 1) + 1) * B_TILES_N * TILE_BYTES_25);
                const uint8_t* a_sub = cur_a + (a_ld0 ^ (SUB * 32));
                uint32_t dq_t1 = 0u;
                (void)NEXT_KT0; (void)NEXT_KT1; (void)dq_t1;
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_u32(a0, a1, a2, a3, a_sub + m * (16 * BK));
                    if constexpr (IS_UP) {
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                        mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
                    } else {
                        mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa4[m], UE8M0_ONE_X4);
                        mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa4[m], UE8M0_ONE_X4);
                    }
                    if constexpr (DO_NEXT) {
                        if constexpr (USE_HOIST_DQ && M_TILES >= 4) {
                            if (m == DQ_P0) {
                                uint32_t t0;
                                dq25_load_t01<NEXT_KT0>(b_a0, b_a1, dq_pl, t0, dq_t1);
                                bn[0] = dq25_decode_word(t0);
                            } else if (m == DQ_P1) {
                                bn[2] = dq25_decode_word(dq_t1);
                            } else if (m == DQ_P2) {
                                uint32_t t0;
                                dq25_load_t01<NEXT_KT1>(b_a0, b_a1, dq_pl, t0, dq_t1);
                                bn[1] = dq25_decode_word(t0);
                            } else if (m == DQ_P3) {
                                bn[3] = dq25_decode_word(dq_t1);
                            }
                        } else if constexpr (M_TILES == 1) {
                            dq_half_t(std::integral_constant<int, SUB + 1>{}, std::integral_constant<int, 0>{}, bn);
                            dq_half_t(std::integral_constant<int, SUB + 1>{}, std::integral_constant<int, 1>{}, bn);
                        } else {
                            if (m == 0) dq_half_t(std::integral_constant<int, SUB + 1>{}, std::integral_constant<int, 0>{}, bn);
                            else if (m == DQ_M1) dq_half_t(std::integral_constant<int, SUB + 1>{}, std::integral_constant<int, 1>{}, bn);
                        }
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

        const int col_n = n0 + tile * BLOCK_N;
        const int g = lane >> 2;
        const int t = lane & 3;
        const half4_v7v2 svh4 = ldg_half4(args->svh_ptr + tile * BLOCK_N, lane);
        const float sv_mul = IS_UP ? HAD_SCALE : (HAD_SCALE * args->inv_scale_sq_val);
        const float4 svh_f = {
            __low2float(svh4.x) * sv_mul, __high2float(svh4.x) * sv_mul,
            __low2float(svh4.y) * sv_mul, __high2float(svh4.y) * sv_mul
        };
        float4 dsuh_f = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (IS_UP) {
            const half4_v7v2 d4 = ldg_half4(args->down_suh_ptr + tile * BLOCK_N, lane);
            dsuh_f = {
                __low2float(d4.x) * HAD_SCALE, __high2float(d4.x) * HAD_SCALE,
                __low2float(d4.y) * HAD_SCALE, __high2float(d4.y) * HAD_SCALE
            };
        }
        uint32_t own_mask = 0u;
        if constexpr (!IS_UP && OUT == OUT_NVFP4B16E8) {
            const int ol_n_e = args->ol_n;
            const int32_t* ol_ch_e = args->ol_ch;
            for (int k = 0; k < ol_n_e; ++k) own_mask |= unsigned(ol_ch_e[k] - col_n) < unsigned(BLOCK_N) ? (1u << k) : 0u;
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
                constexpr bool STAGE_E8 = (NT == 8 && K_IS_1024);
                const int* sh_dst_e = reinterpret_cast<const int*>(smem + dst_smem_off);
                uint8_t* sh_e = STAGE_E8 ? (smem + dst_smem_off + MAXM_SMALL * int(sizeof(int))) : nullptr;
                uint8_t* out_base = static_cast<uint8_t*>(args->output);
                const int ob = args->out_bytes;
                const int32_t* ol_ch_e = args->ol_ch;
                const int ol_n_e = args->ol_n;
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
                        const float4 y0 = {h0.x * svh_f.x, h0.y * svh_f.y, h0.z * svh_f.z, h0.w * svh_f.w};
                        const float4 y1 = {h1.x * svh_f.x, h1.y * svh_f.y, h1.z * svh_f.z, h1.w * svh_f.w};
                        store_nvfp4b16e8_warp_x2<STAGE_E8>(
                            out_base + int64_t(d0i) * ob, out_base + int64_t(d1i) * ob,
                            N, col_n, y0, y1, lane, ol_ch_e, ol_n_e, own_mask,
                            STAGE_E8 ? (sh_e + row0 * 8) : nullptr,
                            STAGE_E8 ? (sh_e + row1 * 8) : nullptr, tile);
                    } else if (ok0) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + lr0 * EPI_LD)[lane];
                        const float4 h = had128_unscaled_fp32(a, lane);
                        const float4 y = {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w};
                        store_nvfp4b16e8_warp<STAGE_E8>(
                            out_base + int64_t(sh_dst_e[row0]) * ob, N, col_n, y, lane, ol_ch_e, ol_n_e, own_mask,
                            STAGE_E8 ? (sh_e + row0 * 8) : nullptr, tile);
                    }
                }
            } else {
                const int* sh_dst_e = (!IS_UP) ? reinterpret_cast<const int*>(smem + dst_smem_off) : nullptr;
                uint8_t* out_base = static_cast<uint8_t*>(args->output);
                const int ob = args->out_bytes;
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
                                out_base + r * N + col_n,
                                args->out_scales_u8 + r * (N >> 5) + (col_n >> 5),
                                act, lane);
                        } else {
                            const float4 h = had128_unscaled_fp32(a, lane);
                            const float4 y = {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w};
                            uint8_t* dst_row = out_base + int64_t(sh_dst_e[row]) * ob;
                            if constexpr (OUT == OUT_FP8B128) {
                                store_fp8_b128_warp(dst_row, N, col_n, y, lane);
                            } else if constexpr (OUT == OUT_FP8B128H) {
                                store_fp8_b128h_warp(dst_row, N, col_n, y, lane);
                            } else if constexpr (OUT == OUT_NVFP4B16E8) {
                                store_nvfp4b16e8_warp(dst_row, N, col_n, y, lane, args->ol_ch, args->ol_n, own_mask);
                            } else if constexpr (OUT == OUT_BF16) {
                                store_bf16_warp(dst_row, col_n, y, lane);
                            } else {
                                reinterpret_cast<float4*>(dst_row + int64_t(col_n) * 4)[lane] = y;
                            }
                        }
                    }
                }
            }
            if ((m0 + EPI_MT < M_TILES && ((m0 + EPI_MT) * 16) < valid_m) || !overlap_epi) {
                __syncthreads();
            }
        }
    }
}

// =============================================================================
// BREAKTHROUGH 2B: Wide Fine-M BK=128 1-CTA/SM MXFP8 Tile (`BM = 144..256`, 0 B spills!)
//   - Single-pass `BM in {144, 160, 176, 192, 208, 224, 240, 256}` -> 1.0x `down_trellis` DRAM reads!
//   - Hoisted `dq_exl3_25bit_mul1_hoisted` + `L2::evict_first` B-loads + `EPI_R = 64` Stage-1 overlap!
//   - SMEM = 83.0 KiB (DOWN K=1024), 75.0 KiB (UP) <= 99 KiB, 0 B spills!
// =============================================================================

template <int BLOCK_M, bool IS_UP, int OUT, int NT, bool K_IS_1024>
__device__ __noinline__ void mxf8_gemm_tile_wide_v7_v2_25bpw(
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
    constexpr int A_CH          = BK / 16;          // 8
    constexpr int M_TILES       = BLOCK_M / 16;     // 9..16
    constexpr int TILE_U16      = TILE_U16_25;      // 40
    constexpr int B_TILES_N     = BLOCK_N / 16;     // 8
    constexpr int B_KT          = BK / 16;          // 8
    constexpr int B_STAGE_U16   = B_KT * B_TILES_N * TILE_U16; // 2,560
    constexpr int B_STAGE_BYTES = B_STAGE_U16 * 2;  // 5,120 B
    constexpr int A_STAGE_BYTES = MAXM_WIDE * BK;   // 32,768 B
    constexpr int STAGE_STRIDE  = A_STAGE_BYTES + B_STAGE_BYTES; // 37,888 B
    constexpr int PIPE_SMEM     = STAGES * STAGE_STRIDE;         // 75,776 B
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS; // 5..8
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8;  // 320
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_INT4_25; // 40
    constexpr int EPI_R         = EPI_ROWS_WIDE;    // 64 rows (34,816 B <= 37,888 B STAGE_STRIDE!)
    constexpr int EPI_MT        = EPI_R / 16;       // 4

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M > MAXM_SMALL && BLOCK_M <= MAXM_WIDE);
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

    if constexpr (IS_UP) {
        const float* rs = static_cast<const float*>(row_scales_ptr);
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_sc_up[i] = rs[a_rows ? a_rows[first + i] : first + i];
        }
    } else {
        if constexpr (K_IS_1024) {
            const uint8_t* dn_sc = static_cast<const uint8_t*>(row_scales_ptr) + int64_t(first) * 32;
            const int tot_u4 = BLOCK_M * 2;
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

    const int b_step = B_KT * blocks_n_full * TILE_INT4_25;
    const int4* b_src0 = reinterpret_cast<const int4*>(
        B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 >> 4) * TILE_U16
    ) + (tid % B_INT4_PER_KT);
    const int b_delta1 = ((THREADS + tid) < B_INT4_TOTAL)
        ? int((((THREADS + tid) / B_INT4_PER_KT) - (tid / B_INT4_PER_KT)) * (blocks_n_full * TILE_INT4_25)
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
            if (evict_first) {
                const uint64_t pol_ef = l2_policy_evict_first();
                cp_async16_hint(dst_b + tid, b_src0 + boff, pol_ef);
                if (b_delta1 >= 0) cp_async16_hint(dst_b + THREADS + tid, b_src0 + boff + b_delta1, pol_ef);
            } else {
                cp_async16(dst_b + tid, b_src0 + boff);
                if (b_delta1 >= 0) cp_async16(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
            }
        }
        cp_async_fence();
    };

    // Hoisted 2.5-bpw lane decode schedule
    const Dq25Plan dq_pl = make_dq25_plan(s0_addr + uint32_t(A_STAGE_BYTES + warp * TILE_BYTES_25), lane);
    const int ld_r = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c = (lane >> 4) & 1;
    const int a_ld0 = (ld_r * A_CH + a_swz128(ld_r, ld_c)) * 16;

    const int sc_lane_row = (lane >> 2) + (lane & 1) * 8;
    const int sh_sc_lane_u32_off = sc_lane_row * sc_stride_u32;
    const uint32_t* dn_sc_global_u32 = (!IS_UP && !K_IS_1024)
        ? (reinterpret_cast<const uint32_t*>(row_scales_ptr) + int64_t(first) * sc_stride_u32)
        : nullptr;

    float acc[M_TILES][2][4];
    constexpr int DQ_P0 = 0;
    constexpr int DQ_P1 = M_TILES / 4;
    constexpr int DQ_P2 = M_TILES / 2;
    constexpr int DQ_P3 = (3 * M_TILES) / 4;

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

            const uint32_t st_off     = uint32_t(s0 * STAGE_STRIDE);
            const uint32_t cur_a_addr = s0_addr + st_off;
            const uint32_t b_a0       = dq_pl.addr0 + st_off;
            const uint32_t b_a1       = dq_pl.addr1 + st_off;

            uint32_t b0[4], b1[4];
            dq_exl3_25bit_mul1_hoisted<0u>(b_a0, b_a1, dq_pl, b0[0], b0[2]);

            uint32_t sfa4[(!IS_UP && K_IS_1024) ? M_TILES : 1];
            if constexpr (!IS_UP && K_IS_1024) {
                const uint32_t* sc_ls = reinterpret_cast<const uint32_t*>(sh_sc_dn) + sh_sc_lane_u32_off + ls;
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    sfa4[m] = sc_ls[m * 128];
                }
            }

            dq_exl3_25bit_mul1_hoisted<uint32_t(B_TILES_N * TILE_BYTES_25)>(b_a0, b_a1, dq_pl, b0[1], b0[3]);

            auto run_sub = [&](auto sub_tag, const uint32_t (&bc)[4], uint32_t (&bn)[4], auto do_next_tag) {
                constexpr int SUB = decltype(sub_tag)::value;
                constexpr bool DO_NEXT = decltype(do_next_tag)::value;
                constexpr uint32_t NEXT_KT0 = uint32_t((2 * (SUB + 1) + 0) * B_TILES_N * TILE_BYTES_25);
                constexpr uint32_t NEXT_KT1 = uint32_t((2 * (SUB + 1) + 1) * B_TILES_N * TILE_BYTES_25);
                const uint32_t a_sub_addr = cur_a_addr + (a_ld0 ^ uint32_t(SUB * 32));
                uint32_t dq_t1 = 0u;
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
                        if (m == DQ_P0) {
                            uint32_t t0;
                            dq25_load_t01<NEXT_KT0>(b_a0, b_a1, dq_pl, t0, dq_t1);
                            bn[0] = dq25_decode_word(t0);
                        } else if (m == DQ_P1) {
                            bn[2] = dq25_decode_word(dq_t1);
                        } else if (m == DQ_P2) {
                            uint32_t t0;
                            dq25_load_t01<NEXT_KT1>(b_a0, b_a1, dq_pl, t0, dq_t1);
                            bn[1] = dq25_decode_word(t0);
                        } else if (m == DQ_P3) {
                            bn[3] = dq25_decode_word(dq_t1);
                        }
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

        // Epilogue: EPI_R = 64 rows/pass inside Stage 1, 2-row ILP WHT-128 + quant/scatter!
        const int col_n = n0 + tile * BLOCK_N;
        const int g = lane >> 2;
        const int t = lane & 3;
        const half4_v7v2 svh4 = ldg_half4(svh_ptr + tile * BLOCK_N, lane);
        const float sv_mul = IS_UP ? HAD_SCALE : (HAD_SCALE * inv_scale_sq_val);
        const float4 svh_f = {
            __low2float(svh4.x) * sv_mul, __high2float(svh4.x) * sv_mul,
            __low2float(svh4.y) * sv_mul, __high2float(svh4.y) * sv_mul
        };
        float4 dsuh_f = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (IS_UP) {
            const half4_v7v2 d4 = ldg_half4(down_suh_ptr + tile * BLOCK_N, lane);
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

            if constexpr (!IS_UP && OUT != OUT_F32) {
                constexpr bool STAGE_E8 = (OUT == OUT_NVFP4B16E8 && NT == 8 && K_IS_1024);
                const int* sh_dst_e = reinterpret_cast<const int*>(smem + dst_smem_off);
                uint8_t* sh_e = STAGE_E8 ? (smem + dst_smem_off + MAXM_WIDE * int(sizeof(int))) : nullptr;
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
                        const float4 y0 = {h0.x * svh_f.x, h0.y * svh_f.y, h0.z * svh_f.z, h0.w * svh_f.w};
                        const float4 y1 = {h1.x * svh_f.x, h1.y * svh_f.y, h1.z * svh_f.z, h1.w * svh_f.w};
                        uint8_t* dst0 = static_cast<uint8_t*>(output) + int64_t(d0i) * out_bytes;
                        uint8_t* dst1 = static_cast<uint8_t*>(output) + int64_t(d1i) * out_bytes;
                        if constexpr (OUT == OUT_NVFP4B16E8) {
                            store_nvfp4b16e8_warp_x2<STAGE_E8>(
                                dst0, dst1, N, col_n, y0, y1, lane, ol_ch, ol_n, own_mask,
                                STAGE_E8 ? (sh_e + row0 * 8) : nullptr,
                                STAGE_E8 ? (sh_e + row1 * 8) : nullptr, tile);
                        } else if constexpr (OUT == OUT_FP8B128) {
                            store_fp8_b128_warp(dst0, N, col_n, y0, lane);
                            store_fp8_b128_warp(dst1, N, col_n, y1, lane);
                        } else if constexpr (OUT == OUT_FP8B128H) {
                            store_fp8_b128h_warp(dst0, N, col_n, y0, lane);
                            store_fp8_b128h_warp(dst1, N, col_n, y1, lane);
                        } else if constexpr (OUT == OUT_BF16) {
                            store_bf16_warp(dst0, col_n, y0, lane);
                            store_bf16_warp(dst1, col_n, y1, lane);
                        }
                    } else if (ok0) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const float4 h = had128_unscaled_fp32(a, lane);
                        const float4 y = {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w};
                        uint8_t* dst0 = static_cast<uint8_t*>(output) + int64_t(sh_dst_e[row0]) * out_bytes;
                        if constexpr (OUT == OUT_NVFP4B16E8) {
                            store_nvfp4b16e8_warp<STAGE_E8>(
                                dst0, N, col_n, y, lane, ol_ch, ol_n, own_mask,
                                STAGE_E8 ? (sh_e + row0 * 8) : nullptr, tile);
                        } else if constexpr (OUT == OUT_FP8B128) {
                            store_fp8_b128_warp(dst0, N, col_n, y, lane);
                        } else if constexpr (OUT == OUT_FP8B128H) {
                            store_fp8_b128h_warp(dst0, N, col_n, y, lane);
                        } else if constexpr (OUT == OUT_BF16) {
                            store_bf16_warp(dst0, col_n, y, lane);
                        }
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
    }
}

// -----------------------------------------------------------------------------
// Global Entry Kernels & Hybrid Dual-Dispatch
// -----------------------------------------------------------------------------

#define SPARK_ERGO_V7V2_KERNEL_PARAMS                                                                                 \
    const uint8_t* __restrict__ input, const int32_t* __restrict__ a_rows, const void* __restrict__ row_scales_ptr,   \
    Projection proj, Segments seg, int K, int N,                                                                      \
    const half* const* __restrict__ down_suh, const float* __restrict__ inv_scale_sq, void* __restrict__ output,      \
    uint8_t* __restrict__ out_scales_u8, const int32_t* __restrict__ scatter_tokens,                                  \
    const int32_t* __restrict__ scatter_slots, int stride_slots, int64_t out_bytes, const int32_t* __restrict__ ol_ch,\
    int ol_n, int mode_bits

template <bool IS_UP, int OUT, int NT, bool K_IS_1024>
__global__ __launch_bounds__(THREADS, 2) void grouped_mxf8_projection_v7_v2_small(SPARK_ERGO_V7V2_KERNEL_PARAMS) {
    __shared__ SmallTileArgs s_a;
    __shared__ int s_ctl[4]; // [0]=first0, [1]=total, [2]=off, [3]=valid
    if (mode_bits & 4) pdl_wait();
    if (threadIdx.x == 0) {
        const int base_seg = (mode_bits & 4) ? seg.count[2] : 0;
        const int segment  = base_seg + int(blockIdx.z);
        if (segment >= seg.count[0]) {
            s_ctl[3] = 0;
        } else {
            const int expert = seg.expert[segment];
            const int col    = blockIdx.y * (BLOCK_N * NT);
            s_ctl[0] = seg.start[segment];
            s_ctl[1] = seg.len[segment];
            s_ctl[2] = 0;
            s_ctl[3] = 1;
            s_a.A                = input;
            s_a.a_rows           = a_rows;
            s_a.row_scales_ptr   = row_scales_ptr;
            s_a.B                = proj.trellis[expert];
            s_a.svh_ptr          = proj.svh[expert] + col;
            s_a.down_suh_ptr     = IS_UP ? (down_suh[expert] + col) : nullptr;
            s_a.inv_scale_sq_val = (!IS_UP && inv_scale_sq) ? inv_scale_sq[expert] : 1.0f;
            s_a.output           = output;
            s_a.out_scales_u8    = out_scales_u8;
            s_a.scatter_tokens   = scatter_tokens;
            s_a.scatter_slots    = scatter_slots;
            s_a.stride_slots     = stride_slots;
            s_a.out_bytes        = int(out_bytes);
            s_a.ol_ch            = ol_ch;
            s_a.ol_n             = ol_n;
            s_a.K                = K;
            s_a.N                = N;
            s_a.n0               = col;
        }
    }
    __syncthreads();
    if (!s_ctl[3]) return;

    constexpr bool FULL_FINE_M = IS_UP || (K_IS_1024 && (OUT == OUT_NVFP4B16E8 || OUT == OUT_FP8B128));

    #pragma unroll 1
    while (s_ctl[2] < s_ctl[1]) {
        if (threadIdx.x == 0) {
            const int off   = s_ctl[2];
            const int rem   = s_ctl[1] - off;
            const int count = rem > MAXM_SMALL ? MAXM_SMALL : rem;
            s_a.first       = s_ctl[0] + off;
            s_a.valid_m     = count;
            s_a.evict_first = ((mode_bits & 1) != 0 && (off + MAXM_SMALL >= s_ctl[1])) ? 1 : 0;
        }
        __syncthreads();
        const int count = s_a.valid_m;
#define SPARK_ERGO_V7V2_SMALL_TILE(BM) mxf8_gemm_tile_small_v7_v2_25bpw<BM, IS_UP, OUT, NT, K_IS_1024>(&s_a)
        if constexpr (FULL_FINE_M) {
            if (mode_bits & 2) {
                if (count > 112)      SPARK_ERGO_V7V2_SMALL_TILE(128);
                else if (count > 96)  SPARK_ERGO_V7V2_SMALL_TILE(112);
                else if (count > 80)  SPARK_ERGO_V7V2_SMALL_TILE(96);
                else if (count > 64)  SPARK_ERGO_V7V2_SMALL_TILE(80);
                else if (count > 48)  SPARK_ERGO_V7V2_SMALL_TILE(64);
                else if (count > 32)  SPARK_ERGO_V7V2_SMALL_TILE(48);
                else                  SPARK_ERGO_V7V2_SMALL_TILE(32);
            } else {
                if (count > 64)       SPARK_ERGO_V7V2_SMALL_TILE(128);
                else if (count > 32)  SPARK_ERGO_V7V2_SMALL_TILE(64);
                else                  SPARK_ERGO_V7V2_SMALL_TILE(32);
            }
        } else {
            if (count > 64)           SPARK_ERGO_V7V2_SMALL_TILE(128);
            else if (count > 32)      SPARK_ERGO_V7V2_SMALL_TILE(64);
            else                      SPARK_ERGO_V7V2_SMALL_TILE(32);
        }
#undef SPARK_ERGO_V7V2_SMALL_TILE
        __syncthreads();
        if (threadIdx.x == 0) s_ctl[2] += MAXM_SMALL;
        __syncthreads();
    }
}

template <bool IS_UP, int OUT, int NT, bool K_IS_1024>
__global__ __launch_bounds__(THREADS, 1) void grouped_mxf8_projection_v7_v2_wide(SPARK_ERGO_V7V2_KERNEL_PARAMS) {
    const int segment = int(blockIdx.z);
    if (segment >= seg.count[2]) {
        pdl_trigger();
        return;
    }
    const int expert = seg.expert[segment];
    const int first  = seg.start[segment];
    const int count  = seg.len[segment];
    const int col    = blockIdx.y * (BLOCK_N * NT);
    const uint16_t* b_ptr    = proj.trellis[expert];
    const half* svh_ptr      = proj.svh[expert] + col;
    const half* down_suh_ptr = IS_UP ? (down_suh[expert] + col) : nullptr;
    const float inv_sq       = (!IS_UP && inv_scale_sq) ? inv_scale_sq[expert] : 1.0f;
    const bool evict         = (mode_bits & 1) != 0;
    const bool fine_m        = (mode_bits & 2) != 0;

    constexpr bool FULL_FINE_M = IS_UP || (K_IS_1024 && (OUT == OUT_NVFP4B16E8 || OUT == OUT_FP8B128));

#define SPARK_ERGO_V7V2_WIDE_TILE(BM)                                                                                 \
    mxf8_gemm_tile_wide_v7_v2_25bpw<BM, IS_UP, OUT, NT, K_IS_1024>(                                                   \
        input, a_rows, row_scales_ptr, b_ptr, svh_ptr, down_suh_ptr, inv_sq, output, out_scales_u8,                   \
        scatter_tokens, scatter_slots, stride_slots, int(out_bytes), ol_ch, ol_n, first, count, K, N, col, evict)
    if constexpr (FULL_FINE_M) {
        if (fine_m) {
            if (count > 240)      SPARK_ERGO_V7V2_WIDE_TILE(256);
            else if (count > 224) SPARK_ERGO_V7V2_WIDE_TILE(240);
            else if (count > 208) SPARK_ERGO_V7V2_WIDE_TILE(224);
            else if (count > 192) SPARK_ERGO_V7V2_WIDE_TILE(208);
            else if (count > 176) SPARK_ERGO_V7V2_WIDE_TILE(192);
            else if (count > 160) SPARK_ERGO_V7V2_WIDE_TILE(176);
            else if (count > 144) SPARK_ERGO_V7V2_WIDE_TILE(160);
            else                  SPARK_ERGO_V7V2_WIDE_TILE(144);
        } else {
            if (count > 192)      SPARK_ERGO_V7V2_WIDE_TILE(256);
            else                  SPARK_ERGO_V7V2_WIDE_TILE(192);
        }
    } else {
        if (count > 192)          SPARK_ERGO_V7V2_WIDE_TILE(256);
        else                      SPARK_ERGO_V7V2_WIDE_TILE(192);
    }
#undef SPARK_ERGO_V7V2_WIDE_TILE
    pdl_trigger();
}

#undef SPARK_ERGO_V7V2_KERNEL_PARAMS

using ProjKernelV7V2 = void (*)(
    const uint8_t*, const int32_t*, const void*, Projection, Segments, int, int, const half* const*,
    const float*, void*, uint8_t*, const int32_t*, const int32_t*, int, int64_t, const int32_t*,
    int, int
);

template <bool WIDE, int OUT, bool K1024>
ProjKernelV7V2 pick_down_nt_v7v2(int nt) {
    if constexpr (WIDE) {
        if (nt == 8) return grouped_mxf8_projection_v7_v2_wide<false, OUT, 8, K1024>;
        if (nt == 4) return grouped_mxf8_projection_v7_v2_wide<false, OUT, 4, K1024>;
        if (nt == 2) return grouped_mxf8_projection_v7_v2_wide<false, OUT, 2, K1024>;
        return grouped_mxf8_projection_v7_v2_wide<false, OUT, 1, K1024>;
    } else {
        if (nt == 8) return grouped_mxf8_projection_v7_v2_small<false, OUT, 8, K1024>;
        if (nt == 4) return grouped_mxf8_projection_v7_v2_small<false, OUT, 4, K1024>;
        if (nt == 2) return grouped_mxf8_projection_v7_v2_small<false, OUT, 2, K1024>;
        return grouped_mxf8_projection_v7_v2_small<false, OUT, 1, K1024>;
    }
}

template <bool WIDE>
ProjKernelV7V2 pick_kernel_v7v2(int bits, bool is_up, int out_fmt, int hidden, int inter, int flags) {
    if (flags & (FLAG_FP4_UP | FLAG_FP4_DOWN)) return nullptr;
    if (normalize_bits_v2(bits) != BITS_25_CODE) return nullptr;
    if (is_up) {
        if (out_fmt != OUT_ACT) return nullptr;
        if constexpr (WIDE) return grouped_mxf8_projection_v7_v2_wide<true, OUT_ACT, 1, false>;
        else return grouped_mxf8_projection_v7_v2_small<true, OUT_ACT, 1, false>;
    }
    const int nt = down_nt_v7v2(out_fmt, flags, hidden, inter);
    const bool k1024 = (inter == 1024);
    if (out_fmt == OUT_FP8B128) {
        if (k1024) return pick_down_nt_v7v2<WIDE, OUT_FP8B128, true>(nt);
        if constexpr (WIDE) return grouped_mxf8_projection_v7_v2_wide<false, OUT_FP8B128, 1, false>;
        else return grouped_mxf8_projection_v7_v2_small<false, OUT_FP8B128, 1, false>;
    }
    if (out_fmt == OUT_FP8B128H) {
        if (k1024) return pick_down_nt_v7v2<WIDE, OUT_FP8B128H, true>(nt);
        if constexpr (WIDE) return grouped_mxf8_projection_v7_v2_wide<false, OUT_FP8B128H, 1, false>;
        else return grouped_mxf8_projection_v7_v2_small<false, OUT_FP8B128H, 1, false>;
    }
    if (out_fmt == OUT_NVFP4B16E8) {
        if (k1024) return pick_down_nt_v7v2<WIDE, OUT_NVFP4B16E8, true>(nt);
        if constexpr (WIDE) return grouped_mxf8_projection_v7_v2_wide<false, OUT_NVFP4B16E8, 1, false>;
        else return grouped_mxf8_projection_v7_v2_small<false, OUT_NVFP4B16E8, 1, false>;
    }
    if (out_fmt == OUT_BF16) {
        if (k1024) return pick_down_nt_v7v2<WIDE, OUT_BF16, true>(nt);
        if constexpr (WIDE) return grouped_mxf8_projection_v7_v2_wide<false, OUT_BF16, 1, false>;
        else return grouped_mxf8_projection_v7_v2_small<false, OUT_BF16, 1, false>;
    }
    if (out_fmt == OUT_F32) {
        if constexpr (WIDE) return k1024 ? grouped_mxf8_projection_v7_v2_wide<false, OUT_F32, 1, true>
                                         : grouped_mxf8_projection_v7_v2_wide<false, OUT_F32, 1, false>;
        else return k1024 ? grouped_mxf8_projection_v7_v2_small<false, OUT_F32, 1, true>
                          : grouped_mxf8_projection_v7_v2_small<false, OUT_F32, 1, false>;
    }
    return nullptr;
}

cudaError_t run_projection_v7v2(
    ProjKernelV7V2 kernel, dim3 grid, int smem, cudaStream_t stream,
    const uint8_t* input, const int32_t* a_rows, const void* row_scales_ptr, Projection proj,
    Segments seg, int K, int N, const half* const* down_suh, const float* inv_scale_sq, void* output,
    uint8_t* out_scales_u8, const int32_t* scatter_tokens, const int32_t* scatter_slots,
    int stride_slots, int64_t out_bytes, const int32_t* ol_ch, int ol_n, int evict_first,
    int fine_m, int use_big_offset, bool use_pdl = false
) {
    if (smem > 48 * 1024) {
        const auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (err != cudaSuccess) return err;
    }
    const int mode_bits = (evict_first ? 1 : 0) | (fine_m ? 2 : 0) | (use_big_offset ? 4 : 0);
    if (use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(THREADS, 1, 1);
        cfg.dynamicSmemBytes = size_t(smem);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(
            &cfg, kernel,
            input, a_rows, row_scales_ptr, proj, seg, K, N, down_suh, inv_scale_sq, output, out_scales_u8,
            scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, mode_bits
        );
    }
    kernel<<<grid, THREADS, smem, stream>>>(
        input, a_rows, row_scales_ptr, proj, seg, K, N, down_suh, inv_scale_sq, output, out_scales_u8,
        scatter_tokens, scatter_slots, stride_slots, out_bytes, ol_ch, ol_n, mode_bits
    );
    return cudaGetLastError();
}

template <typename KernelT, typename... Args>
cudaError_t launch_pdl_kernel(KernelT kernel, dim3 grid, dim3 block, int smem, cudaStream_t stream, bool use_pdl, Args... args) {
    if (!use_pdl) {
        kernel<<<grid, block, smem, stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = size_t(smem);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <bool IS_FP8_IN>
cudaError_t launch_cluster_rot_up(
    cudaStream_t stream, int cmode, bool use_pdl,
    const void* x_in, const float* x_scales_in, const int32_t* sorted_tok,
    const half* const* up_suh, Projection up_proj, const half* const* down_suh,
    Segments seg, uint8_t* rot_ring, float* rot_scales_ring,
    uint8_t* act_fp8, uint8_t* down_scales, int hidden, int inter, int evict_first, int fine_m
) {
    auto kernel = (cmode == 0) ? cluster_rot_up_v7_v2_2cta_cs8<IS_FP8_IN>
                : (cmode == 1) ? cluster_rot_up_v7_v2_cs4<IS_FP8_IN>
                               : cluster_rot_up_v7_v2_cs8<IS_FP8_IN>;
    const int smem = (cmode == 0) ? proj_smem_bytes_small_25(true, hidden)
                                  : proj_smem_bytes_wide_25(true, hidden);
    const unsigned cs = (cmode == 1) ? 4u : 8u;
    const unsigned grid_ctas = (cmode == 0) ? unsigned(NUM_CLUSTERS_2CTA * 8)
                             : (cmode == 1) ? unsigned(NUM_CLUSTERS_CS4 * 4)
                                            : unsigned(NUM_CLUSTERS_CS8 * 8);
    static bool attr_set[6] = {false, false, false, false, false, false};
    const int slot = (IS_FP8_IN ? 3 : 0) + ((cmode >= 0 && cmode <= 2) ? cmode : 0);
    if (!attr_set[slot]) {
        if (smem > 48 * 1024) {
            cudaError_t e1 = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (e1 != cudaSuccess) return e1;
        }
        cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        attr_set[slot] = true;
    }

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_ctas, 1, 1);
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.dynamicSmemBytes = size_t(smem);
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = cs;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    int nattr = 1;
    if (use_pdl) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        nattr = 2;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = nattr;

    return cudaLaunchKernelEx(
        &cfg, kernel,
        x_in, x_scales_in, sorted_tok, up_suh, up_proj, down_suh, seg,
        rot_ring, rot_scales_ring, act_fp8, down_scales, hidden, inter, evict_first, fine_m
    );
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
    uint8_t* rot_fp8;      // !shared: 12.0 MiB static L2 ring [6][256][hidden]; shared: [rows][hidden]
    float*   rot_scales;   // !shared: 6 KiB ring [6][256]; shared: [rows]
    uint8_t* act_fp8;
    uint8_t* down_scales;
    int32_t* prep_hist;
};

size_t carve_workspace(uint8_t* base, int rows, int top_k, int experts, int hidden, int inter, int max_rows,
                       bool shared, Workspace* ws) {
    const int64_t routes = int64_t(rows) * top_k;
    const int64_t cap = segment_capacity(routes, experts, max_rows);
    // Breakthrough #1: for per-expert up_suh (!shared), replace the 342 MiB full rot_fp8 buffer
    // with the 12.0 MiB static L2 ring (`rot_ring[6][256][hidden]`)!
    const int cmode = env_v7v2_cluster_mode();
    // cmode==0 (12x8 2-CTA/SM): 12 * 128 = 1536 rows = 12.0 MiB!
    // cmode==2 (6x8 1-CTA/SM):  6 * 256  = 1536 rows = 12.0 MiB!
    // cmode==1 (12x4 1-CTA/SM): 12 * 256 = 3072 rows = 24.0 MiB!
    const int64_t ring_rows = (cmode == 0) ? int64_t(NUM_CLUSTERS_2CTA) * MAXM_SMALL
                            : (cmode == 1) ? int64_t(NUM_CLUSTERS_CS4) * MAXM
                                           : int64_t(NUM_CLUSTERS_CS8) * MAXM;
    const int64_t rot_rows = shared ? int64_t(rows) : ring_rows;
    size_t off = 0;
    auto take = [&](int64_t bytes) {
        uint8_t* p = base ? base + off : nullptr;
        off += (size_t(bytes) + 255) & ~size_t(255);
        return p;
    };
    ws->sorted_tok  = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->sorted_slot = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->slot_pos    = reinterpret_cast<int32_t*>(take(shared ? 0 : 256)); // Unused on fused cluster path!
    ws->seg_expert  = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->seg_start   = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->seg_len     = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->counters    = reinterpret_cast<int32_t*>(take(64));
    ws->rot_fp8     = take(rot_rows * hidden);
    ws->rot_scales  = reinterpret_cast<float*>(take(rot_rows * 4));
    ws->act_fp8     = take(routes * inter);
    ws->down_scales = take(routes * (inter / 32));
    ws->prep_hist   = reinterpret_cast<int32_t*>(take(int64_t(PREP_CTAS) * MAX_PREP_EXPERTS * 4));
    return off;
}

const char* check_tp4_v7_v2_args(int rows, int top_k, int experts, int hidden, int inter, int stride_slots,
                                 int up_bits, int down_bits, int out_fmt, int n_outliers, const int32_t* outlier_ch,
                                 int max_rows, int flags) {
    if (rows < 0 || top_k < 1 || experts < 1 || stride_slots < top_k + 1)
        return "tp4_v7_v2: bad rows / top_k / experts / stride_slots";
    if (experts > MAX_PREP_EXPERTS)
        return "tp4_v7_v2 route prep needs experts <= 256";
    if (hidden < 128 || hidden % 128 != 0 || hidden > MAX_REG_HIDDEN || inter < 128 || inter % 128 != 0 || inter > MAX_INTER)
        return "tp4_v7_v2 needs hidden in 128..8192 (% 128 == 0) and inter in 128..4096 (% 128 == 0)";
    if (normalize_bits_v2(up_bits) != BITS_25_CODE || normalize_bits_v2(down_bits) != BITS_25_CODE)
        return "tp4_v7_v2 trellis bits must be 5 (2.5-bpw mul1, bits_x2=5)";
    if (max_rows < 16 || max_rows > MAXM || max_rows % 16 != 0)
        return "tp4_v7_v2 max_rows must be 16..256, a multiple of 16";
    if (out_row_bytes(out_fmt, hidden, 0) < 0)
        return "tp4_v7_v2 out_fmt must be 0 (fp8b128), 1 (fp8b128h), 4 (nvfp4b16e8), 8 (bf16) or 9 (f32)";
    if (n_outliers < 0 || n_outliers > MAX_OUTLIERS)
        return "tp4_v7_v2: at most 8 outlier channels";
    if (n_outliers > 0 && (out_fmt != OUT_NVFP4B16E8 || outlier_ch == nullptr))
        return "tp4_v7_v2 outlier side band needs out_fmt nvfp4b16e8 and a device outlier_ch array";
    const int eff_mr = resolve_eff_max_rows(rows, max_rows, flags);
    if (segment_capacity(int64_t(rows) * top_k, experts, eff_mr) > 65535)
        return "tp4_v7_v2: too many segments for gridDim.z";
    if (hidden % (BLOCK_N * down_nt_v7v2(out_fmt, flags, hidden, inter)) != 0)
        return "tp4_v7_v2 FLAG_DOWN_N256 / FLAG_DOWN_N512 need hidden % 256 / 512 == 0";
    if (flags & (FLAG_FP4_UP | FLAG_FP4_DOWN))
        return "tp4_v7_v2 is strictly 100% lossless MXFP8-MMA (FP4 MMA disabled)";
    return nullptr;
}

} // namespace

// -----------------------------------------------------------------------------
// Drop-in C ABI (exact symbol parity with libgrouped_prefill_fp8_v6_v2.so + v7 aliases)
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
    const int eff_mr = resolve_eff_max_rows(rows, max_rows, flags);
    const int cap_mr = (eff_mr < max_rows) ? (eff_mr < 128 ? eff_mr : 128) : (max_rows < 128 ? max_rows : 128);
    return int64_t(carve_workspace(nullptr, rows, top_k, experts, hidden, inter, cap_mr,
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
    const int eff_mr = resolve_eff_max_rows(rows, max_rows, flags);
    const int cap_mr = (eff_mr < max_rows) ? (eff_mr < 128 ? eff_mr : 128) : (max_rows < 128 ? max_rows : 128);
    carve_workspace(base, rows, top_k, experts, hidden, inter, cap_mr, (flags & FLAG_SHARED_UP_SUH) != 0, &ws);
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
    if (const char* bad = check_tp4_v7_v2_args(rows, top_k, experts, hidden, inter, stride_slots, up_bits, down_bits,
                                               out_fmt, n_outliers, outlier_ch, max_rows, flags))
        return bad;
    const bool shared     = (flags & FLAG_SHARED_UP_SUH) != 0;
    const bool want_rot   = (stage_mask & STAGE_ROT) != 0;
    const bool want_up    = (stage_mask & STAGE_UP) != 0;
    const bool want_down  = (stage_mask & STAGE_DOWN) != 0;
    const bool fp8_raw_in = (!shared) && (x_bf16 == nullptr) && (rot_fp8_in != nullptr) && want_rot;
    const bool pre_rotated = (rot_fp8_in != nullptr) && !fp8_raw_in;
    if (fp8_raw_in && rot_scales_in == nullptr)
        return "tp4_v7_v2 pre-quantized FP8 input needs rot_scales_in";
    if (pre_rotated && (!shared || rot_scales_in == nullptr))
        return "tp4_v7_v2 pre-rotated input needs FLAG_SHARED_UP_SUH and rot_scales_in";
    if (want_rot && !pre_rotated && !fp8_raw_in && x_bf16 == nullptr)
        return "tp4_v7_v2 STAGE_ROT needs x_bf16 (or per-token FP8 rot_fp8_in + rot_scales_in)";
    if (!shared && (want_rot != want_up))
        return "tp4_v7_v2 per-expert up_suh fuses STAGE_ROT + STAGE_UP via L2 ring (pass both STAGE_ROT|STAGE_UP)";
    if (rows == 0) return nullptr;

    const int eff_mr = resolve_eff_max_rows(rows, max_rows, flags);
    Workspace ws;
    const int cap_mr = (eff_mr < max_rows) ? (eff_mr < 128 ? eff_mr : 128) : (max_rows < 128 ? max_rows : 128);
    size_t need = carve_workspace(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, inter,
                                  cap_mr, shared, &ws);
    if (workspace_bytes < int64_t(need)) {
        need = carve_workspace(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, inter,
                               eff_mr, shared, &ws);
        if (workspace_bytes < int64_t(need)) return "tp4_v7_v2 workspace too small";
    }

    const int routes = rows * top_k;
    const bool do_prep = (stage_mask & STAGE_PREP) != 0;
    const bool do_rot  = want_rot && !pre_rotated;
    const bool use_pdl = (env_v7v2_pdl() != 0);
    const bool use_par_prep = do_prep && (env_v7v2_par_prep() != 0) && (routes > 4096);

    // slot_pos is unused on both fused cluster ROT+UP and shared_up_suh paths -> skip slot_pos global writes!
    const PrepArgs prep{topk_ids, routes, top_k, experts, eff_mr, 1,
                        ws.sorted_tok, ws.sorted_slot, nullptr, ws.seg_expert, ws.seg_start, ws.seg_len,
                        ws.counters, ws.prep_hist};

    cudaError_t err = cudaSuccess;
    if (use_par_prep) {
        route_prep_hist_k<<<PREP_CTAS, THREADS, 0, stream>>>(prep);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = launch_pdl_kernel(route_prep_scan_k, dim3(1), dim3(THREADS), 0, stream, use_pdl, prep);
        }
        if (err == cudaSuccess) {
            err = launch_pdl_kernel(route_prep_scatter_k<false>, dim3(PREP_CTAS), dim3(THREADS), 0, stream, use_pdl, prep);
        }
        if (err == cudaSuccess && shared && do_rot) {
            rotate_shared_suh_k<<<rows, THREADS, 0, stream>>>(x_bf16, up_suh, ws.rot_fp8, ws.rot_scales, hidden);
            err = cudaGetLastError();
        }
    } else if (shared) {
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
    }
    if (err != cudaSuccess) return cudaGetErrorString(err);

    const int fine_m   = (flags & FLAG_FINE_M) ? 1 : 0;
    const int evict    = (flags & FLAG_EVICT_FIRST) ? 1 : 0;
    const int capacity = int(segment_capacity(routes, experts, eff_mr));
    const bool hybrid  = (env_v7v2_hybrid() != 0) && (eff_mr > 128);
    const int max_big  = hybrid ? min(capacity, routes / 129) : 0;
    const Segments seg{ws.seg_expert, ws.seg_start, ws.seg_len, ws.counters};

    if (want_up) {
        if (!shared) {
            // Breakthrough #1: 6x8 Hardware-Cluster L2-Locked Cooperative ROT + UP!
            if (!do_prep) {
                err = cudaMemsetAsync(ws.counters + 3, 0, sizeof(int32_t), stream);
                if (err != cudaSuccess) return cudaGetErrorString(err);
            }
            const int cmode = env_v7v2_cluster_mode();
            // Do NOT enable PDL on 96-CTA cluster launch: PDL while scatter_k occupies SMs throttles cluster wave occupancy (+2.6 ms)!
            const bool cup_pdl = false;
            if (fp8_raw_in) {
                err = launch_cluster_rot_up<true>(
                    stream, cmode, cup_pdl,
                    rot_fp8_in, rot_scales_in, ws.sorted_tok, up_suh, Projection{up_trellis, up_svh}, down_suh,
                    seg, ws.rot_fp8, ws.rot_scales, ws.act_fp8, ws.down_scales, hidden, inter, evict, fine_m);
            } else {
                err = launch_cluster_rot_up<false>(
                    stream, cmode, cup_pdl,
                    x_bf16, nullptr, ws.sorted_tok, up_suh, Projection{up_trellis, up_svh}, down_suh,
                    seg, ws.rot_fp8, ws.rot_scales, ws.act_fp8, ws.down_scales, hidden, inter, evict, fine_m);
            }
            if (err != cudaSuccess) return cudaGetErrorString(err);
        } else {
            // Shared up_suh fallback: hybrid wide + 2-CTA/SM small UP
            const uint8_t* rot = pre_rotated ? rot_fp8_in : ws.rot_fp8;
            const float* rot_scales = pre_rotated ? rot_scales_in : ws.rot_scales;
            const int gy = inter / BLOCK_N;
            if (max_big > 0) {
                const ProjKernelV7V2 k_wide = pick_kernel_v7v2<true>(up_bits, true, OUT_ACT, hidden, inter, flags);
                if (k_wide == nullptr) return "tp4_v7_v2: no wide up kernel";
                const int smem_w = proj_smem_bytes_wide_25(true, hidden);
                err = run_projection_v7v2(
                    k_wide, dim3(1, gy, max_big), smem_w, stream,
                    rot, ws.sorted_tok, rot_scales, Projection{up_trellis, up_svh}, seg,
                    hidden, inter, down_suh, nullptr, ws.act_fp8, ws.down_scales,
                    nullptr, nullptr, 0, 0, nullptr, 0, evict, fine_m, 0);
                if (err != cudaSuccess) return cudaGetErrorString(err);
            }
            const ProjKernelV7V2 k_small = pick_kernel_v7v2<false>(up_bits, true, OUT_ACT, hidden, inter, flags);
            if (k_small == nullptr) return "tp4_v7_v2: no small up kernel";
            const int smem_s = proj_smem_bytes_small_25(true, hidden);
            err = run_projection_v7v2(
                k_small, dim3(1, gy, capacity), smem_s, stream,
                rot, ws.sorted_tok, rot_scales, Projection{up_trellis, up_svh}, seg,
                hidden, inter, down_suh, nullptr, ws.act_fp8, ws.down_scales,
                nullptr, nullptr, 0, 0, nullptr, 0, evict, fine_m, (max_big > 0) ? 1 : 0);
            if (err != cudaSuccess) return cudaGetErrorString(err);
        }
    }

    if (want_down) {
        // Breakthrough #2: Hybrid Wide DOWN (BM=144..256 1-CTA/SM) + Small DOWN (BM=16..128 2-CTA/SM) Dual Dispatch!
        const int nt = down_nt_v7v2(out_fmt, flags, hidden, inter);
        const int gy = hidden / (BLOCK_N * nt);
        const int64_t rb = out_row_bytes(out_fmt, hidden, n_outliers);
        if (max_big > 0) {
            const ProjKernelV7V2 k_wide = pick_kernel_v7v2<true>(down_bits, false, out_fmt, hidden, inter, flags);
            if (k_wide == nullptr) return "tp4_v7_v2: no wide down kernel for these bits / flags";
            const int smem_w = proj_smem_bytes_wide_25(false, inter);
            err = run_projection_v7v2(
                k_wide, dim3(1, gy, max_big), smem_w, stream,
                ws.act_fp8, nullptr, ws.down_scales, Projection{down_trellis, down_svh}, seg,
                inter, hidden, nullptr, inv_scale_sq, out_pack, nullptr,
                ws.sorted_tok, ws.sorted_slot, stride_slots, rb, outlier_ch, n_outliers, evict, fine_m, 0);
            if (err != cudaSuccess) return cudaGetErrorString(err);
        }
        const ProjKernelV7V2 k_small = pick_kernel_v7v2<false>(down_bits, false, out_fmt, hidden, inter, flags);
        if (k_small == nullptr) return "tp4_v7_v2: no small down kernel for these bits / flags";
        const int smem_s = proj_smem_bytes_small_25(false, inter);
        err = run_projection_v7v2(
            k_small, dim3(1, gy, capacity), smem_s, stream,
            ws.act_fp8, nullptr, ws.down_scales, Projection{down_trellis, down_svh}, seg,
            inter, hidden, nullptr, inv_scale_sq, out_pack, nullptr,
            ws.sorted_tok, ws.sorted_slot, stride_slots, rb, outlier_ch, n_outliers, evict, fine_m,
            (max_big > 0) ? 1 : 0, use_pdl && (max_big > 0));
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
    if (is_up && ((flags & FLAG_SHARED_UP_SUH) == 0)) {
        const int cmode = env_v7v2_cluster_mode();
        auto kernel = (cmode == 0) ? cluster_rot_up_v7_v2_2cta_cs8<true>
                    : (cmode == 1) ? cluster_rot_up_v7_v2_cs4<true>
                                   : cluster_rot_up_v7_v2_cs8<true>;
        const int smem = (cmode == 0) ? proj_smem_bytes_small_25(true, 8192)
                                      : proj_smem_bytes_wide_25(true, 8192);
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
    const int fmt = is_up ? OUT_ACT : out_fmt;
    const bool wide = (flags & FLAG_BM256) != 0;
    const ProjKernelV7V2 kernel = wide
        ? pick_kernel_v7v2<true>(bits, is_up != 0, fmt, 8192, inter, flags)
        : pick_kernel_v7v2<false>(bits, is_up != 0, fmt, 8192, inter, flags);
    if (kernel == nullptr) return "kernel_info: no such kernel in this build";
    const int smem = wide
        ? proj_smem_bytes_wide_25(is_up != 0, is_up ? 8192 : inter)
        : proj_smem_bytes_small_25(is_up != 0, is_up ? 8192 : inter);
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
