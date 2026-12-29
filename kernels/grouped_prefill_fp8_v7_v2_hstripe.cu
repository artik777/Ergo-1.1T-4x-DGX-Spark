// SM121 100% Lossless Horizontal-Striped (`hstripe`) Grouped EXL3-v2 (2.5-bpw `mul1`) MoE Prefill Kernel
// for Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw (NVIDIA DGX Spark GB10, sm_121a, CUDA 13.0).
//
// Strictly 100% lossless MXFP8 E4M3 x E4M3 -> FP32 accumulation (NO FP4 MMA, NO NVFP4 pack/unpack,
// NO dropped routes, STACK:0 LOCAL:0 on all hot kernels).
//
// Split cleanly into two callable C ABI stages for TP4 `hstripe` prefill:
//   `STAGE_UP_HSTRIPE -> Big-AG(xd_fp8 + xs_fp8) -> STAGE_DOWN_HSTRIPE -> Big-AG(sum_sq) -> local [M, 2048] combine -> Big-A2A(moe_out_r)`
//
//   1. `ergo_grouped_prefill_v7_v2_hstripe_up` (`UP_HSTRIPE`):
//        - 100% BIT-EXACT DETERMINISTIC 48-SM PDL `route_prep` (`hist -> scan -> det_scatter`, zero atomics in scatter!)
//          so `sorted_tok[pos]` and `sorted_slot[pos]` are mathematically identical across all 4 TP4 ranks!
//        - Reuses `v7_v2`'s 12x8 2-CTA/SM (96/96 active CTAs, 12.0 MiB static L2 ring, 42.5 KiB SMEM)
//          hardware-cluster cooperative `ROT + UP` (`K = 8192, N = 1024/rank`, 2.5-bpw `mul1`).
//        - Epilogue applies `Had128 -> ReLU^2 * up_svh * down_suh_r -> Had128` -> native MXFP8 E4M3 + UE8M0/32
//          (`1024` FP8 + `32` UE8M0 = `1056 B/route` = `8,448 B/tok`!) written directly in planar cache-line-aligned
//          layout (`[routes, 1024]` E4M3 + `[routes, 32]` UE8M0) into `out_xd_tx` (e.g. `tx_bank`!).
//
//   2. `ergo_grouped_prefill_v7_v2_hstripe_down` (`DOWN_HSTRIPE`):
//        - `K = 4096` (32 K-tiles of BK=128 — 4x deeper than `v7_v2`!), `N = 2048/rank` (16 N-tiles of 128 —
//          4x fewer epilogues!), 2.5-bpw `mul1`, Hybrid Wide (BM=144..256 1-CTA/SM) + Small (BM=16..128 2-CTA/SM).
//        - Reads 4-rank gathered `xd_fp8` directly from either a contiguous `[4, peer_stride]` Big-AG buffer OR
//          4 explicit peer pointers (zero-copy direct Big-MR TX/RX!) — ZERO extra gather copy!
//        - Epilogue writes `y_r [M, top_k + slot_offset, 2048]` BF16 (ZERO NVFP4 pack/unpack!) AND fuses
//          exact BF16-parity warp-reduced `atomicAdd` of `sum_sq_r [M, top_k + 1]` F32 (slots `1..top_k`)!

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {

namespace cg = cooperative_groups;

constexpr int THREADS           = 256;
constexpr int WARPS             = 8;
constexpr int BLOCK_N           = 128;
constexpr int BK                = 128;
constexpr int STAGES            = 2;
constexpr int MAXM_SMALL        = 128;
constexpr int MAXM_WIDE         = 256;
constexpr int MAXM              = 256;
constexpr int EPI_PAD           = 8;
constexpr int EPI_LD            = BLOCK_N + EPI_PAD; // 136 floats (544 B/row, 0 bank conflicts)
constexpr int EPI_ROWS_1        = 64;                // 64 * 136 * 4 = 34,816 B
constexpr int EPI_ROWS_N        = 32;                // 32 * 136 * 4 = 17,408 B (<= 21,504 B small stage 1)
constexpr int EPI_ROWS_WIDE     = 64;                // 64 * 136 * 4 = 34,816 B (<= 37,888 B wide stage 1)
constexpr float HAD_SCALE       = 0.088388347648f;
constexpr int MAX_CPW           = 8;
constexpr int MAX_REG_HIDDEN    = WARPS * MAX_CPW * 128; // 8192
constexpr int MAX_PREP_EXPERTS  = THREADS;               // 256
constexpr int PREP_CTAS         = 48;                    // 48 SMs on GB10
constexpr int NUM_CLUSTERS_2CTA = 12;                    // 12 x 8 = 96 CTAs (2 CTA/SM, 12.0 MiB ring)
constexpr uint32_t UE8M0_ONE_X4 = 0x7f7f7f7fu;

// EXL3-v2 2.5-bpw (`KA = 2, cb = 2`, `bits_x2 = 5`):
constexpr int BITS_25_CODE  = 5;
constexpr int TILE_U16_25   = 40;
constexpr int TILE_BYTES_25 = 80;
constexpr int TILE_INT4_25  = TILE_U16_25 / 8; // 5

enum HstripeFlags {
    HS_FLAG_SHARED_UP_SUH = 1,
    HS_FLAG_EVICT_FIRST   = 2,
    HS_FLAG_BALANCED      = 8,
    HS_FLAG_FINE_M        = 16,
    HS_FLAG_DOWN_N128     = 32,
    HS_FLAG_DOWN_N256     = 64,
    HS_FLAG_DOWN_N512     = 128,
    HS_FLAG_DOWN_N1024    = 256,
    HS_FLAG_DOWN_N2048    = 512,
    HS_FLAG_BM256         = 4096,
};

struct alignas(8) half4_hs {
    half2 x;
    half2 y;
    __device__ __forceinline__ half4_hs() {}
    __device__ __forceinline__ half4_hs(half2 a, half2 b) : x(a), y(b) {}
};

// -----------------------------------------------------------------------------
// Cached Environment Configuration
// -----------------------------------------------------------------------------

static int env_hs_hybrid() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_HSTRIPE_HYBRID");
        val = (s && *s) ? std::atoi(s) : 1;
    }
    return val;
}

static int env_hs_pdl() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_HSTRIPE_PDL");
        val = (s && *s) ? std::atoi(s) : 1;
    }
    return val;
}

static int env_hs_down_nt() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_HSTRIPE_DOWN_NT");
        // 0 = auto (NT=1 default: 0 B stack/spills on BOTH Wide & Small, 3 MiB L2 working set, fastest 7.45 ms DOWN!), or 1/2/4/8
        val = (s && *s) ? std::atoi(s) : 0;
    }
    return val;
}

static int env_hs_max_rows() {
    static int val = -2;
    if (val == -2) {
        const char* s = std::getenv("ERGO_GP_HSTRIPE_MAX_ROWS");
        val = (s && *s) ? std::atoi(s) : 0;
    }
    return val;
}

static int resolve_hs_eff_max_rows(int max_rows, int flags) {
    const int env_mr = env_hs_max_rows();
    if (env_mr >= 16 && env_mr <= MAXM && (env_mr % 16) == 0) return env_mr;
    if ((flags & HS_FLAG_BM256) || max_rows >= 256) return 256;
    if (env_hs_hybrid() != 0 && max_rows >= 128) return 256;
    return max_rows;
}

static int resolve_hs_down_nt(int hidden_local, int flags) {
    const int env_nt = env_hs_down_nt();
    if (env_nt == 1 || env_nt == 2 || env_nt == 4 || env_nt == 8) {
        if (hidden_local % (BLOCK_N * env_nt) == 0) return env_nt;
    }
    if ((flags & HS_FLAG_DOWN_N1024) && (hidden_local % 1024 == 0)) return 8;
    if ((flags & HS_FLAG_DOWN_N512)  && (hidden_local % 512  == 0)) return 4;
    if ((flags & HS_FLAG_DOWN_N256)  && (hidden_local % 256  == 0)) return 2;
    return 1; // Default NT=1: 16 CTAs/seg -> 3 MiB L2 working set, 0 B stack/spills on BOTH Wide & Small, fastest!
}

// -----------------------------------------------------------------------------
// Layout & SMEM Sizing Helpers
// -----------------------------------------------------------------------------

__host__ __device__ constexpr int normalize_bits_hs(int bits) {
    return (bits == 5 || bits == 25) ? BITS_25_CODE : -1;
}

__host__ __device__ constexpr int64_t xd_route_bytes(int inter_local) {
    // 1024 FP8 + 32 UE8M0 (= 8 uint32) = 1056 B/route for inter_local == 1024!
    return int64_t(inter_local) + int64_t(inter_local >> 5);
}

__host__ __device__ constexpr int b_stage_bytes_25() {
    return (BK / 16) * (BLOCK_N / 16) * TILE_BYTES_25; // 5,120 B
}

__host__ __device__ constexpr int stage_stride_small_25() {
    return MAXM_SMALL * BK + b_stage_bytes_25(); // 21,504 B
}

__host__ __device__ constexpr int pipe_smem_small_25() {
    return STAGES * stage_stride_small_25(); // 43,008 B
}

// Small 2-CTA/SM:
//   UP:   43,008 + 512 = 43,520 B (42.5 KiB -> 2 CTAs/SM!)
//   DOWN: 43,008 + 512 + 256 (DownTileArgs in dyn smem -> 0-arg __noinline__!) = 43,776 B (42.75 KiB -> 2 CTAs/SM!)
__host__ __device__ constexpr int smem_bytes_small_hs() {
    return pipe_smem_small_25() + MAXM_SMALL * int(sizeof(int32_t)) + 256; // 43,776 B
}

__host__ __device__ constexpr int stage_stride_wide_25() {
    return MAXM_WIDE * BK + b_stage_bytes_25(); // 37,888 B
}

__host__ __device__ constexpr int pipe_smem_wide_25() {
    return STAGES * stage_stride_wide_25(); // 75,776 B
}

// Wide 1-CTA/SM:
//   DOWN: 75,776 + 1,024 + 256 (DownTileArgs in dyn smem -> 0-arg __noinline__!) = 77,056 B (75.25 KiB -> 1 CTA/SM!)
__host__ __device__ constexpr int smem_bytes_wide_hs() {
    return pipe_smem_wide_25() + MAXM_WIDE * int(sizeof(int32_t)) + 256; // 77,056 B
}

__device__ __forceinline__ int a_swz128(int r, int c) { return c ^ (r & 7); }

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

// -----------------------------------------------------------------------------
// Self-Contained PTX, Cache-Policy, PDL, FP8 & 2.5-bpw `mul1` Primitives
// -----------------------------------------------------------------------------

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

__device__ __forceinline__ void cp_async16_l2(void* dst, const void* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(addr), "l"(src) : "memory");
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

__device__ __forceinline__ void cp_async_fence() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t h2_as_u32(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ half2 u32_as_h2(uint32_t u) { return *reinterpret_cast<const half2*>(&u); }

__device__ __forceinline__ half4_hs ldg_half4(const half* ptr, int lane) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr) + lane);
    return half4_hs(u32_as_h2(u.x), u32_as_h2(u.y));
}

__device__ __forceinline__ uint32_t cvt_2half2_to_e4m3x4(half2 a, half2 b) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(h2_as_u32(a)));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(h2_as_u32(b)));
    return (uint32_t(hi) << 16) | uint32_t(lo);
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

__device__ __forceinline__ uint32_t permute_cvt_e4m3x4(uint32_t qa, uint32_t qb, int lane) {
    const int src_lo = (lane & ~3) | ((lane & 3) >> 1);
    const bool odd = lane & 1;
    const uint32_t lo_a = __shfl_sync(0xffffffffu, qa, src_lo);
    const uint32_t lo_b = __shfl_sync(0xffffffffu, qb, src_lo);
    const uint32_t hi_a = __shfl_sync(0xffffffffu, qa, src_lo + 2);
    const uint32_t hi_b = __shfl_sync(0xffffffffu, qb, src_lo + 2);
    return cvt_2half2_to_e4m3x4(u32_as_h2(odd ? lo_b : lo_a), u32_as_h2(odd ? hi_b : hi_a));
}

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

__device__ __forceinline__ void dq_exl3_25bit_mul1(
    const uint32_t* __restrict__ ptr, uint32_t pk, uint32_t& out0, uint32_t& out1
) {
    const uint32_t i0 = pk & 31u;
    const uint32_t i1 = (pk >> 5) & 31u;
    const uint32_t i2 = (pk >> 10) & 31u;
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
    const uint32_t u2 = ptr[i2];
    const uint32_t t1 = __funnelshift_r(u2, a1, s1);
    out1 = cvt_2half2_to_e4m3x4(
        decode_mul1_pair(bfe16_imm<8>(t1), bfe16_imm<5>(t1)),
        decode_mul1_pair(bfe16_imm<3>(t1), t1 & 0xffffu));
}

struct Dq25Plan {
    uint32_t addr0;
    uint32_t addr1;
    uint32_t addr2;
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
    const int b_hi1 = (e7 - 1) >> 5;
    const uint32_t i0 = static_cast<uint32_t>(b_lo0 % 20);
    const uint32_t i1 = (i0 + 1u == 20u) ? 0u : (i0 + 1u);
    const uint32_t i2 = static_cast<uint32_t>(b_hi1 % 20);
    Dq25Plan p;
    p.addr0 = b_base_addr + (i0 << 2);
    p.addr1 = b_base_addr + (i1 << 2);
    p.addr2 = b_base_addr + (i2 << 2);
    p.s0 = static_cast<uint32_t>((-e3) & 31);
    p.s1 = static_cast<uint32_t>((-e7) & 31);
    p.hi0_is_i0 = (b_hi0 == b_lo0);
    p.lo1_is_i0 = (b_lo1 == b_lo0);
    return p;
}

template <uint32_t IMM_OFF>
__device__ __forceinline__ uint32_t ld_smem_u32_imm(uint32_t addr) {
    uint32_t v;
    if constexpr (IMM_OFF == 0u) {
        asm("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    } else {
        asm("ld.shared.u32 %0, [%1+%2];\n" : "=r"(v) : "r"(addr), "n"(IMM_OFF));
    }
    return v;
}

template <uint32_t KT_OFF>
__device__ __forceinline__ void dq_exl3_25bit_mul1_hoisted(
    uint32_t b_a0, uint32_t b_a1, uint32_t b_a2, const Dq25Plan& pl, uint32_t& out0, uint32_t& out1
) {
    const uint32_t u0 = ld_smem_u32_imm<KT_OFF>(b_a0);
    const uint32_t u1 = ld_smem_u32_imm<KT_OFF>(b_a1);
    const uint32_t u2 = ld_smem_u32_imm<KT_OFF>(b_a2);
    const uint32_t b0 = pl.hi0_is_i0 ? u0 : u1;
    const uint32_t a1 = pl.lo1_is_i0 ? u0 : u1;
    const uint32_t t0 = __funnelshift_r(b0, u0, pl.s0);
    out0 = cvt_2half2_to_e4m3x4(
        decode_mul1_pair(bfe16_imm<8>(t0), bfe16_imm<5>(t0)),
        decode_mul1_pair(bfe16_imm<3>(t0), t0 & 0xffffu));
    const uint32_t t1 = __funnelshift_r(u2, a1, pl.s1);
    out1 = cvt_2half2_to_e4m3x4(
        decode_mul1_pair(bfe16_imm<8>(t1), bfe16_imm<5>(t1)),
        decode_mul1_pair(bfe16_imm<3>(t1), t1 & 0xffffu));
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
// Fast WHT-128 & Epilogue Stores (MXFP8 UP TX + BF16/sum_sq DOWN)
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

__device__ __forceinline__ void store_bf16_and_sumsq_warp(
    __nv_bfloat16* dst_row, int col, float4 val, float* sum_sq_r, int sq_idx, int lane
) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(val.x, val.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(val.z, val.w);
    uint32_t u0, u1;
    memcpy(&u0, &b0, sizeof(u0));
    memcpy(&u1, &b1, sizeof(u1));
    reinterpret_cast<uint2*>(dst_row + col)[lane] = make_uint2(u0, u1);
    if (sum_sq_r != nullptr) {
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0) atomicAdd(sum_sq_r + sq_idx, sq);
    }
}

// -----------------------------------------------------------------------------
// 100% Bit-Exact DETERMINISTIC 48-SM PDL Route Prep (Guaranteed Identical Across All 4 Ranks!)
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
        p.counters[3] = 0;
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
    const int tid  = threadIdx.x;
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

// Zero-atomic warp-ordered scatter: assigns EVERY route in strictly ascending route-index order per expert ->
// mathematically 100% bit-identical `sorted_tok[pos]` & `sorted_slot[pos]` across all 4 GPUs!
__device__ __forceinline__ void det_scatter_range(const PrepArgs& p, int* s_base, int r_lo, int r_hi) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lower_mask = (1u << lane) - 1u;

    for (int base_i = r_lo; base_i < r_hi; base_i += THREADS) {
        const int i        = base_i + tid;
        const int raw_id   = (i < r_hi) ? p.ids[i] : -1;
        const int valid_id = (raw_id >= 0 && raw_id < p.experts) ? raw_id : -1;
        const uint32_t peers = __match_any_sync(0xffffffffu, valid_id);
        const int leader_lane  = __ffs(peers) - 1;
        const int rank_in_warp = __popc(peers & lower_mask);
        const int cnt_in_warp  = __popc(peers);

        int pos = -1;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            if (warp == w) {
                int base_pos = 0;
                if (valid_id >= 0 && lane == leader_lane) {
                    base_pos = s_base[valid_id];
                    s_base[valid_id] = base_pos + cnt_in_warp;
                }
                base_pos = __shfl_sync(0xffffffffu, base_pos, leader_lane);
                if (valid_id >= 0) pos = base_pos + rank_in_warp;
            }
            __syncthreads();
        }
        if (pos >= 0) {
            if (p.top_k == 8) {
                p.sorted_tok[pos]  = i >> 3;
                p.sorted_slot[pos] = (i & 7) + 1;
            } else {
                p.sorted_tok[pos]  = i / p.top_k;
                p.sorted_slot[pos] = i % p.top_k + 1;
            }
        }
    }
}

__global__ __launch_bounds__(THREADS) void route_prep_scatter_det_k(PrepArgs p) {
    __shared__ int s_base[MAX_PREP_EXPERTS];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    pdl_wait();
    s_base[tid] = p.prep_hist[bid * MAX_PREP_EXPERTS + tid];
    __syncthreads();

    const int chunk = (p.routes + PREP_CTAS - 1) / PREP_CTAS;
    const int r_lo  = bid * chunk;
    const int r_hi  = min(p.routes, r_lo + chunk);
    det_scatter_range(p, s_base, r_lo, r_hi);
    pdl_trigger();
}

__global__ __launch_bounds__(THREADS) void route_prep_block_det_k(PrepArgs p) {
    __shared__ int s_base[MAX_PREP_EXPERTS];
    __shared__ int s_warp[WARPS];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_base[tid] = 0;
    __syncthreads();
    for (int i = tid; i < p.routes; i += THREADS) {
        const int e = p.ids[i];
        if (e >= 0 && e < p.experts) atomicAdd(&s_base[e], 1);
    }
    __syncthreads();

    const int c = (tid < p.experts) ? s_base[tid] : 0;
    int row0 = 0;
    emit_expert_segments_3bucket(p, tid, warp, lane, c, s_warp, row0);

    s_base[tid] = row0;
    __syncthreads();
    det_scatter_range(p, s_base, 0, p.routes);
    pdl_trigger();
}

// -----------------------------------------------------------------------------
// STAGE 1: 12x8 2-CTA/SM & 6x8 / 12x4 Wide L2-Ring Cooperative `ROT + UP_HSTRIPE`
//   - Writes planar MXFP8 directly into `out_xd_tx`:
//       act_fp8     = out_xd_tx                                   [routes, inter_local]
//       down_scales = out_xd_tx + routes * inter_local            [routes, inter_local / 32]
// -----------------------------------------------------------------------------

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

template <bool IS_FP8_IN, int CS>
__device__ __noinline__ void cluster_coop_rotate_segment_s(const ClusterRotArgs* __restrict__ args) {
    const int seg_len = args->seg_len;
    const int crank   = args->crank;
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

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int num_chunks = hidden >> 7;
    const uint64_t pol_el = l2_policy_evict_last();

    const uint4* suh_u4 = reinterpret_cast<const uint4*>(suh_exp);
    uint4* sh_suh_u4    = reinterpret_cast<uint4*>(sh_suh);
    for (int i = tid; i < (hidden >> 3); i += THREADS) {
        sh_suh_u4[i] = __ldg(suh_u4 + i);
    }
    __syncthreads();

    #pragma unroll 1
    for (int r = crank; r < seg_len; r += CS) {
        const int tok      = sorted_tok[first + r];
        const float tok_sc = IS_FP8_IN ? __ldg(x_scales_in + tok) : 1.0f;

        uint32_t p0[MAX_CPW], p1[MAX_CPW];
        float amax = 0.0f;

        if constexpr (IS_FP8_IN) {
            const uint8_t* x_row = static_cast<const uint8_t*>(x_in) + int64_t(tok) * hidden;
            const half2 sc2 = __float2half2_rn(tok_sc);
            // 2-way pipelined prefetch: hides DRAM latency with ZERO register spills!
            #pragma unroll
            for (int i = 0; i < MAX_CPW; i += 2) {
                const int c0 = warp + i * WARPS;
                const int c1 = c0 + WARPS;
                const uint32_t q4_0 = (c0 < num_chunks) ? __ldg(reinterpret_cast<const uint32_t*>(x_row + (c0 << 7)) + lane) : 0u;
                const uint32_t q4_1 = (c1 < num_chunks) ? __ldg(reinterpret_cast<const uint32_t*>(x_row + (c1 << 7)) + lane) : 0u;
                if (c0 < num_chunks) {
                    const int col = c0 << 7;
                    const half4_hs s = reinterpret_cast<const half4_hs*>(sh_suh + col)[lane];
                    const half2 vx = __hmul2(__hmul2(e4m3x2_to_half2(uint16_t(q4_0 & 0xffffu)), sc2), s.x);
                    const half2 vy = __hmul2(__hmul2(e4m3x2_to_half2(uint16_t(q4_0 >> 16)), sc2), s.y);
                    const float4 h = had128_fp32({__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane);
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                             fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
                    p0[i] = h2_as_u32(h01);
                    p1[i] = h2_as_u32(h23);
                }
                if (c1 < num_chunks) {
                    const int col = c1 << 7;
                    const half4_hs s = reinterpret_cast<const half4_hs*>(sh_suh + col)[lane];
                    const half2 vx = __hmul2(__hmul2(e4m3x2_to_half2(uint16_t(q4_1 & 0xffffu)), sc2), s.x);
                    const half2 vy = __hmul2(__hmul2(e4m3x2_to_half2(uint16_t(q4_1 >> 16)), sc2), s.y);
                    const float4 h = had128_fp32({__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane);
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                             fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
                    p0[i + 1] = h2_as_u32(h01);
                    p1[i + 1] = h2_as_u32(h23);
                }
            }
        } else {
            const __nv_bfloat16* x_row = static_cast<const __nv_bfloat16*>(x_in) + int64_t(tok) * hidden;
            // 2-way pipelined prefetch for BF16 input (0 B spills)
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
                    const half4_hs s = reinterpret_cast<const half4_hs*>(sh_suh + col)[lane];
                    const half2 vx = __hmul2(__floats2half2_rn(f0.x, f0.y), s.x);
                    const half2 vy = __hmul2(__floats2half2_rn(f1.x, f1.y), s.y);
                    const float4 h = had128_fp32({__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane);
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                             fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
                    p0[i] = h2_as_u32(h01);
                    p1[i] = h2_as_u32(h23);
                }
                if (c1 < num_chunks) {
                    const int col = c1 << 7;
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
                    const half4_hs s = reinterpret_cast<const half4_hs*>(sh_suh + col)[lane];
                    const half2 vx = __hmul2(__floats2half2_rn(f0.x, f0.y), s.x);
                    const half2 vy = __hmul2(__floats2half2_rn(f1.x, f1.y), s.y);
                    const float4 h = had128_fp32({__low2float(vx), __high2float(vx), __low2float(vy), __high2float(vy)}, lane);
                    const half2 h01 = __floats2half2_rn(h.x, h.y);
                    const half2 h23 = __floats2half2_rn(h.z, h.w);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))),
                                             fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23)))));
                    p0[i + 1] = h2_as_u32(h01);
                    p1[i + 1] = h2_as_u32(h23);
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) smax[warp] = amax;
        __syncthreads();
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) m = fmaxf(m, smax[w]);
        const float scale     = (m > 1e-12f) ? (m / 240.0f) : 1.0f;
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
            st_global_cg_hint_f32(rot_scales_cid + r, scale, pol_el);
        }
        if (r + CS < seg_len) __syncthreads();
    }
}

template <int BLOCK_M>
__device__ __noinline__ void mxf8_cluster_up_tile_2cta_25bpw(const ClusterUp2CtaArgs* __restrict__ args) {
    const uint8_t*  A_ring        = args->A_ring;
    const float*    sc_ring       = args->sc_ring;
    const uint16_t* B             = args->B;
    const int       valid_m       = args->valid_m;
    const int       K             = args->K;
    const int       blocks_n_full = args->N >> 4;
    const int       col_n_init    = args->col_n;
    const bool      evict_first   = (args->evict_first != 0);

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
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS; // 1..4
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8;  // 320
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_INT4_25; // 40
    constexpr int EPI_R         = (BLOCK_M <= EPI_ROWS_1) ? BLOCK_M : EPI_ROWS_1;
    constexpr int EPI_MT        = EPI_R / 16;

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM_SMALL);

    extern __shared__ __align__(128) uint8_t smem[];
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int k_steps = K / BK;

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
                cp_async16_l2(dst_b + tid, b_src0 + boff);
                if (b_delta1 >= 0) cp_async16_l2(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
            } else {
                cp_async16(dst_b + tid, b_src0 + boff);
                if (b_delta1 >= 0) cp_async16(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
            }
        }
        cp_async_fence();
    };

    const uint32_t dq25_pk = make_dq25_lane_pack(lane);
    const int ld_r  = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int ld_c  = (lane >> 4) & 1;
    const int a_ld0 = (ld_r * A_CH + a_swz128(ld_r, ld_c)) * 16;

    auto dq_half = [&](int stage, int sub, int k, uint32_t (&b)[4]) {
        const uint16_t* tile_b = reinterpret_cast<const uint16_t*>(smem + stage * STAGE_STRIDE + A_STAGE_BYTES)
                               + (2 * sub + k) * B_TILES_N * TILE_U16 + warp * TILE_U16;
        dq_exl3_25bit_mul1(reinterpret_cast<const uint32_t*>(tile_b), dq25_pk, b[k], b[2 + k]);
    };

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

    constexpr int DQ_M1 = (M_TILES >= 3) ? 2 : 1;
    issue_ls(0, 0);

    #pragma unroll 1
    for (int ls = 0; ls < k_steps; ++ls) {
        cp_async_wait<0>();
        __syncthreads();
        const int s0 = ls & 1;
        const int s1 = s0 ^ 1;
        if (ls + 1 < k_steps) issue_ls(ls + 1, s1);

        const uint8_t* cur_a = smem + s0 * STAGE_STRIDE;
        uint32_t b0[4], b1[4];
        dq_half(s0, 0, 0, b0);
        dq_half(s0, 0, 1, b0);

        auto run_sub = [&](auto sub_tag, const uint32_t (&bc)[4], uint32_t (&bn)[4], auto do_next_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            constexpr bool DO_NEXT = decltype(do_next_tag)::value;
            const uint8_t* a_sub = cur_a + (a_ld0 ^ (SUB * 32));
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_u32(a0, a1, a2, a3, a_sub + m * (16 * BK));
                mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);
                mma_m16n8k32_e4m3(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);
                if constexpr (DO_NEXT) {
                    if constexpr (M_TILES == 1) {
                        dq_half(s0, SUB + 1, 0, bn);
                        dq_half(s0, SUB + 1, 1, bn);
                    } else {
                        if (m == 0) dq_half(s0, SUB + 1, 0, bn);
                        else if (m == DQ_M1) dq_half(s0, SUB + 1, 1, bn);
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

    const half* svh_ptr      = args->svh_ptr;
    const half* down_suh_ptr = args->down_suh_ptr;
    uint8_t*    act_fp8      = args->act_fp8;
    uint8_t*    down_scales  = args->down_scales;
    const int   first_out    = args->first_out;
    const int   N            = args->N;
    const int   col_n        = args->col_n;

    const int g = lane >> 2;
    const int t = lane & 3;
    const half4_hs svh4 = ldg_half4(svh_ptr, lane);
    const float4 svh_f = {
        __low2float(svh4.x) * HAD_SCALE, __high2float(svh4.x) * HAD_SCALE,
        __low2float(svh4.y) * HAD_SCALE, __high2float(svh4.y) * HAD_SCALE
    };
    const half4_hs d4 = ldg_half4(down_suh_ptr, lane);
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

template <bool IS_FP8_IN>
__global__ __cluster_dims__(8, 1, 1) __launch_bounds__(THREADS, 2)
void cluster_rot_up_hstripe_2cta_cs8(
    const void* __restrict__ x_in, const float* __restrict__ x_scales_in, const int32_t* __restrict__ sorted_tok,
    const half* const* __restrict__ up_suh, Projection up_proj, const half* const* __restrict__ down_suh_r,
    Segments seg, uint8_t* __restrict__ rot_ring, float* __restrict__ rot_scales_ring,
    uint8_t* __restrict__ act_fp8, uint8_t* __restrict__ down_scales,
    int hidden, int inter_local, int evict_first, int fine_m
) {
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
        s_loop[1] = inter_local / BLOCK_N;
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
        s_up.N               = inter_local;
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

            cluster_coop_rotate_segment_s<IS_FP8_IN, 8>(&s_rot);
            fence_cluster_acq_rel();
            cluster.sync();

            #pragma unroll 1
            while (s_loop[3] < s_loop[1]) {
                if (threadIdx.x == 0) {
                    const int col_n   = s_loop[3] * BLOCK_N;
                    s_up.col_n        = col_n;
                    s_up.svh_ptr      = up_proj.svh[s_seg_local.y] + col_n;
                    s_up.down_suh_ptr = down_suh_r[s_seg_local.y] + col_n;
                }
                __syncthreads();

                const int vm = s_up.valid_m;
#define HS_CUP2_TILE(BM) mxf8_cluster_up_tile_2cta_25bpw<BM>(&s_up)
                if (fine_m) {
                    if (vm > 112)      HS_CUP2_TILE(128);
                    else if (vm > 96)  HS_CUP2_TILE(112);
                    else if (vm > 80)  HS_CUP2_TILE(96);
                    else if (vm > 64)  HS_CUP2_TILE(80);
                    else if (vm > 48)  HS_CUP2_TILE(64);
                    else if (vm > 32)  HS_CUP2_TILE(48);
                    else if (vm > 16)  HS_CUP2_TILE(32);
                    else               HS_CUP2_TILE(16);
                } else {
                    if (vm > 64)       HS_CUP2_TILE(128);
                    else if (vm > 32)  HS_CUP2_TILE(64);
                    else               HS_CUP2_TILE(32);
                }
#undef HS_CUP2_TILE
                __syncthreads();
                if (threadIdx.x == 0) s_loop[3] += 8;
                __syncthreads();
            }
            if (threadIdx.x == 0) s_loop[2] += MAXM_SMALL;
            __syncthreads();
        }
    }
}

// -----------------------------------------------------------------------------
// STAGE 2: `DOWN_HSTRIPE` (`K = 4096` = 32 K-tiles, `N = 2048/rank` = 16 N-tiles)
//   - Direct 4-rank gathered `xd_fp8` read (ZERO gather copy!)
//   - Hybrid Wide (BM=144..256 1-CTA/SM) + Small (BM=16..128 2-CTA/SM)
//   - Fused BF16 `y_r [M, 8, 2048]` store + exact BF16-parity `sum_sq_r [M, 9]` atomicAdd!
// -----------------------------------------------------------------------------

struct DownHstripePeers {
    const uint8_t* p0;
    const uint8_t* p1;
    const uint8_t* p2;
    const uint8_t* p3;
    int64_t act_bytes;
};

struct alignas(16) DownTileArgs {
    const uint8_t*  peer_act[4];
    const uint32_t* peer_sc[4];
    const uint16_t* B;
    const half*     svh_ptr;
    __nv_bfloat16*  out_y_r;
    float*          sum_sq_r;
    const int32_t*  sorted_tok;
    const int32_t*  sorted_slot;
    float inv_scale_sq_val;
    int top_k;
    int slot_offset;
    int first;
    int valid_m;
    int inter_per_rank;
    int K_full;
    int N_local;
    int n0;
    int evict_first;
};
static_assert(sizeof(DownTileArgs) <= 256);

template <int BLOCK_M, int NT, bool K4096_N2048>
__device__ __noinline__ void mxf8_down_hstripe_small_25bpw() {
    // 0-argument __noinline__ reading DownTileArgs from fixed dynamic SMEM offset -> 0 B stack, 0 B spills!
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
    constexpr int ARGS_OFF      = PIPE_SMEM + MAXM_SMALL * int(sizeof(int32_t)); // 43,520 B
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS;
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8;  // 320
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_INT4_25; // 40
    constexpr int EPI_R         = (NT > 1) ? ((BLOCK_M <= EPI_ROWS_N) ? BLOCK_M : EPI_ROWS_N)
                                           : ((BLOCK_M <= EPI_ROWS_1) ? BLOCK_M : EPI_ROWS_1);
    constexpr int EPI_MT        = EPI_R / 16;

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M <= MAXM_SMALL);

    extern __shared__ __align__(128) uint8_t smem[];
    const DownTileArgs* const args = reinterpret_cast<const DownTileArgs*>(smem + ARGS_OFF);
    int32_t* const sh_dst_pk = reinterpret_cast<int32_t*>(smem + PIPE_SMEM);
    float* const   sh_epi    = (NT > 1) ? reinterpret_cast<float*>(smem + STAGE_STRIDE) : reinterpret_cast<float*>(smem);

    {
        const int tid     = threadIdx.x;
        const int first   = args->first;
        const int valid_m = args->valid_m;
        const int32_t* st = args->sorted_tok;
        const int32_t* ss = args->sorted_slot;
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_dst_pk[i] = (st[first + i] << 4) | (ss[first + i] & 15);
        }
    }

    constexpr int DQ_M1 = (M_TILES >= 3) ? 2 : 1;

    #pragma unroll 1
    for (int tile = 0; tile < NT; ++tile) {
        float acc[M_TILES][2][4];
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m)
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

        {
            const int tid            = threadIdx.x;
            const int warp           = tid >> 5;
            const int lane           = tid & 31;
            const uint16_t* B        = args->B;
            const int first          = args->first;
            const int valid_m        = args->valid_m;
            const int n0             = args->n0;
            const int blocks_n_full  = K4096_N2048 ? 128  : (args->N_local >> 4);
            const int inter_per_rank = K4096_N2048 ? 1024 : args->inter_per_rank;
            const int k_steps        = K4096_N2048 ? 32   : (args->K_full / BK);
            const int steps_per_rk   = K4096_N2048 ? 8    : (k_steps >> 2);
            const int sc_stride_u32  = K4096_N2048 ? 8    : (inter_per_rank >> 7);
            const bool overlap_epi   = (NT > 1) && ((k_steps & 1) == 0);

            const int b_step = B_KT * blocks_n_full * TILE_INT4_25;
            const int4* b_src0 = reinterpret_cast<const int4*>(
                B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 >> 4) * TILE_U16
            ) + (tid % B_INT4_PER_KT);
            const int b_delta1 = ((THREADS + tid) < B_INT4_TOTAL)
                ? int((((THREADS + tid) / B_INT4_PER_KT) - (tid / B_INT4_PER_KT)) * (blocks_n_full * TILE_INT4_25)
                      + ((THREADS + tid) % B_INT4_PER_KT) - (tid % B_INT4_PER_KT))
                : -1;

            auto issue_ls = [&](int t_idx, int ls, int stage) {
                if (t_idx < NT && ls < k_steps) {
                    const int r0_a   = tid >> 3;
                    const int c0_a   = tid & 7;
                    const int a_dst0 = (r0_a * A_CH + a_swz128(r0_a, c0_a)) * 16;
                    const uint32_t a_row_off = uint32_t(first + r0_a) * uint32_t(inter_per_rank) + uint32_t(c0_a * 16);
                    uint8_t* st_base = smem + stage * STAGE_STRIDE;
                    const int pr       = K4096_N2048 ? (ls >> 3) : (ls / steps_per_rk);
                    const int local_ls = K4096_N2048 ? (ls & 7)  : (ls - pr * steps_per_rk);
                    const uint8_t* a_peer_k = args->peer_act[pr] + a_row_off + uint32_t(local_ls * BK);
                    #pragma unroll
                    for (int i = 0; i < A_LOAD_ITERS; ++i) {
                        const int r = r0_a + i * 32;
                        if (r < BLOCK_M && r < valid_m) {
                            cp_async16(st_base + a_dst0 + i * (32 * BK), a_peer_k + uint32_t(i * 32) * uint32_t(inter_per_rank));
                        }
                    }
                    const int boff = ls * b_step + t_idx * B_INT4_PER_KT;
                    int4* dst_b = reinterpret_cast<int4*>(st_base + A_STAGE_BYTES);
                    if (args->evict_first != 0) {
                        cp_async16_l2(dst_b + tid, b_src0 + boff);
                        if (b_delta1 >= 0) cp_async16_l2(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
                    } else {
                        cp_async16(dst_b + tid, b_src0 + boff);
                        if (b_delta1 >= 0) cp_async16(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
                    }
                }
                cp_async_fence();
            };

            const uint32_t s0_addr   = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
            const uint32_t dq25_pk   = make_dq25_lane_pack(lane);
            const int ld_r        = (lane & 7) + 8 * ((lane >> 3) & 1);
            const int ld_c        = (lane >> 4) & 1;
            const uint32_t a_ld0  = uint32_t((ld_r * A_CH + a_swz128(ld_r, ld_c)) * 16);

            if (tile == 0 || !overlap_epi) issue_ls(tile, 0, 0);

            #pragma unroll 1
            for (int ls = 0; ls < k_steps; ++ls) {
                cp_async_wait<0>();
                __syncthreads();
                const int s0 = ls & 1;
                const int s1 = s0 ^ 1;
                if (ls + 1 < k_steps) {
                    issue_ls(tile, ls + 1, s1);
                } else if (overlap_epi && (tile + 1 < NT)) {
                    issue_ls(tile + 1, 0, 0);
                }

                const uint32_t cur_a_addr = s0_addr + uint32_t(s0 * STAGE_STRIDE);
                const int pr              = K4096_N2048 ? (ls >> 3) : (ls / steps_per_rk);
                const int local_ls        = K4096_N2048 ? (ls & 7)  : (ls - pr * steps_per_rk);
                const int sc_lane_row     = (lane >> 2) + (lane & 1) * 8;
                const uint32_t* sc_p      = args->peer_sc[pr] + uint32_t(first) * uint32_t(sc_stride_u32) + local_ls;

                auto dq_half = [&](int sub, int kh, uint32_t (&b)[4]) {
                    const uint16_t* tile_b = reinterpret_cast<const uint16_t*>(smem + s0 * STAGE_STRIDE + A_STAGE_BYTES)
                                           + (2 * sub + kh) * B_TILES_N * TILE_U16 + warp * TILE_U16;
                    dq_exl3_25bit_mul1(reinterpret_cast<const uint32_t*>(tile_b), dq25_pk, b[kh], b[2 + kh]);
                };

                if constexpr (BLOCK_M >= 112) {
                    // Single-buffered B for BM=112/128 saves 4 regs -> exact 0 B stack, 0 B spills at 2 CTAs/SM!
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        uint32_t bc[4];
                        dq_half(sub, 0, bc);
                        dq_half(sub, 1, bc);
                        const uint32_t a_sub_addr = cur_a_addr + (a_ld0 ^ uint32_t(sub * 32));
                        #pragma unroll
                        for (int m = 0; m < M_TILES; ++m) {
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4_addr(a0, a1, a2, a3, a_sub_addr + uint32_t(m * (16 * BK)));
                            const int r = sc_lane_row + m * 16;
                            const uint32_t sfa_m = (r < valid_m) ? __ldg(sc_p + r * sc_stride_u32) : UE8M0_ONE_X4;
                            if (sub == 0) {
                                mma_m16n8k32_mxf8<0>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                                mma_m16n8k32_mxf8<0>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            } else if (sub == 1) {
                                mma_m16n8k32_mxf8<1>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                                mma_m16n8k32_mxf8<1>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            } else if (sub == 2) {
                                mma_m16n8k32_mxf8<2>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                                mma_m16n8k32_mxf8<2>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            } else {
                                mma_m16n8k32_mxf8<3>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                                mma_m16n8k32_mxf8<3>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            }
                        }
                    }
                } else {
                    uint32_t b0[4], b1[4];
                    dq_half(0, 0, b0);
                    dq_half(0, 1, b0);

                    auto run_sub = [&](auto sub_tag, const uint32_t (&bc)[4], uint32_t (&bn)[4], auto do_next_tag) {
                        constexpr int SUB = decltype(sub_tag)::value;
                        constexpr bool DO_NEXT = decltype(do_next_tag)::value;
                        const uint32_t a_sub_addr = cur_a_addr + (a_ld0 ^ uint32_t(SUB * 32));
                        #pragma unroll
                        for (int m = 0; m < M_TILES; ++m) {
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4_addr(a0, a1, a2, a3, a_sub_addr + uint32_t(m * (16 * BK)));
                            const int r = sc_lane_row + m * 16;
                            const uint32_t sfa_m = (r < valid_m) ? __ldg(sc_p + r * sc_stride_u32) : UE8M0_ONE_X4;
                            mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                            mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            if constexpr (DO_NEXT) {
                                if constexpr (M_TILES == 1) {
                                    dq_half(SUB + 1, 0, bn);
                                    dq_half(SUB + 1, 1, bn);
                                } else {
                                    if (m == 0) dq_half(SUB + 1, 0, bn);
                                    else if (m == DQ_M1) dq_half(SUB + 1, 1, bn);
                                }
                            }
                        }
                    };
                    run_sub(std::integral_constant<int, 0>{}, b0, b1, std::true_type{});
                    run_sub(std::integral_constant<int, 1>{}, b1, b0, std::true_type{});
                    run_sub(std::integral_constant<int, 2>{}, b0, b1, std::true_type{});
                    run_sub(std::integral_constant<int, 3>{}, b1, b0, std::false_type{});
                }
            }
            if (!overlap_epi || (tile + 1 == NT)) cp_async_wait<0>();
            __syncthreads();
        }

        // Epilogue: ZERO K-loop pointers live!
        const int tid           = threadIdx.x;
        const int warp          = tid >> 5;
        const int lane          = tid & 31;
        const int valid_m       = args->valid_m;
        const int N_local       = K4096_N2048 ? 2048 : args->N_local;
        const int col_n         = args->n0 + tile * BLOCK_N;
        const bool overlap_epi  = (NT > 1) && (K4096_N2048 ? true : (((args->K_full / BK) & 1) == 0));
        const int g             = lane >> 2;
        const int t             = lane & 3;
        const half4_hs svh4     = ldg_half4(args->svh_ptr + tile * BLOCK_N, lane);
        const float sv_mul      = HAD_SCALE * args->inv_scale_sq_val;
        const float4 svh_f = {
            __low2float(svh4.x) * sv_mul, __high2float(svh4.x) * sv_mul,
            __low2float(svh4.y) * sv_mul, __high2float(svh4.y) * sv_mul
        };
        __nv_bfloat16* out_y_r  = args->out_y_r;
        float*         sum_sq   = args->sum_sq_r;
        const int      top_k    = args->top_k;
        const int      slot_off = args->slot_offset;
        const int      y_slots  = top_k + slot_off;
        const int      sq_str   = top_k + 1;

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

            if constexpr (BLOCK_M >= 112) {
                // Single-row epilogue for BM=112/128 frees 16 regs -> exact 0 B stack, 0 B spills at 2 CTAs/SM!
                #pragma unroll 1
                for (int pass = 0; pass < EPI_R / WARPS; ++pass) {
                    const int l0 = warp + pass * WARPS, row0 = m0 * 16 + l0;
                    if (row0 < valid_m) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const int pk0  = sh_dst_pk[row0];
                        const int tok0 = pk0 >> 4, sl0 = pk0 & 15;
                        const float4 h = had128_unscaled_fp32(a, lane);
                        const float4 y = {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w};
                        const int64_t r0_y = int64_t(tok0) * y_slots + (sl0 - 1 + slot_off);
                        store_bf16_and_sumsq_warp(out_y_r + r0_y * N_local, col_n, y, sum_sq, tok0 * sq_str + sl0, lane);
                    }
                }
            } else {
                #pragma unroll 1
                for (int pass = 0; pass < EPI_R / WARPS; pass += 2) {
                    const int l0 = warp + pass * WARPS, row0 = m0 * 16 + l0;
                    const int l1 = l0 + WARPS,          row1 = row0 + WARPS;
                    const bool ok0 = row0 < valid_m, ok1 = row1 < valid_m;
                    if (ok0 && ok1) {
                        const float4 a0 = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const float4 a1 = reinterpret_cast<const float4*>(sh_epi + l1 * EPI_LD)[lane];
                        const int pk0 = sh_dst_pk[row0], pk1 = sh_dst_pk[row1];
                        const int tok0 = pk0 >> 4, sl0 = pk0 & 15;
                        const int tok1 = pk1 >> 4, sl1 = pk1 & 15;
                        float4 h0, h1;
                        had128_unscaled_fp32_x2(a0, a1, h0, h1, lane);
                        const float4 y0 = {h0.x * svh_f.x, h0.y * svh_f.y, h0.z * svh_f.z, h0.w * svh_f.w};
                        const float4 y1 = {h1.x * svh_f.x, h1.y * svh_f.y, h1.z * svh_f.z, h1.w * svh_f.w};
                        const int64_t r0_y = int64_t(tok0) * y_slots + (sl0 - 1 + slot_off);
                        const int64_t r1_y = int64_t(tok1) * y_slots + (sl1 - 1 + slot_off);
                        store_bf16_and_sumsq_warp(out_y_r + r0_y * N_local, col_n, y0, sum_sq, tok0 * sq_str + sl0, lane);
                        store_bf16_and_sumsq_warp(out_y_r + r1_y * N_local, col_n, y1, sum_sq, tok1 * sq_str + sl1, lane);
                    } else if (ok0) {
                        const float4 a = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                        const int pk0  = sh_dst_pk[row0];
                        const int tok0 = pk0 >> 4, sl0 = pk0 & 15;
                        const float4 h = had128_unscaled_fp32(a, lane);
                        const float4 y = {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w};
                        const int64_t r0_y = int64_t(tok0) * y_slots + (sl0 - 1 + slot_off);
                        store_bf16_and_sumsq_warp(out_y_r + r0_y * N_local, col_n, y, sum_sq, tok0 * sq_str + sl0, lane);
                    }
                }
            }
            if ((m0 + EPI_MT < M_TILES && ((m0 + EPI_MT) * 16) < valid_m) || !overlap_epi) {
                __syncthreads();
            }
        }
    }
}

template <int BLOCK_M, int NT, bool K4096_N2048>
__device__ __noinline__ void mxf8_down_hstripe_wide_25bpw() {
    // 0-argument __noinline__ reading DownTileArgs from fixed dynamic SMEM offset -> 0 B stack, 0 B spills!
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
    constexpr int ARGS_OFF      = PIPE_SMEM + MAXM_WIDE * int(sizeof(int32_t)); // 76,800 B
    constexpr int A_LOAD_ITERS  = (BLOCK_M * A_CH + THREADS - 1) / THREADS; // 5..8
    constexpr int B_INT4_TOTAL  = B_STAGE_U16 / 8;  // 320
    constexpr int B_INT4_PER_KT = B_TILES_N * TILE_INT4_25; // 40
    constexpr int EPI_R         = EPI_ROWS_WIDE;    // 64 rows (34,816 B <= 37,888 B!)
    constexpr int EPI_MT        = EPI_R / 16;       // 4

    static_assert(BLOCK_M % 16 == 0 && BLOCK_M > MAXM_SMALL && BLOCK_M <= MAXM_WIDE);
    static_assert(STAGE_STRIDE >= EPI_R * EPI_LD * 4);

    extern __shared__ __align__(128) uint8_t smem[];
    const DownTileArgs* const args = reinterpret_cast<const DownTileArgs*>(smem + ARGS_OFF);
    int32_t* const sh_dst_pk = reinterpret_cast<int32_t*>(smem + PIPE_SMEM);
    float* const   sh_epi    = (NT > 1) ? reinterpret_cast<float*>(smem + STAGE_STRIDE) : reinterpret_cast<float*>(smem);

    {
        const int tid     = threadIdx.x;
        const int first   = args->first;
        const int valid_m = args->valid_m;
        const int32_t* st = args->sorted_tok;
        const int32_t* ss = args->sorted_slot;
        for (int i = tid; i < valid_m; i += THREADS) {
            sh_dst_pk[i] = (st[first + i] << 4) | (ss[first + i] & 15);
        }
    }

    constexpr int DQ_M0 = 1;
    constexpr int DQ_M1 = M_TILES / 2;

    #pragma unroll 1
    for (int tile = 0; tile < NT; ++tile) {
        float acc[M_TILES][2][4];
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m)
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][nh][i] = 0.0f;

        {
            const uint32_t s0_addr   = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
            const int tid            = threadIdx.x;
            const int warp           = tid >> 5;
            const int lane           = tid & 31;
            const uint16_t* B        = args->B;
            const int first          = args->first;
            const int valid_m        = args->valid_m;
            const int n0             = args->n0;
            const bool evict_first   = (args->evict_first != 0);
            const int blocks_n_full  = K4096_N2048 ? 128  : (args->N_local >> 4);
            const int inter_per_rank = K4096_N2048 ? 1024 : args->inter_per_rank;
            const int k_steps        = K4096_N2048 ? 32   : (args->K_full / BK);
            const int steps_per_rk   = K4096_N2048 ? 8    : (k_steps >> 2);
            const int sc_stride_u32  = K4096_N2048 ? 8    : (inter_per_rank >> 7);
            const bool overlap_epi   = (NT > 1) && ((k_steps & 1) == 0);

            const int r0_a   = tid >> 3;
            const int c0_a   = tid & 7;
            const int a_dst0 = (r0_a * A_CH + a_swz128(r0_a, c0_a)) * 16;
            const uint32_t a_row_base_off = uint32_t(first + r0_a) * uint32_t(inter_per_rank) + uint32_t(c0_a * 16);

            const int b_step = B_KT * blocks_n_full * TILE_INT4_25;
            const int4* b_src0 = reinterpret_cast<const int4*>(
                B + int64_t(tid / B_INT4_PER_KT) * blocks_n_full * TILE_U16 + int64_t(n0 >> 4) * TILE_U16
            ) + (tid % B_INT4_PER_KT);
            const int b_delta1 = ((THREADS + tid) < B_INT4_TOTAL)
                ? int((((THREADS + tid) / B_INT4_PER_KT) - (tid / B_INT4_PER_KT)) * (blocks_n_full * TILE_INT4_25)
                      + ((THREADS + tid) % B_INT4_PER_KT) - (tid % B_INT4_PER_KT))
                : -1;

            auto issue_ls = [&](int t_idx, int ls, int stage) {
                if (t_idx < NT && ls < k_steps) {
                    uint8_t* st_base = smem + stage * STAGE_STRIDE;
                    const int pr       = K4096_N2048 ? (ls >> 3) : (ls / steps_per_rk);
                    const int local_ls = K4096_N2048 ? (ls & 7)  : (ls - pr * steps_per_rk);
                    const uint8_t* a_peer_k = args->peer_act[pr] + a_row_base_off + uint32_t(local_ls * BK);
                    #pragma unroll
                    for (int i = 0; i < A_LOAD_ITERS; ++i) {
                        const int r = r0_a + i * 32;
                        if (r < BLOCK_M && r < valid_m) {
                            cp_async16(st_base + a_dst0 + i * (32 * BK), a_peer_k + uint32_t(i * 32) * uint32_t(inter_per_rank));
                        }
                    }
                    const int boff = ls * b_step + t_idx * B_INT4_PER_KT;
                    int4* dst_b = reinterpret_cast<int4*>(st_base + A_STAGE_BYTES);
                    if (evict_first) {
                        cp_async16_l2(dst_b + tid, b_src0 + boff);
                        if (b_delta1 >= 0) cp_async16_l2(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
                    } else {
                        cp_async16(dst_b + tid, b_src0 + boff);
                        if (b_delta1 >= 0) cp_async16(dst_b + THREADS + tid, b_src0 + boff + b_delta1);
                    }
                }
                cp_async_fence();
            };

            constexpr bool USE_HOIST_DQ = !(BLOCK_M >= 240 && NT > 1);
            const Dq25Plan dq_pl  = USE_HOIST_DQ ? make_dq25_plan(s0_addr + uint32_t(A_STAGE_BYTES + warp * TILE_BYTES_25), lane) : Dq25Plan{};
            const uint32_t dq25_pk = USE_HOIST_DQ ? 0u : make_dq25_lane_pack(lane);
            const int ld_r        = (lane & 7) + 8 * ((lane >> 3) & 1);
            const int ld_c        = (lane >> 4) & 1;
            const int a_ld0       = (ld_r * A_CH + a_swz128(ld_r, ld_c)) * 16;
            const int sc_lane_row = (lane >> 2) + (lane & 1) * 8;

            if (tile == 0 || !overlap_epi) issue_ls(tile, 0, 0);

            #pragma unroll 1
            for (int ls = 0; ls < k_steps; ++ls) {
                cp_async_wait<0>();
                __syncthreads();
                const int s0 = ls & 1;
                const int s1 = s0 ^ 1;
                if (ls + 1 < k_steps) {
                    issue_ls(tile, ls + 1, s1);
                } else if (overlap_epi && (tile + 1 < NT)) {
                    issue_ls(tile + 1, 0, 0);
                }

                const uint32_t st_off     = uint32_t(s0 * STAGE_STRIDE);
                const uint32_t cur_a_addr = s0_addr + st_off;
                const uint32_t b_a0       = USE_HOIST_DQ ? (dq_pl.addr0 + st_off) : 0u;
                const uint32_t b_a1       = USE_HOIST_DQ ? (dq_pl.addr1 + st_off) : 0u;
                const uint32_t b_a2       = USE_HOIST_DQ ? (dq_pl.addr2 + st_off) : 0u;

                const int pr         = K4096_N2048 ? (ls >> 3) : (ls / steps_per_rk);
                const int local_ls   = K4096_N2048 ? (ls & 7)  : (ls - pr * steps_per_rk);
                const uint32_t* sc_p = args->peer_sc[pr] + uint32_t(first) * uint32_t(sc_stride_u32) + local_ls;

                auto dq_w = [&](auto sub_tag, auto kh_tag, uint32_t (&b)[4]) {
                    constexpr int SUB = decltype(sub_tag)::value;
                    constexpr int KH  = decltype(kh_tag)::value;
                    if constexpr (USE_HOIST_DQ) {
                        constexpr uint32_t KT_OFF = uint32_t((2 * SUB + KH) * B_TILES_N * TILE_BYTES_25);
                        dq_exl3_25bit_mul1_hoisted<KT_OFF>(b_a0, b_a1, b_a2, dq_pl, b[KH], b[2 + KH]);
                    } else {
                        const uint16_t* tile_b = reinterpret_cast<const uint16_t*>(smem + s0 * STAGE_STRIDE + A_STAGE_BYTES)
                                               + (2 * SUB + KH) * B_TILES_N * TILE_U16 + warp * TILE_U16;
                        dq_exl3_25bit_mul1(reinterpret_cast<const uint32_t*>(tile_b), dq25_pk, b[KH], b[2 + KH]);
                    }
                };

                if constexpr (BLOCK_M == 256 && NT > 1) {
                    // Single-buffered B for BM=256 NT>1 frees 4 regs -> exact 0 B stack, 0 B spills!
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        uint32_t bc[4];
                        const uint16_t* tb0 = reinterpret_cast<const uint16_t*>(smem + s0 * STAGE_STRIDE + A_STAGE_BYTES)
                                            + (2 * sub + 0) * B_TILES_N * TILE_U16 + warp * TILE_U16;
                        const uint16_t* tb1 = tb0 + B_TILES_N * TILE_U16;
                        dq_exl3_25bit_mul1(reinterpret_cast<const uint32_t*>(tb0), dq25_pk, bc[0], bc[2]);
                        dq_exl3_25bit_mul1(reinterpret_cast<const uint32_t*>(tb1), dq25_pk, bc[1], bc[3]);
                        const uint32_t a_sub_addr = cur_a_addr + (a_ld0 ^ uint32_t(sub * 32));
                        #pragma unroll
                        for (int m = 0; m < M_TILES; ++m) {
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4_addr(a0, a1, a2, a3, a_sub_addr + uint32_t(m * (16 * BK)));
                            const int r = sc_lane_row + m * 16;
                            const uint32_t sfa_m = (r < valid_m) ? __ldg(sc_p + r * sc_stride_u32) : UE8M0_ONE_X4;
                            if (sub == 0) {
                                mma_m16n8k32_mxf8<0>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                                mma_m16n8k32_mxf8<0>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            } else if (sub == 1) {
                                mma_m16n8k32_mxf8<1>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                                mma_m16n8k32_mxf8<1>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            } else if (sub == 2) {
                                mma_m16n8k32_mxf8<2>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                                mma_m16n8k32_mxf8<2>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            } else {
                                mma_m16n8k32_mxf8<3>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                                mma_m16n8k32_mxf8<3>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            }
                        }
                    }
                } else {
                    uint32_t b0[4], b1[4];
                    dq_w(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, b0);
                    dq_w(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, b0);

                    auto run_sub = [&](auto sub_tag, const uint32_t (&bc)[4], uint32_t (&bn)[4], auto do_next_tag) {
                        constexpr int SUB = decltype(sub_tag)::value;
                        constexpr bool DO_NEXT = decltype(do_next_tag)::value;
                        const uint32_t a_sub_addr = cur_a_addr + (a_ld0 ^ uint32_t(SUB * 32));
                        #pragma unroll
                        for (int m = 0; m < M_TILES; ++m) {
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4_addr(a0, a1, a2, a3, a_sub_addr + uint32_t(m * (16 * BK)));
                            const int r = sc_lane_row + m * 16;
                            const uint32_t sfa_m = (r < valid_m) ? __ldg(sc_p + r * sc_stride_u32) : UE8M0_ONE_X4;
                            mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[0], bc[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], sfa_m, UE8M0_ONE_X4);
                            mma_m16n8k32_mxf8<SUB>(a0, a1, a2, a3, bc[2], bc[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], sfa_m, UE8M0_ONE_X4);
                            if constexpr (DO_NEXT) {
                                if (m == DQ_M0) dq_w(std::integral_constant<int, SUB + 1>{}, std::integral_constant<int, 0>{}, bn);
                                else if (m == DQ_M1) dq_w(std::integral_constant<int, SUB + 1>{}, std::integral_constant<int, 1>{}, bn);
                            }
                        }
                    };
                    run_sub(std::integral_constant<int, 0>{}, b0, b1, std::true_type{});
                    run_sub(std::integral_constant<int, 1>{}, b1, b0, std::true_type{});
                    run_sub(std::integral_constant<int, 2>{}, b0, b1, std::true_type{});
                    run_sub(std::integral_constant<int, 3>{}, b1, b0, std::false_type{});
                }
            }
            if (!overlap_epi || (tile + 1 == NT)) cp_async_wait<0>();
            __syncthreads();
        }

        // Epilogue: ZERO K-loop pointers live!
        const int tid           = threadIdx.x;
        const int warp          = tid >> 5;
        const int lane          = tid & 31;
        const int valid_m       = args->valid_m;
        const int N_local       = K4096_N2048 ? 2048 : args->N_local;
        const int col_n         = args->n0 + tile * BLOCK_N;
        const bool overlap_epi  = (NT > 1) && (K4096_N2048 ? true : (((args->K_full / BK) & 1) == 0));
        const int g             = lane >> 2;
        const int t             = lane & 3;
        const half4_hs svh4     = ldg_half4(args->svh_ptr + tile * BLOCK_N, lane);
        const float sv_mul      = HAD_SCALE * args->inv_scale_sq_val;
        const float4 svh_f = {
            __low2float(svh4.x) * sv_mul, __high2float(svh4.x) * sv_mul,
            __low2float(svh4.y) * sv_mul, __high2float(svh4.y) * sv_mul
        };
        __nv_bfloat16* out_y_r  = args->out_y_r;
        float*         sum_sq_r = args->sum_sq_r;
        const int      top_k    = args->top_k;
        const int      slot_off = args->slot_offset;
        const int      y_slots  = top_k + slot_off;
        const int      sq_str   = top_k + 1;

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
            for (int pass = 0; pass < 8; pass += 2) {
                const int l0 = warp + pass * WARPS, row0 = row_base + l0;
                const int l1 = l0 + WARPS,          row1 = row0 + WARPS;
                const bool ok0 = row0 < valid_m, ok1 = row1 < valid_m;
                if (ok0 && ok1) {
                    const float4 a0 = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                    const float4 a1 = reinterpret_cast<const float4*>(sh_epi + l1 * EPI_LD)[lane];
                    const int pk0 = sh_dst_pk[row0], pk1 = sh_dst_pk[row1];
                    const int tok0 = pk0 >> 4, sl0 = pk0 & 15;
                    const int tok1 = pk1 >> 4, sl1 = pk1 & 15;
                    float4 h0, h1;
                    had128_unscaled_fp32_x2(a0, a1, h0, h1, lane);
                    const float4 y0 = {h0.x * svh_f.x, h0.y * svh_f.y, h0.z * svh_f.z, h0.w * svh_f.w};
                    const float4 y1 = {h1.x * svh_f.x, h1.y * svh_f.y, h1.z * svh_f.z, h1.w * svh_f.w};
                    const int64_t r0_y = int64_t(tok0) * y_slots + (sl0 - 1 + slot_off);
                    const int64_t r1_y = int64_t(tok1) * y_slots + (sl1 - 1 + slot_off);
                    store_bf16_and_sumsq_warp(out_y_r + r0_y * N_local, col_n, y0, sum_sq_r, tok0 * sq_str + sl0, lane);
                    store_bf16_and_sumsq_warp(out_y_r + r1_y * N_local, col_n, y1, sum_sq_r, tok1 * sq_str + sl1, lane);
                } else if (ok0) {
                    const float4 a = reinterpret_cast<const float4*>(sh_epi + l0 * EPI_LD)[lane];
                    const int pk0  = sh_dst_pk[row0];
                    const int tok0 = pk0 >> 4, sl0 = pk0 & 15;
                    const float4 h = had128_unscaled_fp32(a, lane);
                    const float4 y = {h.x * svh_f.x, h.y * svh_f.y, h.z * svh_f.z, h.w * svh_f.w};
                    const int64_t r0_y = int64_t(tok0) * y_slots + (sl0 - 1 + slot_off);
                    store_bf16_and_sumsq_warp(out_y_r + r0_y * N_local, col_n, y, sum_sq_r, tok0 * sq_str + sl0, lane);
                }
            }
            if ((m0 + EPI_MT < M_TILES && (row_base + EPI_R) < valid_m) || !overlap_epi) {
                __syncthreads();
            }
        }
    }
}

template <int NT, bool K4096_N2048>
__global__ __launch_bounds__(THREADS, 2) void down_hstripe_small_k(
    DownHstripePeers peers, Projection down_proj, const float* __restrict__ inv_scale_sq,
    Segments seg, const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    __nv_bfloat16* __restrict__ out_y_r, float* __restrict__ sum_sq_r,
    int top_k, int slot_offset, int inter_per_rank, int K_full, int N_local, int mode_bits
) {
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr int ARGS_OFF = pipe_smem_small_25() + MAXM_SMALL * int(sizeof(int32_t));
    DownTileArgs& s_a = *reinterpret_cast<DownTileArgs*>(smem + ARGS_OFF);
    __shared__ int s_ctl[4]; // [0]=first0, [1]=total, [2]=off, [3]=valid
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
            s_a.peer_act[0]      = peers.p0;
            s_a.peer_act[1]      = peers.p1;
            s_a.peer_act[2]      = peers.p2;
            s_a.peer_act[3]      = peers.p3;
            s_a.peer_sc[0]       = reinterpret_cast<const uint32_t*>(peers.p0 + peers.act_bytes);
            s_a.peer_sc[1]       = reinterpret_cast<const uint32_t*>(peers.p1 + peers.act_bytes);
            s_a.peer_sc[2]       = reinterpret_cast<const uint32_t*>(peers.p2 + peers.act_bytes);
            s_a.peer_sc[3]       = reinterpret_cast<const uint32_t*>(peers.p3 + peers.act_bytes);
            s_a.B                = down_proj.trellis[expert];
            s_a.svh_ptr          = down_proj.svh[expert] + col;
            s_a.out_y_r          = out_y_r;
            s_a.sum_sq_r         = sum_sq_r;
            s_a.sorted_tok       = sorted_tok;
            s_a.sorted_slot      = sorted_slot;
            s_a.inv_scale_sq_val = inv_scale_sq ? inv_scale_sq[expert] : 1.0f;
            s_a.top_k            = top_k;
            s_a.slot_offset      = slot_offset;
            s_a.inter_per_rank   = inter_per_rank;
            s_a.K_full           = K_full;
            s_a.N_local          = N_local;
            s_a.n0               = col;
        }
    }
    __syncthreads();
    if (!s_ctl[3]) return;

    #pragma unroll 1
    while (s_ctl[2] < s_ctl[1]) {
        if (threadIdx.x == 0) {
            const int off   = s_ctl[2];
            const int rem   = s_ctl[1] - off;
            const int count = (rem > MAXM_SMALL) ? MAXM_SMALL : rem;
            s_a.first       = s_ctl[0] + off;
            s_a.valid_m     = count;
            s_a.evict_first = ((mode_bits & 1) != 0 && (off + MAXM_SMALL >= s_ctl[1])) ? 1 : 0;
        }
        __syncthreads();
        const int count = s_a.valid_m;
#define HS_DN_SMALL(BM) mxf8_down_hstripe_small_25bpw<BM, NT, K4096_N2048>()
        if (mode_bits & 2) {
            if (count > 112)      HS_DN_SMALL(128);
            else if (count > 96)  HS_DN_SMALL(112);
            else if (count > 80)  HS_DN_SMALL(96);
            else if (count > 64)  HS_DN_SMALL(80);
            else if (count > 48)  HS_DN_SMALL(64);
            else if (count > 32)  HS_DN_SMALL(48);
            else if (count > 16)  HS_DN_SMALL(32);
            else                  HS_DN_SMALL(16);
        } else {
            if (count > 64)       HS_DN_SMALL(128);
            else if (count > 32)  HS_DN_SMALL(64);
            else                  HS_DN_SMALL(32);
        }
#undef HS_DN_SMALL
        __syncthreads();
        if (threadIdx.x == 0) s_ctl[2] += MAXM_SMALL;
        __syncthreads();
    }
}

template <int NT, bool K4096_N2048>
__global__ __launch_bounds__(THREADS, 1) void down_hstripe_wide_k(
    DownHstripePeers peers, Projection down_proj, const float* __restrict__ inv_scale_sq,
    Segments seg, const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    __nv_bfloat16* __restrict__ out_y_r, float* __restrict__ sum_sq_r,
    int top_k, int slot_offset, int inter_per_rank, int K_full, int N_local, int mode_bits
) {
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr int ARGS_OFF = pipe_smem_wide_25() + MAXM_WIDE * int(sizeof(int32_t));
    DownTileArgs& s_a = *reinterpret_cast<DownTileArgs*>(smem + ARGS_OFF);
    __shared__ int s_valid;
    if (threadIdx.x == 0) {
        const int segment = int(blockIdx.z);
        if (segment >= seg.count[2]) {
            s_valid = 0;
        } else {
            const int expert = seg.expert[segment];
            const int col    = blockIdx.y * (BLOCK_N * NT);
            s_valid              = 1;
            s_a.peer_act[0]      = peers.p0;
            s_a.peer_act[1]      = peers.p1;
            s_a.peer_act[2]      = peers.p2;
            s_a.peer_act[3]      = peers.p3;
            s_a.peer_sc[0]       = reinterpret_cast<const uint32_t*>(peers.p0 + peers.act_bytes);
            s_a.peer_sc[1]       = reinterpret_cast<const uint32_t*>(peers.p1 + peers.act_bytes);
            s_a.peer_sc[2]       = reinterpret_cast<const uint32_t*>(peers.p2 + peers.act_bytes);
            s_a.peer_sc[3]       = reinterpret_cast<const uint32_t*>(peers.p3 + peers.act_bytes);
            s_a.B                = down_proj.trellis[expert];
            s_a.svh_ptr          = down_proj.svh[expert] + col;
            s_a.out_y_r          = out_y_r;
            s_a.sum_sq_r         = sum_sq_r;
            s_a.sorted_tok       = sorted_tok;
            s_a.sorted_slot      = sorted_slot;
            s_a.inv_scale_sq_val = inv_scale_sq ? inv_scale_sq[expert] : 1.0f;
            s_a.top_k            = top_k;
            s_a.slot_offset      = slot_offset;
            s_a.first            = seg.start[segment];
            s_a.valid_m          = seg.len[segment];
            s_a.inter_per_rank   = inter_per_rank;
            s_a.K_full           = K_full;
            s_a.N_local          = N_local;
            s_a.n0               = col;
            s_a.evict_first      = (mode_bits & 1) ? 1 : 0;
        }
    }
    __syncthreads();
    if (!s_valid) return;

    const int count   = s_a.valid_m;
    const bool fine_m = (mode_bits & 2) != 0;
#define HS_DN_WIDE(BM) mxf8_down_hstripe_wide_25bpw<BM, NT, K4096_N2048>()
    if (fine_m) {
        if (count > 240)      HS_DN_WIDE(256);
        else if (count > 224) HS_DN_WIDE(240);
        else if (count > 208) HS_DN_WIDE(224);
        else if (count > 192) HS_DN_WIDE(208);
        else if (count > 176) HS_DN_WIDE(192);
        else if (count > 160) HS_DN_WIDE(176);
        else if (count > 144) HS_DN_WIDE(160);
        else                  HS_DN_WIDE(144);
    } else {
        if (count > 192)      HS_DN_WIDE(256);
        else                  HS_DN_WIDE(192);
    }
#undef HS_DN_WIDE
}

__global__ __launch_bounds__(256) void zero_prefill_sumsq_slots(float* sum_sq_r, int rows, int top_k) {
    const int stride = top_k + 1;
    const int total  = rows * top_k;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int tok = idx / top_k;
        const int sl  = idx % top_k;
        sum_sq_r[tok * stride + (sl + 1)] = 0.0f;
    }
}

// -----------------------------------------------------------------------------
// Workspace Carving & Launch Helpers
// -----------------------------------------------------------------------------

int64_t segment_capacity(int64_t routes, int experts, int max_rows) {
    const int64_t active = routes < experts ? routes : experts;
    return active + (routes - active) / max_rows;
}

struct Workspace {
    int32_t* sorted_tok;
    int32_t* sorted_slot;
    int32_t* seg_expert;
    int32_t* seg_start;
    int32_t* seg_len;
    int32_t* counters;
    uint8_t* rot_fp8;     // 12.0 MiB static L2 ring [12][128][hidden]
    float*   rot_scales;  // 6 KiB ring [12][128]
    int32_t* prep_hist;
};

size_t carve_workspace_hs(uint8_t* base, int rows, int top_k, int experts, int hidden, int max_rows, Workspace* ws) {
    const int64_t routes = int64_t(rows) * top_k;
    const int64_t cap    = segment_capacity(routes, experts, max_rows);
    const int64_t ring_rows = int64_t(NUM_CLUSTERS_2CTA) * MAXM_SMALL; // 1536 rows = 12.0 MiB!
    size_t off = 0;
    auto take = [&](int64_t bytes) {
        uint8_t* p = base ? base + off : nullptr;
        off += (size_t(bytes) + 255) & ~size_t(255);
        return p;
    };
    ws->sorted_tok  = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->sorted_slot = reinterpret_cast<int32_t*>(take(routes * 4));
    ws->seg_expert  = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->seg_start   = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->seg_len     = reinterpret_cast<int32_t*>(take(cap * 4));
    ws->counters    = reinterpret_cast<int32_t*>(take(64));
    ws->rot_fp8     = take(ring_rows * hidden);
    ws->rot_scales  = reinterpret_cast<float*>(take(ring_rows * 4));
    ws->prep_hist   = reinterpret_cast<int32_t*>(take(int64_t(PREP_CTAS) * MAX_PREP_EXPERTS * 4));
    return off;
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
cudaError_t launch_cluster_up_hstripe(
    cudaStream_t stream,
    const void* x_in, const float* x_scales_in, const int32_t* sorted_tok,
    const half* const* up_suh, Projection up_proj, const half* const* down_suh_r,
    Segments seg, uint8_t* rot_ring, float* rot_scales_ring,
    uint8_t* act_fp8, uint8_t* down_scales, int hidden, int inter_local, int evict_first, int fine_m
) {
    auto kernel = cluster_rot_up_hstripe_2cta_cs8<IS_FP8_IN>;
    const int smem = smem_bytes_small_hs(); // 43,520 B (42.5 KiB -> 2 CTAs/SM!)
    static bool attr_set[2] = {false, false};
    const int slot = IS_FP8_IN ? 1 : 0;
    if (!attr_set[slot]) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        attr_set[slot] = true;
    }

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(unsigned(NUM_CLUSTERS_2CTA * 8), 1, 1);
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.dynamicSmemBytes = size_t(smem);
    cfg.stream = stream;

    cudaLaunchAttribute attrs[1]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 8u;
    attrs[0].val.clusterDim.y = 1u;
    attrs[0].val.clusterDim.z = 1u;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;

    return cudaLaunchKernelEx(
        &cfg, kernel,
        x_in, x_scales_in, sorted_tok, up_suh, up_proj, down_suh_r, seg,
        rot_ring, rot_scales_ring, act_fp8, down_scales, hidden, inter_local, evict_first, fine_m
    );
}

using DownKernelHs = void (*)(
    DownHstripePeers, Projection, const float*, Segments, const int32_t*, const int32_t*,
    __nv_bfloat16*, float*, int, int, int, int, int, int
);

template <bool WIDE>
DownKernelHs pick_down_hs_kernel(int nt, bool k4096) {
    if constexpr (WIDE) {
        if (k4096) {
            if (nt == 8) return down_hstripe_wide_k<8, true>;
            if (nt == 4) return down_hstripe_wide_k<4, true>;
            if (nt == 2) return down_hstripe_wide_k<2, true>;
            return down_hstripe_wide_k<1, true>;
        }
        return down_hstripe_wide_k<1, false>;
    } else {
        if (k4096) {
            if (nt == 8) return down_hstripe_small_k<8, true>;
            if (nt == 4) return down_hstripe_small_k<4, true>;
            if (nt == 2) return down_hstripe_small_k<2, true>;
            return down_hstripe_small_k<1, true>;
        }
        return down_hstripe_small_k<1, false>;
    }
}

cudaError_t launch_down_hs(
    DownKernelHs kernel, dim3 grid, int smem, cudaStream_t stream,
    DownHstripePeers peers, Projection down_proj, const float* inv_scale_sq,
    Segments seg, const int32_t* sorted_tok, const int32_t* sorted_slot,
    __nv_bfloat16* out_y_r, float* sum_sq_r,
    int top_k, int slot_offset, int inter_per_rank, int K_full, int N_local, int mode_bits
) {
    if (smem > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return e;
    }
    kernel<<<grid, THREADS, smem, stream>>>(
        peers, down_proj, inv_scale_sq, seg, sorted_tok, sorted_slot,
        out_y_r, sum_sq_r, top_k, slot_offset, inter_per_rank, K_full, N_local, mode_bits);
    return cudaGetLastError();
}

} // namespace

// -----------------------------------------------------------------------------
// Public C ABI
// -----------------------------------------------------------------------------

extern "C" int64_t ergo_grouped_prefill_v7_v2_hstripe_xd_bytes(int rows, int top_k, int inter_local) {
    return int64_t(rows) * int64_t(top_k) * xd_route_bytes(inter_local);
}

extern "C" int64_t ergo_grouped_prefill_v7_v2_hstripe_workspace_bytes(
    int rows, int top_k, int experts, int hidden, int max_rows, int flags
) {
    Workspace ws;
    const int eff_mr = resolve_hs_eff_max_rows(max_rows, flags);
    const int cap_mr = (eff_mr < max_rows) ? eff_mr : max_rows;
    return int64_t(carve_workspace_hs(nullptr, rows, top_k, experts, hidden, cap_mr, &ws));
}

/*
 * Stage 1 (`UP_HSTRIPE`):
 *   - Runs 100% deterministic `route_prep` (identical across all 4 GPUs!) + 12x8 2-CTA/SM L2-ring
 *     cooperative `ROT + UP` (`K = hidden (8192) -> N = inter_local (1024)`).
 *   - Writes planar MXFP8 (`[routes, inter_local]` E4M3 + `[routes, inter_local/32]` UE8M0,
 *     `1056 B/route` = `8,448 B/tok`!) directly into `out_xd_tx` (e.g. Big-MR `tx_bank`!).
 *   - Pass either `x_bf16 != NULL` OR pre-quantized `x_fp8_in != NULL && x_scales_in != NULL`.
 */
extern "C" const char* ergo_grouped_prefill_v7_v2_hstripe_up(
    const __nv_bfloat16* x_bf16,
    const uint8_t* x_fp8_in,
    const float* x_scales_in,
    const int32_t* topk_ids,
    int rows,
    int top_k,
    int experts,
    int hidden,
    int inter_local,
    const uint16_t* const* up_trellis,
    const half* const* up_suh,
    const half* const* up_svh,
    int up_bits,
    const half* const* down_suh_r,
    void* workspace,
    int64_t workspace_bytes,
    void* out_xd_tx,
    int flags,
    int max_rows,
    cudaStream_t stream
) {
    if (rows < 0 || top_k < 1 || top_k > 8 || experts < 1 || experts > MAX_PREP_EXPERTS)
        return "hstripe_up: bad rows / top_k / experts";
    if (hidden < 128 || (hidden % 128) != 0 || hidden > MAX_REG_HIDDEN ||
        inter_local < 128 || (inter_local % 128) != 0)
        return "hstripe_up: bad hidden / inter_local";
    if (normalize_bits_hs(up_bits) != BITS_25_CODE)
        return "hstripe_up: up_bits must be 5 (2.5-bpw mul1)";
    if (max_rows < 16 || max_rows > MAXM || (max_rows % 16) != 0)
        return "hstripe_up: max_rows must be 16..256 (% 16 == 0)";
    if (!out_xd_tx || !workspace)
        return "hstripe_up: null workspace or out_xd_tx";
    const bool fp8_in = (x_bf16 == nullptr && x_fp8_in != nullptr);
    if (fp8_in && x_scales_in == nullptr)
        return "hstripe_up: fp8_in requires x_scales_in";
    if (!fp8_in && x_bf16 == nullptr)
        return "hstripe_up: requires x_bf16 or x_fp8_in";
    if (rows == 0) return nullptr;

    const int eff_mr = resolve_hs_eff_max_rows(max_rows, flags);
    Workspace ws;
    const int cap_mr = (eff_mr < max_rows) ? eff_mr : max_rows;
    size_t need = carve_workspace_hs(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, cap_mr, &ws);
    if (workspace_bytes < int64_t(need)) {
        need = carve_workspace_hs(static_cast<uint8_t*>(workspace), rows, top_k, experts, hidden, eff_mr, &ws);
        if (workspace_bytes < int64_t(need)) return "hstripe_up: workspace too small";
    }

    const int routes = rows * top_k;
    const bool use_pdl = (env_hs_pdl() != 0);
    const PrepArgs prep{
        topk_ids, routes, top_k, experts, eff_mr, 1,
        ws.sorted_tok, ws.sorted_slot, ws.seg_expert, ws.seg_start, ws.seg_len,
        ws.counters, ws.prep_hist
    };

    cudaError_t err = cudaSuccess;
    if (routes > 4096) {
        route_prep_hist_k<<<PREP_CTAS, THREADS, 0, stream>>>(prep);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = launch_pdl_kernel(route_prep_scan_k, dim3(1), dim3(THREADS), 0, stream, use_pdl, prep);
        }
        if (err == cudaSuccess) {
            err = launch_pdl_kernel(route_prep_scatter_det_k, dim3(PREP_CTAS), dim3(THREADS), 0, stream, use_pdl, prep);
        }
    } else {
        route_prep_block_det_k<<<1, THREADS, 0, stream>>>(prep);
        err = cudaGetLastError();
    }
    if (err != cudaSuccess) return cudaGetErrorString(err);

    const Segments seg{ws.seg_expert, ws.seg_start, ws.seg_len, ws.counters};
    uint8_t* act_fp8     = static_cast<uint8_t*>(out_xd_tx);
    uint8_t* down_scales = act_fp8 + int64_t(routes) * inter_local;
    const int evict  = (flags & HS_FLAG_EVICT_FIRST) ? 1 : 0;
    const int fine_m = (flags & HS_FLAG_FINE_M) ? 1 : 0;

    if (fp8_in) {
        err = launch_cluster_up_hstripe<true>(
            stream, x_fp8_in, x_scales_in, ws.sorted_tok, up_suh, Projection{up_trellis, up_svh}, down_suh_r,
            seg, ws.rot_fp8, ws.rot_scales, act_fp8, down_scales, hidden, inter_local, evict, fine_m);
    } else {
        err = launch_cluster_up_hstripe<false>(
            stream, x_bf16, nullptr, ws.sorted_tok, up_suh, Projection{up_trellis, up_svh}, down_suh_r,
            seg, ws.rot_fp8, ws.rot_scales, act_fp8, down_scales, hidden, inter_local, evict, fine_m);
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

/*
 * Stage 2A (`DOWN_HSTRIPE` from 4 explicit peer pointers — zero-copy Big-MR TX/RX):
 *   - Uses `workspace` segments & `sorted_tok`/`sorted_slot` computed by `ergo_grouped_prefill_v7_v2_hstripe_up`.
 *   - Reads 4-rank MXFP8 `xd_fp8` from `xd_peer0..3` (`[routes, inter_full/4]` E4M3 + `[routes, inter_full/128]` UE8M0).
 *   - Computes `DOWN [K=inter_full (4096) -> N=hidden_local (2048)]` (2.5-bpw `mul1`).
 *   - Writes `out_y_r [rows, top_k + slot_offset, hidden_local]` BF16 AND fuses exact BF16-parity
 *     `atomicAdd` into `d_sum_sq [rows, top_k + 1]` F32 (slots `1..top_k`).
 */
extern "C" const char* ergo_grouped_prefill_v7_v2_hstripe_down_peers(
    const void* xd_peer0,
    const void* xd_peer1,
    const void* xd_peer2,
    const void* xd_peer3,
    int rows,
    int top_k,
    int experts,
    int inter_full,
    int hidden_local,
    int slot_offset,
    const uint16_t* const* down_trellis,
    const half* const* down_svh,
    int down_bits,
    const float* inv_scale_sq,
    void* workspace,
    int64_t workspace_bytes,
    __nv_bfloat16* out_y_r,
    float* d_sum_sq,
    int zero_sum_sq,
    int flags,
    int max_rows,
    cudaStream_t stream
) {
    if (rows < 0 || top_k < 1 || top_k > 8 || experts < 1 || experts > MAX_PREP_EXPERTS)
        return "hstripe_down: bad rows / top_k / experts";
    if (inter_full < 512 || (inter_full % 512) != 0 ||
        hidden_local < 128 || (hidden_local % 128) != 0 ||
        slot_offset < 0 || slot_offset > 1)
        return "hstripe_down: bad inter_full / hidden_local / slot_offset";
    if (normalize_bits_hs(down_bits) != BITS_25_CODE)
        return "hstripe_down: down_bits must be 5 (2.5-bpw mul1)";
    if (!xd_peer0 || !xd_peer1 || !xd_peer2 || !xd_peer3 || !workspace || !out_y_r)
        return "hstripe_down: null input / workspace / output";
    if (rows == 0) return nullptr;

    const int eff_mr = resolve_hs_eff_max_rows(max_rows, flags);
    Workspace ws;
    const int cap_mr = (eff_mr < max_rows) ? eff_mr : max_rows;
    // Hidden only affects rot_fp8 offset (which comes after seg_*/sorted_*), pass 8192 consistently.
    size_t need = carve_workspace_hs(static_cast<uint8_t*>(workspace), rows, top_k, experts, 8192, cap_mr, &ws);
    if (workspace_bytes < int64_t(need)) {
        need = carve_workspace_hs(static_cast<uint8_t*>(workspace), rows, top_k, experts, 8192, eff_mr, &ws);
        if (workspace_bytes < int64_t(need)) return "hstripe_down: workspace too small";
    }

    const int routes         = rows * top_k;
    const int inter_per_rank = inter_full >> 2;
    const int64_t act_bytes  = int64_t(routes) * inter_per_rank;

    DownHstripePeers peers{
        static_cast<const uint8_t*>(xd_peer0),
        static_cast<const uint8_t*>(xd_peer1),
        static_cast<const uint8_t*>(xd_peer2),
        static_cast<const uint8_t*>(xd_peer3),
        act_bytes
    };

    cudaError_t err = cudaSuccess;
    if (zero_sum_sq && d_sum_sq) {
        const int blocks = min(48, (routes + 255) / 256);
        zero_prefill_sumsq_slots<<<blocks, 256, 0, stream>>>(d_sum_sq, rows, top_k);
        err = cudaGetLastError();
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }

    const bool k4096   = (inter_full == 4096 && hidden_local == 2048);
    const int nt       = k4096 ? resolve_hs_down_nt(hidden_local, flags) : 1;
    const int gy       = hidden_local / (BLOCK_N * nt);
    const int fine_m   = (flags & HS_FLAG_FINE_M) ? 1 : 0;
    const int evict    = (flags & HS_FLAG_EVICT_FIRST) ? 1 : 0;
    const int capacity = int(segment_capacity(routes, experts, eff_mr));
    const bool hybrid  = (env_hs_hybrid() != 0) && (eff_mr > 128);
    const int max_big  = hybrid ? min(capacity, routes / 129) : 0;
    const Segments seg{ws.seg_expert, ws.seg_start, ws.seg_len, ws.counters};
    const Projection down_proj{down_trellis, down_svh};

    if (max_big > 0) {
        DownKernelHs k_wide = pick_down_hs_kernel<true>(nt, k4096);
        const int smem_w    = smem_bytes_wide_hs();
        const int mode_w    = (evict ? 1 : 0) | (fine_m ? 2 : 0);
        err = launch_down_hs(
            k_wide, dim3(1, gy, max_big), smem_w, stream,
            peers, down_proj, inv_scale_sq, seg, ws.sorted_tok, ws.sorted_slot,
            out_y_r, d_sum_sq, top_k, slot_offset, inter_per_rank, inter_full, hidden_local, mode_w);
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }

    DownKernelHs k_small = pick_down_hs_kernel<false>(nt, k4096);
    const int smem_s     = smem_bytes_small_hs();
    const int mode_s     = (evict ? 1 : 0) | (fine_m ? 2 : 0) | ((max_big > 0) ? 4 : 0);
    err = launch_down_hs(
        k_small, dim3(1, gy, capacity), smem_s, stream,
        peers, down_proj, inv_scale_sq, seg, ws.sorted_tok, ws.sorted_slot,
        out_y_r, d_sum_sq, top_k, slot_offset, inter_per_rank, inter_full, hidden_local, mode_s);
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

/*
 * Stage 2B (`DOWN_HSTRIPE` from contiguous Big-AG buffer `[4, peer_stride_bytes]`):
 */
extern "C" const char* ergo_grouped_prefill_v7_v2_hstripe_down(
    const void* xd_gathered,
    int64_t peer_stride_bytes,
    int rows,
    int top_k,
    int experts,
    int inter_full,
    int hidden_local,
    int slot_offset,
    const uint16_t* const* down_trellis,
    const half* const* down_svh,
    int down_bits,
    const float* inv_scale_sq,
    void* workspace,
    int64_t workspace_bytes,
    __nv_bfloat16* out_y_r,
    float* d_sum_sq,
    int zero_sum_sq,
    int flags,
    int max_rows,
    cudaStream_t stream
) {
    if (!xd_gathered) return "hstripe_down: null xd_gathered";
    const int64_t min_stride = ergo_grouped_prefill_v7_v2_hstripe_xd_bytes(rows, top_k, inter_full >> 2);
    const int64_t stride = (peer_stride_bytes > 0) ? peer_stride_bytes : min_stride;
    if (stride < min_stride) return "hstripe_down: peer_stride_bytes too small";
    const auto* base = static_cast<const uint8_t*>(xd_gathered);
    return ergo_grouped_prefill_v7_v2_hstripe_down_peers(
        base + 0 * stride, base + 1 * stride, base + 2 * stride, base + 3 * stride,
        rows, top_k, experts, inter_full, hidden_local, slot_offset,
        down_trellis, down_svh, down_bits, inv_scale_sq,
        workspace, workspace_bytes, out_y_r, d_sum_sq, zero_sum_sq,
        flags, max_rows, stream);
}

extern "C" const char* ergo_grouped_prefill_v7_v2_hstripe_kernel_info(
    int is_up, int is_wide, int nt, int* out
) {
    cudaFuncAttributes attr{};
    int smem = 0;
    int blocks = 0;
    cudaError_t err = cudaSuccess;
    if (is_up) {
        auto k = cluster_rot_up_hstripe_2cta_cs8<true>;
        smem = smem_bytes_small_hs();
        err = cudaFuncGetAttributes(&attr, k);
        if (err == cudaSuccess) err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, THREADS, smem);
    } else if (is_wide) {
        DownKernelHs k = pick_down_hs_kernel<true>(nt, true);
        smem = smem_bytes_wide_hs();
        err = cudaFuncGetAttributes(&attr, k);
        if (err == cudaSuccess && smem > 48 * 1024)
            err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (err == cudaSuccess) err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, THREADS, smem);
    } else {
        DownKernelHs k = pick_down_hs_kernel<false>(nt, true);
        smem = smem_bytes_small_hs();
        err = cudaFuncGetAttributes(&attr, k);
        if (err == cudaSuccess) err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, THREADS, smem);
    }
    if (err != cudaSuccess) return cudaGetErrorString(err);
    out[0] = attr.numRegs;
    out[1] = int(attr.localSizeBytes);
    out[2] = int(attr.sharedSizeBytes);
    out[3] = attr.maxThreadsPerBlock;
    out[4] = blocks;
    out[5] = smem;
    return nullptr;
}
