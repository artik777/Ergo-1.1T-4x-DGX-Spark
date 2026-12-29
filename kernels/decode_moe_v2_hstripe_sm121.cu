// SM121 (Blackwell GB10, sm_121a) Horizontal-Striped (`hstripe`) Split UP + DOWN 2.5-bpw EXL3-v2 (`mul1`)
// MoE Decode Kernels for Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw (TP4 hstripe: hidden=8192, inter_full=4096,
// inter_local=1024/rank, hidden_local=2048/rank, 256 experts, top_k=8).
//
// 100% self-contained (zero external exl3_ext / util.h dependencies), 100% CUDA-Graph capture &
// replay safe, STACK:0 LOCAL:0, <= 64 regs/thread, 4 CTAs/SM (16 KiB dynamic SMEM/CTA).
//
// Two-Stage `hstripe` Decode Pipeline:
//   - Stage 1 (`ergo_decode_moe_v2_hstripe_up_sm121`):
//       1) 1-CTA `build_decode_worklist_only` (zero `d_moe_rot`!).
//       2) `UP` [K=8192 -> N=1024/rank] (2.5-bpw `mul1`, on-the-fly software-pipelined
//          `Had128(x * up_suh)`, 4-stage B / 1-stage 128-col A = 14,336 B SMEM -> 4 CTAs/SM;
//          optional Split-K=3 at M=1 for 192 CTAs = exact 4 CTAs/SM across all 48 SMs).
//       3) Epilogue: `Had128 -> ReLU^2 * up_svh * down_suh_r -> Had128` (1024 = 8 x 128)
//          -> writes `xd_r [M, top_k, 1024]` FP16 (16 KiB/tok) directly into the next RDMA UMA TX slot
//          (`uma_tx_dev + ((ld_acquire_gpu(d_gpu_sync+1)+1)&1)*tx_slot_stride + tx_byte_offset`,
//          with `tx_byte_offset = M * 2048 * 2` right after `xs_r [M, 2048]` BF16) or direct `out_xd`
//          when `uma_tx_dev == NULL`.
//
//   - Stage 2 (`ergo_decode_moe_v2_hstripe_down_sm121`):
//       1) Reads AllGathered 4-rank `xd [4, M, top_k, 1024]` FP16 directly from `uma_tx_dev` (self rank)
//          and `uma_rx_dev` (3 remote peers) using completed AG1 slot `ld_acquire_gpu(d_gpu_sync+1)&1`
//          — ZERO extra gather copy! (Or reads contiguous `[M, top_k, 4096]` FP16 when `uma_rx_dev == NULL`).
//       2) `DOWN` [K=4096 -> N=2048/rank] (2.5-bpw `mul1`, `exp_dn.trellis [256, 256, 128, 40]`,
//          `exp_dn.svh [256, 2048]`, `inv_scale_sq [256]`), auto-selecting `tile_n=128 (pipe_k=64, 3 stages)`
//          at small M (M<=2) and `tile_n=256 (pipe_k=32, 4 stages)` at M>=3 (both 4 CTAs/SM, <= 64 regs).
//       3) Epilogue: `Had128 -> down_svh * inv_scale_sq` -> stores `y_r [M, top_k, 2048]` BF16/FP16/FP32
//          (L2-hot <= 512 KiB at M=16) AND fuses warp-reduced `atomicAdd` of local `sum_sq_r [M, top_k+1]`
//          F32 (slots `1..top_k`, computed on the stored BF16-rounded values for bit-exact RMSNorm parity!).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int max_rows = 64;
constexpr int max_top_k = 8;
constexpr int max_routes = max_rows * max_top_k;
constexpr int block_n = 128;
constexpr int wide_block_n = 2 * block_n;
constexpr int mma_rows = 16;
constexpr int warps = block_n / 16; // 8
constexpr int threads = warps * 32; // 256
constexpr float had_scale = 0.08838834764831845f; // 1 / sqrt(128)

// EXL3-v2 2.5-bpw (`KA = 2, cb = 2`, `bits_x2 = 5`):
// 256 weights/tile * 2.5 bits = 640 bits = 80 bytes = 40 uint16 = 20 uint32 = 5 int4 vectors.
constexpr int tile_words_25 = 40;
constexpr int tile_int4s_25 = tile_words_25 / 8; // 5

// Deterministic Split-K scratch in .bss (zero cudaMalloc -> 100% CUDA-Graph safe).
constexpr int splitk_max_splits = 3;
constexpr int splitk_max_slots = 64;
constexpr int splitk_max_inter = 1024;
constexpr int splitk_max_ntiles = splitk_max_inter / block_n;

alignas(16) __device__ float g_hs_splitk_partials[splitk_max_splits][splitk_max_slots][splitk_max_inter];
__device__ unsigned int g_hs_splitk_done[splitk_max_slots * splitk_max_ntiles];

// Invalid-route & persistent work-stealing counters in .bss (~524 B), reset in build_hstripe_worklist_only.
__device__ unsigned int g_hs_invalid_count;
__device__ uint16_t g_hs_invalid_routes[max_routes];
__device__ unsigned int g_hs_next_up;
__device__ unsigned int g_hs_next_down;

// -----------------------------------------------------------------------------
// Runtime environment toggles (cached once per process)
// -----------------------------------------------------------------------------

inline int hstripe_persistent_ctas() {
    static int ctas = 0;
    if (ctas <= 0) {
        const char* env = std::getenv("ERGO_HSTRIPE_PERSISTENT_CTAS");
        if (env && env[0] != '\0') ctas = std::atoi(env);
        if (ctas <= 0) {
            int dev = 0, sms = 48;
            if (cudaGetDevice(&dev) == cudaSuccess) {
                int attr = 0;
                if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) {
                    sms = attr;
                }
            }
            ctas = sms * 4; // 192 CTAs = 4 CTAs/SM on 48-SM GB10
        }
    }
    return ctas;
}

inline int hstripe_up_splitk_mode() {
    static int mode = -1;
    if (mode < 0) {
        const char* env = std::getenv("ERGO_HSTRIPE_UP_SPLITK");
        // 0=off, 1=rows==1 (SK=3, default), 2=rows<=2 (SK=3 at M=1, SK=2 at M=2)
        mode = (env && env[0] != '\0') ? std::atoi(env) : 1;
    }
    return mode;
}

inline int hstripe_down_tile_mode() {
    static int mode = -1;
    if (mode < 0) {
        const char* env = std::getenv("ERGO_HSTRIPE_DOWN_TILE");
        // 0=auto (128 with 4-stage B + 2-stage L1/L2 A — fastest across M=1..16!), 128=force 128, 256=force 256
        mode = (env && env[0] != '\0') ? std::atoi(env) : 0;
    }
    return mode;
}

// -----------------------------------------------------------------------------
// Self-contained vector types, PTX, MMA, Hadamard, and 2.5-bpw `mul1` decoder
// -----------------------------------------------------------------------------

struct alignas(8) half4 {
    half2 x;
    half2 y;
};
static_assert(sizeof(half4) == 8 && alignof(half4) == 8);

struct alignas(8) bfloat164 {
    __nv_bfloat162 x;
    __nv_bfloat162 y;
};
static_assert(sizeof(bfloat164) == 8 && alignof(bfloat164) == 8);

template <typename T, int N>
struct Vec {
    T elems[N];
    __device__ __forceinline__ T& operator[](int i) { return elems[i]; }
    __device__ __forceinline__ const T& operator[](int i) const { return elems[i]; }
};

using FragA = Vec<half2, 4>;
using FragB = Vec<half2, 2>;
using FragC = Vec<float, 4>;

__device__ __forceinline__ void cp_async_ca(int4* dst, const int4* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
}

__device__ __forceinline__ void copy_streaming_weight(int4* dst, const int4* src) {
    // Use L2::256B instead of L2::cache_hint on sm_121a to avoid odd-UR descriptor hazards.
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_fence() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(FragA& frag_a, const void* smem_ptr) {
    uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ptx_mma_m16n8k16(const FragA& frag_a, const FragB& frag_b, FragC& frag_c) {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(&frag_a);
    const uint32_t* b = reinterpret_cast<const uint32_t*>(&frag_b);
    float* c = reinterpret_cast<float*>(&frag_c);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void st_global_cg_f4(float* ptr, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ float4 ld_global_cg_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_global_cg_u32(unsigned int* ptr, unsigned int v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned int ld_acquire_gpu_u32(const unsigned int* ptr) {
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ unsigned int ld_relaxed_gpu_u32(const unsigned int* ptr) {
    unsigned int v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

template <int pos>
__device__ __forceinline__ uint32_t bfe16_imm(uint32_t x) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(r) : "r"(x), "n"(pos));
    return r;
}

// Bit-exact exllamav3 `mul1` (cb = 2) 2-weight decoder using native SM121 `dp4a.u32.u32` + `__hfma2`.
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

__device__ __forceinline__ void dq8_25bpw_mul1(
    const uint32_t* __restrict__ ptr, uint32_t pk, FragB& frag0, FragB& frag1) {
    const uint32_t i0 = pk & 31u;
    const uint32_t i1 = (pk >> 5) & 31u;
    const uint32_t i2 = (pk >> 10) & 31u;
    const uint32_t s0 = (pk >> 15) & 31u;
    const uint32_t s1 = (pk >> 20) & 31u;
    const uint32_t u0 = ptr[i0];
    const uint32_t u1 = ptr[i1];
    const uint32_t u2 = ptr[i2];
    const uint32_t b0 = (pk & (1u << 25)) ? u0 : u1;
    const uint32_t a1 = (pk & (1u << 26)) ? u0 : u1;
    const uint32_t t0 = __funnelshift_r(b0, u0, s0);
    const uint32_t t1 = __funnelshift_r(u2, a1, s1);
    const uint32_t w3 = t0 & 0xffffu;
    const uint32_t w2 = bfe16_imm<3>(t0);
    const uint32_t w1 = bfe16_imm<5>(t0);
    const uint32_t w0 = bfe16_imm<8>(t0);
    const uint32_t w7 = t1 & 0xffffu;
    const uint32_t w6 = bfe16_imm<3>(t1);
    const uint32_t w5 = bfe16_imm<5>(t1);
    const uint32_t w4 = bfe16_imm<8>(t1);
    frag0[0] = decode_mul1_pair(w0, w1);
    frag0[1] = decode_mul1_pair(w2, w3);
    frag1[0] = decode_mul1_pair(w4, w5);
    frag1[1] = decode_mul1_pair(w6, w7);
}

// -----------------------------------------------------------------------------
// Batch / Worklist / I/O / Hadamard helpers
// -----------------------------------------------------------------------------

enum ScalarType { FP16 = 0, BF16 = 1, FP32 = 2 };

struct Worklist {
    int active;
    int item_expert[max_routes];
    uint8_t item_count[max_routes];
    uint16_t item_offset[max_routes];
    uint8_t route_tokens[max_routes];
    uint8_t route_slots[max_routes];
    uint8_t route_slot_masks[max_routes];

    __device__ __forceinline__ int flat_route(int route, int top_k) const {
        return route_tokens[route] * top_k + route_slots[route];
    }
};
static_assert(max_routes <= (1 << 16) && max_top_k <= 8 && max_rows <= 64);
static_assert(sizeof(Worklist) % sizeof(int) == 0);

struct UpTxTarget {
    half* direct_out;            // Used when uma_tx_dev == nullptr
    uint8_t* uma_tx_dev;         // Direct RDMA UMA TX buffer base (or nullptr)
    const uint32_t* d_gpu_sync;  // [1] = gpu_dev_seq (next slot = (cur + 1) & 1)
    size_t tx_slot_stride;
    size_t tx_byte_offset;       // e.g. M * 2048 * 2 right after xs_r [M, 2048] BF16
};

struct DownRxSource {
    const half* contig_xd;       // Used when uma_rx_dev == nullptr: [M, top_k, K] FP16
    const uint8_t* uma_tx_dev;   // Self rank UMA TX base (or nullptr if self is also in uma_rx_dev)
    const uint8_t* uma_rx_dev;   // 4-rank UMA RX base (or nullptr for contiguous mode)
    const uint32_t* d_gpu_sync;  // [1] = gpu_dev_seq (completed AG1 slot = cur & 1)
    size_t tx_slot_stride;
    size_t rx_slot_stride;
    size_t xd_byte_offset;       // Byte offset of xd_r inside each rank's AG1 shard (e.g. M * 2048 * 2)
    int rank;                    // 0..3
};

template <bool direct_tx>
__device__ __forceinline__ uint32_t resolve_up_tx_slot(
    UpTxTarget tgt, unsigned int* s_ctl, int tid) {
    if constexpr (!direct_tx) {
        return 0u;
    } else {
        if (tid == 0) {
            const uint32_t cur = tgt.d_gpu_sync ? ld_acquire_gpu_u32(tgt.d_gpu_sync + 1) : 1u;
            s_ctl[0] = (cur + 1u) & 1u;
        }
        __syncthreads();
        const uint32_t slot = s_ctl[0];
        __syncthreads();
        return slot;
    }
}

template <bool direct_tx>
__device__ __forceinline__ half* materialize_up_out_ptr(UpTxTarget tgt, uint32_t tx_slot) {
    if constexpr (!direct_tx) {
        return tgt.direct_out;
    } else {
        asm("" : "+r"(tx_slot));
        return reinterpret_cast<half*>(
            tgt.uma_tx_dev + static_cast<size_t>(tx_slot) * tgt.tx_slot_stride + tgt.tx_byte_offset);
    }
}

__device__ __forceinline__ uint32_t bf162_to_u32(__nv_bfloat162 v) {
    uint32_t r;
    memcpy(&r, &v, sizeof(r));
    return r;
}

__device__ __forceinline__ uint32_t half2_to_u32(half2 v) {
    uint32_t r;
    memcpy(&r, &v, sizeof(r));
    return r;
}

__device__ __forceinline__ half4 load_half4_v2(const half* ptr) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr));
    half4 r;
    memcpy(&r.x, &u.x, sizeof(half2));
    memcpy(&r.y, &u.y, sizeof(half2));
    return r;
}

__device__ __forceinline__ void store_half4_v2(half* ptr, float4 v) {
    const uint2 u = make_uint2(
        half2_to_u32(__floats2half2_rn(v.x, v.y)),
        half2_to_u32(__floats2half2_rn(v.z, v.w)));
    *reinterpret_cast<uint2*>(ptr) = u;
}

__device__ __forceinline__ float4 to_float4(half4 v) {
    return {__low2float(v.x), __high2float(v.x), __low2float(v.y), __high2float(v.y)};
}

__device__ __forceinline__ half2 bf16_pair_to_half2(unsigned bits) {
    const __nv_bfloat162_raw raw{uint16_t(bits), uint16_t(bits >> 16)};
    const float2 v = __bfloat1622float2(__nv_bfloat162(raw));
    return __floats2half2_rn(v.x, v.y);
}

__device__ __forceinline__ half4 load_input_ldg(const void* input, ScalarType type, int64_t idx) {
    if (type == BF16) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(input) + idx / 4);
        return {bf16_pair_to_half2(u.x), bf16_pair_to_half2(u.y)};
    }
    if (type == FP16) {
        return load_half4_v2(static_cast<const half*>(input) + idx);
    }
    const float4 v = __ldg(reinterpret_cast<const float4*>(input) + idx / 4);
    return {__floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w)};
}

template <bool bf16_in>
__device__ __forceinline__ half4 load_input_fast(const void* input, ScalarType type, int64_t idx) {
    if constexpr (bf16_in) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(input) + idx / 4);
        return {bf16_pair_to_half2(u.x), bf16_pair_to_half2(u.y)};
    } else {
        return load_input_ldg(input, type, idx);
    }
}

__device__ __forceinline__ float store_output_and_sq(void* output, ScalarType type, int64_t idx, float4 v) {
    if (type == BF16) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        reinterpret_cast<uint2*>(output)[idx / 4] = make_uint2(bf162_to_u32(b0), bf162_to_u32(b1));
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        return fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
    }
    if (type == FP16) {
        const half2 h0 = __floats2half2_rn(v.x, v.y);
        const half2 h1 = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<uint2*>(output)[idx / 4] = make_uint2(half2_to_u32(h0), half2_to_u32(h1));
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
    }
    reinterpret_cast<float4*>(output)[idx / 4] = v;
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

__device__ __forceinline__ void store_zero_output(void* output, ScalarType type, int64_t idx) {
    if (type == FP32) {
        reinterpret_cast<float4*>(output)[idx / 4] = {0.0f, 0.0f, 0.0f, 0.0f};
    } else {
        reinterpret_cast<uint2*>(output)[idx / 4] = make_uint2(0u, 0u);
    }
}

__device__ __forceinline__ float4 had4(float4 v) {
    const float s0 = v.x + v.y, d0 = v.x - v.y, s1 = v.z + v.w, d1 = v.z - v.w;
    return {s0 + s1, d0 + d1, s0 - s1, d0 - d1};
}

__device__ __forceinline__ float4 had128(float4 v, int lane) {
    v = had4(v);
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float px = __shfl_xor_sync(0xffffffffu, v.x, i);
        const float py = __shfl_xor_sync(0xffffffffu, v.y, i);
        const float pz = __shfl_xor_sync(0xffffffffu, v.z, i);
        const float pw = __shfl_xor_sync(0xffffffffu, v.w, i);
        const uint32_t sgn = (lane & i) ? 0x80000000u : 0u;
        v.x = __uint_as_float(__float_as_uint(v.x) ^ sgn) + px;
        v.y = __uint_as_float(__float_as_uint(v.y) ^ sgn) + py;
        v.z = __uint_as_float(__float_as_uint(v.z) ^ sgn) + pz;
        v.w = __uint_as_float(__float_as_uint(v.w) ^ sgn) + pw;
    }
    return {v.x * had_scale, v.y * had_scale, v.z * had_scale, v.w * had_scale};
}

template <int tile_n>
__device__ __forceinline__ float4 had_projected(const int4* shared, int row, int lane, int stripe = 0) {
    const int col = (4 * lane) ^ ((row & 3) * 8);
    return had128(reinterpret_cast<const float4*>(shared)[(row * tile_n + stripe * block_n + col) / 4], lane);
}

__device__ __forceinline__ float relu2_scaled(float v, float up, float down) {
    const float pos = fmaxf(v * up, 0.0f);
    return (pos * pos) * down;
}

template <int pipe_k>
__device__ __forceinline__ int swizzle_a_col(int row, int col) {
    if constexpr (pipe_k == 64) return col ^ (row & 7);
    return col ^ ((row >> 1) & 3);
}

__device__ __forceinline__ unsigned token_slot_mask(const int* ids, int top_k, int expert) {
    unsigned mask = 0;
    for (int slot = 0; slot < top_k; ++slot) mask |= unsigned(ids[slot] == expert) << slot;
    return mask;
}

template <int tile_n, int pipe_k, int pipe_stages>
constexpr int proj_smem_bytes_25bpw() {
    constexpr int a_bytes = mma_rows * pipe_k * int(sizeof(half));
    constexpr int b_bytes = (pipe_k / 16) * (tile_n / 16) * tile_words_25 * int(sizeof(uint16_t));
    constexpr int pipe_bytes = pipe_stages * (a_bytes + b_bytes);
    constexpr int out_bytes = mma_rows * tile_n * int(sizeof(float));
    return pipe_bytes > out_bytes ? pipe_bytes : out_bytes;
}

// -----------------------------------------------------------------------------
// Stage 1A: 1-CTA Worklist Builder ONLY (zero d_moe_rot!, M = 1..64)
// -----------------------------------------------------------------------------

template <typename Id, int routing_threads>
__global__ __launch_bounds__(routing_threads) void build_hstripe_worklist_only(
    const Id* ids, int rows, int top_k, int experts, Worklist* worklist) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int slots = rows * top_k;

    __shared__ int local_ids[routing_threads];
    __shared__ unsigned totals_per_warp[routing_threads / 32];
    __shared__ unsigned int s_inv_cnt;

    if (tid == 0) {
        st_global_cg_u32(&g_hs_invalid_count, 0u);
        st_global_cg_u32(&g_hs_next_up, 0u);
        st_global_cg_u32(&g_hs_next_down, 0u);
        s_inv_cnt = 0u;
    }

    const bool one_warp = slots <= 32;
    if (one_warp && warp != 0) return;

    const Id id = tid < slots ? ids[tid] : -1;
    const int expert = (id >= 0 && id < experts) ? int(id) : -1;
    if (!one_warp) {
        local_ids[tid] = expert;
        __syncthreads();
        if (tid < slots && expert < 0) {
            const unsigned int pos = atomicAdd(&s_inv_cnt, 1u);
            g_hs_invalid_routes[pos] = static_cast<uint16_t>(tid);
        }
    } else {
        const unsigned inv_mask = __ballot_sync(0xffffffffu, tid < slots && expert < 0);
        if (inv_mask != 0u && lane == 0) {
            unsigned m = inv_mask;
            unsigned cnt = 0u;
            while (m) {
                const int r = __ffs(m) - 1;
                m &= m - 1u;
                g_hs_invalid_routes[cnt++] = static_cast<uint16_t>(r);
            }
            st_global_cg_u32(&g_hs_invalid_count, cnt);
        }
    }

    const unsigned peers = __match_any_sync(0xffffffffu, expert);
    bool leader = expert >= 0 && lane == __ffs(peers) - 1;
    for (int i = 0; leader && i < warp * 32; ++i) {
        leader = local_ids[i] != expert;
    }
    const unsigned slot_bits = (1u << top_k) - 1;
    uint64_t tokens = 0;
    if (leader && one_warp) {
        for (unsigned routes = peers; routes;) {
            const int token = (__ffs(routes) - 1) / top_k;
            tokens |= uint64_t{1} << token;
            routes &= ~(slot_bits << (token * top_k));
        }
    } else if (leader) {
        for (int token = tid / top_k; token < rows; ++token) {
            const unsigned mask = token_slot_mask(local_ids + token * top_k, top_k, expert);
            tokens |= uint64_t(mask != 0) << token;
        }
    }

    constexpr unsigned route_count_radix = 2 * max_routes;
    const int count = __popcll(tokens);
    const unsigned lengths = ((count + mma_rows - 1) / mma_rows) * route_count_radix + count;
    unsigned end = lengths;
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const unsigned prior = __shfl_up_sync(0xffffffffu, end, delta);
        if (lane >= delta) end += prior;
    }
    if (one_warp) {
        if (lane == 31) worklist->active = end / route_count_radix;
    } else {
        if (lane == 31) totals_per_warp[warp] = end;
        __syncthreads();
        if (tid == 0 && s_inv_cnt != 0u) {
            st_global_cg_u32(&g_hs_invalid_count, s_inv_cnt);
        }
        for (int i = 0; i < warp; ++i) end += totals_per_warp[i];
        if (tid == routing_threads - 1) worklist->active = end / route_count_radix;
    }
    if (!leader) return;

    const unsigned begin = end - lengths;
    int item = begin / route_count_radix;
    int route = begin % route_count_radix;
    for (int row = 0; row < count; ++row, ++route) {
        if (row % mma_rows == 0) {
            worklist->item_expert[item] = expert;
            worklist->item_count[item] = min(mma_rows, count - row);
            worklist->item_offset[item] = route;
            ++item;
        }
        const int token = __ffsll(tokens) - 1;
        tokens &= tokens - 1;
        const int token_start = token * top_k;
        const unsigned mask = one_warp ? (peers >> token_start) & slot_bits
            : token_slot_mask(local_ids + token_start, top_k, expert);
        worklist->route_tokens[route] = token;
        worklist->route_slots[route] = __ffs(mask) - 1;
        worklist->route_slot_masks[route] = mask;
    }
}

// -----------------------------------------------------------------------------
// Stage 1B: On-the-Fly Had128(x * up_suh) UP Projection (K=8192 -> N=1024/rank)
//   - 1-stage 128-col A (4,096 B) + 4-stage 64-col B (10,240 B) = 14,336 B <= 16 KiB
//   - 4 CTAs/SM, <= 64 regs/thread, STACK:0 LOCAL:0, supports optional Split-K!
// -----------------------------------------------------------------------------

template <bool bf16_in>
__device__ __forceinline__ void project_up_tile_25bpw_onthefly(
    const void* raw_input, ScalarType input_type, const half* suh_ptr,
    const uint16_t* weight, const Worklist* worklist,
    int count, int offset, int k, int n, int n0, int4* shared,
    int sk_idx = 0, int sk_total = 1) {
    constexpr int tile_n = block_n; // 128
    constexpr int pipe_k = 64;
    constexpr int a_cols = pipe_k / 8;              // 8 int4s per 64-col half
    constexpr int a_half_vecs = mma_rows * a_cols;  // 128 int4s = 2,048 B
    constexpr int a_block_vecs = 2 * a_half_vecs;   // 256 int4s = 4,096 B
    constexpr int n_tiles = tile_n / 16;            // 8
    constexpr int b_vectors_per_k_tile = n_tiles * tile_int4s_25;   // 40
    constexpr int b_vectors = (pipe_k / 16) * b_vectors_per_k_tile; // 160 int4s = 2,560 B
    constexpr int b_stages = 4;
    static_assert((a_block_vecs + b_stages * b_vectors) * int(sizeof(int4)) <= 16384);

    int tid = threadIdx.x;
    asm("" : "+r"(tid));
    const int lane = tid & 31;
    const int warp = tid / 32;
    int4* const shared_b = shared + a_block_vecs;

    const int b_k_stride = (n / 16) * tile_int4s_25;
    const int b_thread_offset = (tid / b_vectors_per_k_tile) * b_k_stride + (tid % b_vectors_per_k_tile);
    const auto* b_src_thr = reinterpret_cast<const int4*>(weight) + (n0 / 16) * tile_int4s_25 + b_thread_offset;
    const int b_step_stride = (pipe_k / 16) * b_k_stride;
    const int num_blocks128 = k / 128;
    const int b_begin = (sk_total == 1) ? 0 : (num_blocks128 * sk_idx) / sk_total;
    const int b_end   = (sk_total == 1) ? num_blocks128 : (num_blocks128 * (sk_idx + 1)) / sk_total;
    const int step_begin = b_begin * 2;
    const int step_end   = b_end * 2;

    auto issue_b = [&](int step, int b_stage) {
        if (step < step_end && tid < b_vectors) {
            int4* dst = shared_b + b_stage * b_vectors + tid;
            const int4* src = b_src_thr + step * b_step_stride;
            copy_streaming_weight(dst, src);
        }
        cp_async_fence();
    };

    // Issue first THREE B stages immediately (4-stage pipeline -> 3 stages in flight!).
    issue_b(step_begin + 0, 0);
    issue_b(step_begin + 1, 1);
    issue_b(step_begin + 2, 2);

    // Zero padding rows [count..15] in 128-col A buffer once in prologue.
    {
        const int z_row = tid >> 4;
        if (z_row >= count) {
            const int z_vec = tid & 15;
            const int off = (z_vec >> 3) * a_half_vecs + z_row * a_cols + (z_vec & 7);
            shared[off] = {};
        }
    }

    // Prologue: compute Had128 for block b_begin into shared[0..255] while B[0..2] stream from DRAM.
    if (b_begin < b_end && warp < count) {
        const int k_col = b_begin * 128 + 4 * lane;
        const half4 scale = load_half4_v2(suh_ptr + k_col);
        int4* const half64 = shared + (lane >> 4) * a_half_vecs;
        const int c_sw_w = ((lane >> 1) & 7) ^ (warp & 7);
        const int sub_lane = lane & 1;
        #pragma unroll 1
        for (int r = warp; r < count; r += warps) {
            const int tok = int(worklist->route_tokens[offset + r]);
            const half4 x = load_input_fast<bf16_in>(raw_input, input_type, int64_t(tok) * k + k_col);
            const float4 v = had128(to_float4({__hmul2(x.x, scale.x), __hmul2(x.y, scale.y)}), lane);
            reinterpret_cast<uint2*>(half64 + r * a_cols + c_sw_w)[sub_lane] = make_uint2(
                half2_to_u32(__floats2half2_rn(v.x, v.y)),
                half2_to_u32(__floats2half2_rn(v.z, v.w)));
        }
    }

    const uint32_t dq_pk = make_dq25_lane_pack(lane);
    FragC acc0 = {};
    FragC acc1 = {};
    const int ld_row = lane & 15;
    const int ld_col = lane >> 4;

    for (int b = b_begin; b < b_end; ++b) {
        const int rel_step0 = (b - b_begin) * 2;
        const int step0 = b * 2;
        const int s0 = rel_step0 & 3;
        const int s1 = (rel_step0 + 1) & 3;
        const int s3 = (rel_step0 + 3) & 3;
        const int s4 = (rel_step0 + 4) & 3;

        // Half 0: K-step = 2*b
        cp_async_wait<2>();
        __syncthreads();
        issue_b(step0 + 3, s3);

        {
            const int4* a_stage = shared;
            const auto* b_stage = reinterpret_cast<const uint16_t*>(shared_b + s0 * b_vectors);
            #pragma unroll
            for (int sub_k = 0; sub_k < 4; ++sub_k) {
                FragA a;
                const int a_sw = swizzle_a_col<pipe_k>(ld_row, ld_col + sub_k * 2);
                ldsm4(a, a_stage + ld_row * a_cols + a_sw);
                FragB b0, b1;
                const int packed_tile = sub_k * n_tiles + warp;
                const auto* packed = reinterpret_cast<const uint32_t*>(b_stage + packed_tile * tile_words_25);
                dq8_25bpw_mul1(packed, dq_pk, b0, b1);
                ptx_mma_m16n8k16(a, b0, acc0);
                ptx_mma_m16n8k16(a, b1, acc1);
            }
        }

        // Half 1: K-step = 2*b + 1 (software-pipeline L2 loads for b+1 before MMAs!)
        cp_async_wait<2>();
        __syncthreads();
        issue_b(step0 + 4, s4);

        uint2 next_s_u2{};
        uint2 next_x_u2{};
        if ((b + 1 < b_end) && (warp < count)) {
            const int next_k_col = (b + 1) * 128 + 4 * lane;
            const int tok0 = int(worklist->route_tokens[offset + warp]);
            next_s_u2 = __ldg(reinterpret_cast<const uint2*>(suh_ptr + next_k_col));
            if constexpr (bf16_in) {
                next_x_u2 = __ldg(reinterpret_cast<const uint2*>(raw_input) + (int64_t(tok0) * k + next_k_col) / 4);
            }
        }

        {
            const int4* a_stage = shared + a_half_vecs;
            const auto* b_stage = reinterpret_cast<const uint16_t*>(shared_b + s1 * b_vectors);
            #pragma unroll
            for (int sub_k = 0; sub_k < 4; ++sub_k) {
                FragA a;
                const int a_sw = swizzle_a_col<pipe_k>(ld_row, ld_col + sub_k * 2);
                ldsm4(a, a_stage + ld_row * a_cols + a_sw);
                FragB b0, b1;
                const int packed_tile = sub_k * n_tiles + warp;
                const auto* packed = reinterpret_cast<const uint32_t*>(b_stage + packed_tile * tile_words_25);
                dq8_25bpw_mul1(packed, dq_pk, b0, b1);
                ptx_mma_m16n8k16(a, b0, acc0);
                ptx_mma_m16n8k16(a, b1, acc1);
            }
        }

        if (b + 1 < b_end) {
            uint2 u_out0{};
            uint2 u_out1{};
            if (warp < count) {
                half4 scale;
                memcpy(&scale.x, &next_s_u2.x, sizeof(half2));
                memcpy(&scale.y, &next_s_u2.y, sizeof(half2));
                const int next_k_col = (b + 1) * 128 + 4 * lane;
                half4 x0;
                if constexpr (bf16_in) {
                    x0 = {bf16_pair_to_half2(next_x_u2.x), bf16_pair_to_half2(next_x_u2.y)};
                } else {
                    const int tok0 = int(worklist->route_tokens[offset + warp]);
                    x0 = load_input_ldg(raw_input, input_type, int64_t(tok0) * k + next_k_col);
                }
                const float4 v = had128(to_float4({__hmul2(x0.x, scale.x), __hmul2(x0.y, scale.y)}), lane);
                u_out0 = make_uint2(
                    half2_to_u32(__floats2half2_rn(v.x, v.y)),
                    half2_to_u32(__floats2half2_rn(v.z, v.w)));
                if (warp + warps < count) {
                    const int r1 = warp + warps;
                    const int tok1 = int(worklist->route_tokens[offset + r1]);
                    const half4 x1 = load_input_fast<bf16_in>(raw_input, input_type, int64_t(tok1) * k + next_k_col);
                    const float4 v1 = had128(to_float4({__hmul2(x1.x, scale.x), __hmul2(x1.y, scale.y)}), lane);
                    u_out1 = make_uint2(
                        half2_to_u32(__floats2half2_rn(v1.x, v1.y)),
                        half2_to_u32(__floats2half2_rn(v1.z, v1.w)));
                }
            }
            __syncthreads();
            if (warp < count) {
                int4* const half64 = shared + (lane >> 4) * a_half_vecs;
                const int c_sw_w = ((lane >> 1) & 7) ^ (warp & 7);
                const int sub_lane = lane & 1;
                reinterpret_cast<uint2*>(half64 + warp * a_cols + c_sw_w)[sub_lane] = u_out0;
                if (warp + warps < count) {
                    reinterpret_cast<uint2*>(half64 + (warp + warps) * a_cols + c_sw_w)[sub_lane] = u_out1;
                }
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    // Swizzled FP32 MMA -> Hadamard epilogue handoff (8,192 B).
    float* tile = reinterpret_cast<float*>(shared);
    const int group = lane / 4;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = group + r * 8;
        if (row >= count) continue;
        const int col0 = warp * 16 + (lane & 3) * 2;
        const int sw0  = col0 ^ ((row & 3) * 8);
        *reinterpret_cast<float2*>(tile + row * tile_n + sw0) = {acc0[r * 2], acc0[r * 2 + 1]};
        const int col1 = col0 + 8;
        const int sw1  = col1 ^ ((row & 3) * 8);
        *reinterpret_cast<float2*>(tile + row * tile_n + sw1) = {acc1[r * 2], acc1[r * 2 + 1]};
    }
    __syncthreads();
}

template <bool shared_suh, bool direct_tx, bool bf16_in>
__global__ __launch_bounds__(threads, 4) void decode_hstripe_up_sm121(
    const void* raw_input, ScalarType input_type, const Worklist* worklist,
    int top_k, int hidden, int inter_local,
    const uint16_t* const* up_trellis, const half* const* up_suh,
    const half* const* up_svh, const half* const* down_suh_r,
    UpTxTarget out_tgt) {
    extern __shared__ __align__(128) int4 shared[];
    // Store tx_slot & tile_id AFTER the 14,336 B pipe buffer -> 0 B static SMEM & 128B-aligned shared[0]!
    auto* s_meta = reinterpret_cast<unsigned int*>(shared + (14336 / 16));
    const int tid = threadIdx.x;
    if constexpr (direct_tx) {
        if (tid == 0) {
            const uint32_t cur = out_tgt.d_gpu_sync ? ld_acquire_gpu_u32(out_tgt.d_gpu_sync + 1) : 1u;
            s_meta[0] = (cur + 1u) & 1u;
        }
        __syncthreads();
    }

    // Cooperative zeroing of any invalid routes in out_xd (0 overhead when all routes valid).
    const unsigned int inv_cnt = ld_relaxed_gpu_u32(&g_hs_invalid_count);
    if (inv_cnt != 0u) {
        half* const out_xd = materialize_up_out_ptr<direct_tx>(out_tgt, direct_tx ? s_meta[0] : 0u);
        const int vecs_per_row = inter_local / 4;
        const int total_vecs = static_cast<int>(inv_cnt) * vecs_per_row;
        const int stride = gridDim.x * threads;
        for (int v = blockIdx.x * threads + tid; v < total_vecs; v += stride) {
            const int r = static_cast<int>(g_hs_invalid_routes[v / vecs_per_row]);
            const int col = (v % vecs_per_row) * 4;
            *reinterpret_cast<uint2*>(out_xd + int64_t(r) * inter_local + col) = make_uint2(0u, 0u);
        }
    }

    const int active = worklist->active;
    if (active <= 0) return;

    const int n_up_tiles = inter_local / block_n;
    const unsigned int total_tiles = static_cast<unsigned int>(active * n_up_tiles);

    // Persistent 192-CTA work-stealing loop (zero wave-tail quantization, <= 64 regs, 4 CTAs/SM!).
    // Self-resetting counter: exact last exiting CTA sees tile_id == total_tiles + gridDim.x - 1.
    while (true) {
        if (tid == 0) {
            s_meta[1] = atomicAdd(&g_hs_next_up, 1u);
        }
        __syncthreads();
        const unsigned int tile_id = s_meta[1];
        __syncthreads();
        if (tile_id >= total_tiles) {
            if (tid == 0 && tile_id == (total_tiles + static_cast<unsigned int>(gridDim.x) - 1u)) {
                st_global_cg_u32(&g_hs_next_up, 0u);
            }
            break;
        }

        const int w  = static_cast<int>(tile_id) / n_up_tiles;
        const int n0 = (static_cast<int>(tile_id) % n_up_tiles) * block_n;
        {
            const int expert = worklist->item_expert[w];
            const int count  = worklist->item_count[w];
            const int offset = worklist->item_offset[w];
            const half* suh_ptr = shared_suh ? up_suh[0] : up_suh[expert];

            project_up_tile_25bpw_onthefly<bf16_in>(
                raw_input, input_type, suh_ptr, up_trellis[expert], worklist,
                count, offset, hidden, inter_local, n0, shared);
        }

        const int warp  = tid / 32;
        const int count = worklist->item_count[w];
        if (warp < count) {
            const int expert = worklist->item_expert[w];
            const int offset = worklist->item_offset[w];
            const int lane = tid & 31;
            const int col  = n0 + 4 * lane;
            const float4 us = to_float4(load_half4_v2(up_svh[expert] + col));
            const float4 ds = to_float4(load_half4_v2(down_suh_r[expert] + col));
            half* const out_xd = materialize_up_out_ptr<direct_tx>(out_tgt, direct_tx ? s_meta[0] : 0u);
            for (int row = warp; row < count; row += warps) {
                const float4 u = had_projected<block_n>(shared, row, lane, 0);
                const float4 v = had128({
                    relu2_scaled(u.x, us.x, ds.x), relu2_scaled(u.y, us.y, ds.y),
                    relu2_scaled(u.z, us.z, ds.z), relu2_scaled(u.w, us.w, ds.w),
                }, lane);
                const int token = worklist->route_tokens[offset + row];
                for (unsigned mask = worklist->route_slot_masks[offset + row]; mask; mask &= mask - 1) {
                    const int route = token * top_k + (__ffs(mask) - 1);
                    store_half4_v2(out_xd + int64_t(route) * inter_local + col, v);
                }
            }
        }
        __syncthreads();
    }
}

template <bool shared_suh, bool direct_tx, bool bf16_in, int SK>
__global__ __launch_bounds__(threads, 4) void decode_hstripe_up_sm121_splitk(
    const void* raw_input, ScalarType input_type, const Worklist* worklist,
    int top_k, int hidden, int inter_local,
    const uint16_t* const* up_trellis, const half* const* up_suh,
    const half* const* up_svh, const half* const* down_suh_r,
    UpTxTarget out_tgt) {
    extern __shared__ __align__(128) int4 shared[];
    __shared__ int s_is_last;
    const int tid = threadIdx.x;
    const uint32_t tx_slot = resolve_up_tx_slot<direct_tx>(
        out_tgt, reinterpret_cast<unsigned int*>(shared), tid);

    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
        const unsigned int inv_cnt = ld_relaxed_gpu_u32(&g_hs_invalid_count);
        if (inv_cnt != 0u) {
            half* const out_xd = materialize_up_out_ptr<direct_tx>(out_tgt, tx_slot);
            const int vecs_per_row = inter_local / 4;
            const int total_vecs = static_cast<int>(inv_cnt) * vecs_per_row;
            for (int v = tid; v < total_vecs; v += threads) {
                const int r = static_cast<int>(g_hs_invalid_routes[v / vecs_per_row]);
                const int col = (v % vecs_per_row) * 4;
                *reinterpret_cast<uint2*>(out_xd + int64_t(r) * inter_local + col) = make_uint2(0u, 0u);
            }
        }
    }

    const int w = blockIdx.y;
    if (w >= worklist->active) return;

    const int expert = worklist->item_expert[w];
    const int count  = worklist->item_count[w];
    const int offset = worklist->item_offset[w];
    const int n_tile = blockIdx.x;
    const int n0     = n_tile * block_n;
    const int sk_idx = blockIdx.z;
    const half* suh_ptr = shared_suh ? up_suh[0] : up_suh[expert];

    project_up_tile_25bpw_onthefly<bf16_in>(
        raw_input, input_type, suh_ptr, up_trellis[expert], worklist,
        count, offset, hidden, inter_local, n0, shared, sk_idx, SK);

    const int warp = tid / 32;
    const int lane = tid & 31;
    const int col  = n0 + 4 * lane;
    for (int row = warp; row < count; row += warps) {
        const int sw_col = (4 * lane) ^ ((row & 3) * 8);
        const float4 part = reinterpret_cast<const float4*>(shared)[(row * block_n + sw_col) / 4];
        st_global_cg_f4(&g_hs_splitk_partials[sk_idx][offset + row][col], part);
    }

    __syncthreads();
    __threadfence();

    const int tile_id = w * splitk_max_ntiles + n_tile;
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&g_hs_splitk_done[tile_id], 1u);
        if (prev == static_cast<unsigned int>(SK - 1)) {
            st_global_cg_u32(&g_hs_splitk_done[tile_id], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    __threadfence();

    if (warp >= count) return;
    const float4 us = to_float4(load_half4_v2(up_svh[expert] + col));
    const float4 ds = to_float4(load_half4_v2(down_suh_r[expert] + col));
    half* const out_xd = materialize_up_out_ptr<direct_tx>(out_tgt, tx_slot);
    for (int row = warp; row < count; row += warps) {
        float4 raw = ld_global_cg_f4(&g_hs_splitk_partials[0][offset + row][col]);
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            const float4 p = ld_global_cg_f4(&g_hs_splitk_partials[s][offset + row][col]);
            raw.x += p.x;
            raw.y += p.y;
            raw.z += p.z;
            raw.w += p.w;
        }
        const float4 u = had128(raw, lane);
        const float4 v = had128({
            relu2_scaled(u.x, us.x, ds.x), relu2_scaled(u.y, us.y, ds.y),
            relu2_scaled(u.z, us.z, ds.z), relu2_scaled(u.w, us.w, ds.w),
        }, lane);
        const int token = worklist->route_tokens[offset + row];
        for (unsigned mask = worklist->route_slot_masks[offset + row]; mask; mask &= mask - 1) {
            const int route = token * top_k + (__ffs(mask) - 1);
            store_half4_v2(out_xd + int64_t(route) * inter_local + col, v);
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 2: Direct-UMA 4-Rank Read DOWN Projection (K=4096 -> N=2048/rank)
//   + Fused BF16/FP16/FP32 `y_r` Store + Warp-Reduced `atomicAdd(sum_sq_r[M, 9])`
// -----------------------------------------------------------------------------

template <int tile_n, int pipe_k, int pipe_stages, bool k4096>
__device__ __forceinline__ void project_down_hstripe_25bpw(
    const uint8_t* const* s_peer_xd, int a_row_stride_vec,
    const uint16_t* weight, const Worklist* worklist, int count, int offset, int top_k,
    int k_full, int n_local, int n0, int4* shared) {
    constexpr int a_cols = pipe_k / 8;
    constexpr int a_vectors = mma_rows * a_cols;
    constexpr int n_tiles = tile_n / 16;
    constexpr int n_warp_tiles = n_tiles / warps;
    constexpr int b_vectors_per_k_tile = n_tiles * tile_int4s_25;
    constexpr int b_vectors = (pipe_k / 16) * b_vectors_per_k_tile;
    constexpr int k4096_steps = 4096 / pipe_k;
    constexpr int k4096_spr_shift = (pipe_k == 64) ? 4 : 5; // 1024/64=16 (<<4), 1024/32=32 (<<5)
    constexpr int k4096_spr_mask  = (1 << k4096_spr_shift) - 1;
    // Fast asymmetric pipeline for tile_n=128, pipe_k=64:
    //   2-stage L1/L2 __ldg A (4,096 B) + 4-stage cp.async B (10,240 B) = 14,336 B <= 16 KiB (4 CTAs/SM, 3 B stages in flight!)
    constexpr bool asym_b4 = (tile_n == block_n && pipe_k == 64 && pipe_stages == 4);
    constexpr int a_stages = asym_b4 ? 2 : pipe_stages;
    static_assert(pipe_k == 32 || pipe_k == 64);
    static_assert(n_tiles % warps == 0 && b_vectors <= threads);
    static_assert((a_stages * a_vectors + pipe_stages * b_vectors) * int(sizeof(int4)) <= 16384);

    int tid = threadIdx.x;
    asm("" : "+r"(tid));
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int a_row = tid / a_cols;
    const int a_col = tid % a_cols;
    const int a_sh_off = a_row * a_cols + swizzle_a_col<pipe_k>(a_row, a_col);
    int4* const shared_b = shared + a_stages * a_vectors;

    int a_route_vec_off = -1;
    if (a_row < count) {
        const int route = worklist->flat_route(offset + a_row, top_k);
        a_route_vec_off = route * a_row_stride_vec + a_col;
    } else if (tid < a_vectors) {
        #pragma unroll
        for (int s = 0; s < a_stages; ++s) {
            shared[s * a_vectors + a_sh_off] = {};
        }
    }

    const int b_k_stride = (n_local / 16) * tile_int4s_25;
    const int b_thread_offset = (tid / b_vectors_per_k_tile) * b_k_stride + (tid % b_vectors_per_k_tile);
    const auto* b_src_thr = reinterpret_cast<const int4*>(weight) + (n0 / 16) * tile_int4s_25 + b_thread_offset;
    const int b_step_stride = (pipe_k / 16) * b_k_stride;
    const int steps = k4096 ? k4096_steps : (k_full / pipe_k);
    const int steps_per_rank = steps >> 2;

    auto issue_stage = [&](int step, int stage) {
        if (step < steps) {
            if constexpr (!asym_b4) {
                if (a_route_vec_off >= 0) {
                    const int pr = k4096 ? (step >> k4096_spr_shift) : (step / steps_per_rank);
                    const int ls = k4096 ? (step & k4096_spr_mask)   : (step - pr * steps_per_rank);
                    const int4* a_src = reinterpret_cast<const int4*>(s_peer_xd[pr]) + a_route_vec_off + ls * a_cols;
                    cp_async_ca(shared + stage * a_vectors + a_sh_off, a_src);
                }
            }
            if (tid < b_vectors) {
                int4* dst = shared_b + stage * b_vectors + tid;
                const int4* src = b_src_thr + step * b_step_stride;
                copy_streaming_weight(dst, src);
            }
        }
        cp_async_fence();
    };

    #pragma unroll
    for (int s = 0; s < pipe_stages - 1; ++s) {
        issue_stage(s, s);
    }

    if constexpr (asym_b4) {
        if (a_route_vec_off >= 0 && steps > 0) {
            shared[a_sh_off] = __ldg(reinterpret_cast<const int4*>(s_peer_xd[0]) + a_route_vec_off);
        }
    }

    const uint32_t dq_pk = make_dq25_lane_pack(lane);
    FragC acc[n_warp_tiles][2] = {};
    const int ld_row = lane & 15;
    const int ld_col = lane >> 4;
    for (int step = 0; step < steps; ++step) {
        const int cur_b = step % pipe_stages;
        const int cur_a = asym_b4 ? (step & 1) : cur_b;
        const int next_b = step + pipe_stages - 1;
        cp_async_wait<pipe_stages - 2>();
        __syncthreads();
        issue_stage(next_b, (step + pipe_stages - 1) % pipe_stages);

        int4 next_a_val{};
        if constexpr (asym_b4) {
            if (step + 1 < steps && a_route_vec_off >= 0) {
                const int ns = step + 1;
                const int pr = k4096 ? (ns >> k4096_spr_shift) : (ns / steps_per_rank);
                const int ls = k4096 ? (ns & k4096_spr_mask)   : (ns - pr * steps_per_rank);
                next_a_val = __ldg(reinterpret_cast<const int4*>(s_peer_xd[pr]) + a_route_vec_off + ls * a_cols);
            }
        }

        const int4* a_stage = shared + cur_a * a_vectors;
        const auto* b_stage = reinterpret_cast<const uint16_t*>(shared_b + cur_b * b_vectors);
        #pragma unroll
        for (int sub_k = 0; sub_k < pipe_k / 16; ++sub_k) {
            FragA a;
            const int a_sw = swizzle_a_col<pipe_k>(ld_row, ld_col + sub_k * 2);
            ldsm4(a, a_stage + ld_row * a_cols + a_sw);
            #pragma unroll
            for (int stripe = 0; stripe < n_warp_tiles; ++stripe) {
                FragB b0, b1;
                const int packed_tile = sub_k * n_tiles + stripe * warps + warp;
                const auto* packed = reinterpret_cast<const uint32_t*>(b_stage + packed_tile * tile_words_25);
                dq8_25bpw_mul1(packed, dq_pk, b0, b1);
                ptx_mma_m16n8k16(a, b0, acc[stripe][0]);
                ptx_mma_m16n8k16(a, b1, acc[stripe][1]);
            }
        }

        if constexpr (asym_b4) {
            if (step + 1 < steps && a_route_vec_off >= 0) {
                shared[(cur_a ^ 1) * a_vectors + a_sh_off] = next_a_val;
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    float* tile = reinterpret_cast<float*>(shared);
    const int group = lane / 4;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = group + r * 8;
        if (row >= count) continue;
        #pragma unroll
        for (int stripe = 0; stripe < n_warp_tiles; ++stripe) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = stripe * block_n + warp * 16 + h * 8 + (lane & 3) * 2;
                const int swizzled = col ^ ((row & 3) * 8);
                *reinterpret_cast<float2*>(tile + row * tile_n + swizzled) = {
                    acc[stripe][h][r * 2], acc[stripe][h][r * 2 + 1],
                };
            }
        }
    }
    __syncthreads();
}

template <int tile_n, int pipe_k, int pipe_stages, bool uma_rx, bool k4096>
__global__ __launch_bounds__(threads, 4) void decode_hstripe_down_sm121(
    DownRxSource rx_src, const Worklist* worklist,
    int top_k, int inter_full, int hidden_local, int slot_offset, ScalarType output_type,
    const uint16_t* const* down_trellis, const half* const* down_svh,
    const float* inv_scale_sq, void* out_y_r, float* d_sum_sq) {
    extern __shared__ __align__(128) int4 shared[];
    __shared__ const uint8_t* s_peer_xd[4];
    __shared__ unsigned int s_tile_id;
    const int tid = threadIdx.x;

    // Cooperative zeroing of any invalid expert slots in out_y_r (0 overhead when all routes valid).
    const unsigned int inv_cnt = ld_relaxed_gpu_u32(&g_hs_invalid_count);
    if (inv_cnt != 0u) {
        const int vecs_per_row = hidden_local / 4;
        const int total_vecs = static_cast<int>(inv_cnt) * vecs_per_row;
        const int row_slots = top_k + slot_offset;
        const int stride = gridDim.x * threads;
        for (int v = blockIdx.x * threads + tid; v < total_vecs; v += stride) {
            const int r = static_cast<int>(g_hs_invalid_routes[v / vecs_per_row]);
            const int tok = r / top_k;
            const int slot = r % top_k;
            const int col = (v % vecs_per_row) * 4;
            const int64_t idx = (int64_t(tok) * row_slots + slot + slot_offset) * hidden_local + col;
            store_zero_output(out_y_r, output_type, idx);
        }
    }

    const int active = worklist->active;
    if (active <= 0) return;

    if (tid == 0) {
        if constexpr (uma_rx) {
            const uint32_t slot = rx_src.d_gpu_sync ? (ld_acquire_gpu_u32(rx_src.d_gpu_sync + 1) & 1u) : 0u;
            const uint8_t* tx_base = rx_src.uma_tx_dev
                ? (rx_src.uma_tx_dev + static_cast<size_t>(slot) * rx_src.tx_slot_stride)
                : nullptr;
            const uint8_t* rx_base = rx_src.uma_rx_dev + static_cast<size_t>(slot) * 4u * rx_src.rx_slot_stride;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint8_t* base = (tx_base != nullptr && p == rx_src.rank)
                    ? tx_base
                    : (rx_base + static_cast<size_t>(p) * rx_src.rx_slot_stride);
                s_peer_xd[p] = base + rx_src.xd_byte_offset;
            }
        } else {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(rx_src.contig_xd);
            const size_t chunk_bytes = static_cast<size_t>(inter_full >> 2) * sizeof(half);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                s_peer_xd[p] = base + static_cast<size_t>(p) * chunk_bytes;
            }
        }
    }
    __syncthreads();

    const int n_dn_tiles = hidden_local / tile_n;
    const unsigned int total_tiles = static_cast<unsigned int>(active * n_dn_tiles);
    const int a_row_stride_vec = uma_rx ? ((inter_full >> 2) / 8) : (inter_full / 8);

    // Persistent 192-CTA work-stealing loop (zero wave-tail quantization, <= 64 regs, 4 CTAs/SM!).
    // Self-resetting counter: exact last exiting CTA sees tile_id == total_tiles + gridDim.x - 1.
    while (true) {
        if (tid == 0) {
            s_tile_id = atomicAdd(&g_hs_next_down, 1u);
        }
        __syncthreads();
        const unsigned int tile_id = s_tile_id;
        __syncthreads();
        if (tile_id >= total_tiles) {
            if (tid == 0 && tile_id == (total_tiles + static_cast<unsigned int>(gridDim.x) - 1u)) {
                st_global_cg_u32(&g_hs_next_down, 0u);
            }
            break;
        }

        const int w  = static_cast<int>(tile_id) / n_dn_tiles;
        const int n0 = (static_cast<int>(tile_id) % n_dn_tiles) * tile_n;
        {
            const int expert = worklist->item_expert[w];
            const int count  = worklist->item_count[w];
            const int offset = worklist->item_offset[w];
            project_down_hstripe_25bpw<tile_n, pipe_k, pipe_stages, k4096>(
                s_peer_xd, a_row_stride_vec, down_trellis[expert], worklist, count, offset,
                top_k, inter_full, hidden_local, n0, shared);
        }

        constexpr int stripes = tile_n / block_n;
        const int warp   = tid / 32;
        const int row0   = warp / stripes;
        const int stripe = warp % stripes;
        const int count  = worklist->item_count[w];
        if (row0 < count) {
            const int expert = worklist->item_expert[w];
            const int offset = worklist->item_offset[w];
            const int lane = tid & 31;
            const float inv = inv_scale_sq ? inv_scale_sq[expert] : 1.0f;
            const int col = n0 + stripe * block_n + 4 * lane;
            const float4 scale = to_float4(load_half4_v2(down_svh[expert] + col));
            const int row_slots = top_k + slot_offset;
            const int sumsq_stride = top_k + 1;

            for (int row = row0; row < count; row += warps / stripes) {
                const float4 v = had_projected<tile_n>(shared, row, lane, stripe);
                const float4 result = {
                    (v.x * scale.x) * inv, (v.y * scale.y) * inv,
                    (v.z * scale.z) * inv, (v.w * scale.w) * inv,
                };
                const int token = worklist->route_tokens[offset + row];
                unsigned mask = worklist->route_slot_masks[offset + row];
                float sq_lane = 0.0f;
                bool first_slot = true;
                while (mask) {
                    const int slot = __ffs(mask) - 1;
                    mask &= mask - 1u;
                    const int64_t out_idx = (int64_t(token) * row_slots + slot + slot_offset) * hidden_local + col;
                    const float sq4 = store_output_and_sq(out_y_r, output_type, out_idx, result);
                    if (first_slot) {
                        sq_lane = sq4;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            sq_lane += __shfl_xor_sync(0xffffffffu, sq_lane, off);
                        }
                        first_slot = false;
                    }
                    if (lane == 0 && d_sum_sq != nullptr) {
                        atomicAdd(d_sum_sq + token * sumsq_stride + (slot + 1), sq_lane);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void zero_sumsq_slots_1_to_k(
    float* d_sum_sq, int rows, int top_k) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        st_global_cg_u32(&g_hs_next_down, 0u);
    }
    if (d_sum_sq == nullptr) return;
    const int sumsq_stride = top_k + 1;
    const int total = rows * top_k;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int tok = idx / top_k;
        const int slot = idx % top_k;
        d_sum_sq[tok * sumsq_stride + (slot + 1)] = 0.0f;
    }
}

template <bool shared_suh, bool direct_tx, bool bf16_in>
cudaError_t launch_hstripe_up_impl(
    const void* input, ScalarType input_type, const Worklist* worklist,
    int rows, int top_k, int experts, int hidden, int inter_local,
    const uint16_t* const* up_trellis, const half* const* up_suh,
    const half* const* up_svh, const half* const* down_suh_r,
    UpTxTarget out_tgt, cudaStream_t stream) {
    const int slots = rows * top_k;
    const int distinct = experts < slots ? experts : slots;
    const int max_items = distinct + (slots - distinct) / mma_rows;
    constexpr int up_smem = 14464; // 14,336 B pipe + 128 B tail meta, 0 B static SMEM, 128B-aligned shared[0] -> 4 CTAs/SM!

    const int sk_mode = hstripe_up_splitk_mode();
    const bool use_sk =
        ((sk_mode == 1 && rows == 1) || (sk_mode >= 2 && rows <= 2)) &&
        slots <= splitk_max_slots &&
        max_items <= splitk_max_slots &&
        inter_local <= splitk_max_inter &&
        hidden >= 512;

    if (use_sk) {
        if (rows == 1) {
            decode_hstripe_up_sm121_splitk<shared_suh, direct_tx, bf16_in, 3>
                <<<dim3(inter_local / block_n, max_items, 3), threads, up_smem, stream>>>(
                    input, input_type, worklist, top_k, hidden, inter_local,
                    up_trellis, up_suh, up_svh, down_suh_r, out_tgt);
        } else {
            decode_hstripe_up_sm121_splitk<shared_suh, direct_tx, bf16_in, 2>
                <<<dim3(inter_local / block_n, max_items, 2), threads, up_smem, stream>>>(
                    input, input_type, worklist, top_k, hidden, inter_local,
                    up_trellis, up_suh, up_svh, down_suh_r, out_tgt);
        }
    } else {
        decode_hstripe_up_sm121<shared_suh, direct_tx, bf16_in>
            <<<hstripe_persistent_ctas(), threads, up_smem, stream>>>(
                input, input_type, worklist, top_k, hidden, inter_local,
                up_trellis, up_suh, up_svh, down_suh_r, out_tgt);
    }
    return cudaGetLastError();
}

template <bool uma_rx>
cudaError_t launch_hstripe_down_impl(
    DownRxSource rx_src, const Worklist* worklist,
    int rows, int top_k, int experts, int inter_full, int hidden_local,
    int slot_offset, ScalarType output_type,
    const uint16_t* const* down_trellis, const half* const* down_svh,
    const float* inv_scale_sq, void* out_y_r, float* d_sum_sq,
    cudaStream_t stream) {
    const int tmode = hstripe_down_tile_mode();
    const bool use_tile128 =
        (tmode != 256) && ((inter_full % 256 == 0) || (hidden_local % wide_block_n != 0));
    const int p_ctas = hstripe_persistent_ctas();
    const bool k4096 = (inter_full == 4096);

    if (use_tile128 && (inter_full % 256 == 0)) {
        constexpr int smem_128_b4 = 14336; // 2*2048(A) + 4*2560(B) = 14,336 B <= 16 KiB -> 4 CTAs/SM, 3 B stages in flight!
        if (k4096) {
            decode_hstripe_down_sm121<block_n, 64, 4, uma_rx, true>
                <<<p_ctas, threads, smem_128_b4, stream>>>(
                    rx_src, worklist, top_k, inter_full, hidden_local, slot_offset, output_type,
                    down_trellis, down_svh, inv_scale_sq, out_y_r, d_sum_sq);
        } else {
            decode_hstripe_down_sm121<block_n, 64, 4, uma_rx, false>
                <<<p_ctas, threads, smem_128_b4, stream>>>(
                    rx_src, worklist, top_k, inter_full, hidden_local, slot_offset, output_type,
                    down_trellis, down_svh, inv_scale_sq, out_y_r, d_sum_sq);
        }
    } else if (hidden_local % wide_block_n == 0) {
        constexpr int smem_256 = proj_smem_bytes_25bpw<wide_block_n, 32, 4>(); // 16,384 B -> 4 CTAs/SM
        if (k4096) {
            decode_hstripe_down_sm121<wide_block_n, 32, 4, uma_rx, true>
                <<<p_ctas, threads, smem_256, stream>>>(
                    rx_src, worklist, top_k, inter_full, hidden_local, slot_offset, output_type,
                    down_trellis, down_svh, inv_scale_sq, out_y_r, d_sum_sq);
        } else {
            decode_hstripe_down_sm121<wide_block_n, 32, 4, uma_rx, false>
                <<<p_ctas, threads, smem_256, stream>>>(
                    rx_src, worklist, top_k, inter_full, hidden_local, slot_offset, output_type,
                    down_trellis, down_svh, inv_scale_sq, out_y_r, d_sum_sq);
        }
    } else {
        constexpr int smem_128_k32 = proj_smem_bytes_25bpw<block_n, 32, 4>(); // 9,216 B -> 4 CTAs/SM
        decode_hstripe_down_sm121<block_n, 32, 4, uma_rx, false>
            <<<p_ctas, threads, smem_128_k32, stream>>>(
                rx_src, worklist, top_k, inter_full, hidden_local, slot_offset, output_type,
                down_trellis, down_svh, inv_scale_sq, out_y_r, d_sum_sq);
    }
    return cudaGetLastError();
}

} // namespace

// -----------------------------------------------------------------------------
// Public C ABI
// -----------------------------------------------------------------------------

extern "C" int ergo_decode_moe_v2_hstripe_sm121_worklist_words() {
    return sizeof(Worklist) / sizeof(int);
}

/*
 * Stage 1 (`UP`):
 *   - Builds `work` (1-CTA worklist, zero `d_moe_rot`) and computes `UP [hidden -> inter_local]`
 *     (2.5-bpw `mul1`, on-the-fly `Had128(x * up_suh)`) + `ReLU^2 * up_svh * down_suh_r -> Had128`.
 *   - Writes `xd_r [rows, top_k, inter_local]` FP16 directly to:
 *       * Next RDMA UMA TX slot (`uma_tx_dev + ((d_gpu_sync[1]+1)&1)*tx_slot_stride + tx_byte_offset`)
 *         when `uma_tx_dev != NULL`, OR
 *       * `out_xd` when `uma_tx_dev == NULL`.
 */
extern "C" const char* ergo_decode_moe_v2_hstripe_up_sm121(
    const void* input,
    const void* ids,
    int rows,
    int top_k,
    int experts,
    int hidden,
    int inter_local,
    const uint16_t* const* up_trellis,
    const half* const* up_suh,
    const half* const* up_svh,
    const int* /*up_bits*/,
    const half* const* down_suh_r,
    int* work,
    half* out_xd,
    uint8_t* uma_tx_dev,
    const uint32_t* d_gpu_sync,
    size_t tx_slot_stride,
    size_t tx_byte_offset,
    int input_type,
    int ids_i64,
    int shared_suh,
    cudaStream_t stream) {
    if (rows < 1 || rows > max_rows || top_k < 1 || top_k > max_top_k || experts < 1 ||
        hidden < block_n || (hidden % block_n) != 0 ||
        inter_local < block_n || (inter_local % block_n) != 0 ||
        input_type < FP16 || input_type > FP32 ||
        (!uma_tx_dev && !out_xd) || !work) {
        return "Invalid hstripe UP decode dimensions or arguments";
    }

    auto* worklist = reinterpret_cast<Worklist*>(work);
    const int slots = rows * top_k;
    if (ids_i64) {
        if (slots <= 128)      build_hstripe_worklist_only<int64_t, 128><<<1, 128, 0, stream>>>(static_cast<const int64_t*>(ids), rows, top_k, experts, worklist);
        else if (slots <= 256) build_hstripe_worklist_only<int64_t, 256><<<1, 256, 0, stream>>>(static_cast<const int64_t*>(ids), rows, top_k, experts, worklist);
        else                   build_hstripe_worklist_only<int64_t, 512><<<1, 512, 0, stream>>>(static_cast<const int64_t*>(ids), rows, top_k, experts, worklist);
    } else {
        if (slots <= 128)      build_hstripe_worklist_only<int32_t, 128><<<1, 128, 0, stream>>>(static_cast<const int32_t*>(ids), rows, top_k, experts, worklist);
        else if (slots <= 256) build_hstripe_worklist_only<int32_t, 256><<<1, 256, 0, stream>>>(static_cast<const int32_t*>(ids), rows, top_k, experts, worklist);
        else                   build_hstripe_worklist_only<int32_t, 512><<<1, 512, 0, stream>>>(static_cast<const int32_t*>(ids), rows, top_k, experts, worklist);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return cudaGetErrorString(err);

    const UpTxTarget out_tgt{out_xd, uma_tx_dev, d_gpu_sync, tx_slot_stride, tx_byte_offset};
    const ScalarType st = static_cast<ScalarType>(input_type);
    const bool direct_tx = (uma_tx_dev != nullptr);
    const bool is_shared = (shared_suh != 0);
    const bool is_bf16   = (st == BF16);

    if (!is_shared && direct_tx && is_bf16) {
        err = launch_hstripe_up_impl<false, true, true>(
            input, st, worklist, rows, top_k, experts, hidden, inter_local,
            up_trellis, up_suh, up_svh, down_suh_r, out_tgt, stream);
    } else if (!is_shared && !direct_tx && is_bf16) {
        err = launch_hstripe_up_impl<false, false, true>(
            input, st, worklist, rows, top_k, experts, hidden, inter_local,
            up_trellis, up_suh, up_svh, down_suh_r, out_tgt, stream);
    } else if (!is_shared && direct_tx && !is_bf16) {
        err = launch_hstripe_up_impl<false, true, false>(
            input, st, worklist, rows, top_k, experts, hidden, inter_local,
            up_trellis, up_suh, up_svh, down_suh_r, out_tgt, stream);
    } else if (!is_shared && !direct_tx && !is_bf16) {
        err = launch_hstripe_up_impl<false, false, false>(
            input, st, worklist, rows, top_k, experts, hidden, inter_local,
            up_trellis, up_suh, up_svh, down_suh_r, out_tgt, stream);
    } else if (is_shared && direct_tx && is_bf16) {
        err = launch_hstripe_up_impl<true, true, true>(
            input, st, worklist, rows, top_k, experts, hidden, inter_local,
            up_trellis, up_suh, up_svh, down_suh_r, out_tgt, stream);
    } else if (is_shared && !direct_tx && is_bf16) {
        err = launch_hstripe_up_impl<true, false, true>(
            input, st, worklist, rows, top_k, experts, hidden, inter_local,
            up_trellis, up_suh, up_svh, down_suh_r, out_tgt, stream);
    } else if (is_shared && direct_tx && !is_bf16) {
        err = launch_hstripe_up_impl<true, true, false>(
            input, st, worklist, rows, top_k, experts, hidden, inter_local,
            up_trellis, up_suh, up_svh, down_suh_r, out_tgt, stream);
    } else {
        err = launch_hstripe_up_impl<true, false, false>(
            input, st, worklist, rows, top_k, experts, hidden, inter_local,
            up_trellis, up_suh, up_svh, down_suh_r, out_tgt, stream);
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

/*
 * Stage 2 (`DOWN`):
 *   - Reads 4-rank AllGathered `xd [4, rows, top_k, inter_full/4]` FP16 directly from UMA RX/TX
 *     (when `uma_rx_dev != NULL`) or contiguous `contig_xd [rows, top_k, inter_full]` FP16
 *     (when `uma_rx_dev == NULL`) — ZERO extra gather copy!
 *   - Computes `DOWN [K=inter_full (4096) -> N=hidden_local (2048)]` (2.5-bpw `mul1`).
 *   - Writes `out_y_r [rows, top_k + slot_offset, hidden_local]` (BF16/FP16/FP32) AND fuses
 *     `atomicAdd` of local `d_sum_sq [rows, top_k + 1]` F32 (slots `1..top_k`).
 *   - Pass `zero_sum_sq = 0` when `d_sum_sq` was already zeroed (e.g. by `ergo_hstripe_wait_ag1_pack_xs_48sm`);
 *     pass `zero_sum_sq = 1` for standalone calls.
 */
extern "C" const char* ergo_decode_moe_v2_hstripe_down_sm121(
    const half* contig_xd,
    const uint8_t* uma_tx_dev,
    const uint8_t* uma_rx_dev,
    const uint32_t* d_gpu_sync,
    size_t tx_slot_stride,
    size_t rx_slot_stride,
    size_t xd_byte_offset,
    int rank,
    const int* work,
    int rows,
    int top_k,
    int experts,
    int inter_full,
    int hidden_local,
    const uint16_t* const* down_trellis,
    const half* const* down_svh,
    const int* /*down_bits*/,
    const float* inv_scale_sq,
    void* out_y_r,
    float* d_sum_sq,
    int slot_offset,
    int output_type,
    int zero_sum_sq,
    cudaStream_t stream) {
    if (rows < 1 || rows > max_rows || top_k < 1 || top_k > max_top_k || experts < 1 ||
        inter_full < 512 || (inter_full % 128) != 0 ||
        hidden_local < block_n || (hidden_local % block_n) != 0 ||
        slot_offset < 0 || slot_offset > 1 ||
        output_type < FP16 || output_type > FP32 ||
        rank < 0 || rank >= 4 ||
        (!uma_rx_dev && !contig_xd) || !work || !out_y_r) {
        return "Invalid hstripe DOWN decode dimensions or arguments";
    }

    if (zero_sum_sq && d_sum_sq) {
        zero_sumsq_slots_1_to_k<<<1, 256, 0, stream>>>(d_sum_sq, rows, top_k);
        cudaError_t zerr = cudaGetLastError();
        if (zerr != cudaSuccess) return cudaGetErrorString(zerr);
    }

    const auto* worklist = reinterpret_cast<const Worklist*>(work);
    const DownRxSource rx_src{
        contig_xd, uma_tx_dev, uma_rx_dev, d_gpu_sync,
        tx_slot_stride, rx_slot_stride, xd_byte_offset, rank};
    const ScalarType ot = static_cast<ScalarType>(output_type);

    cudaError_t err;
    if (uma_rx_dev != nullptr) {
        err = launch_hstripe_down_impl<true>(
            rx_src, worklist, rows, top_k, experts, inter_full, hidden_local,
            slot_offset, ot, down_trellis, down_svh, inv_scale_sq, out_y_r, d_sum_sq, stream);
    } else {
        err = launch_hstripe_down_impl<false>(
            rx_src, worklist, rows, top_k, experts, inter_full, hidden_local,
            slot_offset, ot, down_trellis, down_svh, inv_scale_sq, out_y_r, d_sum_sq, stream);
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
