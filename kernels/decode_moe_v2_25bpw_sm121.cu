// SM121 (Blackwell GB10, sm_121a) Persistent 192-CTA 2.5-bpw EXL3-v2 (`mul1`) MoE Decode Kernel
// for Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw (TP4: hidden=8192, inter=1024, 256 experts, top_k=8).
//
// 100% self-contained (zero external exl3_ext / util.h dependencies), 100% CUDA-Graph capture &
// replay safe, STACK:0 LOCAL:0, 4 CTAs/SM (<= 64 regs/thread, 16 KiB dynamic SMEM/CTA).
//
// Architecture (Wave 9B-1 overhaul):
//   - Stage 1 (M=1..16 persistent): 1-CTA `build_decode_worklist_only` (zero `d_moe_rot` writes!).
//   - UP   : 2.5-bpw `mul1` (KA=2, cb=2, 40 uint16 = 80 B / [16_k, 16_n] tile), tile_n=128,
//            pipe_k=64, 1-stage 128-col A (4,096 B) + 4-stage B (10,240 B) = 14,336 B <= 16,384 B,
//            on-the-fly software-pipelined `Had128(x[token] * up_suh[expert])` -> MMA ->
//            Had128 -> ReLU^2 * up_svh * down_suh -> Had128.
//   - DOWN : 2.5-bpw `mul1` (KA=2, cb=2, 40 uint16 = 80 B / [16_k, 16_n] tile), tile_n=256,
//            pipe_k=32, 4 stages (14,336 B <= 16,384 B; 16,384 B FP32 epilogue tile),
//            Had128 -> down_svh * inv_scale_sq -> STG.E.64 BF16/FP16 (or STG.E.128 FP32) scatter.
//   - M=1..16 : Persistent 192-CTA (48 SMs x 4 CTAs/SM; ERGO_MOE_PERSISTENT_CTAS overrideable)
//               lock-free zero-bubble interleaved early Phase-2 DOWN megakernel (L2-hot `d_moe_act`,
//               zero `d_moe_rot` traffic, optional direct-UMA zero-copy TX output via
//               `ergo_decode_moe_v2_25bpw_sm121_direct_tx`).
//   - M=17..64: Standard 2-kernel UP + DOWN path covering all rows in [1..64].

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {

constexpr int max_rows = 64;
constexpr int max_top_k = 8;
constexpr int max_routes = max_rows * max_top_k;
constexpr int block_n = 128;
constexpr int wide_block_n = 2 * block_n;
constexpr int mma_rows = 16;
constexpr int short_rows = 16;
constexpr int warps = block_n / 16;
constexpr int threads = warps * 32;
constexpr float had_scale = 0.08838834764831845f; // 1 / sqrt(128)

// EXL3-v2 2.5-bpw (`KA = 2, cb = 2`, `bits_x2 = 5`):
// 256 weights/tile * 2.5 bits = 640 bits = 80 bytes = 40 uint16 = 20 uint32 = 5 int4 vectors.
constexpr int tile_words_25 = 40;
constexpr int tile_int4s_25 = tile_words_25 / 8; // 5

// Deterministic Split-K scratch in .bss (zero cudaMalloc -> 100% CUDA-Graph safe).
constexpr int splitk_max_splits = 3;
constexpr int splitk_max_slots = short_rows * max_top_k; // 128 (covers M=1..16)
constexpr int splitk_max_inter = 1024;
constexpr int splitk_max_ntiles = splitk_max_inter / block_n;

alignas(16) __device__ float g_splitk_partials[splitk_max_splits][splitk_max_slots][splitk_max_inter];
__device__ unsigned int g_splitk_done[splitk_max_slots * splitk_max_ntiles];

// -----------------------------------------------------------------------------
// Runtime environment toggles (cached once per process)
// -----------------------------------------------------------------------------

inline int moe_persistent_mode() {
    static int mode = -1;
    if (mode < 0) {
        const char* env = std::getenv("ERGO_MOE_PERSISTENT");
        // 0=off (2-kernel), 1=rows in [2..16] (SK=3+PDL for M=1), 2=rows in [1..16] (default: fastest across M=1..16)
        mode = (env && env[0] != '\0') ? std::atoi(env) : 2;
    }
    return mode;
}

inline int moe_persistent_ctas() {
    static int ctas = 0;
    if (ctas <= 0) {
        const char* env = std::getenv("ERGO_MOE_PERSISTENT_CTAS");
        if (env && env[0] != '\0') {
            ctas = std::atoi(env);
        }
        if (ctas <= 0) {
            int dev = 0;
            int sms = 48;
            if (cudaGetDevice(&dev) == cudaSuccess) {
                int attr = 0;
                if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) {
                    sms = attr;
                }
            }
            // Full 4 CTAs/SM occupancy (192 CTAs on 48-SM GB10): fastest across M=1..16;
            // overrideable via ERGO_MOE_PERSISTENT_CTAS.
            ctas = sms * 4;
        }
    }
    return ctas;
}

inline int moe_splitk_mode() {
    static int mode = -1;
    if (mode < 0) {
        const char* env = std::getenv("ERGO_MOE_SPLITK");
        // 0=off, 1=rows==1 only (default), 2=rows<=8
        mode = (env && env[0] != '\0') ? std::atoi(env) : 1;
    }
    return mode;
}

inline int moe_pdl_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* env = std::getenv("ERGO_MOE_PDL");
        enabled = (env && env[0] != '\0') ? (std::atoi(env) != 0 ? 1 : 0) : 1;
    }
    return enabled;
}

template <typename... KArgs, typename... Args>
inline cudaError_t launch_pdl(
    void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, int pdl, Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    if (pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

// -----------------------------------------------------------------------------
// Self-contained vector types, PTX, MMA, Hadamard, and 2.5-bpw `mul1` decoder
// -----------------------------------------------------------------------------

// Explicit 8-byte alignment guarantees 64-bit STG.E.64 / LDG.E.64 vector memory ops.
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

struct alignas(16) Half8 {
    half4 lo;
    half4 hi;
};
static_assert(sizeof(Half8) == 16 && alignof(Half8) == 16);

template <typename T, int N>
struct Vec {
    T elems[N];
    __device__ __forceinline__ T& operator[](int i) { return elems[i]; }
    __device__ __forceinline__ const T& operator[](int i) const { return elems[i]; }
};

using FragA = Vec<half2, 4>;
using FragB = Vec<half2, 2>;
using FragC = Vec<float, 4>;

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async(int4* dst, const int4* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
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

__device__ __forceinline__ void ldsm2(uint32_t& a0, uint32_t& a2, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(a0), "=r"(a2)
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

__device__ __forceinline__ void mma_m16n8k16_f16_top8(
    uint32_t a0, uint32_t a2, const FragB& frag_b, float& c0, float& c1) {
    const uint32_t* b = reinterpret_cast<const uint32_t*>(&frag_b);
    asm volatile(
        "{\n\t"
        ".reg .f32 d2, d3;\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, d2, d3}, {%2, %3, %4, %3}, {%5, %6}, {%0, %1, %7, %7};\n\t"
        "}"
        : "+f"(c0), "+f"(c1)
        : "r"(a0), "r"(0u), "r"(a2), "r"(b[0]), "r"(b[1]), "f"(0.0f));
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

__device__ __forceinline__ unsigned int atom_acq_rel_gpu_add_u32(unsigned int* ptr, unsigned int v) {
    unsigned int old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void st_release_gpu_u32(unsigned int* ptr, unsigned int v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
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

// Precompute lane-invariant 2.5-bpw (`KA = 2, cb = 2`) bit extraction schedule into ONE uint32 register:
//   e7 = ((t_offset >> 1) + 4) * 5 + 128 * 5 = 20 * lane + 660
//   e3 = e7 - 10                             = 20 * lane + 650
//   gspan = 24 bits -> e3-24 .. e7-1 spans 34 bits, touching at most 3 consecutive uint32 words
//   (i0 = lo0 % 20, i1 = (i0 + 1) % 20, i2 = hi1 % 20), with hi0 in {i0, i1} and lo1 in {i0, i1}.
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

// Bit-exact exllamav3 `dq8_half<2, 2>` (2.5-bpw `mul1`, 3 LDS.32/tile, zero modulo in K-loop).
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
// Batch / Worklist / I/O / Hadamard helpers (matching decode_moe_sm121_v4 ABI)
// -----------------------------------------------------------------------------

enum ScalarType { FP16 = 0, BF16 = 1, FP32 = 2 };

struct Projection {
    const uint16_t* const* trellis;
    const half* const* suh;
    const half* const* svh;
    const int* bits_x2;
};

struct Worklist {
    int active;
    int item_expert[max_routes];
    uint8_t item_count[max_routes];
    uint16_t item_offset[max_routes];
    uint8_t route_tokens[max_routes];
    uint8_t route_slots[max_routes];
    uint8_t route_slot_masks[max_routes];
    // Persistent scheduler state (embedded in Worklist so router_mma_sm121.cuh can prebuild it).
    unsigned int pers_next_up;
    unsigned int pers_ready_tail;
    unsigned int pers_next_down;
    unsigned int pers_invalid_count;
    unsigned int pers_up_done[max_routes];
    unsigned int pers_ready_q[max_routes];
    uint8_t pers_invalid_routes[short_rows * max_top_k];

    __device__ __forceinline__ int flat_route(int route, int top_k) const {
        return route_tokens[route] * top_k + route_slots[route];
    }
};
static_assert(max_routes <= (1 << 16) && max_top_k <= 8 && max_rows <= 64);
static_assert(sizeof(Worklist) % sizeof(int) == 0);

struct Batch {
    int rows;
    int top_k;
    int experts;
    int hidden;
    int inter;
    int slot_offset;
    ScalarType input_type;
    ScalarType output_type;

    __device__ __forceinline__ int64_t output_index(int token, int slot, int col) const {
        return (int64_t(token) * (top_k + slot_offset) + slot + slot_offset) * hidden + col;
    }
};

struct OutputTarget {
    void* base;
    const uint32_t* d_gpu_sync;
    size_t tx_slot_stride;
};

template <bool direct_tx>
__device__ __forceinline__ uint32_t resolve_tx_slot_prologue(
    OutputTarget out_tgt, unsigned int* s_ctl, int tid) {
    if constexpr (!direct_tx) {
        return 0u;
    } else {
        if (tid == 0) {
            const uint32_t cur = ld_acquire_gpu_u32(out_tgt.d_gpu_sync + 1);
            s_ctl[0] = (cur + 1u) & 1u;
        }
        __syncthreads();
        const uint32_t slot = s_ctl[0];
        __syncthreads();
        return slot;
    }
}

template <bool direct_tx>
__device__ __forceinline__ void* materialize_output_ptr(OutputTarget out_tgt, uint32_t tx_slot) {
    if constexpr (!direct_tx) {
        return out_tgt.base;
    } else {
        // Keep pointer materialization in epilogue (don't hoist 64-bit ptr across 63-reg DOWN K-loop).
        asm("" : "+r"(tx_slot));
        return static_cast<uint8_t*>(out_tgt.base) + static_cast<size_t>(tx_slot) * out_tgt.tx_slot_stride;
    }
}

__device__ __forceinline__ uint32_t bf162_to_u32(__nv_bfloat162 v) {
    uint32_t r;
    static_assert(sizeof(v) == sizeof(r));
    memcpy(&r, &v, sizeof(r));
    return r;
}

__device__ __forceinline__ uint32_t half2_to_u32(half2 v) {
    uint32_t r;
    static_assert(sizeof(v) == sizeof(r));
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

__device__ __forceinline__ void store_output(void* output, ScalarType type, int64_t idx, float4 v) {
    if (type == FP32) {
        reinterpret_cast<float4*>(output)[idx / 4] = v;
    } else if (type == BF16) {
        // Explicit uint2 store guarantees single STG.E.64 instruction.
        reinterpret_cast<uint2*>(output)[idx / 4] = make_uint2(
            bf162_to_u32(__floats2bfloat162_rn(v.x, v.y)),
            bf162_to_u32(__floats2bfloat162_rn(v.z, v.w)));
    } else {
        reinterpret_cast<uint2*>(output)[idx / 4] = make_uint2(
            half2_to_u32(__floats2half2_rn(v.x, v.y)),
            half2_to_u32(__floats2half2_rn(v.z, v.w)));
    }
}

__device__ __forceinline__ half4 load_input(const void* input, ScalarType type, int64_t idx) {
    if (type == FP32) {
        const float4 v = reinterpret_cast<const float4*>(input)[idx / 4];
        return {__floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w)};
    }
    if (type == BF16) {
        const bfloat164 b = reinterpret_cast<const bfloat164*>(input)[idx / 4];
        const float2 lo = __bfloat1622float2(b.x);
        const float2 hi = __bfloat1622float2(b.y);
        return {__floats2half2_rn(lo.x, lo.y), __floats2half2_rn(hi.x, hi.y)};
    }
    return reinterpret_cast<const half4*>(input)[idx / 4];
}

__device__ __forceinline__ float4 to_float4(half4 v) {
    return {__low2float(v.x), __high2float(v.x), __low2float(v.y), __high2float(v.y)};
}

__device__ __forceinline__ void copy_shared_partial(
    const void* partial, ScalarType src_type, int64_t src_idx,
    void* output, ScalarType dst_type, int64_t dst_idx) {
    if (src_type == dst_type) {
        if (src_type == FP32) {
            reinterpret_cast<uint4*>(output)[dst_idx / 4] = reinterpret_cast<const uint4*>(partial)[src_idx / 4];
        } else {
            reinterpret_cast<uint2*>(output)[dst_idx / 4] = reinterpret_cast<const uint2*>(partial)[src_idx / 4];
        }
        return;
    }
    float4 v;
    if (src_type == FP32) {
        v = reinterpret_cast<const float4*>(partial)[src_idx / 4];
    } else if (src_type == BF16) {
        const bfloat164 b = reinterpret_cast<const bfloat164*>(partial)[src_idx / 4];
        const float2 lo = __bfloat1622float2(b.x);
        const float2 hi = __bfloat1622float2(b.y);
        v = {lo.x, lo.y, hi.x, hi.y};
    } else {
        v = to_float4(reinterpret_cast<const half4*>(partial)[src_idx / 4]);
    }
    store_output(output, dst_type, dst_idx, v);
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

__device__ __forceinline__ Half8 load_half8(const half* ptr) {
    if (reinterpret_cast<uintptr_t>(ptr) % alignof(Half8) == 0) {
        return *reinterpret_cast<const Half8*>(ptr);
    }
    const auto* halves = reinterpret_cast<const half4*>(ptr);
    return {halves[0], halves[1]};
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

__device__ __forceinline__ Half8 load_input8(const void* input, ScalarType type, int64_t idx) {
    if (type == FP16) return load_half8(static_cast<const half*>(input) + idx);
    if (type == BF16) {
        const auto* ptr = static_cast<const __nv_bfloat16*>(input) + idx;
        if (reinterpret_cast<uintptr_t>(ptr) % alignof(uint4) == 0) {
            const uint4 v = *reinterpret_cast<const uint4*>(ptr);
            return {{bf16_pair_to_half2(v.x), bf16_pair_to_half2(v.y)},
                    {bf16_pair_to_half2(v.z), bf16_pair_to_half2(v.w)}};
        }
    }
    return {load_input(input, type, idx), load_input(input, type, idx + 4)};
}

__device__ __forceinline__ half4 pack_scaled_had(float4 v) {
    return {__floats2half2_rn(v.x * had_scale, v.y * had_scale),
            __floats2half2_rn(v.z * had_scale, v.w * had_scale)};
}

__device__ __forceinline__ float4 had_half_warp(float4 v, int lane) {
    #pragma unroll
    for (int step = 1; step < 16; step *= 2) {
        const unsigned sign = (lane & step) ? 0x80000000u : 0u;
        v = {
            __uint_as_float(__float_as_uint(v.x) ^ sign) + __shfl_xor_sync(0xffffffffu, v.x, step),
            __uint_as_float(__float_as_uint(v.y) ^ sign) + __shfl_xor_sync(0xffffffffu, v.y, step),
            __uint_as_float(__float_as_uint(v.z) ^ sign) + __shfl_xor_sync(0xffffffffu, v.z, step),
            __uint_as_float(__float_as_uint(v.w) ^ sign) + __shfl_xor_sync(0xffffffffu, v.w, step),
        };
    }
    return v;
}

__device__ __forceinline__ Half8 rotate_input8(Half8 x, Half8 scale, int lane) {
    const float4 lo = had4(to_float4({__hmul2(x.lo.x, scale.lo.x), __hmul2(x.lo.y, scale.lo.y)}));
    const float4 hi = had4(to_float4({__hmul2(x.hi.x, scale.hi.x), __hmul2(x.hi.y, scale.hi.y)}));
    const float4 even = {lo.x + hi.x, lo.y + hi.y, lo.z + hi.z, lo.w + hi.w};
    const float4 odd  = {-hi.x + lo.x, -hi.y + lo.y, -hi.z + lo.z, -hi.w + lo.w};
    return {pack_scaled_had(had_half_warp(even, lane)), pack_scaled_had(had_half_warp(odd, lane))};
}

__device__ __forceinline__ unsigned token_slot_mask(const int* ids, int top_k, int expert) {
    unsigned mask = 0;
    for (int slot = 0; slot < top_k; ++slot) mask |= unsigned(ids[slot] == expert) << slot;
    return mask;
}

// -----------------------------------------------------------------------------
// Stage 1A (Primary Persistent Path): 1-CTA Worklist Builder ONLY (zero d_moe_rot!)
// -----------------------------------------------------------------------------

template <typename Id, int routing_threads>
__global__ __launch_bounds__(routing_threads) void build_decode_worklist_only(
    const Id* ids, Batch batch, Worklist* worklist) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int slots = batch.rows * batch.top_k;

    __shared__ int local_ids[routing_threads];
    __shared__ unsigned totals_per_warp[routing_threads / 32];
    __shared__ unsigned int s_inv_cnt;

    if (tid == 0) {
        st_global_cg_u32(&worklist->pers_next_up, 0u);
        st_global_cg_u32(&worklist->pers_ready_tail, 0u);
        st_global_cg_u32(&worklist->pers_next_down, 0u);
        st_global_cg_u32(&worklist->pers_invalid_count, 0u);
        s_inv_cnt = 0u;
    }
    for (int i = tid; i < slots; i += routing_threads) {
        st_global_cg_u32(&worklist->pers_up_done[i], 0u);
        st_global_cg_u32(&worklist->pers_ready_q[i], 0u);
    }

    const bool one_warp = slots <= 32;
    if (!one_warp || warp == 0) {
        const Id id = tid < slots ? ids[tid] : -1;
        const int expert = id >= 0 && id < batch.experts ? int(id) : -1;
        if (!one_warp) {
            local_ids[tid] = expert;
            __syncthreads();
            if (tid < slots && expert < 0) {
                const unsigned int pos = atomicAdd(&s_inv_cnt, 1u);
                worklist->pers_invalid_routes[pos] = static_cast<uint8_t>(tid);
            }
        } else {
            const unsigned inv_mask = __ballot_sync(0xffffffffu, tid < slots && expert < 0);
            if (inv_mask != 0u && lane == 0) {
                unsigned m = inv_mask;
                unsigned cnt = 0u;
                while (m) {
                    const int r = __ffs(m) - 1;
                    m &= m - 1u;
                    worklist->pers_invalid_routes[cnt++] = static_cast<uint8_t>(r);
                }
                st_global_cg_u32(&worklist->pers_invalid_count, cnt);
            }
        }

        const unsigned peers = __match_any_sync(0xffffffffu, expert);
        bool leader = expert >= 0 && lane == __ffs(peers) - 1;
        for (int i = 0; leader && i < warp * 32; ++i) {
            leader = local_ids[i] != expert;
        }
        const unsigned slot_bits = (1u << batch.top_k) - 1;
        uint64_t tokens = 0;
        if (leader && one_warp) {
            for (unsigned routes = peers; routes;) {
                const int token = (__ffs(routes) - 1) / batch.top_k;
                tokens |= uint64_t{1} << token;
                routes &= ~(slot_bits << (token * batch.top_k));
            }
        } else if (leader) {
            for (int token = tid / batch.top_k; token < batch.rows; ++token) {
                const unsigned mask = token_slot_mask(local_ids + token * batch.top_k, batch.top_k, expert);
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
                st_global_cg_u32(&worklist->pers_invalid_count, s_inv_cnt);
            }
            for (int i = 0; i < warp; ++i) end += totals_per_warp[i];
            if (tid == routing_threads - 1) worklist->active = end / route_count_radix;
        }
        if (leader) {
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
                const int token_start = token * batch.top_k;
                const unsigned mask = one_warp ? (peers >> token_start) & slot_bits
                    : token_slot_mask(local_ids + token_start, batch.top_k, expert);
                worklist->route_tokens[route] = token;
                worklist->route_slots[route] = __ffs(mask) - 1;
                worklist->route_slot_masks[route] = mask;
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Stage 1B (Non-persistent fallback): Worklist Builder + Input Hadamard Rotation
// -----------------------------------------------------------------------------

template <typename Id, int routing_threads, int rotation_n, bool shared_suh = false, bool direct_tx = false>
__global__ __launch_bounds__(routing_threads) void build_decode_worklist(
    const void* input, const Id* ids, Batch batch, const half* const* up_suh, Worklist* worklist,
    half* rotated, OutputTarget out_tgt, const void* shared_partial, ScalarType shared_type) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int slots = batch.rows * batch.top_k;
    __shared__ unsigned int s_tx_slot;
    const uint32_t tx_slot = resolve_tx_slot_prologue<direct_tx>(out_tgt, &s_tx_slot, tid);
    void* const output = materialize_output_ptr<direct_tx>(out_tgt, tx_slot);
    if (blockIdx.x == 0) {
        if (batch.rows <= short_rows) {
            if (tid == 0) {
                st_global_cg_u32(&worklist->pers_next_up, 0u);
                st_global_cg_u32(&worklist->pers_ready_tail, 0u);
                st_global_cg_u32(&worklist->pers_next_down, 0u);
                st_global_cg_u32(&worklist->pers_invalid_count, 0u);
            }
            for (int i = tid; i < slots; i += routing_threads) {
                st_global_cg_u32(&worklist->pers_up_done[i], 0u);
                st_global_cg_u32(&worklist->pers_ready_q[i], 0u);
            }
        }
        __shared__ int local_ids[routing_threads];
        __shared__ unsigned totals_per_warp[routing_threads / 32];
        const bool one_warp = slots <= 32;
        if (one_warp && warp != 0) return;
        const Id id = tid < slots ? ids[tid] : -1;
        const int expert = id >= 0 && id < batch.experts ? int(id) : -1;
        if (!one_warp) {
            local_ids[tid] = expert;
            __syncthreads();
        }

        const unsigned peers = __match_any_sync(0xffffffffu, expert);
        bool leader = expert >= 0 && lane == __ffs(peers) - 1;
        for (int i = 0; leader && i < warp * 32; ++i) {
            leader = local_ids[i] != expert;
        }
        const unsigned slot_bits = (1u << batch.top_k) - 1;
        uint64_t tokens = 0;
        if (leader && one_warp) {
            for (unsigned routes = peers; routes;) {
                const int token = (__ffs(routes) - 1) / batch.top_k;
                tokens |= uint64_t{1} << token;
                routes &= ~(slot_bits << (token * batch.top_k));
            }
        } else if (leader) {
            for (int token = tid / batch.top_k; token < batch.rows; ++token) {
                const unsigned mask = token_slot_mask(local_ids + token * batch.top_k, batch.top_k, expert);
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
            const int token_start = token * batch.top_k;
            const unsigned mask = one_warp ? (peers >> token_start) & slot_bits
                : token_slot_mask(local_ids + token_start, batch.top_k, expert);
            worklist->route_tokens[route] = token;
            worklist->route_slots[route] = __ffs(mask) - 1;
            worklist->route_slot_masks[route] = mask;
        }
        return;
    }

    constexpr int lanes_per_warp = 32;
    constexpr int cols_per_lane = rotation_n / lanes_per_warp;
    const int hidden_tiles = batch.hidden / rotation_n;
    const int tile = (blockIdx.x - 1) * (routing_threads / 32) + warp;
    const int route = tile / hidden_tiles;
    const int col = (tile % hidden_tiles) * rotation_n + cols_per_lane * lane;
    if constexpr (shared_suh) {
        if (route >= batch.rows) {
            const int token = route - batch.rows;
            if (shared_partial && token < batch.rows) {
                #pragma unroll
                for (int i = 0; i < cols_per_lane; i += 4) {
                    copy_shared_partial(shared_partial, shared_type, int64_t(token) * batch.hidden + col + i,
                                        output, batch.output_type, batch.output_index(token, -1, col + i));
                }
            }
            return;
        }
        const int token = route;
        for (int s = 0; s < batch.top_k; ++s) {
            const Id eid = ids[token * batch.top_k + s];
            if (eid < 0 || eid >= batch.experts) {
                #pragma unroll
                for (int i = 0; i < cols_per_lane; i += 4) {
                    store_output(output, batch.output_type, batch.output_index(token, s, col + i), {});
                }
            }
        }
        const int64_t input_idx = int64_t(token) * batch.hidden + col;
        half* dst = rotated + input_idx;
        const half* suh0 = up_suh[0];
        if constexpr (rotation_n == wide_block_n) {
            *reinterpret_cast<Half8*>(dst) = rotate_input8(load_input8(input, batch.input_type, input_idx),
                                                           load_half8(suh0 + col), lane);
        } else {
            const half4 x = load_input(input, batch.input_type, input_idx);
            const half4 scale = *reinterpret_cast<const half4*>(suh0 + col);
            const float4 v = had128(to_float4({__hmul2(x.x, scale.x), __hmul2(x.y, scale.y)}), lane);
            *reinterpret_cast<half4*>(dst) = {__floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w)};
        }
        return;
    }

    if (route >= slots) {
        const int token = route - slots;
        if (shared_partial && token < batch.rows) {
            #pragma unroll
            for (int i = 0; i < cols_per_lane; i += 4) {
                copy_shared_partial(shared_partial, shared_type, int64_t(token) * batch.hidden + col + i,
                                    output, batch.output_type, batch.output_index(token, -1, col + i));
            }
        }
        return;
    }
    const int token = route / batch.top_k;
    const int slot = route % batch.top_k;
    const Id expert = ids[route];
    if (expert < 0 || expert >= batch.experts) {
        #pragma unroll
        for (int i = 0; i < cols_per_lane; i += 4) {
            store_output(output, batch.output_type, batch.output_index(token, slot, col + i), {});
        }
        return;
    }
    for (int prior = 0; prior < slot; ++prior) {
        if (ids[token * batch.top_k + prior] == expert) return;
    }

    const int64_t input_idx = int64_t(token) * batch.hidden + col;
    half* dst = rotated + int64_t(route) * batch.hidden + col;
    if constexpr (rotation_n == wide_block_n) {
        *reinterpret_cast<Half8*>(dst) = rotate_input8(load_input8(input, batch.input_type, input_idx),
                                                       load_half8(up_suh[expert] + col), lane);
    } else {
        const half4 x = load_input(input, batch.input_type, input_idx);
        const half4 scale = *reinterpret_cast<const half4*>(up_suh[expert] + col);
        const float4 v = had128(to_float4({__hmul2(x.x, scale.x), __hmul2(x.y, scale.y)}), lane);
        *reinterpret_cast<half4*>(dst) = {__floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w)};
    }
}

// -----------------------------------------------------------------------------
// Stage 2: 2.5-bpw `mul1` Streaming Tensor-Core Tile Projection
// -----------------------------------------------------------------------------

template <int pipe_k>
__device__ __forceinline__ int swizzle_a_col(int row, int col) {
    if constexpr (pipe_k == 64) return col ^ (row & 7);
    return col ^ ((row >> 1) & 3);
}

template <int tile_n, int pipe_k, int pipe_stages, bool stream_weights,
          bool shared_input = false, bool pdl_wait_input = false>
__device__ __forceinline__ void project_tile_25bpw(
    const half* input, const uint16_t* weight, const Worklist* worklist, int count, int offset, int top_k,
    int k, int n, int n0, int4* shared, int sk_idx = 0, int sk_total = 1) {
    constexpr int a_cols = pipe_k / 8;
    constexpr int a_vectors = mma_rows * a_cols;
    constexpr int n_tiles = tile_n / 16;
    constexpr int n_warp_tiles = n_tiles / warps;
    constexpr int b_vectors_per_k_tile = n_tiles * tile_int4s_25;
    constexpr int b_vectors = (pipe_k / 16) * b_vectors_per_k_tile;
    static_assert(pipe_k == 32 || pipe_k == 64);
    static_assert(n_tiles % warps == 0 && b_vectors <= threads);

    int tid = threadIdx.x;
    asm("" : "+r"(tid));
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int a_row = tid / a_cols;
    const int a_col = tid % a_cols;
    const int a_sh_off = a_row * a_cols + swizzle_a_col<pipe_k>(a_row, a_col);
    int4* const shared_b = shared + pipe_stages * a_vectors;

    const int4* a_src = nullptr;
    if (a_row < count) {
        const int route = shared_input ? int(worklist->route_tokens[offset + a_row])
                                       : worklist->flat_route(offset + a_row, top_k);
        a_src = reinterpret_cast<const int4*>(input + int64_t(route) * k) + a_col;
    } else if (tid < a_vectors) {
        #pragma unroll
        for (int s = 0; s < pipe_stages; ++s) {
            shared[s * a_vectors + a_sh_off] = {};
        }
    }

    const int b_k_stride = (n / 16) * tile_int4s_25;
    const int b_thread_offset = (tid / b_vectors_per_k_tile) * b_k_stride + tid % b_vectors_per_k_tile;
    const auto* b_src_thr = reinterpret_cast<const int4*>(weight) + (n0 / 16) * tile_int4s_25 + b_thread_offset;
    const int b_step_stride = (pipe_k / 16) * b_k_stride;
    const int steps = k / pipe_k;
    const int step_begin = (sk_total == 1) ? 0 : (steps * sk_idx) / sk_total;
    const int step_end   = (sk_total == 1) ? steps : (steps * (sk_idx + 1)) / sk_total;

    auto issue_a_stage = [&](int step, int stage) {
        if (step < step_end && a_src) {
            cp_async(shared + stage * a_vectors + a_sh_off, a_src + step * a_cols);
        }
    };
    auto issue_b_stage = [&](int step, int stage) {
        if (step < step_end && tid < b_vectors) {
            int4* dst = shared_b + stage * b_vectors + tid;
            const int4* src = b_src_thr + step * b_step_stride;
            if constexpr (stream_weights) copy_streaming_weight(dst, src);
            else cp_async(dst, src);
        }
    };
    auto issue_stage = [&](int step, int stage) {
        issue_a_stage(step, stage);
        issue_b_stage(step, stage);
        cp_async_fence();
    };

    if constexpr (pdl_wait_input) {
        #pragma unroll
        for (int s = 0; s < pipe_stages - 1; ++s) issue_b_stage(step_begin + s, s);
        cp_async_fence();
        pdl_wait();
        #pragma unroll
        for (int s = 0; s < pipe_stages - 1; ++s) {
            issue_a_stage(step_begin + s, s);
            cp_async_fence();
        }
    } else {
        #pragma unroll
        for (int s = 0; s < pipe_stages - 1; ++s) issue_stage(step_begin + s, s);
    }

    const uint32_t dq_pk = make_dq25_lane_pack(lane);
    FragC acc[n_warp_tiles][2] = {};
    const int ld_row = lane & 15;
    const int ld_col = lane >> 4;
    for (int step = step_begin; step < step_end; ++step) {
        const int rel = step - step_begin;
        const int cur = rel % pipe_stages;
        const int next = step + pipe_stages - 1;
        cp_async_wait<pipe_stages - 2>();
        __syncthreads();
        issue_stage(next, (rel + pipe_stages - 1) % pipe_stages);

        const int4* a_stage = shared + cur * a_vectors;
        const auto* b_stage = reinterpret_cast<const uint16_t*>(shared_b + cur * b_vectors);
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
    }
    cp_async_wait<0>();
    __syncthreads();

    // Reuse SMEM for swizzled FP32 MMA -> Hadamard epilogue handoff.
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

template <int tile_n>
__device__ __forceinline__ float4 had_projected(const int4* shared, int row, int lane, int stripe = 0) {
    const int col = (4 * lane) ^ ((row & 3) * 8);
    return had128(reinterpret_cast<const float4*>(shared)[(row * tile_n + stripe * block_n + col) / 4], lane);
}

__device__ __forceinline__ float relu2_scaled(float v, float up, float down) {
    const float pos = fmaxf(v * up, 0.0f);
    return (pos * pos) * down;
}

// Compile-time SMEM sizing helper (exact 16,384 B for persistent UP + DOWN -> 4 CTAs/SM = 64 KiB SMEM).
template <int tile_n, int pipe_k, int pipe_stages>
constexpr int proj_smem_bytes_25bpw() {
    constexpr int a_bytes = mma_rows * pipe_k * int(sizeof(half));
    constexpr int b_bytes = (pipe_k / 16) * (tile_n / 16) * tile_words_25 * int(sizeof(uint16_t));
    constexpr int pipe_bytes = pipe_stages * (a_bytes + b_bytes);
    constexpr int out_bytes = mma_rows * tile_n * int(sizeof(float));
    return pipe_bytes > out_bytes ? pipe_bytes : out_bytes;
}

// UP: pipe_k=64, 3 stages -> 3 * (2048 + 2560) = 13,824 B <= 16,384 B (overrideable at compile time).
#ifndef ERGO_MOE_V2_UP_PIPE_K
#define ERGO_MOE_V2_UP_PIPE_K 64
#endif
#ifndef ERGO_MOE_V2_UP_STAGES
#define ERGO_MOE_V2_UP_STAGES 3
#endif
// DOWN: tile_n=256, pipe_k=32, 4 stages -> 4 * (1024 + 2560) = 14,336 B, output = 16,384 B.
#ifndef ERGO_MOE_V2_DN_STAGES
#define ERGO_MOE_V2_DN_STAGES 4
#endif

constexpr int kUpPipeK  = ERGO_MOE_V2_UP_PIPE_K;
constexpr int kUpStages = ERGO_MOE_V2_UP_STAGES;
constexpr int kDnStages = ERGO_MOE_V2_DN_STAGES;

// -----------------------------------------------------------------------------
// Non-persistent UP / Split-K UP / DOWN kernels (M=1 Split-K+PDL & M>16 fallback)
// -----------------------------------------------------------------------------

template <int tile_n, int pipe_k, int pipe_stages, bool shared_input, bool pdl_signal>
__global__ __launch_bounds__(threads, 4) void decode_up_relu2_sm121_v2_25bpw(
    const half* input, const Worklist* worklist, Batch batch, Projection up,
    const half* const* down_suh, half* activated) {
    extern __shared__ int4 shared[];
    const int w = blockIdx.y;
    if (w >= worklist->active) {
        if constexpr (pdl_signal) pdl_launch_dependents();
        return;
    }
    const int expert = worklist->item_expert[w];
    const int count  = worklist->item_count[w];
    const int offset = worklist->item_offset[w];
    const int n0     = blockIdx.x * tile_n;

    project_tile_25bpw<tile_n, pipe_k, pipe_stages, true, shared_input, false>(
        input, up.trellis[expert], worklist, count, offset,
        batch.top_k, batch.hidden, batch.inter, n0, shared);
    if constexpr (pdl_signal) pdl_launch_dependents();

    constexpr int stripes = tile_n / block_n;
    const int warp   = threadIdx.x / 32;
    const int row0   = warp / stripes;
    const int stripe = warp % stripes;
    if (row0 >= count) return;
    const int lane = threadIdx.x & 31;
    const int col  = n0 + stripe * block_n + 4 * lane;
    const float4 us = to_float4(load_half4_v2(up.svh[expert] + col));
    const float4 ds = to_float4(load_half4_v2(down_suh[expert] + col));
    for (int row = row0; row < count; row += warps / stripes) {
        const float4 u = had_projected<tile_n>(shared, row, lane, stripe);
        const float4 v = had128({
            relu2_scaled(u.x, us.x, ds.x), relu2_scaled(u.y, us.y, ds.y),
            relu2_scaled(u.z, us.z, ds.z), relu2_scaled(u.w, us.w, ds.w),
        }, lane);
        const int route = worklist->flat_route(offset + row, batch.top_k);
        store_half4_v2(activated + int64_t(route) * batch.inter + col, v);
    }
}

template <bool shared_input, int SK>
__global__ __launch_bounds__(threads, 4) void decode_up_relu2_sm121_v2_25bpw_splitk(
    const half* input, const Worklist* worklist, Batch batch, Projection up,
    const half* const* down_suh, half* activated) {
    extern __shared__ int4 shared[];
    __shared__ int s_is_last;

    const int w = blockIdx.y;
    if (w >= worklist->active) {
        pdl_launch_dependents();
        return;
    }
    const int expert = worklist->item_expert[w];
    const int count  = worklist->item_count[w];
    const int offset = worklist->item_offset[w];
    const int n_tile = blockIdx.x;
    const int n0     = n_tile * block_n;
    const int sk_idx = blockIdx.z;

    project_tile_25bpw<block_n, kUpPipeK, kUpStages, true, shared_input, false>(
        input, up.trellis[expert], worklist, count, offset,
        batch.top_k, batch.hidden, batch.inter, n0, shared, sk_idx, SK);

    pdl_launch_dependents();

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int col  = n0 + 4 * lane;

    for (int row = warp; row < count; row += warps) {
        const int sw_col = (4 * lane) ^ ((row & 3) * 8);
        const float4 part = reinterpret_cast<const float4*>(shared)[(row * block_n + sw_col) / 4];
        st_global_cg_f4(&g_splitk_partials[sk_idx][offset + row][col], part);
    }

    __syncthreads();
    __threadfence();

    const int tile_id = w * splitk_max_ntiles + n_tile;
    if (threadIdx.x == 0) {
        const unsigned int prev = atomicAdd(&g_splitk_done[tile_id], 1u);
        if (prev == static_cast<unsigned int>(SK - 1)) {
            st_global_cg_u32(&g_splitk_done[tile_id], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    __threadfence();

    if (warp >= count) return;
    const float4 us = to_float4(load_half4_v2(up.svh[expert] + col));
    const float4 ds = to_float4(load_half4_v2(down_suh[expert] + col));
    for (int row = warp; row < count; row += warps) {
        float4 raw = ld_global_cg_f4(&g_splitk_partials[0][offset + row][col]);
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            const float4 p = ld_global_cg_f4(&g_splitk_partials[s][offset + row][col]);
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
        const int route = worklist->flat_route(offset + row, batch.top_k);
        store_half4_v2(activated + int64_t(route) * batch.inter + col, v);
    }
}

template <int tile_n, bool pdl_wait_input, bool direct_tx = false>
__global__ __launch_bounds__(threads, 4) void decode_down_scatter_sm121_v2_25bpw(
    const half* input, const Worklist* worklist, Batch batch, Projection down,
    const float* inv_scale_sq, OutputTarget out_tgt) {
    extern __shared__ int4 shared[];
    const uint32_t tx_slot = resolve_tx_slot_prologue<direct_tx>(
        out_tgt, reinterpret_cast<unsigned int*>(shared), threadIdx.x);
    const int w = blockIdx.y;
    if (w >= worklist->active) return;
    const int expert = worklist->item_expert[w];
    const int count  = worklist->item_count[w];
    const int offset = worklist->item_offset[w];
    const int n0     = blockIdx.x * tile_n;

    project_tile_25bpw<tile_n, 32, kDnStages, true, false, pdl_wait_input>(
        input, down.trellis[expert], worklist, count, offset,
        batch.top_k, batch.inter, batch.hidden, n0, shared);

    constexpr int stripes = tile_n / block_n;
    const int warp   = threadIdx.x / 32;
    const int row0   = warp / stripes;
    const int stripe = warp % stripes;
    if (row0 >= count) return;
    const int lane = threadIdx.x & 31;
    const float inv = inv_scale_sq ? inv_scale_sq[expert] : 1.0f;
    const int col = n0 + stripe * block_n + 4 * lane;
    const float4 scale = to_float4(load_half4_v2(down.svh[expert] + col));
    void* const output = materialize_output_ptr<direct_tx>(out_tgt, tx_slot);
    for (int row = row0; row < count; row += warps / stripes) {
        const float4 v = had_projected<tile_n>(shared, row, lane, stripe);
        const float4 result = {
            (v.x * scale.x) * inv, (v.y * scale.y) * inv,
            (v.z * scale.z) * inv, (v.w * scale.w) * inv,
        };
        const int token = worklist->route_tokens[offset + row];
        for (unsigned mask = worklist->route_slot_masks[offset + row]; mask; mask &= mask - 1) {
            store_output(output, batch.output_type, batch.output_index(token, __ffs(mask) - 1, col), result);
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 2 (Primary): Persistent Interleaved Fused UP (On-the-Fly Had128) -> DOWN
// -----------------------------------------------------------------------------

template <bool bf16_in>
__device__ __forceinline__ half4 load_input_fast(const void* input, ScalarType type, int64_t idx) {
    if constexpr (bf16_in) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(input) + idx / 4);
        return {bf16_pair_to_half2(u.x), bf16_pair_to_half2(u.y)};
    } else {
        return load_input_ldg(input, type, idx);
    }
}

// On-the-fly UP tile projection (tile_n=128, pipe_k=64, 4,096 B A + 4-stage 10,240 B B = 14,336 B <= 16,384 B):
//   - `top8 == true` (count <= 8, >99% of experts at M=1..16): 2-stage 8-row A in the same 4,096 B SMEM,
//     ldsm2 + mma_m16n8k16_f16_top8, eliminates the 3rd __syncthreads() per 128-col K block!
//   - `top8 == false` (count in 9..16): 1-stage 16-row A in 4,096 B SMEM, ldsm4 + ptx_mma_m16n8k16.
//   - Supports in-persistent Split-K via `(sk_idx, sk_total)` across 128-col K blocks.
template <bool bf16_in, bool top8>
__device__ __forceinline__ void project_up_tile_25bpw_onthefly(
    const void* raw_input, ScalarType input_type, const half* suh_ptr,
    const uint16_t* weight, const Worklist* worklist,
    int count, int offset, int k, int n, int n0, int4* shared,
    int sk_idx = 0, int sk_total = 1) {
    constexpr int tile_n = block_n;           // 128
    constexpr int pipe_k = 64;
    constexpr int a_cols = pipe_k / 8;        // 8 int4s per 64-col half
    constexpr int a_rows = top8 ? 8 : mma_rows;
    constexpr int a_half_vecs = a_rows * a_cols;    // 64 (top8) or 128 (full16)
    constexpr int a_stage_vecs = 2 * a_half_vecs;   // 128 (top8) or 256 (full16)
    constexpr int a_block_vecs = 256;               // 4,096 B (2 stages for top8, 1 stage for full16)
    constexpr int n_tiles = tile_n / 16;      // 8
    constexpr int b_vectors_per_k_tile = n_tiles * tile_int4s_25; // 40
    constexpr int b_vectors = (pipe_k / 16) * b_vectors_per_k_tile; // 160 int4s = 2,560 B
    constexpr int b_stages = 4;
    static_assert((a_block_vecs + b_stages * b_vectors) * int(sizeof(int4)) <= 16384);

    int tid  = threadIdx.x;
    asm("" : "+r"(tid));
    const int lane = tid & 31;
    const int warp = tid / 32;
    int4* const shared_b = shared + a_block_vecs;

    const int b_k_stride = (n / 16) * tile_int4s_25;
    const int b_thread_offset = (tid / b_vectors_per_k_tile) * b_k_stride + (tid % b_vectors_per_k_tile);
    const auto* b_src_thr = reinterpret_cast<const int4*>(weight) + (n0 / 16) * tile_int4s_25 + b_thread_offset;
    const int b_step_stride = (pipe_k / 16) * b_k_stride;
    const int num_blocks128 = k / 128;
    const int b_beg = (sk_total == 1) ? 0 : (num_blocks128 * sk_idx) / sk_total;
    const int b_end = (sk_total == 1) ? num_blocks128 : (num_blocks128 * (sk_idx + 1)) / sk_total;

    auto issue_b = [&](int step, int b_stage) {
        if (step < b_end * 2 && tid < b_vectors) {
            int4* dst = shared_b + b_stage * b_vectors + tid;
            const int4* src = b_src_thr + step * b_step_stride;
            copy_streaming_weight(dst, src);
        }
        cp_async_fence();
    };

    // Issue first THREE B stages immediately (4-stage pipeline -> 3 stages in flight!).
    const int step_beg = b_beg * 2;
    issue_b(step_beg + 0, 0);
    issue_b(step_beg + 1, 1);
    issue_b(step_beg + 2, 2);

    // Zero padding rows in A SMEM once in prologue.
    if constexpr (top8) {
        // tid = stage(1) | half(1) | row(3) | col(3) -> zeroes rows [count..7] in BOTH stages.
        if (((tid >> 3) & 7) >= count) {
            shared[tid] = {};
        }
    } else {
        const int z_row = tid >> 4;
        if (z_row >= count) {
            const int z_vec = tid & 15;
            const int off = (z_vec >> 3) * a_half_vecs + z_row * a_cols + (z_vec & 7);
            shared[off] = {};
        }
    }

    // Prologue: compute Had128 for block `b_beg` into stage 0 while B[0..2] stream from DRAM.
    if (warp < count) {
        const int k_col = b_beg * 128 + 4 * lane;
        const half4 scale = load_half4_v2(suh_ptr + k_col);
        int4* const half64 = shared + (lane >> 4) * a_half_vecs;
        const int c_sw_w = ((lane >> 1) & 7) ^ (warp & 7);
        const int sub_lane = lane & 1;
        if constexpr (top8) {
            const int tok = int(worklist->route_tokens[offset + warp]);
            const half4 x = load_input_fast<bf16_in>(raw_input, input_type, int64_t(tok) * k + k_col);
            const float4 v = had128(to_float4({__hmul2(x.x, scale.x), __hmul2(x.y, scale.y)}), lane);
            reinterpret_cast<uint2*>(half64 + warp * a_cols + c_sw_w)[sub_lane] = make_uint2(
                half2_to_u32(__floats2half2_rn(v.x, v.y)),
                half2_to_u32(__floats2half2_rn(v.z, v.w)));
        } else {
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
    }

    const uint32_t dq_pk = make_dq25_lane_pack(lane);
    FragC acc0 = {};
    FragC acc1 = {};
    const int ld_row = top8 ? (lane & 7) : (lane & 15);
    const int ld_col = top8 ? ((lane >> 3) & 1) : (lane >> 4);

    for (int b = b_beg; b < b_end; ++b) {
        const int rel_b = b - b_beg;
        const int step0 = b * 2;
        const int rel_step = rel_b * 2;
        const int s0 = rel_step & 3;
        const int s1 = (rel_step + 1) & 3;
        const int s3 = (rel_step + 3) & 3;
        const int s4 = (rel_step + 4) & 3;
        const int a_buf = top8 ? (rel_b & 1) : 0;

        // Half 0: K-step = 2*b (pure MMA + issue_b; 3 B-stages in flight!)
        cp_async_wait<2>();
        __syncthreads();
        issue_b(step0 + 3, s3);

        {
            const int4* a_stage = shared + a_buf * a_stage_vecs;
            const auto* b_stage = reinterpret_cast<const uint16_t*>(shared_b + s0 * b_vectors);
            #pragma unroll
            for (int sub_k = 0; sub_k < 4; ++sub_k) {
                const int a_sw = swizzle_a_col<pipe_k>(ld_row, ld_col + sub_k * 2);
                FragB b0, b1;
                const int packed_tile = sub_k * n_tiles + warp;
                const auto* packed = reinterpret_cast<const uint32_t*>(b_stage + packed_tile * tile_words_25);
                if constexpr (top8) {
                    uint32_t a0, a2;
                    ldsm2(a0, a2, a_stage + ld_row * a_cols + a_sw);
                    dq8_25bpw_mul1(packed, dq_pk, b0, b1);
                    mma_m16n8k16_f16_top8(a0, a2, b0, acc0[0], acc0[1]);
                    mma_m16n8k16_f16_top8(a0, a2, b1, acc1[0], acc1[1]);
                } else {
                    FragA a;
                    ldsm4(a, a_stage + ld_row * a_cols + a_sw);
                    dq8_25bpw_mul1(packed, dq_pk, b0, b1);
                    ptx_mma_m16n8k16(a, b0, acc0);
                    ptx_mma_m16n8k16(a, b1, acc1);
                }
            }
        }

        // Half 1: K-step = 2*b + 1 (issue_b first, then software-pipeline L2 loads for b+1 BEFORE MMAs!)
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
            const int4* a_stage = shared + a_buf * a_stage_vecs + a_half_vecs;
            const auto* b_stage = reinterpret_cast<const uint16_t*>(shared_b + s1 * b_vectors);
            #pragma unroll
            for (int sub_k = 0; sub_k < 4; ++sub_k) {
                const int a_sw = swizzle_a_col<pipe_k>(ld_row, ld_col + sub_k * 2);
                FragB b0, b1;
                const int packed_tile = sub_k * n_tiles + warp;
                const auto* packed = reinterpret_cast<const uint32_t*>(b_stage + packed_tile * tile_words_25);
                if constexpr (top8) {
                    uint32_t a0, a2;
                    ldsm2(a0, a2, a_stage + ld_row * a_cols + a_sw);
                    dq8_25bpw_mul1(packed, dq_pk, b0, b1);
                    mma_m16n8k16_f16_top8(a0, a2, b0, acc0[0], acc0[1]);
                    mma_m16n8k16_f16_top8(a0, a2, b1, acc1[0], acc1[1]);
                } else {
                    FragA a;
                    ldsm4(a, a_stage + ld_row * a_cols + a_sw);
                    dq8_25bpw_mul1(packed, dq_pk, b0, b1);
                    ptx_mma_m16n8k16(a, b0, acc0);
                    ptx_mma_m16n8k16(a, b1, acc1);
                }
            }
        }

        if (b + 1 < b_end) {
            if constexpr (top8) {
                // 2-stage 8-row A: write Had128(b+1) directly into next_a_buf with ZERO 3rd __syncthreads()!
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
                    const uint2 u_out0 = make_uint2(
                        half2_to_u32(__floats2half2_rn(v.x, v.y)),
                        half2_to_u32(__floats2half2_rn(v.z, v.w)));
                    const int next_a_buf = a_buf ^ 1;
                    int4* const half64 = shared + next_a_buf * a_stage_vecs + (lane >> 4) * a_half_vecs;
                    const int c_sw_w = ((lane >> 1) & 7) ^ (warp & 7);
                    const int sub_lane = lane & 1;
                    reinterpret_cast<uint2*>(half64 + warp * a_cols + c_sw_w)[sub_lane] = u_out0;
                }
            } else {
                // 1-stage 16-row A: compute Had128(b+1) in registers BEFORE __syncthreads(), then store.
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
    }
    cp_async_wait<0>();
    __syncthreads();

    // Reuse SMEM for swizzled FP32 MMA -> Hadamard epilogue handoff (8,192 B).
    float* tile = reinterpret_cast<float*>(shared);
    const int group = lane / 4;
    if constexpr (top8) {
        if (group < count) {
            const int col0 = warp * 16 + (lane & 3) * 2;
            const int sw0  = col0 ^ ((group & 3) * 8);
            *reinterpret_cast<float2*>(tile + group * tile_n + sw0) = {acc0[0], acc0[1]};
            const int col1 = col0 + 8;
            const int sw1  = col1 ^ ((group & 3) * 8);
            *reinterpret_cast<float2*>(tile + group * tile_n + sw1) = {acc1[0], acc1[1]};
        }
    } else {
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
    }
    __syncthreads();
}

template <int dn_tile_n, bool direct_tx>
__device__ __forceinline__ void run_persistent_down_tile(
    const half* act, const Worklist* worklist, Batch batch, Projection down,
    const float* inv_scale_sq, OutputTarget out_tgt, uint32_t tx_slot,
    int item, int n0, int4* shared, int tid) {
    {
        const int expert = worklist->item_expert[item];
        const int count  = worklist->item_count[item];
        const int offset = worklist->item_offset[item];
        project_tile_25bpw<dn_tile_n, 32, kDnStages, true, false, false>(
            act, down.trellis[expert], worklist, count, offset,
            batch.top_k, batch.inter, batch.hidden, n0, shared);
    }

    constexpr int stripes = dn_tile_n / block_n;
    const int warp   = tid / 32;
    const int row0   = warp / stripes;
    const int stripe = warp % stripes;
    const int count  = worklist->item_count[item];
    if (row0 < count) {
        const int expert = worklist->item_expert[item];
        const int offset = worklist->item_offset[item];
        const int lane = tid & 31;
        const float inv = inv_scale_sq ? inv_scale_sq[expert] : 1.0f;
        const int col = n0 + stripe * block_n + 4 * lane;
        const float4 scale = to_float4(load_half4_v2(down.svh[expert] + col));
        void* const output = materialize_output_ptr<direct_tx>(out_tgt, tx_slot);
        for (int row = row0; row < count; row += warps / stripes) {
            const float4 v = had_projected<dn_tile_n>(shared, row, lane, stripe);
            const float4 result = {
                (v.x * scale.x) * inv, (v.y * scale.y) * inv,
                (v.z * scale.z) * inv, (v.w * scale.w) * inv,
            };
            const int token = worklist->route_tokens[offset + row];
            for (unsigned mask = worklist->route_slot_masks[offset + row]; mask; mask &= mask - 1) {
                store_output(output, batch.output_type, batch.output_index(token, __ffs(mask) - 1, col), result);
            }
        }
    }
    __syncthreads();
}

template <bool shared_suh, bool direct_tx, bool bf16_in>
__global__ __launch_bounds__(threads, 4) void decode_moe_persistent_sm121_v2_25bpw(
    const void* raw_input, Worklist* worklist, Batch batch, Projection up, Projection down,
    const float* inv_scale_sq, half* act, OutputTarget out_tgt,
    const void* shared_partial, ScalarType shared_type) {
    extern __shared__ int4 shared[];
    auto* s_ctl = reinterpret_cast<unsigned int*>(shared);

    const int tid = threadIdx.x;
    const uint32_t tx_slot = resolve_tx_slot_prologue<direct_tx>(out_tgt, s_ctl, tid);

    // Optional cooperative shared_partial copy (slot 0) when shared_partial != nullptr.
    // Runs BEFORE pdl_wait() so it overlaps with predecessor router / worklist builder!
    if (shared_partial != nullptr) {
        void* const output = materialize_output_ptr<direct_tx>(out_tgt, tx_slot);
        const int vecs_per_row = batch.hidden / 4;
        const int total_vecs = batch.rows * vecs_per_row;
        const int stride = gridDim.x * threads;
        for (int v = blockIdx.x * threads + tid; v < total_vecs; v += stride) {
            const int token = v / vecs_per_row;
            const int col = (v % vecs_per_row) * 4;
            copy_shared_partial(shared_partial, shared_type, int64_t(token) * batch.hidden + col,
                                output, batch.output_type, batch.output_index(token, -1, col));
        }
    }

    // Wait for predecessor (router or build_decode_worklist_only) before reading worklist.
    // Safe no-op if predecessor has no PDL trigger.
    pdl_wait();

    // Optional cooperative zeroing of any invalid expert slots (0 overhead when all routes valid).
    const unsigned int inv_cnt = ld_relaxed_gpu_u32(&worklist->pers_invalid_count);
    if (inv_cnt != 0u) {
        void* const output = materialize_output_ptr<direct_tx>(out_tgt, tx_slot);
        const int vecs_per_row = batch.hidden / 4;
        const int total_vecs = static_cast<int>(inv_cnt) * vecs_per_row;
        const int stride = gridDim.x * threads;
        for (int v = blockIdx.x * threads + tid; v < total_vecs; v += stride) {
            const int r = static_cast<int>(worklist->pers_invalid_routes[v / vecs_per_row]);
            const int token = r / batch.top_k;
            const int slot = r % batch.top_k;
            const int col = (v % vecs_per_row) * 4;
            store_output(output, batch.output_type, batch.output_index(token, slot, col), {});
        }
    }

    if (worklist->active <= 0) return;

    // Unified dual work-stealing loop: prefer ready DOWN tiles over UP tiles so d_moe_act stays 100% L2-hot!
    // Keep scheduler scalars inside `if (tid == 0)` so ZERO extra registers stay live across UP/DOWN K-loops.
    while (true) {
        if (tid == 0) {
            const int active = worklist->active;
            const int n_up_tiles = batch.inter / block_n;
            const bool can_sk_up = (active <= 16) &&
                                   (batch.rows * batch.top_k <= splitk_max_slots) &&
                                   (batch.inter <= splitk_max_inter) &&
                                   (batch.hidden >= 512) &&
                                   ((batch.hidden / 128) >= 3);
            const int sk_up = can_sk_up ? (active <= 8 ? 3 : 2) : 1;
            const unsigned int up_per_item = static_cast<unsigned int>(n_up_tiles * sk_up);
            const unsigned int total_up_tiles = static_cast<unsigned int>(active) * up_per_item;

            const bool dn_narrow = (active <= 16); // Wave 12: tile_n=128 DOWN extended to active <= 16 (sk_up=2 already covers <= 16)
            const int dn_tile_n = dn_narrow ? block_n : wide_block_n;
            const int n_down_tiles = batch.hidden / dn_tile_n;
            const unsigned int total_down_tiles = static_cast<unsigned int>(active * n_down_tiles);

            unsigned int kind = 2u; // 0=UP, 1=DOWN(256), 2=DONE, 3=DOWN(128)
            unsigned int item_out = 0u;
            unsigned int n0_out = 0u;
            unsigned int sk_pack_out = 0u;

            // 1. Lock-free Zero-Bubble Interleaved Early DOWN Dispatch (lowered thresholds: 48 UP / 32 DOWN):
            const unsigned int next_up_cur = ld_relaxed_gpu_u32(&worklist->pers_next_up);
            const unsigned int avail = ld_relaxed_gpu_u32(&worklist->pers_ready_tail) * static_cast<unsigned int>(n_down_tiles);
            const unsigned int cur_dn = ld_relaxed_gpu_u32(&worklist->pers_next_down);
            unsigned int dtile = total_down_tiles;
            if (next_up_cur + 48u <= total_up_tiles && cur_dn + 32u <= avail) {
                dtile = atomicAdd(&worklist->pers_next_down, 1u);
                if (dtile < total_down_tiles) {
                    kind = dn_narrow ? 3u : 1u;
                }
            }

            // 2. Otherwise try to claim an UP tile (with in-persistent Split-K when active <= 16).
            if (kind == 2u && next_up_cur < total_up_tiles) {
                const unsigned int utile = atomicAdd(&worklist->pers_next_up, 1u);
                if (utile < total_up_tiles) {
                    kind = 0u;
                    item_out = utile / up_per_item;
                    const unsigned int rem = utile % up_per_item;
                    const unsigned int n_tile = rem / static_cast<unsigned int>(sk_up);
                    const unsigned int sk_idx = rem % static_cast<unsigned int>(sk_up);
                    n0_out = n_tile * static_cast<unsigned int>(block_n);
                    sk_pack_out = (static_cast<unsigned int>(sk_up) << 8) | sk_idx;
                }
            }

            // 3. All UP tiles are already claimed -> claim remaining DOWN tile (or exit).
            if (kind == 2u) {
                dtile = atomicAdd(&worklist->pers_next_down, 1u);
                if (dtile < total_down_tiles) {
                    kind = dn_narrow ? 3u : 1u;
                }
            }

            // If DOWN was selected, wait briefly for its ready_q entry (guaranteed non-blocking).
            if (kind == 1u || kind == 3u) {
                const int q_idx = static_cast<int>(dtile) / n_down_tiles;
                unsigned int ready = ld_acquire_gpu_u32(&worklist->pers_ready_q[q_idx]);
                while (ready == 0u) {
                    __nanosleep(64);
                    ready = ld_acquire_gpu_u32(&worklist->pers_ready_q[q_idx]);
                }
                item_out = ready - 1u;
                n0_out = (dtile % static_cast<unsigned int>(n_down_tiles)) * static_cast<unsigned int>(dn_tile_n);
            }

            s_ctl[0] = kind;
            s_ctl[1] = item_out;
            s_ctl[2] = n0_out;
            s_ctl[3] = sk_pack_out;
        }
        __syncthreads();
        const unsigned int kind = s_ctl[0];
        const int item = static_cast<int>(s_ctl[1]);
        const int n0   = static_cast<int>(s_ctl[2]);
        const unsigned int sk_pack = s_ctl[3];
        __syncthreads();

        if (kind == 2u) break;

        if (kind == 0u) {
            const int sk_up  = static_cast<int>(sk_pack >> 8);
            const int sk_idx = static_cast<int>(sk_pack & 0xffu);
            // UP tile: on-the-fly Had128(x * up_suh) -> 2.5-bpw mul1 -> Had128 -> ReLU^2 * up_svh * down_suh -> Had128
            {
                const int expert = worklist->item_expert[item];
                const int count  = worklist->item_count[item];
                const int offset = worklist->item_offset[item];
                const half* suh_ptr = shared_suh ? up.suh[0] : up.suh[expert];

                if (count <= 8) {
                    project_up_tile_25bpw_onthefly<bf16_in, true>(
                        raw_input, batch.input_type, suh_ptr, up.trellis[expert], worklist,
                        count, offset, batch.hidden, batch.inter, n0, shared, sk_idx, sk_up);
                } else {
                    project_up_tile_25bpw_onthefly<bf16_in, false>(
                        raw_input, batch.input_type, suh_ptr, up.trellis[expert], worklist,
                        count, offset, batch.hidden, batch.inter, n0, shared, sk_idx, sk_up);
                }
            }

            const int warp  = tid / 32;
            const int lane  = tid & 31;
            const int count = worklist->item_count[item];
            const int col   = n0 + 4 * lane;

            if (sk_up == 1) {
                if (warp < count) {
                    const int expert = worklist->item_expert[item];
                    const int offset = worklist->item_offset[item];
                    const float4 us = to_float4(load_half4_v2(up.svh[expert] + col));
                    const float4 ds = to_float4(load_half4_v2(down.suh[expert] + col));
                    for (int row = warp; row < count; row += warps) {
                        const float4 u = had_projected<block_n>(shared, row, lane, 0);
                        const float4 v = had128({
                            relu2_scaled(u.x, us.x, ds.x), relu2_scaled(u.y, us.y, ds.y),
                            relu2_scaled(u.z, us.z, ds.z), relu2_scaled(u.w, us.w, ds.w),
                        }, lane);
                        const int route = worklist->flat_route(offset + row, batch.top_k);
                        store_half4_v2(act + int64_t(route) * batch.inter + col, v);
                    }
                }

                // SM70+ PTX memory model: __syncthreads() establishes CTA happens-before to tid==0;
                // tid==0's atom.acq_rel.gpu + st.release.gpu provides cumulative GPU-scope release!
                __syncthreads();
                if (tid == 0) {
                    const int n_up_tiles = batch.inter / block_n;
                    const unsigned int prev = atom_acq_rel_gpu_add_u32(&worklist->pers_up_done[item], 1u);
                    if (prev + 1u == static_cast<unsigned int>(n_up_tiles)) {
                        const unsigned int qpos = atomicAdd(&worklist->pers_ready_tail, 1u);
                        st_release_gpu_u32(&worklist->pers_ready_q[qpos], static_cast<unsigned int>(item + 1));
                    }
                }
            } else {
                // In-persistent Split-K UP: store partial -> lock-free GPU-scope acq_rel arrival -> last split reduces.
                const int offset = worklist->item_offset[item];
                for (int row = warp; row < count; row += warps) {
                    const int sw_col = (4 * lane) ^ ((row & 3) * 8);
                    const float4 part = reinterpret_cast<const float4*>(shared)[(row * block_n + sw_col) / 4];
                    st_global_cg_f4(&g_splitk_partials[sk_idx][offset + row][col], part);
                }
                __syncthreads();
                if (tid == 0) {
                    const int tile_id = item * splitk_max_ntiles + (n0 / block_n);
                    const unsigned int prev = atom_acq_rel_gpu_add_u32(&g_splitk_done[tile_id], 1u);
                    if (prev + 1u == static_cast<unsigned int>(sk_up)) {
                        st_global_cg_u32(&g_splitk_done[tile_id], 0u);
                        s_ctl[0] = 1u;
                    } else {
                        s_ctl[0] = 0u;
                    }
                }
                __syncthreads();
                if (s_ctl[0] != 0u) {
                    if (warp < count) {
                        const int expert = worklist->item_expert[item];
                        const float4 us = to_float4(load_half4_v2(up.svh[expert] + col));
                        const float4 ds = to_float4(load_half4_v2(down.suh[expert] + col));
                        for (int row = warp; row < count; row += warps) {
                            float4 raw = ld_global_cg_f4(&g_splitk_partials[0][offset + row][col]);
                            for (int s = 1; s < sk_up; ++s) {
                                const float4 p = ld_global_cg_f4(&g_splitk_partials[s][offset + row][col]);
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
                            const int route = worklist->flat_route(offset + row, batch.top_k);
                            store_half4_v2(act + int64_t(route) * batch.inter + col, v);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        const int n_up_tiles = batch.inter / block_n;
                        const unsigned int prev = atom_acq_rel_gpu_add_u32(&worklist->pers_up_done[item], 1u);
                        if (prev + 1u == static_cast<unsigned int>(n_up_tiles)) {
                            const unsigned int qpos = atomicAdd(&worklist->pers_ready_tail, 1u);
                            st_release_gpu_u32(&worklist->pers_ready_q[qpos], static_cast<unsigned int>(item + 1));
                        }
                    }
                }
                __syncthreads();
            }
        } else if (kind == 1u) {
            run_persistent_down_tile<wide_block_n, direct_tx>(
                act, worklist, batch, down, inv_scale_sq, out_tgt, tx_slot, item, n0, shared, tid);
        } else {
            run_persistent_down_tile<block_n, direct_tx>(
                act, worklist, batch, down, inv_scale_sq, out_tgt, tx_slot, item, n0, shared, tid);
        }
    }
}

// -----------------------------------------------------------------------------
// Host launch wrappers
// -----------------------------------------------------------------------------

template <typename Id, int rotation_n, bool shared_suh, bool direct_tx>
void launch_worklist(const void* input, const void* ids, Batch batch, const half* const* up_suh,
                     Worklist* worklist, half* rotated, OutputTarget out_tgt,
                     const void* shared_partial, ScalarType shared_type, cudaStream_t stream) {
    const int slots = batch.rows * batch.top_k;
    const int routes = shared_suh
        ? batch.rows * (1 + (shared_partial != nullptr))
        : batch.rows * (batch.top_k + (shared_partial != nullptr));
    const int tiles = routes * (batch.hidden / rotation_n);
    auto launch = [&](auto thread_count) {
        constexpr int routing_threads = decltype(thread_count)::value;
        constexpr int rotate_warps = routing_threads / 32;
        const int blocks = 1 + (tiles + rotate_warps - 1) / rotate_warps;
        build_decode_worklist<Id, routing_threads, rotation_n, shared_suh, direct_tx><<<blocks, routing_threads, 0, stream>>>(
            input, static_cast<const Id*>(ids), batch, up_suh, worklist, rotated, out_tgt, shared_partial, shared_type);
    };
    if (slots <= 128) {
        launch(std::integral_constant<int, 128>{});
    } else if (slots <= 256) {
        launch(std::integral_constant<int, 256>{});
    } else {
        launch(std::integral_constant<int, 512>{});
    }
}

template <bool shared_suh, bool direct_tx>
cudaError_t launch_nonpersistent_projections_25bpw(
    Batch batch, Projection up, Projection down,
    const float* inv_scale_sq, const Worklist* worklist,
    const half* rotated, half* act, OutputTarget out_tgt, cudaStream_t stream) {
    const int slots = batch.rows * batch.top_k;
    const int distinct = batch.experts < slots ? batch.experts : slots;
    const int max_items = distinct + (slots - distinct) / mma_rows;

    constexpr int up_smem_128 = proj_smem_bytes_25bpw<block_n, kUpPipeK, kUpStages>();
    constexpr int dn_smem_256 = proj_smem_bytes_25bpw<wide_block_n, 32, kDnStages>();
    constexpr int dn_smem_128 = proj_smem_bytes_25bpw<block_n, 32, kDnStages>();

    if (batch.rows <= short_rows) {
        const int sk_mode = moe_splitk_mode();
        const bool use_splitk =
            ((sk_mode == 1 && batch.rows == 1) || (sk_mode >= 2 && batch.rows <= 8)) &&
            slots <= splitk_max_slots &&
            max_items <= splitk_max_slots &&
            batch.inter <= splitk_max_inter &&
            batch.hidden >= 512;
        if (use_splitk) {
            if (batch.rows == 1) {
                decode_up_relu2_sm121_v2_25bpw_splitk<shared_suh, 3>
                    <<<dim3(batch.inter / block_n, max_items, 3), threads, up_smem_128, stream>>>(
                        rotated, worklist, batch, up, down.suh, act);
            } else {
                decode_up_relu2_sm121_v2_25bpw_splitk<shared_suh, 2>
                    <<<dim3(batch.inter / block_n, max_items, 2), threads, up_smem_128, stream>>>(
                        rotated, worklist, batch, up, down.suh, act);
            }
        } else {
            decode_up_relu2_sm121_v2_25bpw<block_n, kUpPipeK, kUpStages, shared_suh, true>
                <<<dim3(batch.inter / block_n, max_items), threads, up_smem_128, stream>>>(
                    rotated, worklist, batch, up, down.suh, act);
        }
        auto err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        const int use_pdl = moe_pdl_enabled();
        if (batch.hidden % wide_block_n == 0) {
            return launch_pdl(
                decode_down_scatter_sm121_v2_25bpw<wide_block_n, true, direct_tx>,
                dim3(batch.hidden / wide_block_n, max_items),
                dim3(threads),
                dn_smem_256,
                stream,
                use_pdl,
                act, worklist, batch, down, inv_scale_sq, out_tgt);
        } else {
            return launch_pdl(
                decode_down_scatter_sm121_v2_25bpw<block_n, true, direct_tx>,
                dim3(batch.hidden / block_n, max_items),
                dim3(threads),
                dn_smem_128,
                stream,
                use_pdl,
                act, worklist, batch, down, inv_scale_sq, out_tgt);
        }
    }

    // M in [17..64]: 2-kernel path with wide N tiles when aligned.
    if (batch.inter % wide_block_n == 0) {
        decode_up_relu2_sm121_v2_25bpw<wide_block_n, 32, kDnStages, shared_suh, false>
            <<<dim3(batch.inter / wide_block_n, max_items), threads, dn_smem_256, stream>>>(
                rotated, worklist, batch, up, down.suh, act);
    } else {
        decode_up_relu2_sm121_v2_25bpw<block_n, kUpPipeK, kUpStages, shared_suh, false>
            <<<dim3(batch.inter / block_n, max_items), threads, up_smem_128, stream>>>(
                rotated, worklist, batch, up, down.suh, act);
    }
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (batch.hidden % wide_block_n == 0) {
        decode_down_scatter_sm121_v2_25bpw<wide_block_n, false, direct_tx>
            <<<dim3(batch.hidden / wide_block_n, max_items), threads, dn_smem_256, stream>>>(
                act, worklist, batch, down, inv_scale_sq, out_tgt);
    } else {
        decode_down_scatter_sm121_v2_25bpw<block_n, false, direct_tx>
            <<<dim3(batch.hidden / block_n, max_items), threads, dn_smem_128, stream>>>(
                act, worklist, batch, down, inv_scale_sq, out_tgt);
    }
    return cudaGetLastError();
}

template <bool shared_suh, bool direct_tx, bool prebuilt_worklist = false>
const char* launch_decode_moe_v2_25bpw(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act, OutputTarget out_tgt, const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int /*mul1*/, cudaStream_t stream) {
    if (rows < 1 || rows > max_rows || top_k < 1 || top_k > max_top_k || experts < 1 ||
        hidden < block_n || hidden % block_n || inter < block_n || inter % block_n ||
        hidden / block_n > 65535 || inter / block_n > 65535 ||
        slot_offset < 0 || slot_offset > 1 ||
        input_type < FP16 || input_type > FP32 || output_type < FP16 || output_type > FP32 ||
        (shared_partial && (slot_offset != 1 || shared_type < FP16 || shared_type > FP32)) ||
        (direct_tx && (!out_tgt.base || !out_tgt.d_gpu_sync))) {
        return "Invalid SM121 2.5-bpw decode dimensions or scalar type";
    }
    const Batch batch{rows, top_k, experts, hidden, inter, slot_offset,
                      static_cast<ScalarType>(input_type), static_cast<ScalarType>(output_type)};
    const Projection up{up_trellis, up_suh, up_svh, up_bits};
    const Projection down{down_trellis, down_suh, down_svh, down_bits};
    auto* worklist = reinterpret_cast<Worklist*>(work);

    const int pers_mode = moe_persistent_mode();
    const bool use_persistent =
        (batch.rows <= short_rows) &&
        ((pers_mode == 1 && batch.rows >= 2) || (pers_mode >= 2)) &&
        (batch.hidden % wide_block_n == 0);

    if (use_persistent) {
        const int use_pdl = moe_pdl_enabled();
        cudaError_t err = cudaSuccess;
        // Skip 1-CTA worklist builder if caller pre-built `worklist` (e.g. via router_mma_sm121.cuh)
        // indicated by `ids == nullptr` or `prebuilt_worklist == true`.
        if (!prebuilt_worklist && ids != nullptr) {
            if (ids_i64) {
                build_decode_worklist_only<int64_t, 128><<<1, 128, 0, stream>>>(
                    static_cast<const int64_t*>(ids), batch, worklist);
            } else {
                build_decode_worklist_only<int32_t, 128><<<1, 128, 0, stream>>>(
                    static_cast<const int32_t*>(ids), batch, worklist);
            }
            err = cudaGetLastError();
        }
        if (err == cudaSuccess) {
            constexpr int dn_smem_256 = proj_smem_bytes_25bpw<wide_block_n, 32, kDnStages>();
            constexpr int pers_smem = dn_smem_256 > 16384 ? dn_smem_256 : 16384;
            if (batch.input_type == BF16) {
                err = launch_pdl(
                    decode_moe_persistent_sm121_v2_25bpw<shared_suh, direct_tx, true>,
                    dim3(moe_persistent_ctas()),
                    dim3(threads),
                    pers_smem,
                    stream,
                    use_pdl,
                    input, worklist, batch, up, down, inv_scale_sq, act, out_tgt,
                    shared_partial, static_cast<ScalarType>(shared_type));
            } else {
                err = launch_pdl(
                    decode_moe_persistent_sm121_v2_25bpw<shared_suh, direct_tx, false>,
                    dim3(moe_persistent_ctas()),
                    dim3(threads),
                    pers_smem,
                    stream,
                    use_pdl,
                    input, worklist, batch, up, down, inv_scale_sq, act, out_tgt,
                    shared_partial, static_cast<ScalarType>(shared_type));
            }
        }
        return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
    }

    const bool use_wide_rot = (hidden % wide_block_n == 0) &&
                              (shared_suh ? (rows >= mma_rows) : (rows * top_k >= 16));
    const auto build = use_wide_rot
        ? (ids_i64 ? launch_worklist<int64_t, wide_block_n, shared_suh, direct_tx>
                   : launch_worklist<int32_t, wide_block_n, shared_suh, direct_tx>)
        : (ids_i64 ? launch_worklist<int64_t, block_n, shared_suh, direct_tx>
                   : launch_worklist<int32_t, block_n, shared_suh, direct_tx>);
    build(input, ids, batch, up.suh, worklist, rotated, out_tgt, shared_partial,
          static_cast<ScalarType>(shared_type), stream);
    auto err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = launch_nonpersistent_projections_25bpw<shared_suh, direct_tx>(
            batch, up, down, inv_scale_sq, worklist, rotated, act, out_tgt, stream);
    }
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

} // namespace

extern "C" int ergo_decode_moe_v2_25bpw_sm121_worklist_words() {
    return sizeof(Worklist) / sizeof(int);
}

extern "C" int spark_ergo_decode_moe_sm121_worklist_words() {
    return sizeof(Worklist) / sizeof(int);
}

extern "C" const char* ergo_decode_moe_v2_25bpw_sm121(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act, void* output, const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream) {
    const OutputTarget out_tgt{output, nullptr, 0};
    return launch_decode_moe_v2_25bpw<false, false>(
        input, ids, rows, top_k, experts, hidden, inter, up_trellis, up_suh, up_svh, up_bits,
        down_trellis, down_suh, down_svh, down_bits, inv_scale_sq, work, rotated, act, out_tgt,
        shared_partial, slot_offset, input_type, output_type, shared_type, ids_i64, mul1, stream);
}

extern "C" const char* ergo_decode_moe_v2_25bpw_sm121_direct_tx(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act,
    uint8_t* uma_tx_dev, const uint32_t* d_gpu_sync, size_t tx_slot_stride,
    const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream) {
    const OutputTarget out_tgt{uma_tx_dev, d_gpu_sync, tx_slot_stride};
    return launch_decode_moe_v2_25bpw<false, true>(
        input, ids, rows, top_k, experts, hidden, inter, up_trellis, up_suh, up_svh, up_bits,
        down_trellis, down_suh, down_svh, down_bits, inv_scale_sq, work, rotated, act, out_tgt,
        shared_partial, slot_offset, input_type, output_type, shared_type, ids_i64, mul1, stream);
}

extern "C" const char* ergo_decode_moe_v2_25bpw_sm121_shared_suh(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act, void* output, const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream) {
    const OutputTarget out_tgt{output, nullptr, 0};
    return launch_decode_moe_v2_25bpw<true, false>(
        input, ids, rows, top_k, experts, hidden, inter, up_trellis, up_suh, up_svh, up_bits,
        down_trellis, down_suh, down_svh, down_bits, inv_scale_sq, work, rotated, act, out_tgt,
        shared_partial, slot_offset, input_type, output_type, shared_type, ids_i64, mul1, stream);
}

extern "C" const char* ergo_decode_moe_v2_25bpw_sm121_prebuilt(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act, void* output, const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream) {
    const OutputTarget out_tgt{output, nullptr, 0};
    return launch_decode_moe_v2_25bpw<false, false, true>(
        input, ids, rows, top_k, experts, hidden, inter, up_trellis, up_suh, up_svh, up_bits,
        down_trellis, down_suh, down_svh, down_bits, inv_scale_sq, work, rotated, act, out_tgt,
        shared_partial, slot_offset, input_type, output_type, shared_type, ids_i64, mul1, stream);
}

extern "C" const char* ergo_decode_moe_v2_25bpw_sm121_direct_tx_prebuilt(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act,
    uint8_t* uma_tx_dev, const uint32_t* d_gpu_sync, size_t tx_slot_stride,
    const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream) {
    const OutputTarget out_tgt{uma_tx_dev, d_gpu_sync, tx_slot_stride};
    return launch_decode_moe_v2_25bpw<false, true, true>(
        input, ids, rows, top_k, experts, hidden, inter, up_trellis, up_suh, up_svh, up_bits,
        down_trellis, down_suh, down_svh, down_bits, inv_scale_sq, work, rotated, act, out_tgt,
        shared_partial, slot_offset, input_type, output_type, shared_type, ids_i64, mul1, stream);
}
