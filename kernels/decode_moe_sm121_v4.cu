#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_dq.cuh"
#include "quant/hadamard_inner.cuh"

namespace {

constexpr int max_rows = 64;
constexpr int max_top_k = 8;
constexpr int max_routes = max_rows * max_top_k;
constexpr int block_n = 128;
constexpr int wide_block_n = 2 * block_n;
constexpr int stage_k = 32;
constexpr int mma_rows = 16;
// Wave 2B fix: raise short_mcg_rows from 12 -> 16 (== mma_rows) to eliminate the M=16 OPT-Tree cliff.
// At short_mcg_rows = 16, SMEM is exactly 16,384 B for both k2_mcg (pipe_k=64, block_n=128) and
// k3_mcg<256> (pipe_k=32, wide_block_n=256), preserving 4 CTAs/SM (64 KiB <= 99 KiB) with zero spills
// and removing the staged_rows < mma_rows branch + zero_a vector from the inner MMA loop.
constexpr int short_mcg_rows = 16;
constexpr int stages = 4;
constexpr int warps = block_n / 16;
constexpr int threads = warps * 32;
constexpr float had_scale = 0.088388347648f;

// Wave 5B-2: Deterministic Split-K decode_up + SM121 PDL (up -> down).
// Static L2-hot device scratch in .bss: 3 * 64 * 1024 * 4 B = 768 KiB (+ 2 KiB counters).
// Zero cudaMalloc -> 100% CUDA-Graph capture & replay safe!
constexpr int splitk_max_splits = 3;
constexpr int splitk_max_slots = 64;
constexpr int splitk_max_inter = 1024;
constexpr int splitk_max_ntiles = splitk_max_inter / block_n;

alignas(16) __device__ float g_splitk_partials[splitk_max_splits][splitk_max_slots][splitk_max_inter];
__device__ unsigned int g_splitk_done[splitk_max_slots * splitk_max_ntiles];

// Wave 6C: Persistent 192-CTA (48 SMs x 4 CTAs/SM) fused decode_up -> decode_down megakernel.
// Static L2-hot device worklist counters in .bss (~4 KiB): zero cudaMalloc, 100% CUDA-Graph safe,
// reset in build_decode_worklist block 0 before every launch.
__device__ unsigned int g_pers_next_up;
__device__ unsigned int g_pers_ready_tail;
__device__ unsigned int g_pers_next_down;
__device__ unsigned int g_pers_up_done[max_routes];
__device__ unsigned int g_pers_ready_q[max_routes];

inline int moe_persistent_mode() {
    static int mode = -1;
    if (mode < 0) {
        const char* env = std::getenv("ERGO_MOE_PERSISTENT");
        /* 0=off (2-kernel fallback), 1=rows in [2..16] (default; keeps SK=3 for M=1), 2=rows in [1..16] */
        mode = (env && env[0] != '\0') ? std::atoi(env) : 1;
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
            // Wave 7C: 160 CTAs on 48-SM GB10 (leaves 32 CTA slots for concurrent shared_stream,
            // aligns 35/40/45 unique experts to exact 7/8/9 DOWN waves and 40 experts to 2.00 UP waves).
            ctas = (sms == 48) ? 160 : (sms * 4);
        }
    }
    return ctas;
}

inline int moe_splitk_mode() {
    static int mode = -1;
    if (mode < 0) {
        const char* env = std::getenv("ERGO_MOE_SPLITK");
        /* 0=off, 1=rows==1 only (default: SK=3 for M=1 without hurting M=2..8 verify), 2=rows<=8 */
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

    __device__ int flat_route(int route, int top_k) const {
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

    __device__ int64_t output_index(int token, int slot, int col) const {
        return (int64_t(token) * (top_k + slot_offset) + slot + slot_offset) * hidden + col;
    }
};

__device__ __forceinline__ void store_output(void* output, ScalarType type, int64_t idx, float4 v) {
    if (type == FP32) {
        reinterpret_cast<float4*>(output)[idx / 4] = v;
    } else if (type == BF16) {
        reinterpret_cast<bfloat164*>(output)[idx / 4] = {
            __floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w),
        };
    } else {
        reinterpret_cast<half4*>(output)[idx / 4] = {
            __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w),
        };
    }
}

__device__ __forceinline__ half4 load_input(const void* input, ScalarType type, int64_t idx) {
    if (type == FP32) {
        const float4 v = reinterpret_cast<const float4*>(input)[idx / 4];
        return {__floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w)};
    }
    if (type == BF16) {
        const auto* src = reinterpret_cast<const __nv_bfloat162*>(input) + idx / 2;
        const float2 a = __bfloat1622float2(src[0]);
        const float2 b = __bfloat1622float2(src[1]);
        return {__floats2half2_rn(a.x, a.y), __floats2half2_rn(b.x, b.y)};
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
        const auto* src = reinterpret_cast<const __nv_bfloat162*>(partial) + src_idx / 2;
        const float2 a = __bfloat1622float2(src[0]);
        const float2 b = __bfloat1622float2(src[1]);
        v = {a.x, a.y, b.x, b.y};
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
    shuffle_had_f4x32(v.x, v.y, v.z, v.w, lane);
    return {v.x * had_scale, v.y * had_scale, v.z * had_scale, v.w * had_scale};
}

struct alignas(16) Half8 {
    half4 lo, hi;
};
static_assert(sizeof(Half8) == 16);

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
            __uint_as_float(__float_as_uint(v.x) ^ sign) + __shfl_xor_sync(0xffffffff, v.x, step),
            __uint_as_float(__float_as_uint(v.y) ^ sign) + __shfl_xor_sync(0xffffffff, v.y, step),
            __uint_as_float(__float_as_uint(v.z) ^ sign) + __shfl_xor_sync(0xffffffff, v.z, step),
            __uint_as_float(__float_as_uint(v.w) ^ sign) + __shfl_xor_sync(0xffffffff, v.w, step),
        };
    }
    return v;
}

__device__ __forceinline__ Half8 rotate_input8(Half8 x, Half8 scale, int lane) {
    const float4 lo = had4(to_float4({__hmul2(x.lo.x, scale.lo.x), __hmul2(x.lo.y, scale.lo.y)}));
    const float4 hi = had4(to_float4({__hmul2(x.hi.x, scale.hi.x), __hmul2(x.hi.y, scale.hi.y)}));
    // Each half warp rotates 128 columns. The old first shuffle is within
    // the eight values in this lane, so all seven butterflies stay in order.
    const float4 even = {lo.x + hi.x, lo.y + hi.y, lo.z + hi.z, lo.w + hi.w};
    const float4 odd = {-hi.x + lo.x, -hi.y + lo.y, -hi.z + lo.z, -hi.w + lo.w};
    return {pack_scaled_had(had_half_warp(even, lane)), pack_scaled_had(had_half_warp(odd, lane))};
}

__device__ __forceinline__ unsigned token_slot_mask(const int* ids, int top_k, int expert) {
    unsigned mask = 0;
    for (int slot = 0; slot < top_k; ++slot) mask |= unsigned(ids[slot] == expert) << slot;
    return mask;
}

template <typename Id, int routing_threads, int rotation_n, bool shared_suh = false>
__global__ __launch_bounds__(routing_threads) void build_decode_worklist(
    const void* input, const Id* ids, Batch batch, const half* const* up_suh, Worklist* worklist,
    half* rotated, void* output, const void* shared_partial, ScalarType shared_type) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int slots = batch.rows * batch.top_k;
    if (blockIdx.x == 0) {
        if (batch.rows <= short_mcg_rows) {
            if (tid == 0) {
                st_global_cg_u32(&g_pers_next_up, 0u);
                st_global_cg_u32(&g_pers_ready_tail, 0u);
                st_global_cg_u32(&g_pers_next_down, 0u);
            }
            for (int i = tid; i < slots; i += routing_threads) {
                st_global_cg_u32(&g_pers_up_done[i], 0u);
                st_global_cg_u32(&g_pers_ready_q[i], 0u);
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

        const unsigned peers = __match_any_sync(0xffffffff, expert);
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

        // Scan item and route counts together. Neither sum can exceed slots.
        constexpr unsigned route_count_radix = 2 * max_routes;
        const int count = __popcll(tokens);
        const unsigned lengths = ((count + mma_rows - 1) / mma_rows) * route_count_radix + count;
        unsigned end = lengths;
        #pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            const unsigned prior = __shfl_up_sync(0xffffffff, end, delta);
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

    // Rotation CTAs use the input IDs directly. They can run concurrently with
    // the worklist CTA and store at the original flattened route index (or token index when shared_suh).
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
        // Zero any invalid-expert output slots for this token.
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

    // Match EXL3's half input-scale multiply before the FP32 butterflies.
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

__device__ __forceinline__ void copy_streaming_weight(int4* dst, const int4* src) {
    // Use L2::256B instead of createpolicy.fractional.L2::evict_first.b64 + L2::cache_hint:
    // on GB10 sm_121a, ptxas can allocate an odd uniform register (desc[UR1]) for cache_hint,
    // raising CUDA_ERROR_ILLEGAL_INSTRUCTION (same fix as grouped_prefill_fp8_v4.cu).
    const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                 :: "r"(address), "l"(src) : "memory");
}

template <int pipe_k>
__device__ __forceinline__ int swizzle_a_col(int row, int col) {
    // At K=64 each row starts on the same bank. Use all three row bits
    // within an 8-row ldmatrix group to select a distinct vector bank.
    if constexpr (pipe_k == 64) return col ^ (row & 7);
    return col ^ ((row >> 1) & 3);
}

template <int bits, int codebook, int tile_n, int pipe_k = stage_k,
          int pipe_stages = stages, int staged_rows = mma_rows, bool stream_weights = false,
          bool shared_input = false, bool pdl_wait_input = false>
__device__ __forceinline__ void project_tile(
    const half* input, const uint16_t* weight, const Worklist* worklist, int count, int offset, int top_k,
    int k, int n, int n0, int4* shared, int sk_idx = 0, int sk_total = 1) {
    constexpr int a_cols = pipe_k / 8;
    constexpr int a_vectors = staged_rows * a_cols;
    constexpr int tile_words = 16 * bits;
    constexpr int n_tiles = tile_n / 16;
    constexpr int n_warp_tiles = n_tiles / warps;
    constexpr int b_vectors_per_k_tile = n_tiles * tile_words / 8;
    constexpr int b_vectors = (pipe_k / 16) * b_vectors_per_k_tile;
    static_assert(pipe_k == 32 || pipe_k == 64);
    static_assert(n_tiles % warps == 0 && b_vectors <= threads);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int a_row = tid / a_cols;
    const int a_col = tid % a_cols;
    const int a_sh_col = swizzle_a_col<pipe_k>(a_row, a_col);
    int4* const shared_b = shared + pipe_stages * a_vectors;
    int4* const zero_a = shared_b + pipe_stages * b_vectors;
    const int4* a_src = nullptr;
    if (a_row < count) {
        const int route = shared_input ? int(worklist->route_tokens[offset + a_row])
                                       : worklist->flat_route(offset + a_row, top_k);
        a_src = reinterpret_cast<const int4*>(input + int64_t(route) * k) + a_col;
    } else if constexpr (staged_rows == mma_rows) {
        if (tid < a_vectors) {
            #pragma unroll
            for (int s = 0; s < pipe_stages; ++s) shared[s * a_vectors + a_row * a_cols + a_sh_col] = {};
        }
    }
    if constexpr (staged_rows < mma_rows) {
        // All padded MMA rows read this one vector at either K offset.
        if (tid == 0) *zero_a = {};
    }

    // Each CTA takes a contiguous stripe of packed N tiles from each of the
    // K tiles in this stage. No reconstructed weights reach global memory.
    const int b_k_stride = (n / 16) * (tile_words / 8);
    const auto* b_src = reinterpret_cast<const int4*>(weight) + (n0 / 16) * (tile_words / 8);
    const int b_thread_offset = (tid / b_vectors_per_k_tile) * b_k_stride + tid % b_vectors_per_k_tile;
    const int b_step_stride = (pipe_k / 16) * b_k_stride;
    const int steps = k / pipe_k;
    const int step_begin = (sk_total == 1) ? 0 : (steps * sk_idx) / sk_total;
    const int step_end   = (sk_total == 1) ? steps : (steps * (sk_idx + 1)) / sk_total;

    auto issue_a_stage = [&](int step, int stage) {
        if (step < step_end && a_src) {
            cp_async(shared + stage * a_vectors + a_row * a_cols + a_sh_col,
                     a_src + step * a_cols);
        }
    };
    auto issue_b_stage = [&](int step, int stage) {
        if (step < step_end && tid < b_vectors) {
            auto* dst = shared_b + stage * b_vectors + tid;
            const auto* src = b_src + step * b_step_stride + b_thread_offset;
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
        // SM121 PDL: issue first (pipe_stages - 1) stages of static down_trellis weights
        // BEFORE griddepcontrol.wait so DRAM weight prefetch overlaps with decode_up's epilogue/tail.
        #pragma unroll
        for (int s = 0; s < pipe_stages - 1; ++s) issue_b_stage(step_begin + s, s);
        cp_async_fence();
        pdl_wait();
        // Now decode_up has 100% completed and `act` is globally visible; issue matching A stages.
        // Group 0 = {B[0..pipe_stages-2]}, Groups 1..pipe_stages-1 = {A[0]}, {A[1]}, ..., {A[pipe_stages-2]}.
        // At step == step_begin, cp_async_wait<pipe_stages - 2>() drains BOTH Group 0 (all prologue B)
        // and Group 1 (A[0]), preserving exact pipeline depth for all subsequent steps!
        #pragma unroll
        for (int s = 0; s < pipe_stages - 1; ++s) {
            issue_a_stage(step_begin + s, s);
            cp_async_fence();
        }
    } else {
        #pragma unroll
        for (int s = 0; s < pipe_stages - 1; ++s) issue_stage(step_begin + s, s);
    }

    FragC acc[n_warp_tiles][2] = {};
    const int ld_row = lane & 15;
    const int ld_col = lane >> 4;
    for (int step = step_begin; step < step_end; ++step) {
        const int rel = step - step_begin;
        const int cur = rel % pipe_stages;
        const int next = step + pipe_stages - 1;
        cp_async_wait<pipe_stages - 2>();
        // Also orders the previous iteration's shared reads before reuse of its stage.
        __syncthreads();
        issue_stage(next, (rel + pipe_stages - 1) % pipe_stages);

        const int4* a_stage = shared + cur * a_vectors;
        const auto* b_stage = reinterpret_cast<const uint16_t*>(shared_b + cur * b_vectors);
        #pragma unroll
        for (int sub_k = 0; sub_k < pipe_k / 16; ++sub_k) {
            FragA a;
            const int a_sw = swizzle_a_col<pipe_k>(ld_row, ld_col + sub_k * 2);
            if constexpr (staged_rows < mma_rows) {
                ldsm4(a, ld_row < count ? a_stage + ld_row * a_cols + a_sw : zero_a);
            } else {
                ldsm4(a, a_stage + ld_row * a_cols + a_sw);
            }
            // A wide tile reuses this A fragment for both N stripes.
            #pragma unroll
            for (int stripe = 0; stripe < n_warp_tiles; ++stripe) {
                FragB b0, b1;
                const int packed_tile = sub_k * n_tiles + stripe * warps + warp;
                const auto* packed = reinterpret_cast<const uint32_t*>(b_stage + packed_tile * tile_words);
                dq_dispatch<bits, codebook, false>(packed, lane * 8, b0, b1);
                ptx_mma_m16n8k16(a, b0, acc[stripe][0]);
                ptx_mma_m16n8k16(a, b1, acc[stripe][1]);
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    // Reuse the pipeline storage to put the MMA fragments in Hadamard order.
    // XOR rotates each four-row group so the float2 stores use distinct banks.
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

template <int codebook, int tile_n, int hot_bits = 0, bool shared_input = false, bool pdl_wait_input = false>
__device__ __forceinline__ void project(
    const half* input, Projection proj, int expert, const Worklist* worklist, int count, int offset, int top_k,
    int k, int n, int n0, int4* shared, int sk_idx = 0, int sk_total = 1) {
    const auto* weight = proj.trellis[expert];
    const int bits_x2 = proj.bits_x2[expert];
    if constexpr (hot_bits != 0) {
        static_assert(codebook == 1 && (hot_bits == 2 || hot_bits == 3));
        if (bits_x2 == 2 * hot_bits) {
            constexpr int pipe_k = hot_bits == 2 ? 64 : stage_k;
            project_tile<hot_bits, codebook, tile_n, pipe_k, stages, short_mcg_rows, true, shared_input, pdl_wait_input>(
                input, weight, worklist, count, offset, top_k, k, n, n0, shared, sk_idx, sk_total);
            return;
        }
    }
    // The device table keeps mixed-width layers and graph updates valid.
    // Use three stages for alternate widths so they fit the compact launch.
    constexpr int fallback_stages = hot_bits ? stages - 1 : stages;
    constexpr int fallback_rows = hot_bits ? short_mcg_rows : mma_rows;
    switch (bits_x2) {
        case 4:
            if constexpr (hot_bits != 2) {
                project_tile<2, codebook, tile_n, stage_k, fallback_stages, fallback_rows, false, shared_input, pdl_wait_input>(
                    input, weight, worklist, count, offset, top_k, k, n, n0, shared, sk_idx, sk_total);
            }
            break;
        case 6:
            if constexpr (hot_bits != 3) {
                project_tile<3, codebook, tile_n, stage_k, fallback_stages, fallback_rows, false, shared_input, pdl_wait_input>(
                    input, weight, worklist, count, offset, top_k, k, n, n0, shared, sk_idx, sk_total);
            }
            break;
        case 8:
            project_tile<4, codebook, tile_n, stage_k, fallback_stages, fallback_rows, false, shared_input, pdl_wait_input>(
                input, weight, worklist, count, offset, top_k, k, n, n0, shared, sk_idx, sk_total);
            break;
        default: asm volatile("trap;");
    }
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

template <int codebook, int tile_n, int hot_bits = 0, bool shared_input = false, bool pdl_signal = false>
__device__ __forceinline__ void decode_up_relu2(
    const half* input, const Worklist* worklist, Batch batch, Projection up,
    const half* const* down_suh, half* activated, int4* shared) {
    const int w = blockIdx.y;
    if (w >= worklist->active) {
        if constexpr (pdl_signal) pdl_launch_dependents();
        return;
    }
    const int expert = worklist->item_expert[w];
    const int count = worklist->item_count[w];
    const int offset = worklist->item_offset[w];
    const int n0 = blockIdx.x * tile_n;
    project<codebook, tile_n, hot_bits, shared_input, false>(input, up, expert, worklist, count, offset,
                                                             batch.top_k, batch.hidden, batch.inter, n0, shared);
    if constexpr (pdl_signal) pdl_launch_dependents();

    constexpr int stripes = tile_n / block_n;
    const int warp = threadIdx.x / 32;
    const int row0 = warp / stripes;
    const int stripe = warp % stripes;
    if (row0 >= count) return;
    const int lane = threadIdx.x & 31;
    const int col = n0 + stripe * block_n + 4 * lane;
    const float4 us = to_float4(*reinterpret_cast<const half4*>(up.svh[expert] + col));
    const float4 ds = to_float4(*reinterpret_cast<const half4*>(down_suh[expert] + col));
    for (int row = row0; row < count; row += warps / stripes) {
        const float4 u = had_projected<tile_n>(shared, row, lane, stripe);
        const float4 v = had128({
            relu2_scaled(u.x, us.x, ds.x), relu2_scaled(u.y, us.y, ds.y),
            relu2_scaled(u.z, us.z, ds.z), relu2_scaled(u.w, us.w, ds.w),
        }, lane);
        const int route = worklist->flat_route(offset + row, batch.top_k);
        *reinterpret_cast<half4*>(activated + int64_t(route) * batch.inter + col) = {
            __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w),
        };
    }
}

template <int codebook, int tile_n, int hot_bits = 0, bool pdl_wait_input = false>
__device__ __forceinline__ void decode_down_scatter(
    const half* input, const Worklist* worklist, Batch batch, Projection down,
    const float* inv_scale_sq, void* output, int4* shared) {
    const int w = blockIdx.y;
    if (w >= worklist->active) return;
    const int expert = worklist->item_expert[w];
    const int count = worklist->item_count[w];
    const int offset = worklist->item_offset[w];
    const int n0 = blockIdx.x * tile_n;
    project<codebook, tile_n, hot_bits, false, pdl_wait_input>(input, down, expert, worklist, count, offset,
                                                               batch.top_k, batch.inter, batch.hidden, n0, shared);

    constexpr int stripes = tile_n / block_n;
    const int warp = threadIdx.x / 32;
    const int row0 = warp / stripes;
    const int stripe = warp % stripes;
    if (row0 >= count) return;
    const int lane = threadIdx.x & 31;
    const float inv = inv_scale_sq ? inv_scale_sq[expert] : 1.0f;
    const int col = n0 + stripe * block_n + 4 * lane;
    const float4 scale = to_float4(*reinterpret_cast<const half4*>(down.svh[expert] + col));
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

template <int codebook, int tile_n, bool shared_input = false>
__global__ __launch_bounds__(threads) void decode_up_relu2_sm121(
    const half* input, const Worklist* worklist, Batch batch, Projection up,
    const half* const* down_suh, half* activated) {
    extern __shared__ int4 shared[];
    decode_up_relu2<codebook, tile_n, 0, shared_input, false>(input, worklist, batch, up, down_suh, activated, shared);
}

template <int codebook, int tile_n>
__global__ __launch_bounds__(threads) void decode_down_scatter_sm121(
    const half* input, const Worklist* worklist, Batch batch, Projection down,
    const float* inv_scale_sq, void* output) {
    extern __shared__ int4 shared[];
    decode_down_scatter<codebook, tile_n, 0, false>(input, worklist, batch, down, inv_scale_sq, output, shared);
}

template <bool shared_input = false>
__global__ __launch_bounds__(threads, 4) void decode_up_relu2_sm121_k2_mcg(
    const half* input, const Worklist* worklist, Batch batch, Projection up,
    const half* const* down_suh, half* activated) {
    extern __shared__ int4 shared[];
    decode_up_relu2<1, block_n, 2, shared_input, true>(input, worklist, batch, up, down_suh, activated, shared);
}

// Wave 5B-2: Wave-balanced deterministic Split-K decode_up (SK=3 for M=1 -> 192 CTAs = 4.000 waves on 48 SMs;
// SK=2 for M=2..8 -> halves wave-tail loss). Strict s=0..SK-1 reduction order guarantees det_diffs=0!
template <bool shared_input, int SK>
__global__ __launch_bounds__(threads, 4) void decode_up_relu2_sm121_k2_mcg_splitk(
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

    project<1, block_n, 2, shared_input, false>(
        input, up, expert, worklist, count, offset,
        batch.top_k, batch.hidden, batch.inter, n0, shared, sk_idx, SK);

    // Signal dependent decode_down CTAs to begin prefetching down_trellis while epilogue runs.
    pdl_launch_dependents();

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int col  = n0 + 4 * lane;

    // Store unswizzled FP32 partials [count, 128] into L2-hot static scratch (bypassing L1).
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

    // Order L2 reads strictly after all SK CTAs' __threadfence() + atomicAdd.
    __threadfence();

    if (warp >= count) return;
    const float4 us = to_float4(*reinterpret_cast<const half4*>(up.svh[expert] + col));
    const float4 ds = to_float4(*reinterpret_cast<const half4*>(down_suh[expert] + col));
    for (int row = warp; row < count; row += warps) {
        // Strict fixed accumulation order s = 0, 1, ..., SK - 1 -> 100% deterministic (det_diffs=0)!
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
        *reinterpret_cast<half4*>(activated + int64_t(route) * batch.inter + col) = {
            __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w),
        };
    }
}

template <int tile_n>
__global__ __launch_bounds__(threads, 4) void decode_down_scatter_sm121_k3_mcg(
    const half* input, const Worklist* worklist, Batch batch, Projection down,
    const float* inv_scale_sq, void* output) {
    extern __shared__ int4 shared[];
    decode_down_scatter<1, tile_n, 3, true>(input, worklist, batch, down, inv_scale_sq, output, shared);
}

// Wave 6C: Persistent 192-CTA fused decode_up -> decode_down megakernel (M=1..16, codebook=1, hidden%256==0).
// Eliminates empty CTAs, up/down wave-tail idle time, and cross-kernel L2 eviction of `act`
// while remaining 100% bit-exact lossless (det_diffs=0), deadlock-free, and CUDA-Graph safe.
template <bool shared_input>
__global__ __launch_bounds__(threads, 4) void decode_moe_persistent_sm121_k2k3_mcg(
    const half* rotated, const Worklist* worklist, Batch batch, Projection up, Projection down,
    const float* inv_scale_sq, half* act, void* output) {
    extern __shared__ int4 shared[];
    // Reuse shared[0] for CTA-wide broadcast between tiles so static SMEM = 0 B
    // (total SMEM = exact 16,384 B/CTA -> 4 CTAs/SM = exact 64 KiB, preserving full 64 KiB L1 cache).
    auto* s_ctl = reinterpret_cast<unsigned int*>(shared);

    const int tid = threadIdx.x;
    const int active = worklist->active;
    if (active <= 0) return;

    // Phase 1: Dynamic decode_up tiles (128-wide N tiles, hot_bits=2, pipe_k=64).
    // No CTA ever blocks in Phase 1 -> guaranteed finite completion of all `up` tiles.
    {
        const int n_up_tiles = batch.inter / block_n;
        const unsigned int total_up_tiles = static_cast<unsigned int>(active * n_up_tiles);
        while (true) {
            if (tid == 0) {
                s_ctl[0] = atomicAdd(&g_pers_next_up, 1u);
            }
            __syncthreads();
            const unsigned int tile = s_ctl[0];
            __syncthreads();
            if (tile >= total_up_tiles) break;

            const int item = static_cast<int>(tile) / n_up_tiles;
            const int n_tile = static_cast<int>(tile) % n_up_tiles;
            const int expert = worklist->item_expert[item];
            const int count = worklist->item_count[item];
            const int offset = worklist->item_offset[item];
            const int n0 = n_tile * block_n;

            project<1, block_n, 2, shared_input, false>(
                rotated, up, expert, worklist, count, offset,
                batch.top_k, batch.hidden, batch.inter, n0, shared);

            const int warp = tid / 32;
            if (warp < count) {
                const int lane = tid & 31;
                const int col = n0 + 4 * lane;
                const float4 us = to_float4(*reinterpret_cast<const half4*>(up.svh[expert] + col));
                const float4 ds = to_float4(*reinterpret_cast<const half4*>(down.suh[expert] + col));
                for (int row = warp; row < count; row += warps) {
                    const float4 u = had_projected<block_n>(shared, row, lane, 0);
                    const float4 v = had128({
                        relu2_scaled(u.x, us.x, ds.x), relu2_scaled(u.y, us.y, ds.y),
                        relu2_scaled(u.z, us.z, ds.z), relu2_scaled(u.w, us.w, ds.w),
                    }, lane);
                    const int route = worklist->flat_route(offset + row, batch.top_k);
                    *reinterpret_cast<half4*>(act + int64_t(route) * batch.inter + col) = {
                        __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w),
                    };
                }
            }

            // Flush every thread's `act` stores to L2 before signaling completion of this up tile.
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const unsigned int prev = atom_acq_rel_gpu_add_u32(&g_pers_up_done[item], 1u);
                if (prev + 1u == static_cast<unsigned int>(n_up_tiles)) {
                    const unsigned int qpos = atomicAdd(&g_pers_ready_tail, 1u);
                    st_release_gpu_u32(&g_pers_ready_q[qpos], static_cast<unsigned int>(item + 1));
                }
            }
        }
    }

    // Phase 2: Dynamic decode_down tiles (256-wide N tiles, hot_bits=3, pipe_k=32).
    // Immediately overlaps with the tail wave of Phase 1 while `act` is hot in L2.
    {
        const int n_down_tiles = batch.hidden / wide_block_n;
        const unsigned int total_down_tiles = static_cast<unsigned int>(active * n_down_tiles);
        while (true) {
            if (tid == 0) {
                const unsigned int dtile = atomicAdd(&g_pers_next_down, 1u);
                s_ctl[0] = dtile;
                if (dtile < total_down_tiles) {
                    const int q_idx = static_cast<int>(dtile) / n_down_tiles;
                    unsigned int ready = ld_acquire_gpu_u32(&g_pers_ready_q[q_idx]);
                    while (ready == 0u) {
                        __nanosleep(64);
                        ready = ld_acquire_gpu_u32(&g_pers_ready_q[q_idx]);
                    }
                    s_ctl[1] = ready - 1u;
                } else {
                    s_ctl[1] = 0u;
                }
            }
            __syncthreads();
            const unsigned int dtile = s_ctl[0];
            const int item = static_cast<int>(s_ctl[1]);
            __syncthreads();
            if (dtile >= total_down_tiles) break;

            const int dn_tile = static_cast<int>(dtile) % n_down_tiles;
            const int expert = worklist->item_expert[item];
            const int count = worklist->item_count[item];
            const int offset = worklist->item_offset[item];
            const int n0 = dn_tile * wide_block_n;

            project<1, wide_block_n, 3, false, false>(
                act, down, expert, worklist, count, offset,
                batch.top_k, batch.inter, batch.hidden, n0, shared);

            constexpr int stripes = wide_block_n / block_n;
            const int warp = tid / 32;
            const int row0 = warp / stripes;
            const int stripe = warp % stripes;
            if (row0 < count) {
                const int lane = tid & 31;
                const float inv = inv_scale_sq ? inv_scale_sq[expert] : 1.0f;
                const int col = n0 + stripe * block_n + 4 * lane;
                const float4 scale = to_float4(*reinterpret_cast<const half4*>(down.svh[expert] + col));
                for (int row = row0; row < count; row += warps / stripes) {
                    const float4 v = had_projected<wide_block_n>(shared, row, lane, stripe);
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
    }
}

template <int tile_n, int hot_bits = 0>
constexpr int projection_shared_bytes() {
    constexpr int max_bits = 4;
    if constexpr (hot_bits == 0) {
        constexpr int bytes = stages * stage_k * (mma_rows * sizeof(half) + tile_n * max_bits / 8);
        static_assert(bytes >= mma_rows * tile_n * sizeof(float));
        return bytes;
    } else {
        constexpr int pipe_k = hot_bits == 2 ? 64 : stage_k;
        constexpr int a_bytes = short_mcg_rows * sizeof(half);
        constexpr int hot = stages * pipe_k * (a_bytes + tile_n * hot_bits / 8);
        constexpr int fallback = (stages - 1) * stage_k * (a_bytes + tile_n * max_bits / 8);
        constexpr int extra = (short_mcg_rows < mma_rows) ? int(sizeof(int4)) : 0;
        constexpr int pipe_bytes = (hot > fallback ? hot : fallback) + extra;
        constexpr int output_bytes = short_mcg_rows * tile_n * sizeof(float);
        return pipe_bytes > output_bytes ? pipe_bytes : output_bytes;
    }
}

template <typename Id, int rotation_n, bool shared_suh = false>
void launch_worklist(const void* input, const void* ids, Batch batch, const half* const* up_suh,
                     Worklist* worklist, half* rotated, void* output,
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
        build_decode_worklist<Id, routing_threads, rotation_n, shared_suh><<<blocks, routing_threads, 0, stream>>>(
            input, static_cast<const Id*>(ids), batch, up_suh, worklist, rotated, output, shared_partial, shared_type);
    };
    if (slots <= 128) {
        launch(std::integral_constant<int, 128>{});
    } else if (slots <= 256) {
        launch(std::integral_constant<int, 256>{});
    } else {
        launch(std::integral_constant<int, 512>{});
    }
}

template <int codebook, bool use_v4 = false, bool shared_suh = false>
cudaError_t launch_projections(Batch batch, Projection up, Projection down,
                               const float* inv_scale_sq, const Worklist* worklist,
                               const half* rotated, half* act, void* output, cudaStream_t stream) {
    const int slots = batch.rows * batch.top_k;
    // One item per populated expert. Each additional item takes another
    // 16 routes. The bound increases with the populated expert count.
    const int distinct = batch.experts < slots ? batch.experts : slots;
    const int max_items = distinct + (slots - distinct) / mma_rows;
    if constexpr (use_v4 && codebook == 1) {
        if (batch.rows <= short_mcg_rows) {
            const int pers_mode = moe_persistent_mode();
            const bool use_persistent =
                ((pers_mode == 1 && batch.rows >= 2) || (pers_mode >= 2)) &&
                (batch.hidden % wide_block_n == 0);
            if (use_persistent) {
                constexpr int pers_up_smem = projection_shared_bytes<block_n, 2>();
                constexpr int pers_dn_smem = projection_shared_bytes<wide_block_n, 3>();
                constexpr int pers_smem = pers_up_smem > pers_dn_smem ? pers_up_smem : pers_dn_smem;
                decode_moe_persistent_sm121_k2k3_mcg<shared_suh>
                    <<<moe_persistent_ctas(), threads, pers_smem, stream>>>(
                        rotated, worklist, batch, up, down, inv_scale_sq, act, output);
                return cudaGetLastError();
            }
            const int sk_mode = moe_splitk_mode();
            const bool use_splitk =
                ((sk_mode == 1 && batch.rows == 1) || (sk_mode >= 2 && batch.rows <= 8)) &&
                slots <= splitk_max_slots &&
                max_items <= splitk_max_slots &&
                batch.inter <= splitk_max_inter &&
                batch.hidden >= 512;
            if (use_splitk) {
                if (batch.rows == 1) {
                    decode_up_relu2_sm121_k2_mcg_splitk<shared_suh, 3>
                        <<<dim3(batch.inter / block_n, max_items, 3), threads,
                           projection_shared_bytes<block_n, 2>(), stream>>>(
                            rotated, worklist, batch, up, down.suh, act);
                } else {
                    decode_up_relu2_sm121_k2_mcg_splitk<shared_suh, 2>
                        <<<dim3(batch.inter / block_n, max_items, 2), threads,
                           projection_shared_bytes<block_n, 2>(), stream>>>(
                            rotated, worklist, batch, up, down.suh, act);
                }
            } else {
                decode_up_relu2_sm121_k2_mcg<shared_suh><<<dim3(batch.inter / block_n, max_items), threads,
                                                           projection_shared_bytes<block_n, 2>(), stream>>>(
                    rotated, worklist, batch, up, down.suh, act);
            }
            auto error = cudaGetLastError();
            if (error != cudaSuccess) return error;
            const int use_pdl = moe_pdl_enabled();
            auto launch_down = [&](auto width) -> cudaError_t {
                constexpr int tile_n = decltype(width)::value;
                return launch_pdl(
                    decode_down_scatter_sm121_k3_mcg<tile_n>,
                    dim3(batch.hidden / tile_n, max_items),
                    dim3(threads),
                    projection_shared_bytes<tile_n, 3>(),
                    stream,
                    use_pdl,
                    act, worklist, batch, down, inv_scale_sq, output);
            };
            if (batch.hidden % wide_block_n == 0) {
                return launch_down(std::integral_constant<int, wide_block_n>{});
            } else {
                return launch_down(std::integral_constant<int, block_n>{});
            }
        }
    }
    if (batch.rows >= mma_rows && batch.inter % wide_block_n == 0) {
        decode_up_relu2_sm121<codebook, wide_block_n, shared_suh><<<dim3(batch.inter / wide_block_n, max_items), threads,
                                                                    projection_shared_bytes<wide_block_n>(), stream>>>(
            rotated, worklist, batch, up, down.suh, act);
    } else {
        decode_up_relu2_sm121<codebook, block_n, shared_suh><<<dim3(batch.inter / block_n, max_items), threads,
                                                               projection_shared_bytes<block_n>(), stream>>>(
            rotated, worklist, batch, up, down.suh, act);
    }
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    if (batch.hidden % wide_block_n == 0) {
        decode_down_scatter_sm121<codebook, wide_block_n><<<dim3(batch.hidden / wide_block_n, max_items), threads,
                                                           projection_shared_bytes<wide_block_n>(), stream>>>(
            act, worklist, batch, down, inv_scale_sq, output);
    } else {
        decode_down_scatter_sm121<codebook, block_n><<<dim3(batch.hidden / block_n, max_items), threads,
                                                      projection_shared_bytes<block_n>(), stream>>>(
            act, worklist, batch, down, inv_scale_sq, output);
    }
    return cudaGetLastError();
}

template <bool use_v4, bool shared_suh = false>
const char* launch_decode_moe_sm121(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act, void* output, const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream) {
    if (rows < 1 || rows > max_rows || top_k < 1 || top_k > max_top_k || experts < 1 ||
        hidden < block_n || hidden % block_n || inter < block_n || inter % block_n ||
        hidden / block_n > 65535 || inter / block_n > 65535 ||
        slot_offset < 0 || slot_offset > 1 ||
        input_type < FP16 || input_type > FP32 || output_type < FP16 || output_type > FP32 ||
        (shared_partial && (slot_offset != 1 || shared_type < FP16 || shared_type > FP32))) {
        return "Invalid SM121 decode dimensions or scalar type";
    }
    const Batch batch{rows, top_k, experts, hidden, inter, slot_offset,
                      static_cast<ScalarType>(input_type), static_cast<ScalarType>(output_type)};
    const Projection up{up_trellis, up_suh, up_svh, up_bits};
    const Projection down{down_trellis, down_suh, down_svh, down_bits};
    auto* worklist = reinterpret_cast<Worklist*>(work);
    const auto build = rows >= mma_rows && hidden % wide_block_n == 0
        ? (ids_i64 ? launch_worklist<int64_t, wide_block_n, shared_suh> : launch_worklist<int32_t, wide_block_n, shared_suh>)
        : (ids_i64 ? launch_worklist<int64_t, block_n, shared_suh> : launch_worklist<int32_t, block_n, shared_suh>);
    build(input, ids, batch, up.suh, worklist, rotated, output, shared_partial,
          static_cast<ScalarType>(shared_type), stream);
    auto error = cudaGetLastError();
    if (error == cudaSuccess) {
        const auto run = mul1 ? launch_projections<2, false, shared_suh>
                              : launch_projections<1, use_v4, shared_suh>;
        error = run(batch, up, down, inv_scale_sq, worklist, rotated, act, output, stream);
    }
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}

} // namespace

extern "C" int spark_ergo_decode_moe_sm121_worklist_words() {
    return sizeof(Worklist) / sizeof(int);
}

extern "C" const char* spark_ergo_decode_moe_sm121_v3(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act, void* output, const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream) {
    return launch_decode_moe_sm121<false, false>(
        input, ids, rows, top_k, experts, hidden, inter, up_trellis, up_suh, up_svh, up_bits,
        down_trellis, down_suh, down_svh, down_bits, inv_scale_sq, work, rotated, act, output,
        shared_partial, slot_offset, input_type, output_type, shared_type, ids_i64, mul1, stream);
}

extern "C" const char* spark_ergo_decode_moe_sm121_v4(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act, void* output, const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream) {
    return launch_decode_moe_sm121<true, false>(
        input, ids, rows, top_k, experts, hidden, inter, up_trellis, up_suh, up_svh, up_bits,
        down_trellis, down_suh, down_svh, down_bits, inv_scale_sq, work, rotated, act, output,
        shared_partial, slot_offset, input_type, output_type, shared_type, ids_i64, mul1, stream);
}

// Shared up_suh variant: rotates M tokens instead of M * top_k (8x smaller `rotated` buffer & 8x less rotation work).
extern "C" const char* spark_ergo_decode_moe_sm121_v4_shared_suh(
    const void* input, const void* ids, int rows, int top_k, int experts, int hidden, int inter,
    const uint16_t* const* up_trellis, const half* const* up_suh, const half* const* up_svh, const int* up_bits,
    const uint16_t* const* down_trellis, const half* const* down_suh, const half* const* down_svh, const int* down_bits,
    const float* inv_scale_sq, int* work, half* rotated, half* act, void* output, const void* shared_partial,
    int slot_offset, int input_type, int output_type, int shared_type, int ids_i64, int mul1, cudaStream_t stream) {
    return launch_decode_moe_sm121<true, true>(
        input, ids, rows, top_k, experts, hidden, inter, up_trellis, up_suh, up_svh, up_bits,
        down_trellis, down_suh, down_svh, down_bits, inv_scale_sq, work, rotated, act, output,
        shared_partial, slot_offset, input_type, output_type, shared_type, ids_i64, mul1, stream);
}
