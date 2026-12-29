#pragma once
#include <stdint.h>
#include <math.h>

// Pico Wave 12 (7630149): sample the survival probability directly so the
// upper Gumbel tail retains 32 bits instead of rounding 1 - v to 1 in FP32.
static __device__ __forceinline__ float ergo_gumbel_from_hash(uint64_t hash) {
    const float v = fminf(((float)(hash >> 32) + 0.5f) * 0x1p-32f, 0x1.fffffep-1f);
    return -logf(-log1pf(-v));
}
