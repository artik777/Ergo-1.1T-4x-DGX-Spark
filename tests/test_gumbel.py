"""Run on Spark with CUDA: python3 tests/test_gumbel.py (no model needed)."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
files = ['engine/ergo_engine.cu', 'kernels/exl3_v2_dense_sm121.cuh',
         'kernels/int8_lm_head_fused_sm121.cuh', 'kernels/cert_lm_head_sm121.cuh']
functions = []
for path in files:
    source = (root / path).read_text()
    body = re.search(r'static __device__ __forceinline__ float (?:cert_)?gumbel_noise\(.*?\n}', source, re.S)[0]
    body = re.sub(r'/\*.*?\*/|//[^\n]*', '', body, flags=re.S)
    functions.append(body.replace('cert_gumbel_noise', 'gumbel_noise'))
assert len({' '.join(f.split()) for f in functions}) == 1, 'Gumbel implementations diverged'
assert 'return ergo_gumbel_from_hash(x);' in functions[0]
program = '''
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include "gumbel.cuh"
''' + functions[0] + '''
__global__ void check(unsigned *errors) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    // 2^24 threads x 256 bins: exhaust every 32-bit input, including both ends.
    for (unsigned j = 0; j < 256; ++j) {
        uint64_t h = (uint64_t)((j << 24) | i) << 32;
        if (!isfinite(ergo_gumbel_from_hash(h))) atomicAdd(errors, 1u);
    }
    if (i == 0) {
        // Live reproductions: 数字, VOID, SIMPLE at three successive positions.
        if (fabsf(ergo_gumbel_from_hash(0) - 22.873857f) > 0.0001f ||
            fabsf(ergo_gumbel_from_hash(~0ULL) + 2.81154f) > 0.0001f ||
            !isfinite(gumbel_noise(5675246955669407744ULL, 62, 23904)) ||
            !isfinite(gumbel_noise(4340549486168807424ULL, 63, 88343)) ||
            !isfinite(gumbel_noise(514319724994863104ULL, 64, 151277))) atomicAdd(errors + 1, 1u);
    }
}
int main() {
    unsigned *errors;
    if (cudaMallocManaged(&errors, 8) != cudaSuccess) return 2;
    errors[0] = errors[1] = 0;
    check<<<65536, 256>>>(errors);
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    printf("nonfinite=%u/4294967296, regression_failed=%u\\n", errors[0], errors[1]);
    return errors[0] || errors[1];
}
'''
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / 'test.cu'
    src.write_text(program)
    exe = Path(tmp) / 'test'
    subprocess.run([os.environ.get('NVCC', '/usr/local/cuda/bin/nvcc'), '-O3', '--use_fast_math',
                    '-gencode=arch=compute_121a,code=sm_121a', '-I', str(root / 'kernels'), str(src), '-o', str(exe)], check=True)
    raise SystemExit(subprocess.run([str(exe)]).returncode)
