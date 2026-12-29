#!/usr/bin/env python3
"""Compare standalone bench_gp_v7_v2 runs against two isolated library dirs.

Example: python3 tests/compare_gp_v7_v2.py ./bench ./ref ./candidate --rounds 2
Never changes clocks, services, or the library used by a running rank.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile


def run(bench, folder, rows, route, dump):
    lib = folder / 'libgrouped_prefill_fp8_v7_v2.so'
    if not lib.is_file():
        raise FileNotFoundError(lib)
    env = os.environ.copy()
    env.pop('ERGO_BENCH_SHARED', None)
    env.update(ERGO_BENCH_VAR_SUH='1', ERGO_BENCH_DUMP=str(dump),
               LD_LIBRARY_PATH=os.pathsep.join([str(folder), env.get('LD_LIBRARY_PATH', '')]))
    # Reject binaries with a hardwired RPATH or a missing dependency.
    links = subprocess.check_output(['ldd', str(bench)], env=env, text=True)
    if not any(line.strip().startswith(f'{lib.name} => {lib} (') for line in links.splitlines()):
        raise RuntimeError(f'not loading {lib}: {links}')
    dump.unlink(missing_ok=True)
    out = subprocess.check_output([str(bench), str(rows), route], env=env, text=True, timeout=60)
    print(folder.name, out.strip(), flush=True)
    if dump.stat().st_size != rows * 9 * 4704:
        raise RuntimeError('wrong wire buffer size')
    digest = hashlib.sha256()
    with dump.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    times = {key: float(ms) for key, ms in re.findall(r'(rot_up|down|full)=([0-9.]+)ms', out)}
    return digest.hexdigest(), times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('bench', 'baseline', 'candidate'):
        p.add_argument(key, type=Path)
    p.add_argument('--rows', type=int, default=5456)
    p.add_argument('--rounds', type=int, default=1)
    args = p.parse_args()
    a, b = args.baseline.resolve(), args.candidate.resolve()
    if a == b or args.rounds < 1:
        p.error('need two different library directories and at least one round')
    with tempfile.TemporaryDirectory() as tmp:
        for route in ('uniform', 'skew'):
            expected = None
            results = {a: [], b: []}
            for folder in (a, b, b, a) * args.rounds:
                zones = list(Path('/sys/class/thermal').glob('thermal_zone*/temp'))
                if zones and max(int(z.read_text()) for z in zones) >= 65000:
                    raise RuntimeError('insufficient thermal headroom for another microbenchmark')
                digest, times = run(args.bench.resolve(), folder, args.rows, route, Path(tmp)/'wire')
                if expected is not None and digest != expected:
                    raise RuntimeError(f'{route}: {folder} SHA256 {digest} != {expected}')
                expected = digest
                results[folder].append(times)
            print(route, 'wire SHA256', expected)
            for key in ('rot_up', 'down', 'full'):
                x, y = [statistics.median(t[key] for t in results[d]) for d in (a, b)]
                print(f'{key}: {x:.4f} -> {y:.4f} ms ({100*(y/x-1):+.2f}%)')


if __name__ == '__main__':
    main()
