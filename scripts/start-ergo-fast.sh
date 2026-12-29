#!/usr/bin/env bash
# start-ergo-fast.sh — Launch standalone 4x DGX Spark ergo-fast OpenAI server
# Configure hosts and paths in launch/fleet.env (copy from launch/fleet.env.example).
# Strict invariants: TC=106/SL=3 (+0/+0 RoCE drops), GPU 2.2GHz / CPU 1.8GHz untouched.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="${ERGO_FLEET_ENV:-$ROOT/launch/fleet.env}"
[[ -f "$ENV_FILE" ]] && source "$ENV_FILE"

RANK0_HOST="${ERGO_RANK0_HOST:-spark1}"
RANK1_HOST="${ERGO_RANK1_HOST:-spark2}"
RANK2_HOST="${ERGO_RANK2_HOST:-spark3}"
RANK3_HOST="${ERGO_RANK3_HOST:-spark4}"
HEAD_ADDR="${ERGO_HEAD_ADDR:-127.0.0.1}"
REMOTE_DIR="${ERGO_REMOTE_DIR:-~/ergo-fast}"
TOKENIZER="${ERGO_TOKENIZER:-~/ergo-fast/tokenizer.json}"

KV_TOKENS="${ERGO_KV_TOKENS:-524288}"
SPEC_K="${ERGO_SPEC_K:-7}"
PACK_DIR="${ERGO_PACK_DIR:-packed-v2-stock}"
MODEL_NAME="${ERGO_MODEL_NAME:-Ergo-1.1T-EXL3-v2-2.5bpw-Stock}"
PORT="${ERGO_PORT:-8000}"
DSPARK_PREFIX="${ERGO_DSPARK_PREFIX:-dspark_exl3_rank}"
EAGLE3_PREFIX="${ERGO_EAGLE3_PREFIX:-}"
EXTRA_ENV="${ERGO_EXTRA_ENV:-}"
PROFILE="${ERGO_PROFILE:-v2-stock}"
case "$PROFILE" in
    ''|custom) ;;
    v1-stock) PACK_DIR=packed; MODEL_NAME=Ergo-1.1T-EXL3-2.5bpw-Stock ;;
    v2-stock) PACK_DIR=packed-v2-stock; MODEL_NAME=Ergo-1.1T-EXL3-v2-2.5bpw-Stock ;;
    v1-ablit) PACK_DIR=packed-ab-v151; MODEL_NAME=Ergo-1.1T-EXL3-Abliterated ;;
    v2-ablit)
        PACK_DIR=packed-v2-stock; MODEL_NAME=Ergo-1.1T-EXL3-v2-2.5bpw-Abliterated
        EXTRA_ENV="LD_LIBRARY_PATH=./profiles/v2-ablit ERGO_WO_LORA_DIR=./profiles/v2-ablit ${EXTRA_ENV}" ;;
    *) echo "Unknown ERGO_PROFILE: $PROFILE" >&2; exit 2 ;;
esac

if [ -n "$EAGLE3_PREFIX" ]; then
    DRAFTER_FLAG="--eagle3"
    DRAFTER_PREFIX="$EAGLE3_PREFIX"
    DRAFTER_DESC="eagle3=${EAGLE3_PREFIX}"
else
    DRAFTER_FLAG="--dspark"
    DRAFTER_PREFIX="$DSPARK_PREFIX"
    DRAFTER_DESC="dspark=${DSPARK_PREFIX}"
fi

# Never evict another workload. Check every rank before starting even one.
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --check-only && $1 != --check-files ) ]]; then
    echo "Usage: $0 [--check-only|--check-files]" >&2
    exit 2
fi
[[ $DRAFTER_PREFIX =~ ^[[:alnum:]_.-]+$ ]] || { echo 'Invalid drafter prefix' >&2; exit 2; }
[[ $PACK_DIR =~ ^[[:alnum:]_.-]+$ ]] || { echo 'Invalid pack dir' >&2; exit 2; }

NODES=("${RANK0_HOST}:0" "${RANK1_HOST}:1" "${RANK2_HOST}:2" "${RANK3_HOST}:3")
blocked=0
for node in "${NODES[@]}"; do
    h=${node%:*}
    r=${node#*:}
    if ! ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" "python3 -B - $r $DRAFTER_PREFIX $PACK_DIR ${PROFILE:-custom} ${1:-start} $REMOTE_DIR $TOKENIZER" <<'PY'
import os, struct, subprocess, sys
from pathlib import Path

rank = int(sys.argv[1])
root = Path(os.path.expanduser(sys.argv[6]))
tok_path = Path(os.path.expanduser(sys.argv[7]))
errors = []
files_only = sys.argv[5] == '--check-files'
for name in (() if files_only else ('dsgb10_rank', 'ergo-serve')):
    status = subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode
    if status != 1:
        errors.append(name + (' already running' if status == 0 else ' status unknown'))
mem = Path('/proc/meminfo').read_text().splitlines()
gib = next((int(s.split()[1]) / 1048576 for s in mem if s.startswith('MemAvailable:')), 0)
# Stock 512K profile uses about 95 GiB per rank; retain at least 8 GiB spare.
if not files_only and gib < 104:
    errors.append('below 104 GiB launch threshold')
pack = root / sys.argv[3] / f'rank{rank}.ergo'
header = struct.Struct('<Q14I2Q')
if not pack.is_file():
    errors.append(f'missing pack: {pack}')
else:
    with pack.open('rb') as f:
        fields = header.unpack(f.read(header.size))
    ver = fields[1]
    if fields[0] != 0x505431314F475245 or ver not in (1, 2, 3) or fields[2:6] != (rank, 4, 64, 8192) or fields[-1] != pack.stat().st_size:
        errors.append('invalid pack header or size')
    elif ver == 1 and fields[-1] != 92244404224:
        errors.append('invalid v1 pack size')
    elif ver in (2, 3) and fields[-1] < 75 * 1024**3:
        errors.append('invalid v2/v3 pack size')
    profile = sys.argv[4]
    if profile not in ('custom', '') and ver != int(profile[1]):
        errors.append('profile/pack version mismatch')
required = [root / 'packed' / f'{sys.argv[2]}{rank}.ergo', root / 'build/ergo-serve', root / 'build/libergo_fast.so']
if rank == 0:
    required.append(tok_path)
if sys.argv[4] == 'v2-ablit':
    required.extend([root / 'profiles/v2-ablit' / f'wo-rank{rank}.bin', root / 'profiles/v2-ablit/libergo_fast.so'])
for path in required:
    if not path.is_file() or not path.stat().st_size:
        errors.append(f'missing or empty: {path}')
print(f'[rank {rank}] {gib:.2f} GiB available: ' + ('; '.join(errors) or 'OK'))
sys.exit(bool(errors))
PY
    then
        echo "[start-ergo-fast] $h preflight failed" >&2
        blocked=1
    fi
done
if (( blocked )); then
    echo '[start-ergo-fast] Blocked. No processes stopped or started.' >&2
    exit 1
fi
if [[ ${1:-} == --check-only || ${1:-} == --check-files ]]; then
    exit 0
fi

COMMON_ENV="CUDA_DEVICE_MAX_CONNECTIONS=32 ERGO_FAST_LIB_DIR=./lib ERGO_DSPARK_LM_MODE=2stage ERGO_DSPARK_LAYERS_FP4=0 ERGO_USE_TREE=1 ERGO_TREE_NODES=-16 ERGO_USE_FASTTREE=0 ERGO_PREFILL_CHUNK=16384 $EXTRA_ENV"
echo "[start-ergo-fast] Launching all 4 ranks in parallel (head=${RANK0_HOST}:${PORT}, pack=${PACK_DIR}, model=${MODEL_NAME}, ${DRAFTER_DESC})..."

ssh -n -oBatchMode=yes "$RANK0_HOST" "bash -lc 'cd ${REMOTE_DIR} || exit 1; $COMMON_ENV nohup ./build/ergo-serve --rank 0 --pack ./${PACK_DIR}/rank0.ergo ${DRAFTER_FLAG} ./packed/${DRAFTER_PREFIX}0.ergo --tokenizer ${TOKENIZER} --kv-tokens $KV_TOKENS --spec-k $SPEC_K --port $PORT --model $MODEL_NAME > /tmp/ergo-fast-r0.log 2>&1 < /dev/null &'"
ssh -n -oBatchMode=yes "$RANK1_HOST" "bash -lc 'cd ${REMOTE_DIR} || exit 1; $COMMON_ENV nohup ./build/ergo-serve --worker --rank 1 --pack ./${PACK_DIR}/rank1.ergo ${DRAFTER_FLAG} ./packed/${DRAFTER_PREFIX}1.ergo --kv-tokens $KV_TOKENS --spec-k $SPEC_K > /tmp/ergo-fast-r1.log 2>&1 < /dev/null &'"
ssh -n -oBatchMode=yes "$RANK2_HOST" "bash -lc 'cd ${REMOTE_DIR} || exit 1; $COMMON_ENV nohup ./build/ergo-serve --worker --rank 2 --pack ./${PACK_DIR}/rank2.ergo ${DRAFTER_FLAG} ./packed/${DRAFTER_PREFIX}2.ergo --kv-tokens $KV_TOKENS --spec-k $SPEC_K > /tmp/ergo-fast-r2.log 2>&1 < /dev/null &'"
ssh -n -oBatchMode=yes "$RANK3_HOST" "bash -lc 'cd ${REMOTE_DIR} || exit 1; $COMMON_ENV nohup ./build/ergo-serve --worker --rank 3 --pack ./${PACK_DIR}/rank3.ergo ${DRAFTER_FLAG} ./packed/${DRAFTER_PREFIX}3.ergo --kv-tokens $KV_TOKENS --spec-k $SPEC_K > /tmp/ergo-fast-r3.log 2>&1 < /dev/null &'"

T0=$(date +%s)
for _ in $(seq 1 60); do
    if curl -sf "http://${HEAD_ADDR}:${PORT}/health" >/dev/null 2>&1; then
        ELAPSED=$(( $(date +%s) - T0 ))
        echo "[start-ergo-fast] LIVE on http://${HEAD_ADDR}:${PORT} in ${ELAPSED}s!"
        curl -s "http://${HEAD_ADDR}:${PORT}/v1/models"
        echo ""
        exit 0
    fi
    sleep 1
done

echo "[start-ergo-fast] ERROR: timed out waiting for http://${HEAD_ADDR}:${PORT}/health"
for node in "${NODES[@]}"; do
    h="${node%%:*}"; r="${node##*:}"
    echo "=== $h (rank $r) ==="
    ssh "$h" "tail -n 15 /tmp/ergo-fast-r${r}.log 2>/dev/null || true"
done
exit 1
