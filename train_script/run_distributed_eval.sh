#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/ruihang/DeepMIMO/DeepMIMO/clawbot_codes"
LOCK_DIR="/tmp/deepmimo_gpu_locks"
POLL_SEC=5
MAX_MEM_MB=12000
MAX_UTIL=95
NUM_GPUS=2
CONDA_ENV=""
EVAL_ARGS=""
EXCLUSIVE_MODE=0
MASTER_PORT=""

mkdir -p "$LOCK_DIR"

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "[ERROR] $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --conda-env) CONDA_ENV="$2"; shift 2 ;;
    --num-gpus) NUM_GPUS="$2"; shift 2 ;;
    --poll-sec) POLL_SEC="$2"; shift 2 ;;
    --max-mem-mb) MAX_MEM_MB="$2"; shift 2 ;;
    --max-util) MAX_UTIL="$2"; shift 2 ;;
    --eval-args) EVAL_ARGS="$2"; shift 2 ;;
    --exclusive-mode) EXCLUSIVE_MODE=1; shift 1 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    *) die "Unknown arg: $1" ;;
  esac
done

[[ -n "$CONDA_ENV" ]] || die "--conda-env is required"

if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
  die "Cannot find conda.sh"
fi
conda activate "$CONDA_ENV" || die "Failed to activate conda env: $CONDA_ENV"

cd "$PROJECT_DIR" || die "Cannot cd to $PROJECT_DIR"
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found"
command -v torchrun >/dev/null 2>&1 || die "torchrun not found"

pick_free_port() {
  python - <<'PY'
import socket
for p in range(29500, 29999):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("127.0.0.1", p))
        print(p)
        s.close()
        break
    except OSError:
        s.close()
        continue
else:
    raise SystemExit(1)
PY
}

if [[ -z "$MASTER_PORT" ]]; then
  MASTER_PORT="$(pick_free_port)" || die "Failed to find a free master_port"
fi

LOCK_FDS=()
SELECTED_GPUS=()

cleanup() {
  set +e
  for fd in "${LOCK_FDS[@]:-}"; do
    eval "exec ${fd}>&-"
  done
  if [[ "$EXCLUSIVE_MODE" -eq 1 ]] && [[ "${#SELECTED_GPUS[@]}" -gt 0 ]]; then
    for g in "${SELECTED_GPUS[@]}"; do
      sudo nvidia-smi -i "$g" -c DEFAULT >/dev/null 2>&1 || true
    done
  fi
}
trap cleanup EXIT INT TERM

try_lock_gpu() {
  local gpu_idx="$1"
  local lock_file="$LOCK_DIR/gpu_${gpu_idx}.lock"
  local fd
  for fd in $(seq 200 400); do
    if ! { true >&$fd; } 2>/dev/null; then
      break
    fi
  done
  eval "exec ${fd}>\"${lock_file}\""
  if flock -n "$fd"; then
    LOCK_FDS+=("$fd")
    return 0
  else
    eval "exec ${fd}>&-"
    return 1
  fi
}

release_round_locks() {
  for fd in "${LOCK_FDS[@]:-}"; do
    eval "exec ${fd}>&-"
  done
  LOCK_FDS=()
}

pick_and_lock_gpus() {
  local picked=()
  while IFS=',' read -r idx mem util; do
    idx="${idx// /}"
    mem="${mem// /}"
    util="${util// /}"
    [[ -n "$idx" ]] || continue
    if (( mem <= MAX_MEM_MB && util <= MAX_UTIL )); then
      if try_lock_gpu "$idx"; then
        picked+=("$idx")
        if (( ${#picked[@]} >= NUM_GPUS )); then
          echo "${picked[*]}"
          return 0
        fi
      fi
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)

  release_round_locks
  return 1
}

log "Waiting for ${NUM_GPUS} free GPU(s): mem<=${MAX_MEM_MB}MB, util<=${MAX_UTIL}%"
while true; do
  if gpu_str=$(pick_and_lock_gpus); then
    read -r -a SELECTED_GPUS <<< "$gpu_str"
    break
  fi
  log "No sufficient free GPUs yet. Sleep ${POLL_SEC}s ..."
  sleep "$POLL_SEC"
done

log "Selected GPUs: ${SELECTED_GPUS[*]}"
export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${SELECTED_GPUS[*]}")"

if [[ "$EXCLUSIVE_MODE" -eq 1 ]]; then
  log "Enabling EXCLUSIVE_PROCESS mode on selected GPUs"
  for g in "${SELECTED_GPUS[@]}"; do
    sudo nvidia-smi -i "$g" -c EXCLUSIVE_PROCESS
  done
fi

NPROC=${#SELECTED_GPUS[@]}
log "Launching eval torchrun with nproc_per_node=$NPROC, master_port=$MASTER_PORT"
set +e
torchrun --master_port="$MASTER_PORT" --nproc_per_node="$NPROC" eval.py $EVAL_ARGS
RC=$?
set -e

if [[ "$RC" -ne 0 ]]; then
  die "Distributed eval failed with code $RC"
fi

log "Distributed eval finished. Merging shard outputs..."
python train_script/merge_eval_shards.py --latest --eval_outputs_root /home/ruihang/dataset/DeepMIMO/output/eval_outputs
log "Done."
