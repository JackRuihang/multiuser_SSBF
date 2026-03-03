#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="deepmimo"
POLL_SEC=5
MAX_MEM_MB=800
MAX_UTIL=10
MEM_RATIO=0.85
MAT_SIZE=2048
LOCK_EXCLUSIVE=1
RESTORE_ON_EXIT=0
SUDO_KEEPALIVE=1
SUDO_KEEPALIVE_PID=""

log() { echo "[$(date '+%F %T')] $*"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --conda-env) CONDA_ENV="$2"; shift 2 ;;
    --poll-sec) POLL_SEC="$2"; shift 2 ;;
    --max-mem-mb) MAX_MEM_MB="$2"; shift 2 ;;
    --max-util) MAX_UTIL="$2"; shift 2 ;;
    --mem-ratio) MEM_RATIO="$2"; shift 2 ;;
    --mat-size) MAT_SIZE="$2"; shift 2 ;;
    --lock-exclusive) LOCK_EXCLUSIVE=1; shift 1 ;;
    --no-lock-exclusive) LOCK_EXCLUSIVE=0; shift 1 ;;
    --restore-on-exit) RESTORE_ON_EXIT=1; shift 1 ;;
    --no-restore-on-exit) RESTORE_ON_EXIT=0; shift 1 ;;
    --sudo-keepalive) SUDO_KEEPALIVE=1; shift 1 ;;
    --no-sudo-keepalive) SUDO_KEEPALIVE=0; shift 1 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
  echo "Cannot find conda.sh" >&2
  exit 1
fi

conda activate "$CONDA_ENV"
cd /home/ruihang/DeepMIMO/DeepMIMO/clawbot_codes

command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi not found" >&2; exit 1; }

if [[ "$LOCK_EXCLUSIVE" -eq 1 && "$SUDO_KEEPALIVE" -eq 1 ]]; then
  log "sudo pre-auth now (enter password once; script will keep it alive while waiting)"
  sudo -v
  (
    while true; do
      sudo -n true >/dev/null 2>&1 || exit 0
      sleep 60
    done
  ) &
  SUDO_KEEPALIVE_PID=$!
  log "sudo keepalive started: pid=$SUDO_KEEPALIVE_PID"
fi

pick_two_free() {
  local rows pmon idx mem util busy
  rows=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  pmon=$(nvidia-smi pmon -c 1 -s um 2>/dev/null || true)
  local picked=()

  while IFS=',' read -r idx mem util; do
    [[ -n "$idx" ]] || continue
    busy=$(echo "$pmon" | awk -v g="$idx" '$1==g && $2!="-" {c++} END{print c+0}')
    if (( mem <= MAX_MEM_MB && util <= MAX_UTIL && busy == 0 )); then
      picked+=("$idx")
      if (( ${#picked[@]} == 2 )); then
        echo "${picked[*]}"
        return 0
      fi
    fi
  done <<< "$rows"

  return 1
}

PICKED=()
while true; do
  if gpus=$(pick_two_free); then
    read -r -a PICKED <<< "$gpus"
    break
  fi
  log "waiting 2 free GPUs (mem<=${MAX_MEM_MB}MB util<=${MAX_UTIL}%) ..."
  sleep "$POLL_SEC"
done

log "selected GPUs: ${PICKED[*]}"

cleanup() {
  set +e
  if [[ -n "${SUDO_KEEPALIVE_PID:-}" ]]; then
    kill "$SUDO_KEEPALIVE_PID" >/dev/null 2>&1 || true
  fi
  if [[ "$LOCK_EXCLUSIVE" -eq 1 && "$RESTORE_ON_EXIT" -eq 1 ]]; then
    for g in "${PICKED[@]:-}"; do
      sudo nvidia-smi -i "$g" -c DEFAULT >/dev/null 2>&1 || true
    done
  fi
}
trap cleanup EXIT INT TERM

if [[ "$LOCK_EXCLUSIVE" -eq 1 ]]; then
  log "setting EXCLUSIVE_PROCESS on GPUs: ${PICKED[*]}"
  for g in "${PICKED[@]}"; do
    sudo nvidia-smi -i "$g" -c EXCLUSIVE_PROCESS
  done
fi

GPU_IDS_CSV="$(IFS=,; echo "${PICKED[*]}")"
log "starting hold process on GPUs: ${GPU_IDS_CSV}"

exec python train_script/train_gpu.py \
  --gpu-ids "$GPU_IDS_CSV" \
  --poll-sec "$POLL_SEC" \
  --max-mem-mb "$MAX_MEM_MB" \
  --max-util "$MAX_UTIL" \
  --mem-ratio "$MEM_RATIO" \
  --mat-size "$MAT_SIZE"
