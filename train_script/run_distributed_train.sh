#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/ruihang/DeepMIMO/DeepMIMO/clawbot_codes"
LOCK_DIR="/tmp/deepmimo_gpu_locks"
RUN_DIR="$PROJECT_DIR/train_script"
POLL_SEC=5
MAX_MEM_MB=800
MAX_UTIL=10
NUM_GPUS=1
CONDA_ENV=""
TRAIN_ARGS=""
EXCLUSIVE_MODE=0
ENABLE_KILL_AUDIT=1

mkdir -p "$LOCK_DIR" "$RUN_DIR"

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "[ERROR] $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --conda-env) CONDA_ENV="$2"; shift 2 ;;
    --num-gpus) NUM_GPUS="$2"; shift 2 ;;
    --poll-sec) POLL_SEC="$2"; shift 2 ;;
    --max-mem-mb) MAX_MEM_MB="$2"; shift 2 ;;
    --max-util) MAX_UTIL="$2"; shift 2 ;;
    --train-args) TRAIN_ARGS="$2"; shift 2 ;;
    --exclusive-mode) EXCLUSIVE_MODE=1; shift 1 ;;
    --disable-kill-audit) ENABLE_KILL_AUDIT=0; shift 1 ;;
    *) die "Unknown arg: $1" ;;
  esac
done

[[ -n "$CONDA_ENV" ]] || die "--conda-env is required"

# conda
if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
  die "Cannot find conda.sh under ~/miniconda3 or ~/anaconda3"
fi
conda activate "$CONDA_ENV" || die "Failed to activate conda env: $CONDA_ENV"

cd "$PROJECT_DIR" || die "Cannot cd to $PROJECT_DIR"
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found"
command -v torchrun >/dev/null 2>&1 || die "torchrun not found in current env"

LOCK_FDS=()
SELECTED_GPUS=()
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
PID_FILE="$RUN_DIR/train_${RUN_ID}.pid"
AUDIT_LOG="$RUN_DIR/train_${RUN_ID}_kill_audit.log"
START_ISO="$(date --iso-8601=seconds 2>/dev/null || date '+%F %T')"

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

report_possible_killer() {
  local target_pid="$1"
  [[ "$ENABLE_KILL_AUDIT" -eq 1 ]] || return 0
  command -v ausearch >/dev/null 2>&1 || return 0

  {
    echo "===== kill audit report ====="
    echo "run_id=$RUN_ID"
    echo "target_pid=$target_pid"
    echo "start=$START_ISO"
    echo "generated_at=$(date '+%F %T')"
    echo
    echo "[raw ausearch events filtered by key=proc_kill_watch]"
    sudo ausearch -k proc_kill_watch -ts "$START_ISO" -i || true
    echo
    echo "[hint] check records where a0=$target_pid (target pid), a1=9 means SIGKILL"
    echo "[hint] look at auid/uid/exe/comm to identify killer"
  } | tee "$AUDIT_LOG"

  log "Kill-audit report saved to: $AUDIT_LOG"
}

trap cleanup EXIT INT TERM

setup_kill_audit_rules() {
  [[ "$ENABLE_KILL_AUDIT" -eq 1 ]] || return 0
  if ! command -v auditctl >/dev/null 2>&1; then
    log "auditctl not found; skip kill-audit setup"
    return 0
  fi

  log "Ensuring audit kill rules are present (sudo)"
  sudo auditctl -a always,exit -F arch=b64 -S kill -S tgkill -S tkill -k proc_kill_watch >/dev/null 2>&1 || true
  sudo auditctl -a always,exit -F arch=b32 -S kill -S tgkill -S tkill -k proc_kill_watch >/dev/null 2>&1 || true
}

gpu_has_process() {
  local gpu_idx="$1"
  local pids
  pids=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader,nounits 2>/dev/null | awk -F',' '{gsub(/ /, "", $0); print $1}' | tr '
' ' ')
  if [[ -z "${pids// }" ]]; then
    return 1
  fi
  # fallback robust check via per-gpu pmon
  local cnt
  cnt=$(nvidia-smi pmon -c 1 -s um 2>/dev/null | awk -v g="$gpu_idx" '$1==g && $2!="-" {c++} END{print c+0}')
  [[ "$cnt" -gt 0 ]]
}

list_candidate_gpus() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' '
}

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
    [[ -n "$idx" ]] || continue
    if (( mem <= MAX_MEM_MB && util <= MAX_UTIL )); then
      # In exclusive mode, skip any GPU with existing compute processes.
      if [[ "$EXCLUSIVE_MODE" -eq 1 ]] && gpu_has_process "$idx"; then
        continue
      fi
      if try_lock_gpu "$idx"; then
        picked+=("$idx")
        if (( ${#picked[@]} >= NUM_GPUS )); then
          echo "${picked[*]}"
          return 0
        fi
      fi
    fi
  done < <(list_candidate_gpus)

  release_round_locks
  return 1
}

setup_kill_audit_rules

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
  log "Enabling EXCLUSIVE_PROCESS mode on selected GPUs (sudo)"
  for g in "${SELECTED_GPUS[@]}"; do
    sudo nvidia-smi -i "$g" -c EXCLUSIVE_PROCESS
  done
fi

NPROC=${#SELECTED_GPUS[@]}
log "Launching torchrun with nproc_per_node=$NPROC"

set +e
torchrun --nproc_per_node="$NPROC" train.py $TRAIN_ARGS &
TRAIN_PID=$!
set -e

echo "$TRAIN_PID" > "$PID_FILE"
log "Train PID: $TRAIN_PID (saved to $PID_FILE)"

set +e
wait "$TRAIN_PID"
RC=$?
set -e

if [[ "$RC" -ne 0 ]]; then
  log "Training exited abnormally with code $RC"
  report_possible_killer "$TRAIN_PID"
  exit "$RC"
fi

log "Training completed successfully."
