#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="deepmimo"
POLL_SEC=5
MAX_MEM_MB=800
MAX_UTIL=10
MEM_RATIO=0.85
MAT_SIZE=2048

while [[ $# -gt 0 ]]; do
  case "$1" in
    --conda-env) CONDA_ENV="$2"; shift 2 ;;
    --poll-sec) POLL_SEC="$2"; shift 2 ;;
    --max-mem-mb) MAX_MEM_MB="$2"; shift 2 ;;
    --max-util) MAX_UTIL="$2"; shift 2 ;;
    --mem-ratio) MEM_RATIO="$2"; shift 2 ;;
    --mat-size) MAT_SIZE="$2"; shift 2 ;;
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

exec python train_script/hold_two_gpus.py \
  --poll-sec "$POLL_SEC" \
  --max-mem-mb "$MAX_MEM_MB" \
  --max-util "$MAX_UTIL" \
  --mem-ratio "$MEM_RATIO" \
  --mat-size "$MAT_SIZE"
