#!/usr/bin/env bash
set -euo pipefail

cd /home/ruihang/DeepMIMO/DeepMIMO/clawbot_codes

CONDA_ENV="deepmimo"
SCENARIO="boston5g_28"
EPOCHS_PER_ROUND=20
NUM_GROUPS=10240
SLEEP_SEC=30
# 1: keep looping forever even if STOP file exists (default)
# 0: allow STOP file to terminate loop
IGNORE_STOP_FILE=1

# Stop loop by creating this file:
#   touch train_script/STOP_KEEP_TRAINING
STOP_FILE="train_script/STOP_KEEP_TRAINING"

while true; do
  if [[ "${IGNORE_STOP_FILE}" != "1" ]] && [[ -f "$STOP_FILE" ]]; then
    echo "[KEEP] stop file found, exiting."
    rm -f "$STOP_FILE"
    exit 0
  fi

  LAST_CKPT=$(ls -t /home/ruihang/dataset/DeepMIMO/output/run_*/checkpoint-last.pth 2>/dev/null | head -n 1 || true)

  TRAIN_ARGS="--scenario ${SCENARIO} --epochs ${EPOCHS_PER_ROUND} --num_groups ${NUM_GROUPS}"
  if [[ -n "${LAST_CKPT}" ]]; then
    TRAIN_ARGS="${TRAIN_ARGS} --resume ${LAST_CKPT}"
    echo "[KEEP] resume from: ${LAST_CKPT}"
  else
    echo "[KEEP] no checkpoint found, start fresh."
  fi

  echo "[KEEP] launching 2-GPU training round..."
  bash train_script/run_distributed_train.sh \
    --conda-env "${CONDA_ENV}" \
    --num-gpus 2 \
    --max-mem-mb 12000 \
    --max-util 95 \
    --train-args "${TRAIN_ARGS}" || true

  echo "[KEEP] round ended, sleep ${SLEEP_SEC}s then retry..."
  sleep "${SLEEP_SEC}"
done
