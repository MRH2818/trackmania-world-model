#!/usr/bin/env bash
# One-command pipeline (Linux/macOS): upload Trackmania dataset to Modal -> launch 4x H100 training.
# Usage:
#   ./scripts/train_on_modal.sh [RUN_NAME] [PRESET] [EPOCHS]
# Example:
#   ./scripts/train_on_modal.sh a01_proto proto 300
set -euo pipefail

RUN_NAME="${1:-trackmania_proto}"
PRESET="${2:-proto}"
EPOCHS="${3:-300}"
DATASET_NAME="${DATASET_NAME:-diamond_trackmania}"
DATASET_DIR="${DATASET_DIR:-data/diamond_trackmania}"
RAW_DIR="${RAW_DIR:-data/raw_hdf5}"
VOLUME_NAME="${VOLUME_NAME:-trackmania-diamond-vol}"
REMOTE_BUILD="${REMOTE_BUILD:-0}"

if ! command -v modal >/dev/null 2>&1; then
  echo "[1/5] Installing modal..."
  pip install -q "modal>=0.73.0"
fi

if ! modal token info >/dev/null 2>&1; then
  echo "[2/5] Authenticating Modal..."
  modal setup
fi

echo "[3/5] Ensuring Modal volume '${VOLUME_NAME}' exists..."
modal volume create "${VOLUME_NAME}" >/dev/null 2>&1 || true

if [[ "${REMOTE_BUILD}" == "1" ]]; then
  echo "[4/5] Uploading raw HDF5s (${RAW_DIR}) and building low_res remotely on Modal CPU..."
  modal volume put "${VOLUME_NAME}" "${RAW_DIR}" /data/raw_hdf5 --force
  modal run modal_app/train_diamond.py --mode build-dataset --raw-dir raw_hdf5 --dataset-name "${DATASET_NAME}"
else
  if [[ ! -f "${DATASET_DIR}/low_res/train/info.pt" ]]; then
    echo "[4/5] Formatting ${RAW_DIR} -> ${DATASET_DIR}..."
    python3 -m src.build_diamond_dataset --input-dir "${RAW_DIR}" --out-dir "${DATASET_DIR}" --link-mode hardlink
  fi
  echo "[4/5] Uploading ${DATASET_DIR} -> /data/${DATASET_NAME}..."
  modal volume put "${VOLUME_NAME}" "${DATASET_DIR}" "/data/${DATASET_NAME}" --force
fi

echo "[5/5] Launching 4x H100 training (--detach) for '${RUN_NAME}' (${PRESET}, ${EPOCHS} epochs)..."
modal run --detach modal_app/train_diamond.py \
  --run-name "${RUN_NAME}" \
  --dataset-name "${DATASET_NAME}" \
  --preset "${PRESET}" \
  --epochs "${EPOCHS}"

echo ""
echo "Launched! Download weights when done:"
echo "  modal volume get ${VOLUME_NAME} /runs/${RUN_NAME}/checkpoints/agent.pt ./agent.pt"
