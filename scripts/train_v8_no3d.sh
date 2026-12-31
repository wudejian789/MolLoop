#!/usr/bin/env bash
# ==============================================================================
# MolLoop v8-No3D: Sequence-Only / Pocket-Free Flagship (8.51M params)
# Recommended for ultra-sparse HTS screening (LIT-PCBA: 280 S1 / 243 S2, 14/15)
# and DUD-E multi-series scaffold hopping (88.55% HR, 26.81 unique scaffolds).
# ==============================================================================
set -euo pipefail

SEED="${1:-42}"
OUT_DIR="${2:-artifacts/stage1-v8-no3d-s${SEED}}"

python -m molloop.train_stage1 \
  --data artifacts/bioassay-v1 \
  --extra-data artifacts/bioassay-v2-extra \
  --mol-emb artifacts/bioassay-v1/ouroboros_m1c_2048.npy \
  --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_esm2_pca512.npy \
  --target-fusion concat \
  --target-3d-dim 0 \
  --use-multiview \
  --aux-kernel-gamma 3.0 \
  --modality-dropout 0.15 \
  --use-delta-sar \
  --use-adaptive-delta-sar \
  --use-asym-neg \
  --use-surprise-gate \
  --use-pre-exp-surprise \
  --use-gated-fail-query \
  --use-decoupled-xt-head \
  --use-domain-kernel \
  --exclude-hist-neg-from-cand \
  --p-binarize-cont 0.0 \
  --n-bg-decoys 24 \
  --bg-decoy-weight 0.25 \
  --context-delta-weight 0.30 \
  --iso-weight 0.10 \
  --cross-target-weight 0.25 \
  --t0-intra-weight 0.35 \
  --ema-decay 0.995 \
  --steps 2700 \
  --batch-size 32 \
  --lr 3e-4 \
  --weight-decay 3e-2 \
  --eval-every 300 \
  --val-assays 80 \
  --bf16 \
  --seed "${SEED}" \
  --output "${OUT_DIR}"
