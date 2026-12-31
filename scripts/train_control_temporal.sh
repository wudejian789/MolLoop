#!/usr/bin/env bash
# ==============================================================================
# Benchmark Isolation Control (NOT for Deployment): Strict Causal Temporal <=2020
# Trains strictly on <= 2020 records with causally recomputed thresholds and
# <= 2020 ESM-2 PCA solely to benchmark prospective 2021-2026 generalization.
# ==============================================================================
set -euo pipefail

OUT_DIR="${1:-artifacts/stage1-control-temporal}"

python -m molloop.train_stage1 \
  --data artifacts/bioassay-v1 \
  --max-train-year 2020 \
  --mol-emb artifacts/bioassay-v1/mol_emb_ouroboros.npy \
  --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_emb_esm2_pca128_le2020.npy \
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
  --dropout 0.18 \
  --ema-decay 0.995 \
  --steps 2700 \
  --batch-size 32 \
  --lr 3e-4 \
  --weight-decay 3e-2 \
  --eval-every 900 \
  --val-assays 100 \
  --workers 4 \
  --bf16 \
  --seed 42 \
  --output "${OUT_DIR}"
