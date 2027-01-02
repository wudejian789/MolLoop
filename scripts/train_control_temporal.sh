#!/usr/bin/env bash
# ==============================================================================
# Benchmark Isolation Control (NOT for Deployment): Strict Causal Temporal <=2020
# Trains strictly on <= 2020 records (4,042 assays) with causally recomputed
# thresholds, <= 2020 ESM-2 PCA + 94.3% 3D pockets, Sparse MMP-DeltaSAR, and
# strictly <= 2020 Cross-Assay RAG bank for prospective 2021-2026 evaluation.
# ==============================================================================
set -euo pipefail

OUT_DIR="${1:-artifacts/stage1-v10-ultimate-temporal}"

python -m molloop.train_stage1 \
  --data artifacts/bioassay-v1 \
  --max-train-year 2020 \
  --mol-emb artifacts/bioassay-v1/mol_emb_ouroboros.npy \
  --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_emb_esm2_3d_v10_258_le2020.npy \
  --target-fusion concat \
  --target-3d-dim 130 \
  --target-3d-dropout 0.35 \
  --use-decoupled-3d \
  --use-multiview \
  --aux-kernel-gamma 3.0 \
  --modality-dropout 0.15 \
  --use-delta-sar \
  --use-adaptive-delta-sar \
  --use-mmp-delta-sar \
  --use-cross-assay-rag \
  --max-aux 16 \
  --p-aux-dropout 0.25 \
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
