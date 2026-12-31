#!/usr/bin/env bash
# ==============================================================================
# Benchmark Isolation Control (NOT for Deployment): Strict 107-Target ZeroLeak
# Artificially excludes 182,114 overlapping LIT-PCBA molecules & 107 homologous
# targets (4-mer containment >= 0.08) solely for zero-leakage LIT-PCBA auditing.
# ==============================================================================
set -euo pipefail

LITPCBA_DIR="${1:-artifacts/litpcba-full}"
OUT_DIR="${2:-artifacts/stage1-control-zero-litpcba}"

python -m molloop.train_stage1 \
  --data artifacts/bioassay-v1 \
  --extra-data artifacts/bioassay-v2-extra \
  --exclude-litpcba "${LITPCBA_DIR}" \
  --mol-emb artifacts/bioassay-v1/mol_emb_ouroboros.npy \
  --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_emb_esm2_3d_256.npy \
  --target-fusion concat \
  --target-3d-dim 128 \
  --target-3d-dropout 0.40 \
  --use-decoupled-3d \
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
