#!/usr/bin/env bash
# ==============================================================================
# Benchmark Isolation Control (NOT for Deployment): Strict 108-Target ZeroLeak
# Artificially excludes 272,736 overlapping LIT-PCBA molecules & 108 homologous
# targets (4-mer containment >= 0.08) across all 40,789 assays (both training
# AND Cross-Assay RAG bank) solely for strict zero-leakage LIT-PCBA auditing.
# ==============================================================================
set -euo pipefail

LITPCBA_DIR="${1:-artifacts/litpcba-full}"
OUT_DIR="${2:-artifacts/stage1-v10-ultimate-zero-litpcba}"

python -m molloop.train_stage1 \
  --data artifacts/bioassay-v1 \
  --extra-data artifacts/bioassay-v2-extra,artifacts/bioassay-v3-chembl37 \
  --exclude-litpcba "${LITPCBA_DIR}" \
  --mol-emb artifacts/bioassay-v1/mol_emb_ouroboros.npy \
  --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_emb_esm2_3d_v10_258.npy \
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
  --dropout 0.15 \
  --ema-decay 0.996 \
  --steps 3600 \
  --warmup-steps 300 \
  --batch-size 32 \
  --lr 3e-4 \
  --weight-decay 3e-2 \
  --eval-every 900 \
  --val-assays 100 \
  --workers 4 \
  --bf16 \
  --seed 42 \
  --output "${OUT_DIR}"
