#!/usr/bin/env bash
# ==============================================================================
# MolLoop v8 Complete Evaluation Suite (Zero-Leakage Test, Retrieval, External)
# ==============================================================================
set -euo pipefail

CKPT_FULL="${1:-artifacts/stage1-v8-full-s42/best.pt}"
CKPT_NO3D="${2:-artifacts/stage1-v8-no3d-s42/best.pt}"
CKPT_ZERO="${3:-artifacts/stage1-v8-zero-litpcba/best.pt}"
CKPT_TEMP="${4:-artifacts/stage1-v8-temporal/best.pt}"
OUT_DIR="artifacts/eval-v8"
mkdir -p "${OUT_DIR}"

# 1. Validation Policy Lock (strictly BEFORE touching test)
python -m molloop.diagnose_nmi \
  --data artifacts/bioassay-v1 --extra-data artifacts/bioassay-v2-extra \
  --mol-emb artifacts/bioassay-v1/ouroboros_m1c_2048.npy --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_esm2_pca512_plus_drugclip3d128.npy --target-fusion concat \
  --checkpoint "${CKPT_FULL}" --split valid \
  --output "${OUT_DIR}/diag_v8_full_valid_lock.json"

# 2. 368-Assay Unseen-Target Test (K=0..64, Cliffs, 0-Pos Falsification, Closed-Loop)
python -m molloop.diagnose_nmi \
  --data artifacts/bioassay-v1 --extra-data artifacts/bioassay-v2-extra \
  --mol-emb artifacts/bioassay-v1/ouroboros_m1c_2048.npy --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_esm2_pca512_plus_drugclip3d128.npy --target-fusion concat \
  --checkpoint "${CKPT_FULL}" --split test \
  --output "${OUT_DIR}/diag_v8_full_test.json"

# 3. 1.09M Real Compound Two-Stage ZCA Retrieval (lambda=0.003)
python -m molloop.benchmark_retrieval \
  --data artifacts/bioassay-v1 \
  --mol-emb artifacts/bioassay-v1/ouroboros_m1c_2048.npy --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_esm2_pca512_plus_drugclip3d128.npy --target-fusion concat \
  --checkpoint "${CKPT_FULL}" --split test --whiten-lambda 0.003 \
  --output "${OUT_DIR}/retrieval_v8_full_zca003_test.json"

# 4. Real-World DMTA (Lead-Opt, Zero-Shot MPO Selectivity/Safety, Real 1.09M PQ-32x8)
python -m molloop.benchmark_nmi_realworld \
  --data artifacts/bioassay-v1 \
  --mol-emb artifacts/bioassay-v1/ouroboros_m1c_2048.npy --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_esm2_pca512_plus_drugclip3d128.npy --target-fusion concat \
  --checkpoint "${CKPT_FULL}" --locked-policy MolLoop_ENS \
  --suites lead_opt,mpo,billion_pq \
  --output "${OUT_DIR}/realworld_v8_full_test.json"

# 5. Strict Causal Record-Level Prospective Temporal (2021-2026)
python -m molloop.benchmark_nmi_realworld \
  --data artifacts/bioassay-v1 \
  --mol-emb artifacts/bioassay-v1/ouroboros_m1c_2048.npy --mol-fusion concat \
  --target-emb artifacts/bioassay-v1/target_esm2_pca512_pre2020.npy --target-fusion concat \
  --checkpoint "${CKPT_TEMP}" --locked-policy MolLoop_ENS \
  --suites temporal \
  --output "${OUT_DIR}/temporal_v8_2021_2026.json"

# 6. Full Un-Downsampled LIT-PCBA (15 Targets, 2.78M Pairs) — No3D & Strict 107-Target ZeroLeak
python -m molloop.benchmark_vs_libraries eval-litpcba \
  --litpcba-dir artifacts/litpcba-full \
  --molloop-fused "${CKPT_NO3D}" \
  --skip-external-baselines \
  --output "${OUT_DIR}/litpcba_v8_no3d_ucb_test.json"

python -m molloop.benchmark_vs_libraries eval-litpcba \
  --litpcba-dir artifacts/litpcba-full \
  --molloop-zero-litpcba "${CKPT_ZERO}" \
  --use-ens-lookahead \
  --skip-external-baselines \
  --output "${OUT_DIR}/litpcba_v8_zero_3d_bma_test.json"

# 7. Full Un-Downsampled DUD-E (101 Targets, 1.41M Compounds) — Zero-Param BIC-BMA MolLoop-ENS
python -m molloop.benchmark_vs_libraries eval-dude \
  --dude-dir datasets/DUD-E \
  --molloop-fused "${CKPT_NO3D}" \
  --use-ens-lookahead \
  --skip-external-baselines \
  --output "${OUT_DIR}/dude_v8_no3d_bma_all.json"
