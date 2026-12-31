#!/usr/bin/env bash
# ==============================================================================
# Complete Evaluation Suite for the ONE Unified MolLoop Flagship Model
# ==============================================================================
set -euo pipefail

CKPT="${1:-artifacts/stage1-molloop-unified-s42/best.pt}"
OUT_DIR="artifacts/eval-molloop"
mkdir -p "${OUT_DIR}"

EMB_FLAGS="--mol-emb artifacts/bioassay-v1/mol_emb_ouroboros.npy --mol-fusion concat --target-emb artifacts/bioassay-v1/target_emb_esm2_3d_256.npy --target-fusion concat"

# 1. Validation Policy Lock (strictly BEFORE touching test)
python -m molloop.diagnose_nmi --data artifacts/bioassay-v1 --extra-data artifacts/bioassay-v2-extra ${EMB_FLAGS} \
  --checkpoint "${CKPT}" --split valid --output "${OUT_DIR}/diag_valid_lock.json"

# 2. 368-Assay Unseen-Target Test (K=0..64, Cliffs, 0-Pos Falsification, Closed-Loop BDB/HTS/MUV)
python -m molloop.diagnose_nmi --data artifacts/bioassay-v1 --extra-data artifacts/bioassay-v2-extra ${EMB_FLAGS} \
  --checkpoint "${CKPT}" --split test --output "${OUT_DIR}/diag_test.json"

# 3. 1.09M Real Compound Two-Stage ZCA Retrieval (lambda=0.003)
python -m molloop.benchmark_retrieval --data artifacts/bioassay-v1 ${EMB_FLAGS} \
  --checkpoint "${CKPT}" --split test --whiten-lambda 0.003 --output "${OUT_DIR}/retrieval_1M_zca003_test.json"

# 4. Real-World DMTA (Congeneric Lead-Opt, Zero-Shot MPO Selectivity/Safety, Real 1.09M PQ-32x8)
python -m molloop.benchmark_nmi_realworld --data artifacts/bioassay-v1 ${EMB_FLAGS} \
  --checkpoint "${CKPT}" --locked-policy MolLoop_ENS --suites leadopt,mpo,billion \
  --output "${OUT_DIR}/realworld_test.json"

# 5. Full Un-Downsampled LIT-PCBA (15 Targets, 2.78M Pairs — ZERO manual 3D toggle needed!)
python -m molloop.benchmark_vs_libraries eval-litpcba \
  --litpcba-dir artifacts/litpcba-full --molloop-fused "${CKPT}" --skip-external-baselines \
  --output "${OUT_DIR}/litpcba_15_test.json"

# 6. Full Un-Downsampled DUD-E (101 Targets, 1.41M Compounds — Out-of-Sample BIC-BMA MolLoop-ENS)
python -m molloop.benchmark_vs_libraries eval-dude \
  --dude-dir artifacts/raw_vs/DUDE --molloop-fused "${CKPT}" --use-ens-lookahead --skip-external-baselines \
  --output "${OUT_DIR}/dude_101_test.json"
