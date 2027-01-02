#!/usr/bin/env bash
# ==============================================================================
# Complete Evaluation Suite for the ONE Unified MolLoop v10 Flagship Model
# ==============================================================================
set -euo pipefail

CKPT="${1:-artifacts/stage1-v10-ultimate-s42/best.pt}"
OUT_DIR="${2:-artifacts/eval-v10}"
mkdir -p "${OUT_DIR}"

EXTRA="artifacts/bioassay-v2-extra,artifacts/bioassay-v3-chembl37"
MEMB="artifacts/bioassay-v1/mol_emb_ouroboros.npy"
TEMB="artifacts/bioassay-v1/target_emb_esm2_3d_v10_258.npy"
EMB_FLAGS="--mol-emb ${MEMB} --mol-fusion concat --target-emb ${TEMB} --target-fusion concat"

# 1. 368-Assay Unseen-Target Test (WITH Cross-Assay RAG & standalone --no-rag ablation)
python -m molloop.diagnose_nmi --data artifacts/bioassay-v1 --extra-data "${EXTRA}" ${EMB_FLAGS} \
  --checkpoint "${CKPT}" --split test --output "${OUT_DIR}/diag_test.json"

python -m molloop.diagnose_nmi --data artifacts/bioassay-v1 --extra-data "${EXTRA}" ${EMB_FLAGS} \
  --checkpoint "${CKPT}" --split test --no-rag --output "${OUT_DIR}/diag_norag_test.json"

# 2. 1.09M Real Compound Two-Stage ZCA Retrieval (lambda=0.003)
python -m molloop.benchmark_retrieval --data artifacts/bioassay-v1 --extra-data "${EXTRA}" ${EMB_FLAGS} \
  --checkpoint "${CKPT}" --split test --whiten-lambda 0.003 --output "${OUT_DIR}/retrieval_1M_zca003_test.json"

# 3. Real-World DMTA (Congeneric Lead-Opt, Zero-Shot MPO Selectivity/Safety, Real 1.09M PQ-32x8)
python -m molloop.benchmark_nmi_realworld --data artifacts/bioassay-v1 --extra-data "${EXTRA}" ${EMB_FLAGS} \
  --checkpoint "${CKPT}" --locked-policy MolLoop_ENS --suites leadopt,mpo,billion \
  --output "${OUT_DIR}/realworld_test.json"

# 4. Full Un-Downsampled LIT-PCBA (15 Targets, 2.78M Pairs — UCB & OOS BIC-BMA)
python -m molloop.benchmark_vs_libraries eval-litpcba \
  --litpcba-dir artifacts/litpcba-full --molloop-fused "${CKPT}" \
  --rag-data artifacts/bioassay-v1 --rag-extra-data "${EXTRA}" \
  --rag-mol-emb "${MEMB}" --rag-target-emb "${TEMB}" \
  --skip-external-baselines --output "${OUT_DIR}/litpcba_15_ucb.json"

# 5. Full Un-Downsampled DUD-E (101 Targets, 1.41M Compounds — Out-of-Sample BIC-BMA MolLoop-ENS)
python -m molloop.benchmark_vs_libraries eval-dude \
  --dude-dir artifacts/raw_vs/DUDE --molloop-fused "${CKPT}" --use-ens-lookahead \
  --rag-data artifacts/bioassay-v1 --rag-extra-data "${EXTRA}" \
  --rag-mol-emb "${MEMB}" --rag-target-emb "${TEMB}" \
  --skip-external-baselines --output "${OUT_DIR}/dude_101_bma.json"
