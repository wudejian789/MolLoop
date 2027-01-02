"""Standalone MolLoop (v10 Unified) Inference Demo.

Demonstrates all three inference modes with zero parameter fine-tuning:
  1. Zero-shot virtual screening (t = 0) given a protein sequence (and optional 3D pocket).
  2. Closed-loop in-context screening (t >= 1) with BOTH positive hits and experimental failures.
  3. Zero-shot Multi-Objective Optimization (MPO) combining on-target activity and off-target/toxicity avoidance.

Usage:
  # With a trained checkpoint:
  python scripts/infer_demo.py --checkpoint artifacts/stage1-v10-ultimate-s42/best.pt

  # Quick out-of-the-box smoke test (no checkpoint required):
  python scripts/infer_demo.py --demo-random-init
"""
from __future__ import annotations

import argparse
import torch

from molloop.infer import MolLoopPredictor
from molloop.model import MolLoop, MolLoopConfig


SAMPLE_TARGET_SEQ = (
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWK"
    "RQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEF"
)

CANDIDATES = [
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",     # Gefitinib-like quinazoline
    "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",         # Erlotinib-like quinazoline
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",  # Imatinib-like
    "CC(=O)Oc1ccccc1C(=O)O",                              # Aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",                       # Caffeine
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",                         # Ibuprofen
    "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",         # Omeprazole
    "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1", # Celecoxib
]

# Real-style experimental history: (SMILES, pIC50) — includes BOTH strong hits and experimental failures!
ON_TARGET_HISTORY = [
    ("COc1cc2ncnc(Nc3ccc(Br)cc3)c2cc1OC", 8.4),           # Potent active (4 nM)
    ("COc1cc2ncnc(Nc3cccc(Cl)c3)c2cc1OC", 7.8),           # Active (16 nM)
    ("CC(=O)Nc1ccc(O)cc1", 4.1),                          # Experimental failure (> 80 uM)
    ("O=C(O)c1ccccc1O", 4.0),                             # Experimental failure (> 100 uM)
]

TOX_HISTORY = [
    ("CC(=O)Oc1ccccc1C(=O)O", 0.0),                       # Safe (0)
    ("Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1", 1.0),  # Flagged toxic/off-target (1)
]


def main() -> None:
    p = argparse.ArgumentParser(description="MolLoop v10 unified zero-shot, closed-loop, and MPO inference demo")
    p.add_argument("--checkpoint", type=str, default="", help="Path to trained MolLoop v10 .pt checkpoint")
    p.add_argument("--demo-random-init", action="store_true", help="Run API smoke test with fresh v10 weights")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.checkpoint:
        predictor = MolLoopPredictor.from_checkpoint(args.checkpoint, device=device)
    elif args.demo_random_init:
        cfg = MolLoopConfig(
            use_decoupled_3d=True,
            use_delta_sar_attn=True,
            use_adaptive_delta_sar=True,
            use_mmp_delta_sar=True,
            use_cross_assay_rag=True,
            use_asym_neg_kernel=True,
            use_surprise_gate=True,
            use_pre_exp_surprise=True,
            use_gated_fail_query=True,
            use_decoupled_xt_head=True,
            use_domain_kernel=True,
        )
        predictor = MolLoopPredictor(MolLoop(cfg), device=device)
        print("[Demo] Using randomly initialized unified MolLoop v10 architecture (pass --checkpoint for trained weights).")
    else:
        raise SystemExit("Please pass --checkpoint <path/to/best.pt> or --demo-random-init")

    print("\n=== 1. Zero-Shot Open-Loop Virtual Screening (t = 0) ===")
    res_t0 = predictor.predict(CANDIDATES, target_sequence=SAMPLE_TARGET_SEQ, is_continuous=True, acquisition="greedy")
    for r in res_t0[:4]:
        print(f"  #{r['rank']} | mean={r['mean']:+.3f} | std={r['std']:.3f} | {r['canonical_smiles'][:58]}")

    print("\n=== 2. Closed-Loop Feedback Screening (t = 4 obs, Positives + Failures, MolLoop-ENS) ===")
    res_cl = predictor.predict(
        CANDIDATES,
        history=ON_TARGET_HISTORY,
        target_sequence=SAMPLE_TARGET_SEQ,
        is_continuous=True,
        acquisition="ens",
        remaining_budget=10,
    )
    for r in res_cl[:4]:
        print(f"  #{r['rank']} | ENS={r['acq_score']:+.3f} | mean={r['mean']:+.3f} | std={r['std']:.3f} | {r['canonical_smiles'][:58]}")

    print("\n=== 3. Zero-Shot Multi-Objective Optimization (On-Target +1.0, Toxicity -0.5) ===")
    res_mpo = predictor.predict_mpo(
        CANDIDATES,
        objectives=[
            {"name": "on_target", "weight": 1.0, "history": ON_TARGET_HISTORY, "target_sequence": SAMPLE_TARGET_SEQ, "is_continuous": True},
            {"name": "toxicity",  "weight": -0.5, "history": TOX_HISTORY, "target_sequence": None, "is_continuous": False},
        ],
    )
    for r in res_mpo[:4]:
        print(f"  #{r['rank']} | MPO={r['mpo_score']:+.3f} | breakdown={r['objectives_z']} | {r['canonical_smiles'][:50]}")


if __name__ == "__main__":
    main()
