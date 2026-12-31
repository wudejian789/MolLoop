from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .baselines import tanimoto_kernel_matrix
from .data import BioAssayCorpus
from .diagnose_nmi import build_train_molecule_and_scaffold_sets
from .evaluate import paired_bootstrap_ci


def _gp_predict_from_kernel(K_full: np.ndarray, ctx_idx: np.ndarray, qry_idx: np.ndarray, y_ctx: np.ndarray, noise: float = 0.08) -> np.ndarray:
    K_oo = K_full[np.ix_(ctx_idx, ctx_idx)]
    K_po = K_full[np.ix_(qry_idx, ctx_idx)]
    y = y_ctx.astype(np.float64)
    ym, ys = float(y.mean()), float(y.std())
    yc = (y - ym) / (ys + 1e-6) if ys > 1e-6 else (y - ym)
    L = np.linalg.cholesky(K_oo + noise * np.eye(len(ctx_idx)))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
    return K_po @ alpha


def _rbf_cosine_kernel(X: np.ndarray, gamma: float = 2.0) -> np.ndarray:
    x = np.nan_to_num(X.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    cos = np.clip(x @ x.T, -1.0, 1.0)
    return np.exp(-gamma * (1.0 - cos))


def run_zero_training_kernel_ablation(
    data_dir: str | Path,
    out_path: str | Path,
    *,
    split: str = "test",
    seed: int = 42,
) -> dict:
    """Level 1 Controlled Probe: Apples-to-apples representation quality across ALL 152 unseen test assays
    with ZERO confounding from neural training — compares Non-Pretrained ECFP+MACCS Tanimoto against
    Uni-Mol, DrugCLIP (512 & 128), GeminiMol, Ouroboros_M1c, and MolMetaLM (both Standalone and 50/50 Fused).
    """
    data_p = Path(data_dir)
    corpus = BioAssayCorpus(data_p)
    train_mids, train_scafs = build_train_molecule_and_scaffold_sets(corpus)

    enc_files = {
        "UniMol_512": data_p / "mol_emb_unimol.npy",
        "DrugCLIP_512": data_p / "mol_emb_drugclip_512.npy",
        "DrugCLIP_128": data_p / "mol_emb_drugclip_128.npy",
        "GeminiMol_2048": data_p / "mol_emb_geminimol.npy",
        "Ouroboros_M1c_2048": data_p / "mol_emb_ouroboros.npy",
        "MolMetaLM_768": data_p / "mol_emb_molmetalm.npy",
    }
    embs = {}
    for name, fp in enc_files.items():
        if fp.exists():
            arr = np.load(fp, mmap_mode="r")
            embs[name] = arr
            print(f"[Probe] Loaded {name}: {arr.shape}", flush=True)

    methods = ["ECFP_MACCS_Tanimoto"]
    for name in embs:
        methods.append(f"Only_{name}")
        methods.append(f"Fused_ECFP+{name}")

    # Collect per-assay paired metrics
    metrics: dict[str, dict[str, list[float]]] = {
        k: {m: [] for m in methods}
        for k in ["bdb_k4", "bdb_k16", "bdb_k32", "bdb_unseen_scaf_k16", "hts_k16", "muv_k16", "cliffs_k32"]
    }

    rng = np.random.default_rng(seed)
    indices = corpus.assay_indices(split)
    t0 = time.time()

    for aidx in indices:
        assay = corpus.get_assay(aidx)
        mids = assay["mol_ids"]
        vals = assay["values"]
        is_cont = bool(assay["is_continuous"])
        src = assay["source"]
        n = len(mids)
        if n < 30:
            continue

        fp_feats = np.asarray(corpus.mol_features[mids], dtype=np.float32)
        K_tan = tanimoto_kernel_matrix(fp_feats, fp_feats)
        kernels = {"ECFP_MACCS_Tanimoto": K_tan}
        for name, arr in embs.items():
            K_e = _rbf_cosine_kernel(np.asarray(arr[mids], dtype=np.float32), gamma=2.0)
            kernels[f"Only_{name}"] = K_e
            kernels[f"Fused_ECFP+{name}"] = 0.5 * K_tan + 0.5 * K_e

        unseen_scaf_all = np.array([corpus.mol_scaffolds[int(m)] not in train_scafs for m in mids], dtype=bool)
        perm = rng.permutation(n)

        if is_cont:
            for k, bname in [(4, "bdb_k4"), (16, "bdb_k16"), (32, "bdb_k32")]:
                if n < k + 15:
                    continue
                ctx, qry = perm[:k], perm[k:]
                yq = vals[qry]
                if float(np.std(yq)) < 1e-4:
                    continue
                rhos_this = {}
                ok = True
                for m in methods:
                    pred = _gp_predict_from_kernel(kernels[m], ctx, qry, vals[ctx])
                    r = float(spearmanr(pred, yq).statistic) if np.std(pred) > 1e-8 else float("nan")
                    if not math.isfinite(r):
                        ok = False
                        break
                    rhos_this[m] = r
                if ok:
                    for m in methods:
                        metrics[bname][m].append(rhos_this[m])

                if k == 16:
                    us_msk = unseen_scaf_all[qry]
                    if int(us_msk.sum()) >= 10 and float(np.std(yq[us_msk])) > 1e-4:
                        us_rhos = {}
                        ok_us = True
                        for m in methods:
                            pred = _gp_predict_from_kernel(kernels[m], ctx, qry, vals[ctx])[us_msk]
                            r = float(spearmanr(pred, yq[us_msk]).statistic) if np.std(pred) > 1e-8 else float("nan")
                            if not math.isfinite(r):
                                ok_us = False
                                break
                            us_rhos[m] = r
                        if ok_us:
                            for m in methods:
                                metrics["bdb_unseen_scaf_k16"][m].append(us_rhos[m])

            # Activity cliffs at K=32 (defined strictly by chemical Tanimoto >= 0.55 and |delta| >= 1.5!)
            if n >= 47:
                ctx, qry = perm[:32], perm[32:]
                K_qq = K_tan[np.ix_(qry, qry)]
                iu, ju = np.triu_indices(len(qry), k=1)
                yq = vals[qry]
                cm = (K_qq[iu, ju] >= 0.55) & (np.abs(yq[iu] - yq[ju]) >= 1.5)
                if np.any(cm):
                    ci, cj = iu[cm], ju[cm]
                    if len(ci) > 50:
                        sel = rng.choice(len(ci), size=50, replace=False)
                        ci, cj = ci[sel], cj[sel]
                    true_sign = yq[ci] > yq[cj]
                    for m in methods:
                        pred = _gp_predict_from_kernel(kernels[m], ctx, qry, vals[ctx])
                        metrics["cliffs_k32"][m].append(float(np.mean((pred[ci] > pred[cj]) == true_sign)))
        else:
            if n >= 31:
                ctx, qry = perm[:16], perm[16:]
                yb = (vals[qry] > 0.5).astype(np.int32)
                if len(np.unique(yb)) == 2 and len(np.unique(vals[ctx] > 0.5)) == 2:
                    for m in methods:
                        pred = _gp_predict_from_kernel(kernels[m], ctx, qry, vals[ctx])
                        auc = float(roc_auc_score(yb, pred))
                        metrics["hts_k16"][m].append(auc)
                        if src == "muv":
                            metrics["muv_k16"][m].append(auc)

    # Summarize with paired bootstrap 95% CIs vs ECFP_MACCS_Tanimoto!
    summary: dict[str, dict] = {}
    base = "ECFP_MACCS_Tanimoto"
    for bname, per_m in metrics.items():
        n_a = len(per_m[base])
        summary[bname] = {"n_assays": n_a, "methods": {}}
        for m in methods:
            arr = per_m[m]
            ci = paired_bootstrap_ci(arr, per_m[base], seed=seed) if (m != base and n_a > 3) else None
            summary[bname]["methods"][m] = {
                "mean": round(float(np.mean(arr)), 4) if arr else 0.0,
                "diff_vs_ecfp": round(ci["mean_diff"], 4) if ci else 0.0,
                "ci95": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)] if ci else [0.0, 0.0],
                "p_gt_ecfp": round(ci["p_gt_zero"], 4) if ci else 0.5,
            }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Probe] Completed in {time.time() - t0:.1f}s -> {out_p}\n", flush=True)

    # Print clean comparison table
    for bname in ["bdb_k4", "bdb_k16", "bdb_k32", "bdb_unseen_scaf_k16", "cliffs_k32", "hts_k16", "muv_k16"]:
        info = summary[bname]
        print(f"=== {bname} (n={info['n_assays']}) ===", flush=True)
        for m, st in info["methods"].items():
            tag = " [BASELINE]" if m == base else f" (diff={st['diff_vs_ecfp']:+.4f}, CI={st['ci95']}, p={st['p_gt_ecfp']:.3f})"
            print(f"  {m:30s}: {st['mean']:.4f}{tag}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Controlled Pretrained vs Non-Pretrained Encoder Ablation Probe")
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", default="test", choices=["valid", "test"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_zero_training_kernel_ablation(args.data, args.output, split=args.split, seed=args.seed)


if __name__ == "__main__":
    main()
