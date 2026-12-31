from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .baselines import (
    MolLoopPolicy,
    PosOnlyTanimotoPolicy,
    RFActiveLearning,
    RandomPolicy,
    StaticPriorPlusGPBO,
    TanimotoGPBO,
)
from .data import BioAssayCorpus, encode_feedback_array
from .evaluate import eval_activity_cliffs, eval_closed_loop_discovery, eval_multi_objective_composition, paired_bootstrap_ci
from .model import MolLoop
from .train_stage1 import load_checkpoint


def build_train_molecule_and_scaffold_sets(corpus: BioAssayCorpus) -> tuple[set[str], set[str]]:
    """Collect EVERY canonical SMILES and generic Murcko scaffold appearing in ANY train assay
    (including --extra-data train assays when loaded into corpus!)."""
    train_smiles: set[str] = set()
    train_scafs: set[str] = set()
    for aidx in corpus.assay_indices("train"):
        mids = corpus.get_assay(aidx)["mol_ids"]
        for m in mids:
            mi = int(m)
            train_smiles.add(corpus.mol_smiles[mi])
            train_scafs.add(corpus.mol_scaffolds[mi])
    return train_smiles, train_scafs


@torch.no_grad()
def eval_double_disjoint_scaling(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    train_smiles: set[str],
    train_scafs: set[str],
    *,
    split: str = "test",
    k_values: list[int] = [0, 4, 8, 16, 32, 64],
    seed: int = 42,
) -> dict:
    """Evaluate BOTH All-Query and Strictly Double-Disjoint (Unseen-Target x Unseen-Mol/Scaffold) queries
    using canonical SMILES union across all training sources + homology-cluster paired bootstrap CIs."""
    model.eval()
    rng = np.random.default_rng(seed)
    gp = TanimotoGPBO(ucb_beta=0.0, fp_dim=corpus.chem_fp_dim)
    indices = corpus.assay_indices(split)

    out = {}
    for k in k_values:
        buckets = {
            "bdb_all": ([], [], []),           # (molloop, gp, cluster_id)
            "bdb_unseen_mol": ([], [], []),
            "bdb_unseen_scaf": ([], [], []),
            "hts_all": ([], [], []),
            "hts_unseen_mol": ([], [], []),
            "hts_unseen_scaf": ([], [], []),
        }
        for aidx in indices:
            assay = corpus.get_assay(aidx)
            mol_ids = assay["mol_ids"]
            values = assay["values"]
            is_cont = bool(assay["is_continuous"])
            cid = corpus.target_cluster_by_idx.get(int(assay["target_idx"]), int(aidx))
            n = len(mol_ids)
            if k == 0 and assay["target_idx"] < 0:
                continue
            if n < k + 15:
                continue

            feats_np = corpus.get_mol_feats(mol_ids)
            feats_t = torch.from_numpy(feats_np).to(device)
            all_z = model.encode_molecules(feats_t)
            has_t = torch.tensor([assay["target_idx"] >= 0], dtype=torch.bool, device=device)
            t_feat = torch.from_numpy(corpus.get_target_feat(assay["target_idx"])).unsqueeze(0).to(device)
            is_c = torch.tensor([is_cont], dtype=torch.bool, device=device)

            perm = rng.permutation(n)
            ctx_idx = perm[:k]
            qry_idx = perm[k:]
            if k == 0:
                ctx_z, ctx_f, fb_t, ctx_mask = None, None, None, None
            else:
                ctx_z = all_z[ctx_idx].unsqueeze(0)
                ctx_f = feats_t[ctx_idx].unsqueeze(0)
                fb_t = torch.from_numpy(encode_feedback_array(values[ctx_idx], is_cont, drop_anchor=False)).unsqueeze(0).to(device)
                ctx_mask = torch.ones((1, k), dtype=torch.bool, device=device)

            st = model.infer_query_state(ctx_z, fb_t, ctx_mask, t_feat, has_t, is_c, ctx_feats=ctx_f, batch_size=1)
            pred_all = model.score_embeddings(st, all_z[qry_idx].unsqueeze(0), cand_feats=feats_t[qry_idx].unsqueeze(0))["mean"][0].cpu().numpy()
            gp_all = gp.score_pool(feats_np, list(ctx_idx), values[ctx_idx], is_cont, None, False, rng, {})[qry_idx] if k > 0 else None
            y_q = values[qry_idx]

            q_mids = mol_ids[qry_idx]
            unseen_mol_mask = np.array([corpus.mol_smiles[int(m)] not in train_smiles for m in q_mids], dtype=bool)
            unseen_scaf_mask = np.array([corpus.mol_scaffolds[int(m)] not in train_scafs for m in q_mids], dtype=bool)

            prefix = "bdb" if is_cont else "hts"
            for suffix, msk in [("all", np.ones(len(qry_idx), dtype=bool)), ("unseen_mol", unseen_mol_mask), ("unseen_scaf", unseen_scaf_mask)]:
                if int(msk.sum()) < 10:
                    continue
                pm, yy = pred_all[msk], y_q[msk]
                pg = gp_all[msk] if gp_all is not None else None
                if is_cont:
                    if np.std(yy) > 1e-4 and np.std(pm) > 1e-6:
                        r_m = float(spearmanr(pm, yy).statistic)
                        r_g = float(spearmanr(pg, yy).statistic) if (pg is not None and np.std(pg) > 1e-6) else float("nan")
                        if math.isfinite(r_m):
                            buckets[f"{prefix}_{suffix}"][0].append(r_m)
                            buckets[f"{prefix}_{suffix}"][2].append(cid)
                            if math.isfinite(r_g):
                                buckets[f"{prefix}_{suffix}"][1].append(r_g)
                else:
                    yb = (yy > 0.5).astype(np.int32)
                    if len(np.unique(yb)) == 2:
                        buckets[f"{prefix}_{suffix}"][0].append(float(roc_auc_score(yb, pm)))
                        buckets[f"{prefix}_{suffix}"][2].append(cid)
                        if pg is not None:
                            buckets[f"{prefix}_{suffix}"][1].append(float(roc_auc_score(yb, pg)))

        out[str(k)] = {
            name: {
                "molloop": round(float(np.mean(ml)), 4) if ml else None,
                "gp": round(float(np.mean(gpl)), 4) if gpl else None,
                "n": len(ml),
                "ci_vs_gp": paired_bootstrap_ci(ml, gpl, seed=seed, cluster_ids=cids) if (len(ml) == len(gpl) and len(ml) > 3) else None,
            }
            for name, (ml, gpl, cids) in buckets.items()
        }
    return out


@torch.no_grad()
def eval_pure_zero_positive_falsification(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    split: str = "test",
    sources: set[str] | None = None,
    n_failures_list: list[int] = [4, 8, 16],
    max_assays: int = 120,
    seed: int = 42,
) -> dict:
    """Pure 0-positive falsification test (BEFORE ANY positive is ever revealed — zero post-hit confound!).

    Given ONLY N top-scoring FALSE POSITIVES from the t=0 prior (0 positives in context!),
    measures AUROC and Top-10% Recall on the remaining unseen candidates vs:
      - Static_t0 (ignores failures)
      - OtherAssay_Failures (length-matched negative control from a different target/assay)
      - Tanimoto_GP (classical GP given the exact same 0-positive top-prior failures)
    """
    model.eval()
    rng = np.random.default_rng(seed)
    sources = sources or {"bindingdb"}
    indices = [
        idx for idx in corpus.assay_indices(split, sources=sources)
        if corpus.assay_meta[idx]["num_mols"] >= max(n_failures_list) + 25
    ]
    if len(indices) > max_assays:
        indices = list(rng.choice(indices, size=max_assays, replace=False))

    donor_pool = []
    for idx in indices[:30]:
        a = corpus.get_assay(int(idx))
        is_c = bool(a["is_continuous"])
        neg_i = np.where((a["values"] < a["active_threshold"]) | a["censored"])[0] if is_c else np.where(a["values"] <= 0.5)[0]
        if len(neg_i) > 0:
            sel = neg_i[:min(8, len(neg_i))]
            donor_pool.append((a["assay_id"], corpus.get_mol_feats(a["mol_ids"][sel]), a["values"][sel], is_c))

    gp = TanimotoGPBO(ucb_beta=0.0, fp_dim=corpus.chem_fp_dim)
    results = {}
    for nf in n_failures_list:
        auroc_real, auroc_t0, auroc_other, auroc_gp = [], [], [], []
        rec10_real, rec10_t0, rec10_other = [], [], []

        for aidx in indices:
            assay = corpus.get_assay(int(aidx))
            mol_ids = assay["mol_ids"]
            values = assay["values"]
            censored = assay["censored"]
            is_cont = bool(assay["is_continuous"])
            thr = float(assay["active_threshold"])
            is_active = (values >= thr) & (~censored) if is_cont else (values > 0.5)
            neg_idx = np.where(~is_active)[0]
            if is_active.sum() < 4 or len(neg_idx) < nf + 10:
                continue

            feats_np = corpus.get_mol_feats(mol_ids)
            feats_t = torch.from_numpy(feats_np).to(device)
            all_z = model.encode_molecules(feats_t)
            has_target = assay["target_idx"] >= 0
            t_feat = torch.from_numpy(corpus.get_target_feat(assay["target_idx"])).unsqueeze(0).to(device)
            has_t = torch.tensor([has_target], dtype=torch.bool, device=device)
            is_c = torch.tensor([is_cont], dtype=torch.bool, device=device)

            st0 = model.infer_query_state(None, None, None, t_feat, has_t, is_c, batch_size=1)
            s0 = model.score_embeddings(st0, all_z.unsqueeze(0), cand_feats=feats_t.unsqueeze(0))["mean"][0].cpu().numpy()

            # Top nf highest-scoring FALSE POSITIVES from the t=0 prior (0 positives!)
            top_fp = neg_idx[np.argsort(-s0[neg_idx])[:nf]]
            rem_mask = np.ones(len(mol_ids), dtype=bool)
            rem_mask[top_fp] = False
            rem_idx = np.where(rem_mask)[0]
            y_rem = is_active[rem_idx].astype(np.int32)
            if len(np.unique(y_rem)) < 2:
                continue

            # 1. MolLoop with REAL top-prior failures (0 positives!)
            fb_real = torch.from_numpy(encode_feedback_array(values[top_fp], is_cont)).unsqueeze(0).to(device)
            st_real = model.infer_query_state(
                all_z[top_fp].unsqueeze(0), fb_real, torch.ones((1, nf), dtype=torch.bool, device=device),
                t_feat, has_t, is_c, ctx_feats=feats_t[top_fp].unsqueeze(0), batch_size=1,
            )
            s_real = model.score_embeddings(st_real, all_z[rem_idx].unsqueeze(0), cand_feats=feats_t[rem_idx].unsqueeze(0))["mean"][0].cpu().numpy()

            # 2. Length-matched other-assay failure control
            of_list, ov_list = [], []
            for aid_d, df, dv, dc in donor_pool:
                if aid_d != assay["assay_id"] and dc == is_cont:
                    of_list.append(df)
                    ov_list.append(dv)
            of_np = np.concatenate(of_list, axis=0)[:nf]
            ov_np = np.concatenate(ov_list, axis=0)[:nf]
            of_t = torch.from_numpy(of_np).to(device)
            oz_t = model.encode_molecules(of_t)
            fb_oth = torch.from_numpy(encode_feedback_array(ov_np, is_cont)).unsqueeze(0).to(device)
            st_oth = model.infer_query_state(
                oz_t.unsqueeze(0), fb_oth, torch.ones((1, nf), dtype=torch.bool, device=device),
                t_feat, has_t, is_c, ctx_feats=of_t.unsqueeze(0), batch_size=1,
            )
            s_oth = model.score_embeddings(st_oth, all_z[rem_idx].unsqueeze(0), cand_feats=feats_t[rem_idx].unsqueeze(0))["mean"][0].cpu().numpy()

            # 3. Classical Tanimoto GP given the exact same failures
            s_gp = gp.score_pool(feats_np, list(top_fp), values[top_fp], is_cont, None, False, rng, {})[rem_idx]
            s_t0 = s0[rem_idx]

            auroc_real.append(float(roc_auc_score(y_rem, s_real)))
            auroc_t0.append(float(roc_auc_score(y_rem, s_t0)))
            auroc_other.append(float(roc_auc_score(y_rem, s_oth)))
            auroc_gp.append(float(roc_auc_score(y_rem, s_gp)))

            top10 = max(5, len(rem_idx) // 10)
            n_pos = max(int(y_rem.sum()), 1)
            rec10_real.append(float(y_rem[np.argsort(-s_real)[:top10]].sum() / n_pos))
            rec10_t0.append(float(y_rem[np.argsort(-s_t0)[:top10]].sum() / n_pos))
            rec10_other.append(float(y_rem[np.argsort(-s_oth)[:top10]].sum() / n_pos))

        results[str(nf)] = {
            "num_assays": len(auroc_real),
            "auroc_real_failures": round(float(np.mean(auroc_real)), 4) if auroc_real else 0.0,
            "auroc_static_t0": round(float(np.mean(auroc_t0)), 4) if auroc_t0 else 0.0,
            "auroc_other_assay_failures": round(float(np.mean(auroc_other)), 4) if auroc_other else 0.0,
            "auroc_tanimoto_gp": round(float(np.mean(auroc_gp)), 4) if auroc_gp else 0.0,
            "recall10_real_failures": round(float(np.mean(rec10_real)), 4) if rec10_real else 0.0,
            "recall10_static_t0": round(float(np.mean(rec10_t0)), 4) if rec10_t0 else 0.0,
            "recall10_other_assay_failures": round(float(np.mean(rec10_other)), 4) if rec10_other else 0.0,
            "ci_auroc_vs_static_t0": paired_bootstrap_ci(auroc_real, auroc_t0, seed=seed),
            "ci_auroc_vs_other_neg": paired_bootstrap_ci(auroc_real, auroc_other, seed=seed),
            "ci_auroc_vs_gp": paired_bootstrap_ci(auroc_real, auroc_gp, seed=seed),
        }
    return results


@torch.no_grad()
def eval_top_prior_failure_falsification(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    split: str = "test",
    n_failures: int = 12,
    budget: int = 25,
    max_assays: int = 80,
    seed: int = 42,
) -> dict:
    """Falsification test: Start with ZERO positives and N top-scoring FALSE POSITIVES from the t=0 prior!

    Directly models the real DrugCLIP failure regime (top-ranked virtual screening picks fail in wet lab).
    Compares:
      - MolLoop_With_Failures (sees exact top-prior failures)
      - Static_t0_No_Feedback (ignores failures, keeps marching down static t=0 list)
      - MolLoop_OtherAssay_Negs (length-matched negative control from another assay)
      - Tanimoto_GP_Failures (classical GP-BO given the exact same failures)
    """
    model.eval()
    rng = np.random.default_rng(seed)
    indices = [
        idx for idx in corpus.assay_indices(split, sources={"bindingdb"})
        if corpus.assay_meta[idx]["num_mols"] >= n_failures + budget + 20
    ]
    if len(indices) > max_assays:
        indices = list(rng.choice(indices, size=max_assays, replace=False))

    # Pre-collect a pool of genuine low-activity molecules from other assays for length-matched control
    donor_pool_feats = []
    for idx in indices[:25]:
        a = corpus.get_assay(int(idx))
        neg_i = np.where((a["values"] < a["active_threshold"]) | a["censored"])[0]
        if len(neg_i) > 0:
            sel = neg_i[:min(8, len(neg_i))]
            donor_pool_feats.append((a["assay_id"], corpus.get_mol_feats(a["mol_ids"][sel]), a["values"][sel]))

    gp = TanimotoGPBO(ucb_beta=1.0, fp_dim=corpus.chem_fp_dim)
    methods = ["MolLoop_RealFailures", "Static_t0_IgnoreFailures", "MolLoop_OtherAssayFailures", "Tanimoto_GP_RealFailures"]
    hit5 = {m: [] for m in methods}
    hit25 = {m: [] for m in methods}
    total_hits = {m: [] for m in methods}
    steps_to_first = {m: [] for m in methods}

    for aidx in indices:
        assay = corpus.get_assay(int(aidx))
        mol_ids = assay["mol_ids"]
        values = assay["values"]
        censored = assay["censored"]
        thr = float(assay["active_threshold"])
        is_active = (values >= thr) & (~censored)
        if is_active.sum() < 4 or (~is_active).sum() < n_failures + 10:
            continue

        feats_np = corpus.get_mol_feats(mol_ids)
        feats_t = torch.from_numpy(feats_np).to(device)
        all_z = model.encode_molecules(feats_t)
        t_feat = torch.from_numpy(corpus.get_target_feat(assay["target_idx"])).unsqueeze(0).to(device)
        has_t = torch.tensor([True], dtype=torch.bool, device=device)
        is_c = torch.tensor([True], dtype=torch.bool, device=device)

        # Rank all molecules with static t=0 prior and pick the TOP n_failures FALSE POSITIVES!
        st0 = model.infer_query_state(None, None, None, t_feat, has_t, is_c, batch_size=1)
        s0 = model.score_embeddings(st0, all_z.unsqueeze(0), cand_feats=feats_t.unsqueeze(0))["mean"][0].cpu().numpy()
        neg_idx = np.where(~is_active)[0]
        top_fp = list(neg_idx[np.argsort(-s0[neg_idx])[:n_failures]])

        # Pick length-matched donor failures from other assays
        other_f_list, other_v_list = [], []
        for aid_d, df, dv in donor_pool_feats:
            if aid_d != assay["assay_id"]:
                other_f_list.append(df)
                other_v_list.append(dv)
        other_f = np.concatenate(other_f_list, axis=0)[:n_failures]
        other_v = np.concatenate(other_v_list, axis=0)[:n_failures]
        other_f_t = torch.from_numpy(other_f).to(device)
        other_z_t = model.encode_molecules(other_f_t)

        for mname in methods:
            obs = list(top_fp)
            obs_set = set(obs)
            first_step = budget + 1
            hits_found = 0

            for r in range(1, budget + 1):
                if mname == "Static_t0_IgnoreFailures":
                    sc = s0.copy()
                elif mname == "Tanimoto_GP_RealFailures":
                    sc = gp.score_pool(feats_np, obs, values[obs], True, None, False, rng, {})
                elif mname == "MolLoop_RealFailures":
                    obs_arr = np.array(obs, dtype=np.int64)
                    fb = torch.from_numpy(encode_feedback_array(values[obs_arr], True)).unsqueeze(0).to(device)
                    st = model.infer_query_state(all_z[obs_arr].unsqueeze(0), fb, torch.ones((1, len(obs)), dtype=torch.bool, device=device), t_feat, has_t, is_c, ctx_feats=feats_t[obs_arr].unsqueeze(0), batch_size=1)
                    out = model.score_embeddings(st, all_z.unsqueeze(0), cand_feats=feats_t.unsqueeze(0))
                    sc = (out["mean"][0] + 0.5 * out["std"][0]).cpu().numpy()
                else:  # MolLoop_OtherAssayFailures (replace initial top_fp with other-assay negatives; append new picks normally)
                    extra = obs[n_failures:]
                    if extra:
                        ex_arr = np.array(extra, dtype=np.int64)
                        cz = torch.cat([other_z_t, all_z[ex_arr]], dim=0).unsqueeze(0)
                        cf = torch.cat([other_f_t, feats_t[ex_arr]], dim=0).unsqueeze(0)
                        cv = np.concatenate([other_v, values[ex_arr]], axis=0)
                    else:
                        cz, cf, cv = other_z_t.unsqueeze(0), other_f_t.unsqueeze(0), other_v
                    fb = torch.from_numpy(encode_feedback_array(cv, True)).unsqueeze(0).to(device)
                    st = model.infer_query_state(cz, fb, torch.ones((1, len(cv)), dtype=torch.bool, device=device), t_feat, has_t, is_c, ctx_feats=cf, batch_size=1)
                    out = model.score_embeddings(st, all_z.unsqueeze(0), cand_feats=feats_t.unsqueeze(0))
                    sc = (out["mean"][0] + 0.5 * out["std"][0]).cpu().numpy()

                sc = sc.astype(np.float64, copy=True)
                for seen in obs_set:
                    sc[seen] = -1e18
                pick = int(np.argmax(sc))
                obs.append(pick)
                obs_set.add(pick)
                if bool(is_active[pick]):
                    hits_found += 1
                    if first_step > budget:
                        first_step = r

            hit5[mname].append(float(first_step <= 5))
            hit25[mname].append(float(first_step <= budget))
            total_hits[mname].append(float(hits_found / budget))
            steps_to_first[mname].append(float(first_step))

    summary = {
        m: {
            "first_hit_at_5": round(float(np.mean(hit5[m])), 4),
            "first_hit_at_25": round(float(np.mean(hit25[m])), 4),
            "mean_steps_to_first_hit": round(float(np.mean(steps_to_first[m])), 3),
            "hit_rate_25": round(float(np.mean(total_hits[m])), 4),
        }
        for m in methods
    }
    return {
        "num_assays": len(hit5[methods[0]]),
        "n_top_prior_failures": n_failures,
        "budget": budget,
        "summary": summary,
        "ci_hit_rate_vs_static_t0": paired_bootstrap_ci(total_hits["MolLoop_RealFailures"], total_hits["Static_t0_IgnoreFailures"], seed=seed),
        "ci_hit_rate_vs_other_neg": paired_bootstrap_ci(total_hits["MolLoop_RealFailures"], total_hits["MolLoop_OtherAssayFailures"], seed=seed),
        "ci_hit_rate_vs_gp": paired_bootstrap_ci(total_hits["MolLoop_RealFailures"], total_hits["Tanimoto_GP_RealFailures"], seed=seed),
        "ci_first5_vs_static_t0": paired_bootstrap_ci(hit5["MolLoop_RealFailures"], hit5["Static_t0_IgnoreFailures"], seed=seed),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Strict NMI double-disjoint & failure-falsification diagnostics")
    p.add_argument("--data", required=True)
    p.add_argument("--extra-data", type=str, default="", help="Optional extra training pack so unseen mol/scaffold union is 100%% exact!")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mol-emb", type=str, default="")
    p.add_argument("--target-emb", type=str, default="")
    p.add_argument("--mol-fusion", type=str, default="concat", choices=["concat", "replace"])
    p.add_argument("--target-fusion", type=str, default="replace", choices=["replace", "concat"])
    p.add_argument("--split", default="test", choices=["valid", "test"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = BioAssayCorpus(
        args.data,
        extra_dir=args.extra_data or None,
        mol_emb_path=args.mol_emb or None,
        target_emb_path=args.target_emb or None,
        mol_fusion=args.mol_fusion,
        target_fusion=args.target_fusion,
    )
    model, ckpt = load_checkpoint(args.checkpoint, device=device)
    train_smiles, train_scafs = build_train_molecule_and_scaffold_sets(corpus)
    print(f"[Diag] Strict union train unique SMILES={len(train_smiles):,}, scaffolds={len(train_scafs):,}", flush=True)

    print("[Diag] 1. Double-Disjoint Static Scaling (Unseen Target x Unseen Mol/Scaffold)...", flush=True)
    dd_scaling = eval_double_disjoint_scaling(model, corpus, device, train_smiles, train_scafs, split=args.split, seed=args.seed)

    print("[Diag] 2. Pure 0-Positive Failure Falsification (BEFORE first hit: BindingDB & Binary HTS!)...", flush=True)
    pure_zero_pos_bdb = eval_pure_zero_positive_falsification(model, corpus, device, split=args.split, sources={"bindingdb"}, seed=args.seed)
    pure_zero_pos_hts = eval_pure_zero_positive_falsification(model, corpus, device, split=args.split, sources={"pcba", "muv", "toxcast"}, seed=args.seed)

    print("[Diag] 2b. Multi-Round Top-Prior Failure Falsification...", flush=True)
    falsification = eval_top_prior_failure_falsification(model, corpus, device, split=args.split, seed=args.seed)

    print("[Diag] 3. Closed-Loop Multi-Round Discovery (BindingDB & Pocket-Free HTS)...", flush=True)
    static_t0 = MolLoopPolicy(model, device, mode="static_t0", name="Static_t0_Prior")
    policies = [
        MolLoopPolicy(model, device, mode="ens_lookahead", name="MolLoop_v6_ENS"),
        MolLoopPolicy(model, device, mode="budget_policy", name="MolLoop_v3_BudgetPolicy"),
        MolLoopPolicy(model, device, mode="full", ucb_beta=0.5, name="MolLoop_v3_Full_UCB"),
        MolLoopPolicy(model, device, mode="greedy", name="MolLoop_v3_Greedy"),
        MolLoopPolicy(model, device, mode="pos_only", ucb_beta=0.5, name="MolLoop_v3_PosOnly"),
        MolLoopPolicy(model, device, mode="no_target", ucb_beta=0.5, name="MolLoop_v3_NoTarget"),
        static_t0,
        StaticPriorPlusGPBO(static_t0, gp_beta=1.0, fp_dim=corpus.chem_fp_dim, name="StaticPrior_plus_GP_BO"),
        TanimotoGPBO(ucb_beta=1.0, fp_dim=corpus.chem_fp_dim, name="Tanimoto_GP_BO"),
        RFActiveLearning(n_estimators=32, ucb_beta=0.5, name="RF_AL_UCB"),
        PosOnlyTanimotoPolicy(fp_dim=corpus.chem_fp_dim),
        RandomPolicy(),
    ]
    cl_bdb = eval_closed_loop_discovery(policies, corpus, split=args.split, sources={"bindingdb"}, init_k=5, rounds=25, max_assays=80, seed=args.seed)
    cl_hts = eval_closed_loop_discovery(policies, corpus, split=args.split, sources={"pcba", "muv", "toxcast"}, init_k=5, rounds=25, max_assays=80, seed=args.seed)
    cl_muv = eval_closed_loop_discovery(policies, corpus, split=args.split, sources={"muv"}, init_k=5, rounds=25, max_assays=17, seed=args.seed)

    print("[Diag] 4. Real Experimental Activity Cliffs & Multi-Objective Composition...", flush=True)
    cliffs = eval_activity_cliffs(model, corpus, device, split=args.split, seed=args.seed)
    mpo = eval_multi_objective_composition(model, corpus, device, split=args.split, seed=args.seed)

    report = {
        "checkpoint": args.checkpoint,
        "step": ckpt.get("step"),
        "split": args.split,
        "double_disjoint_scaling": dd_scaling,
        "pure_zero_positive_falsification_bdb": pure_zero_pos_bdb,
        "pure_zero_positive_falsification_hts": pure_zero_pos_hts,
        "top_prior_failure_falsification": falsification,
        "closed_loop_bindingdb": cl_bdb,
        "closed_loop_hts_all": cl_hts,
        "closed_loop_muv_zero_overlap": cl_muv,
        "activity_cliffs": cliffs,
        "multi_objective_composition": mpo,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Diag] Report saved to {out_path}", flush=True)
    print("\n=== DOUBLE-DISJOINT SCALING (K=0, 4, 16, 32, 64) ===")
    for k in ["0", "4", "16", "32", "64"]:
        if k in dd_scaling:
            print(f"K={k}:", json.dumps(dd_scaling[k]))
    print("\n=== PURE 0-POSITIVE FAILURE FALSIFICATION: BINDINGDB ===")
    print(json.dumps(pure_zero_pos_bdb, indent=2))
    print("\n=== PURE 0-POSITIVE FAILURE FALSIFICATION: BINARY HTS ===")
    print(json.dumps(pure_zero_pos_hts, indent=2))
    print("\n=== CLOSED-LOOP BINDINGDB ===")
    for k, v in cl_bdb["summary"].items():
        print(f"  {k:26s} | HitRate={v['hit_rate']:.4f} | AUC={v['discovery_auc']:.4f} | Scaffolds={v['unique_active_scaffolds']:.2f}")
    print("\n=== CLOSED-LOOP MUV (17 UNBIASED HTS) ===")
    for k, v in cl_muv["summary"].items():
        print(f"  {k:26s} | HitRate={v['hit_rate']:.4f} | AUC={v['discovery_auc']:.4f} | Scaffolds={v['unique_active_scaffolds']:.2f}")
    print("\n=== ACTIVITY CLIFFS ===")
    print(json.dumps(cliffs, indent=2))


if __name__ == "__main__":
    main()
