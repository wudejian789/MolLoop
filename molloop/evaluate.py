from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from .baselines import (
    BaseDiscoveryPolicy,
    MolLoopPolicy,
    PosOnlyTanimotoPolicy,
    RFActiveLearning,
    RandomPolicy,
    StaticPriorPlusGPBO,
    TanimotoGPBO,
    tanimoto_kernel_matrix,
)
from .data import BioAssayCorpus, encode_feedback_array
from .model import MolLoop
from .train_stage1 import load_checkpoint


def paired_bootstrap_ci(
    a: list[float],
    b: list[float],
    draws: int = 2000,
    seed: int = 42,
    cluster_ids: list[int] | None = None,
) -> dict[str, float]:
    """Paired bootstrap 95% confidence interval for mean(a - b).

    When cluster_ids (e.g., protein homology cluster IDs) is supplied, resamples
    whole clusters so multiple metrics (Ki/IC50) on the same target are never treated
    as independent observations!
    """
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    n = len(diff)
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_gt_zero": 0.5}
    rng = np.random.default_rng(seed)
    if cluster_ids is not None and len(cluster_ids) == n:
        by_c: dict[int, list[float]] = {}
        for cid, dv in zip(cluster_ids, diff.tolist()):
            by_c.setdefault(int(cid), []).append(dv)
        clusters = [np.asarray(vs, dtype=np.float64) for vs in by_c.values()]
        c_sums = np.array([c.sum() for c in clusters], dtype=np.float64)
        c_cnts = np.array([len(c) for c in clusters], dtype=np.float64)
        m_c = len(clusters)
        idx = rng.integers(0, m_c, size=(draws, m_c))
        boot_means = c_sums[idx].sum(axis=1) / np.maximum(c_cnts[idx].sum(axis=1), 1.0)
    else:
        idx = rng.integers(0, n, size=(draws, n))
        boot_means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.quantile(boot_means, 0.025)),
        "ci_high": float(np.quantile(boot_means, 0.975)),
        "p_gt_zero": float((boot_means > 0.0).mean()),
    }


@torch.no_grad()
def eval_static_scaling(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    split: str = "test",
    k_values: list[int] = [0, 4, 8, 16, 32, 64],
    max_assays_per_source: int = 100,
    seed: int = 42,
) -> dict:
    """Tier 1: Zero-fine-tuning static in-context scaling across K = 0..64 on unseen targets/assays."""
    model.eval()
    rng = np.random.default_rng(seed)
    indices = corpus.assay_indices(split)

    # Cap per source for fast, balanced evaluation
    by_src: dict[str, list[int]] = {}
    for idx in indices:
        by_src.setdefault(corpus.assay_meta[idx]["source"], []).append(idx)
    selected: list[int] = []
    for src, lst in sorted(by_src.items()):
        if len(lst) > max_assays_per_source:
            selected.extend(list(rng.choice(lst, size=max_assays_per_source, replace=False)))
        else:
            selected.extend(lst)

    results = {}
    for k in k_values:
        cont_rhos, bin_aurocs, bin_auprcs = [], [], []
        cont_gp_rhos, bin_gp_aurocs = [], []
        gp = TanimotoGPBO(ucb_beta=0.0)

        for aidx in selected:
            assay = corpus.get_assay(int(aidx))
            mol_ids = assay["mol_ids"]
            values = assay["values"]
            is_cont = bool(assay["is_continuous"])
            n = len(mol_ids)
            if k == 0 and assay["target_idx"] < 0:
                continue  # pocket-free HTS assays have no t=0 target prior
            if n < k + 12:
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

            state = model.infer_query_state(ctx_z, fb_t, ctx_mask, t_feat, has_t, is_c, ctx_feats=ctx_f, batch_size=1)
            pred = model.score_embeddings(state, all_z[qry_idx].unsqueeze(0), cand_feats=feats_t[qry_idx].unsqueeze(0))["mean"][0].cpu().numpy()
            y_q = values[qry_idx]

            # Matched Tanimoto GP baseline on exact same split
            gp_pred = gp.score_pool(feats_np, list(ctx_idx), values[ctx_idx], is_cont, None, False, rng, {})[qry_idx] if k > 0 else None

            if is_cont:
                if np.std(y_q) > 1e-4 and np.std(pred) > 1e-6:
                    rho = float(spearmanr(pred, y_q).statistic)
                    if math.isfinite(rho):
                        cont_rhos.append(rho)
                        if gp_pred is not None and np.std(gp_pred) > 1e-6:
                            gr = float(spearmanr(gp_pred, y_q).statistic)
                            if math.isfinite(gr):
                                cont_gp_rhos.append(gr)
            else:
                y_bin = (y_q > 0.5).astype(np.int32)
                if len(np.unique(y_bin)) == 2:
                    bin_aurocs.append(float(roc_auc_score(y_bin, pred)))
                    bin_auprcs.append(float(average_precision_score(y_bin, pred)))
                    if gp_pred is not None:
                        bin_gp_aurocs.append(float(roc_auc_score(y_bin, gp_pred)))

        results[str(k)] = {
            "cont_spearman": float(np.mean(cont_rhos)) if cont_rhos else None,
            "cont_gp_spearman": float(np.mean(cont_gp_rhos)) if cont_gp_rhos else None,
            "n_cont": len(cont_rhos),
            "bin_auroc": float(np.mean(bin_aurocs)) if bin_aurocs else None,
            "bin_gp_auroc": float(np.mean(bin_gp_aurocs)) if bin_gp_aurocs else None,
            "bin_auprc": float(np.mean(bin_auprcs)) if bin_auprcs else None,
            "n_bin": len(bin_aurocs),
        }
    return results


def eval_closed_loop_discovery(
    policies: list[BaseDiscoveryPolicy],
    corpus: BioAssayCorpus,
    *,
    split: str = "test",
    sources: set[str] | None = None,
    init_k: int = 5,
    rounds: int = 30,
    max_assays: int = 60,
    max_pool: int = 1500,
    mostly_negative_init: bool = True,
    seed: int = 42,
) -> dict:
    """Tier 2 & 3: Retrospective closed-loop multi-round discovery on real wet-lab assays."""
    rng_master = np.random.default_rng(seed)
    cand_indices = [
        idx for idx in corpus.assay_indices(split, sources=sources)
        if corpus.assay_meta[idx]["num_mols"] >= init_k + rounds + 25
    ]
    if len(cand_indices) > max_assays:
        cand_indices = list(rng_master.choice(cand_indices, size=max_assays, replace=False))

    per_policy_hits: dict[str, list[float]] = {p.name: [] for p in policies}
    per_policy_auc: dict[str, list[float]] = {p.name: [] for p in policies}
    per_policy_scaffolds: dict[str, list[float]] = {p.name: [] for p in policies}
    per_policy_curves: dict[str, list[np.ndarray]] = {p.name: [] for p in policies}
    evaluated_assays: list[str] = []

    for aidx in cand_indices:
        assay = corpus.get_assay(int(aidx))
        mol_ids = assay["mol_ids"]
        values = assay["values"]
        censored = assay["censored"]
        is_cont = bool(assay["is_continuous"])
        thr = float(assay["active_threshold"])
        is_active = (values >= thr) & (~censored) if is_cont else (values > 0.5)
        n_total = len(mol_ids)
        if is_active.sum() < 5:
            continue

        # Subsample huge pools consistently across ALL policies (exact paired evaluation!)
        rng_assay = np.random.default_rng(seed + int(aidx) * 97)
        if n_total > max_pool:
            pos_i = np.where(is_active)[0]
            neg_i = np.where(~is_active)[0]
            keep_pos = pos_i if len(pos_i) <= max_pool // 4 else rng_assay.choice(pos_i, size=max_pool // 4, replace=False)
            keep_neg = rng_assay.choice(neg_i, size=min(len(neg_i), max_pool - len(keep_pos)), replace=False)
            sub = np.concatenate([keep_pos, keep_neg])
            rng_assay.shuffle(sub)
        else:
            sub = np.arange(n_total)

        sub_mids = mol_ids[sub]
        sub_vals = values[sub]
        sub_act = is_active[sub]
        sub_scafs = [corpus.mol_scaffolds[int(m)] for m in sub_mids]
        pool_feats = corpus.get_mol_feats(sub_mids)
        has_target = assay["target_idx"] >= 0
        target_feat = corpus.get_target_feat(assay["target_idx"]) if has_target else None

        # Identical starting history across every policy (realistic early DMTA: mostly negative!)
        neg_local = np.where(~sub_act)[0]
        if mostly_negative_init and len(neg_local) >= init_k:
            # Start with (init_k - 1) guaranteed failures + 1 random molecule (realistic hard start!)
            init_neg = list(rng_assay.choice(neg_local, size=init_k - 1, replace=False))
            rem = [i for i in range(len(sub)) if i not in init_neg]
            init_obs = init_neg + [int(rng_assay.choice(rem))]
        else:
            init_obs = list(rng_assay.choice(len(sub), size=init_k, replace=False))

        evaluated_assays.append(assay["assay_id"])
        shared_cache: dict = {}

        for policy in policies:
            rng_p = np.random.default_rng(seed + int(aidx) * 131)
            obs = list(init_obs)
            obs_set = set(obs)
            hits_curve = np.zeros(rounds, dtype=np.float64)
            active_scaffolds: set[str] = set()
            cum_hits = 0

            for r in range(rounds):
                scores = policy.score_pool(
                    pool_feats=pool_feats,
                    obs_indices=obs,
                    obs_values=sub_vals[obs],
                    is_continuous=is_cont,
                    target_feat=target_feat,
                    has_target=has_target,
                    rng=rng_p,
                    cache=shared_cache,
                    rem_budget=rounds - r,
                    total_budget=rounds,
                    obs_is_active=sub_act[obs],
                )
                scores = scores.astype(np.float64, copy=True)
                for seen in obs_set:
                    scores[seen] = -1e18
                pick = int(np.argmax(scores))
                obs.append(pick)
                obs_set.add(pick)
                if bool(sub_act[pick]):
                    cum_hits += 1
                    active_scaffolds.add(sub_scafs[pick])
                hits_curve[r] = cum_hits

            per_policy_hits[policy.name].append(float(cum_hits / rounds))
            per_policy_auc[policy.name].append(float(hits_curve.mean() / rounds))
            per_policy_scaffolds[policy.name].append(float(len(active_scaffolds)))
            per_policy_curves[policy.name].append(hits_curve)

    summary = {}
    for policy in policies:
        name = policy.name
        curves = np.stack(per_policy_curves[name], axis=0) if per_policy_curves[name] else np.zeros((1, rounds))
        summary[name] = {
            "hit_rate": float(np.mean(per_policy_hits[name])) if per_policy_hits[name] else 0.0,
            "hit_count_mean": float(curves[:, -1].mean()),
            "discovery_auc": float(np.mean(per_policy_auc[name])) if per_policy_auc[name] else 0.0,
            "unique_active_scaffolds": float(np.mean(per_policy_scaffolds[name])) if per_policy_scaffolds[name] else 0.0,
            "curve_by_round": [round(float(x), 3) for x in curves.mean(axis=0)],
        }

    # Paired bootstrap comparisons of primary MolLoop policy vs all baselines & ablations
    primary_name = policies[0].name
    paired_ci = {}
    for policy in policies[1:]:
        paired_ci[f"{primary_name}_vs_{policy.name}"] = paired_bootstrap_ci(
            per_policy_hits[primary_name], per_policy_hits[policy.name], seed=seed
        )

    return {
        "num_assays": len(evaluated_assays),
        "init_k": init_k,
        "rounds": rounds,
        "summary": summary,
        "paired_bootstrap_hit_rate_diff": paired_ci,
    }


@torch.no_grad()
def eval_multi_objective_composition(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    split: str = "test",
    ctx_k: int = 24,
    num_pairs: int = 30,
    seed: int = 42,
) -> dict:
    """Tier 4: Zero-shot multi-objective vector composition across pairs of held-out HTS assays."""
    model.eval()
    rng = np.random.default_rng(seed)
    # Use binary assays sharing a large molecule pool (PCBA / MUV / ToxCast) so joint ground truth exists!
    bin_indices = [
        idx for idx in corpus.assay_indices(split)
        if not corpus.assay_meta[idx]["is_continuous"]
    ]
    if len(bin_indices) < 2:
        return {"num_pairs": 0}

    # Pre-fetch sets of mol_ids per assay
    assay_objs = [corpus.get_assay(i) for i in bin_indices]
    mpo_gains = []
    joint_comp_rates, joint_single_rates, joint_rand_rates = [], [], []

    for i in range(len(assay_objs)):
        for j in range(i + 1, len(assay_objs)):
            if len(joint_comp_rates) >= num_pairs:
                break
            a1, a2 = assay_objs[i], assay_objs[j]
            if a1["source"] != a2["source"]:
                continue
            map1 = {int(m): float(v) for m, v in zip(a1["mol_ids"], a1["values"])}
            map2 = {int(m): float(v) for m, v in zip(a2["mol_ids"], a2["values"])}
            shared = sorted(set(map1.keys()) & set(map2.keys()))
            if len(shared) < 120:
                continue
            y1 = np.array([map1[m] for m in shared], dtype=np.float32)
            y2 = np.array([map2[m] for m in shared], dtype=np.float32)
            # Goal: Active on Assay 1 (y1 == 1) AND Inactive on Assay 2 (y2 == 0, e.g. selective / non-toxic!)
            # OR Active on both (when enough dual actives exist)
            dual_target = (y1 > 0.5) & (y2 < 0.5)
            if dual_target.sum() < 8 or (y2 > 0.5).sum() < 8 or (y1 > 0.5).sum() < 8:
                continue

            feats = corpus.get_mol_feats(np.array(shared, dtype=np.int32))
            feats_t = torch.from_numpy(feats).to(device)
            all_z = model.encode_molecules(feats_t)
            has_t = torch.tensor([False], dtype=torch.bool, device=device)
            is_c = torch.tensor([False], dtype=torch.bool, device=device)

            # Sample separate single-objective contexts for Assay 1 and Assay 2
            p1 = np.where(y1 > 0.5)[0]
            n1 = np.where(y1 <= 0.5)[0]
            ctx1 = np.concatenate([
                rng.choice(p1, size=min(len(p1) // 2, 6), replace=False),
                rng.choice(n1, size=min(len(n1) // 2, ctx_k - 6), replace=False),
            ])
            p2 = np.where(y2 > 0.5)[0]
            n2 = np.where(y2 <= 0.5)[0]
            ctx2 = np.concatenate([
                rng.choice(p2, size=min(len(p2) // 2, 6), replace=False),
                rng.choice(n2, size=min(len(n2) // 2, ctx_k - 6), replace=False),
            ])
            used = set(ctx1.tolist()) | set(ctx2.tolist())
            qry = np.array([idx for idx in range(len(shared)) if idx not in used], dtype=np.int64)
            if len(qry) < 50 or dual_target[qry].sum() < 4:
                continue

            fb1 = torch.from_numpy(encode_feedback_array(y1[ctx1], False)).unsqueeze(0).to(device)
            fb2 = torch.from_numpy(encode_feedback_array(y2[ctx2], False)).unsqueeze(0).to(device)
            st1 = model.infer_query_state(all_z[ctx1].unsqueeze(0), fb1, torch.ones((1, len(ctx1)), dtype=torch.bool, device=device), None, has_t, is_c, ctx_feats=feats_t[ctx1].unsqueeze(0), batch_size=1)
            st2 = model.infer_query_state(all_z[ctx2].unsqueeze(0), fb2, torch.ones((1, len(ctx2)), dtype=torch.bool, device=device), None, has_t, is_c, ctx_feats=feats_t[ctx2].unsqueeze(0), batch_size=1)

            s1 = model.score_embeddings(st1, all_z[qry].unsqueeze(0), cand_feats=feats_t[qry].unsqueeze(0))["mean"][0]
            s2 = model.score_embeddings(st2, all_z[qry].unsqueeze(0), cand_feats=feats_t[qry].unsqueeze(0))["mean"][0]
            # Calibrated Bayes-optimal zero-shot selectivity composition: log P(y1=1) + log P(y2=0)
            s_comp = (torch.nn.functional.logsigmoid(s1) + torch.nn.functional.logsigmoid(-s2)).cpu().numpy()
            s1_np = s1.cpu().numpy()

            top_k = max(10, len(qry) // 10)
            rate_comp = float(dual_target[qry][np.argsort(-s_comp)[:top_k]].mean())
            rate_single = float(dual_target[qry][np.argsort(-s1_np)[:top_k]].mean())
            rate_rand = float(dual_target[qry].mean())
            joint_comp_rates.append(rate_comp)
            joint_single_rates.append(rate_single)
            joint_rand_rates.append(rate_rand)
            mpo_gains.append(rate_comp - rate_single)

    return {
        "num_pairs": len(joint_comp_rates),
        "top10pct_selectivity_hit_composed": float(np.mean(joint_comp_rates)) if joint_comp_rates else 0.0,
        "top10pct_selectivity_hit_single_obj": float(np.mean(joint_single_rates)) if joint_single_rates else 0.0,
        "top10pct_selectivity_hit_random": float(np.mean(joint_rand_rates)) if joint_rand_rates else 0.0,
        "mean_gain_over_single": float(np.mean(mpo_gains)) if mpo_gains else 0.0,
    }


@torch.no_grad()
def eval_activity_cliffs(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    split: str = "test",
    ctx_k: int = 32,
    sim_threshold: float = 0.55,
    delta_threshold: float = 1.5,
    max_assays: int = 120,
    seed: int = 42,
) -> dict:
    """Evaluate real experimental activity-cliff pairwise direction accuracy on unseen targets.

    A cliff pair (i, j) in the same held-out BindingDB target satisfies:
      Tanimoto(i, j) >= sim_threshold AND |pActivity_i - pActivity_j| >= delta_threshold (>=30x shift).
    """
    model.eval()
    rng = np.random.default_rng(seed)
    indices = [idx for idx in corpus.assay_indices(split, sources={"bindingdb"}) if corpus.assay_meta[idx]["num_mols"] >= ctx_k + 15]
    if len(indices) > max_assays:
        indices = list(rng.choice(indices, size=max_assays, replace=False))

    gp = TanimotoGPBO(ucb_beta=0.0, fp_dim=corpus.chem_fp_dim)
    molloop_correct, molloop_posonly_correct, gp_correct, t0_correct = [], [], [], []
    n_assays_with_cliffs = 0

    for aidx in indices:
        assay = corpus.get_assay(int(aidx))
        mol_ids = assay["mol_ids"]
        values = assay["values"]
        n = len(mol_ids)
        feats = corpus.get_mol_feats(mol_ids)
        raw_fp = np.asarray(corpus.mol_features[mol_ids], dtype=np.float32)

        perm = rng.permutation(n)
        ctx_idx = perm[:ctx_k]
        qry_idx = perm[ctx_k:]
        # Subsample query set to <= 300 so pairwise Tanimoto matrix is instant
        if len(qry_idx) > 300:
            qry_idx = qry_idx[:300]
        qf_fp = raw_fp[qry_idx]
        qy = values[qry_idx]
        K_mat = tanimoto_kernel_matrix(qf_fp, qf_fp)
        iu, ju = np.triu_indices(len(qry_idx), k=1)
        sims = K_mat[iu, ju]
        diffs = np.abs(qy[iu] - qy[ju])
        cliff_mask = (sims >= sim_threshold) & (diffs >= delta_threshold)
        if not np.any(cliff_mask):
            continue
        ci, cj = iu[cliff_mask], ju[cliff_mask]
        # Cap to 50 pairs per assay so no huge assay dominates
        if len(ci) > 50:
            sel = rng.choice(len(ci), size=50, replace=False)
            ci, cj = ci[sel], cj[sel]
        n_assays_with_cliffs += 1

        feats_t = torch.from_numpy(feats).to(device)
        all_z = model.encode_molecules(feats_t)
        t_feat = torch.from_numpy(corpus.get_target_feat(assay["target_idx"])).unsqueeze(0).to(device)
        has_t = torch.tensor([True], dtype=torch.bool, device=device)
        is_c = torch.tensor([True], dtype=torch.bool, device=device)

        # Full MolLoop (Pos + Neg continuous context)
        fb = torch.from_numpy(encode_feedback_array(values[ctx_idx], True)).unsqueeze(0).to(device)
        st_full = model.infer_query_state(all_z[ctx_idx].unsqueeze(0), fb, torch.ones((1, ctx_k), dtype=torch.bool, device=device), t_feat, has_t, is_c, ctx_feats=feats_t[ctx_idx].unsqueeze(0), batch_size=1)
        s_full = model.score_embeddings(st_full, all_z[qry_idx].unsqueeze(0), cand_feats=feats_t[qry_idx].unsqueeze(0))["mean"][0].cpu().numpy()

        # Pos-Only MolLoop (keep only top-50% of context)
        keep_pos = values[ctx_idx] >= float(np.median(values[ctx_idx]))
        p_idx = ctx_idx[keep_pos]
        fb_p = torch.from_numpy(encode_feedback_array(values[p_idx], True)).unsqueeze(0).to(device)
        st_pos = model.infer_query_state(all_z[p_idx].unsqueeze(0), fb_p, torch.ones((1, len(p_idx)), dtype=torch.bool, device=device), t_feat, has_t, is_c, ctx_feats=feats_t[p_idx].unsqueeze(0), batch_size=1)
        s_pos = model.score_embeddings(st_pos, all_z[qry_idx].unsqueeze(0), cand_feats=feats_t[qry_idx].unsqueeze(0))["mean"][0].cpu().numpy()

        # Static t=0 target prior
        st_0 = model.infer_query_state(None, None, None, t_feat, has_t, is_c, batch_size=1)
        s_0 = model.score_embeddings(st_0, all_z[qry_idx].unsqueeze(0), cand_feats=feats_t[qry_idx].unsqueeze(0))["mean"][0].cpu().numpy()

        # Matched Tanimoto GP
        s_gp = gp.score_pool(feats, list(ctx_idx), values[ctx_idx], True, None, False, rng, {})[qry_idx]

        true_sign = qy[ci] > qy[cj]
        molloop_correct.append(float(np.mean((s_full[ci] > s_full[cj]) == true_sign)))
        molloop_posonly_correct.append(float(np.mean((s_pos[ci] > s_pos[cj]) == true_sign)))
        gp_correct.append(float(np.mean((s_gp[ci] > s_gp[cj]) == true_sign)))
        t0_correct.append(float(np.mean((s_0[ci] > s_0[cj]) == true_sign)))

    return {
        "num_assays_with_cliffs": n_assays_with_cliffs,
        "sim_threshold": sim_threshold,
        "delta_threshold": delta_threshold,
        "molloop_full_acc": float(np.mean(molloop_correct)) if molloop_correct else 0.0,
        "molloop_posonly_acc": float(np.mean(molloop_posonly_correct)) if molloop_posonly_correct else 0.0,
        "tanimoto_gp_acc": float(np.mean(gp_correct)) if gp_correct else 0.0,
        "static_t0_acc": float(np.mean(t0_correct)) if t0_correct else 0.0,
        "paired_ci_full_vs_gp": paired_bootstrap_ci(molloop_correct, gp_correct, seed=seed),
        "paired_ci_full_vs_posonly": paired_bootstrap_ci(molloop_correct, molloop_posonly_correct, seed=seed),
    }


def run_evaluation(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = BioAssayCorpus(args.data)
    model, _ = load_checkpoint(args.checkpoint, device=device)
    model_stage1 = load_checkpoint(args.stage1_checkpoint, device=device)[0] if args.stage1_checkpoint else None

    print(f"[Eval] Running Tier 1: Static In-Context Scaling on {args.split}...", flush=True)
    scaling = eval_static_scaling(model, corpus, device, split=args.split, seed=args.seed)
    print(json.dumps(scaling, indent=2), flush=True)

    # Build complete apples-to-apples policy benchmark
    static_t0 = MolLoopPolicy(model, device, mode="static_t0", name="Static_t0_DrugCLIP_Style")
    policies: list[BaseDiscoveryPolicy] = [
        MolLoopPolicy(model, device, mode="full", ucb_beta=args.ucb_beta, name="MolLoop_Full"),
    ]
    if model_stage1 is not None:
        policies.append(MolLoopPolicy(model_stage1, device, mode="full", ucb_beta=args.ucb_beta, name="MolLoop_Stage1_Only"))
    policies.extend([
        MolLoopPolicy(model, device, mode="greedy", name="MolLoop_Greedy_NoUCB"),
        MolLoopPolicy(model, device, mode="pos_only", ucb_beta=args.ucb_beta, name="MolLoop_PosOnly_Ablation"),
        MolLoopPolicy(model, device, mode="shuffled_neg", ucb_beta=args.ucb_beta, name="MolLoop_ShuffledNeg_Ablation"),
        MolLoopPolicy(model, device, mode="no_target", ucb_beta=args.ucb_beta, name="MolLoop_NoTarget_Ablation"),
        static_t0,
        StaticPriorPlusGPBO(static_t0, gp_beta=1.0, name="StaticPrior_plus_GP_BO"),
        TanimotoGPBO(ucb_beta=1.0, name="Tanimoto_GP_BO"),
        RFActiveLearning(n_estimators=32, ucb_beta=0.5, name="RF_AL_UCB"),
        PosOnlyTanimotoPolicy(),
        RandomPolicy(),
    ])

    report = {"checkpoint": str(args.checkpoint), "split": args.split, "static_scaling": scaling, "closed_loop": {}}

    # Evaluate separately on (a) Unseen Protein Targets (BindingDB, target+feedback!) and (b) Pocket-Free HTS (PCBA + MUV!)
    for group_name, sources in [("bindingdb_unseen_targets", {"bindingdb"}), ("hts_pocket_free_pcba_muv", {"pcba", "muv", "toxcast"})]:
        print(f"[Eval] Running Tier 2/3 Closed-Loop Discovery: {group_name}...", flush=True)
        cl_res = eval_closed_loop_discovery(
            policies,
            corpus,
            split=args.split,
            sources=sources,
            init_k=args.init_k,
            rounds=args.rounds,
            max_assays=args.max_assays,
            seed=args.seed,
        )
        report["closed_loop"][group_name] = cl_res
        print(f"=== {group_name} ({cl_res['num_assays']} assays, init={args.init_k}, rounds={args.rounds}) ===", flush=True)
        for pname, stats in cl_res["summary"].items():
            print(
                f"  {pname:28s} | HitRate={stats['hit_rate']:.4f} | Hits={stats['hit_count_mean']:.2f} | "
                f"AUC={stats['discovery_auc']:.4f} | Scaffolds={stats['unique_active_scaffolds']:.2f}",
                flush=True,
            )

    print("[Eval] Running Tier 4: Zero-Shot Multi-Objective Composition...", flush=True)
    mpo = eval_multi_objective_composition(model, corpus, device, split=args.split, seed=args.seed)
    report["multi_objective_composition"] = mpo
    print(json.dumps(mpo, indent=2), flush=True)

    print("[Eval] Running Tier 5: Real Experimental Activity-Cliff Discrimination...", flush=True)
    cliffs = eval_activity_cliffs(model, corpus, device, split=args.split, seed=args.seed)
    report["activity_cliffs"] = cliffs
    print(json.dumps(cliffs, indent=2), flush=True)

    out_path = out_dir / f"eval_{args.split}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Eval] Full report written to {out_path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate MolLoop across all 4 NMI benchmark tiers")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--stage1-checkpoint", type=str, default="")
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--split", type=str, default="test", choices=["valid", "test"])
    p.add_argument("--init-k", type=int, default=5)
    p.add_argument("--rounds", type=int, default=25)
    p.add_argument("--max-assays", type=int, default=60)
    p.add_argument("--ucb-beta", type=float, default=0.5)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
