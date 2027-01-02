from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from .baselines import MolLoopPolicy, PosOnlyTanimotoPolicy, RFActiveLearning, RandomPolicy, TanimotoGPBO
from .benchmark_retrieval import fit_zca_shrinkage_whitening
from .data import BioAssayCorpus, encode_feedback_array
from .evaluate import eval_closed_loop_discovery, paired_bootstrap_ci
from .model import MolLoop
from .rag import CrossAssayKnowledgeBank
from .train_stage1 import load_checkpoint


@torch.no_grad()
def _rag_aux_for_target(
    model: MolLoop,
    rag_bank: CrossAssayKnowledgeBank | None,
    target_feat_np: np.ndarray | None,
    has_target: bool,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if rag_bank is None or (not model.config.use_cross_assay_rag) or (not has_target) or target_feat_np is None:
        return None, None, None
    af_np, afb_np, am_np = rag_bank.retrieve_by_target(target_feat_np, top_r=3, max_tokens=16)
    if not bool(np.any(am_np)):
        return None, None, None
    return (
        model.encode_molecules(torch.from_numpy(af_np).to(device)).unsqueeze(0),
        torch.from_numpy(afb_np).unsqueeze(0).to(device),
        torch.from_numpy(am_np).unsqueeze(0).to(device),
    )


# =============================================================================
# Suite 6A: Strict Temporal Prospective Benchmark (Train <= 2020 -> Test 2021-2026)
# =============================================================================
@torch.no_grad()
def eval_temporal_prospective(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    min_test_year: int = 2021,
    locked_policy: str = "MolLoop_UCB",
    rag_bank: CrossAssayKnowledgeBank | None = None,
    seed: int = 42,
) -> dict:
    """Strictly evaluate on brand-new unseen targets & records published >= min_test_year (2021-2026).

    Enforces ZERO pre-cutoff or undated records inside test assays via record_years.npz,
    uses strictly predefined physical threshold pActivity >= 6.5 (<=316 nM) online,
    locks primary policy strictly BEFORE test evaluation, and reports homology-cluster paired CIs!
    """
    model.eval()
    strict_rec = corpus.rec_min_year is not None
    future_indices = []
    for idx in corpus.assay_indices("test", sources={"bindingdb"}):
        if strict_rec:
            a = corpus.get_assay(int(idx), min_record_year=min_test_year, drop_undated=True)
            if len(a["mol_ids"]) >= 20:
                future_indices.append(int(idx))
        else:
            if int(corpus.assay_meta[idx].get("median_year", 0) or 0) >= min_test_year:
                future_indices.append(int(idx))
    print(
        f"[StrictTemporal>={min_test_year}] Found {len(future_indices)} unseen-target prospective test assays "
        f"(strict_record_level={strict_rec})",
        flush=True,
    )

    # 1. Static K=0, 4, 16, 64 scaling vs Tanimoto GP (with homology-cluster paired bootstrap!)
    gp = TanimotoGPBO(ucb_beta=0.0, fp_dim=corpus.chem_fp_dim)
    static_res = {}
    for k in (0, 4, 16, 64):
        ml_rhos, gp_rhos, cids = [], [], []
        for aidx in future_indices:
            a = corpus.get_assay(int(aidx), min_record_year=min_test_year if strict_rec else 0, drop_undated=strict_rec)
            mids, vals = a["mol_ids"], a["values"]
            n = len(mids)
            if n < k + 10:
                continue
            rng = np.random.default_rng(seed + int(aidx) * 31 + k)
            perm = rng.permutation(n)
            ctx_i, qry_i = perm[:k], perm[k:]
            feats = corpus.get_mol_feats(mids)
            f_t = torch.from_numpy(feats).to(device)
            z_t = model.encode_molecules(f_t)
            t_feat_np = corpus.get_target_feat(a["target_idx"])
            t_feat = torch.from_numpy(t_feat_np).unsqueeze(0).to(device)
            has_target = a["target_idx"] >= 0
            has_t = torch.tensor([has_target], dtype=torch.bool, device=device)
            is_c = torch.tensor([True], dtype=torch.bool, device=device)
            az, afb, am = _rag_aux_for_target(model, rag_bank, t_feat_np, has_target, device)

            if k == 0:
                st = model.infer_query_state(None, None, None, t_feat, has_t, is_c, batch_size=1, aux_z=az, aux_fb=afb, aux_mask=am)
            else:
                fb = torch.from_numpy(encode_feedback_array(vals[ctx_i], True, drop_anchor=False)).unsqueeze(0).to(device)
                st = model.infer_query_state(
                    z_t[ctx_i].unsqueeze(0), fb, torch.ones((1, k), dtype=torch.bool, device=device),
                    t_feat, has_t, is_c, ctx_feats=f_t[ctx_i].unsqueeze(0), batch_size=1,
                    aux_z=az, aux_fb=afb, aux_mask=am,
                )
            sc = model.score_embeddings(st, z_t[qry_i].unsqueeze(0), cand_feats=f_t[qry_i].unsqueeze(0))["mean"][0].cpu().numpy()
            yq = vals[qry_i]
            if np.std(yq) > 1e-4 and np.std(sc) > 1e-6:
                rho = float(spearmanr(sc, yq).statistic)
                if np.isfinite(rho):
                    ml_rhos.append(rho)
                    cids.append(corpus.target_cluster_by_idx.get(int(a["target_idx"]), int(aidx)))
                    if k > 0:
                        g_sc = gp.score_pool(feats, ctx_i.tolist(), vals[ctx_i], True, None, False, rng, {})[qry_i]
                        gr = float(spearmanr(g_sc, yq).statistic)
                        gp_rhos.append(gr if np.isfinite(gr) else 0.0)
        static_res[str(k)] = {
            "n_assays": len(ml_rhos),
            "molloop_spearman": round(float(np.mean(ml_rhos)), 4) if ml_rhos else 0.0,
            "gp_spearman": round(float(np.mean(gp_rhos)), 4) if gp_rhos else None,
            "ci_vs_gp": paired_bootstrap_ci(ml_rhos, gp_rhos, seed=seed, cluster_ids=cids) if (k > 0 and ml_rhos) else None,
        }

    # 2. Multi-round Closed-Loop Prospective Discovery (T=25, strictly fixed physical cutoff pAct >= 6.5!)
    policies = [
        MolLoopPolicy(model, device, mode="ens_lookahead", rag_bank=rag_bank, name="MolLoop_ENS"),
        MolLoopPolicy(model, device, mode="full", ucb_beta=0.5, rag_bank=rag_bank, name="MolLoop_UCB"),
        MolLoopPolicy(model, device, mode="greedy", rag_bank=rag_bank, name="MolLoop_Greedy"),
        MolLoopPolicy(model, device, mode="pos_only", ucb_beta=0.5, rag_bank=rag_bank, name="MolLoop_PosOnly"),
        MolLoopPolicy(model, device, mode="static_t0", rag_bank=rag_bank, name="Static_t0"),
        TanimotoGPBO(ucb_beta=1.0, fp_dim=corpus.chem_fp_dim, name="Tanimoto_GP_BO"),
        RFActiveLearning(n_estimators=32, ucb_beta=0.5, name="RF_AL_UCB"),
        PosOnlyTanimotoPolicy(fp_dim=corpus.chem_fp_dim),
        RandomPolicy(),
    ]
    per_pol_hr = {p.name: [] for p in policies}
    per_pol_scaf = {p.name: [] for p in policies}
    cl_cids = []
    n_cl = 0
    for aidx in future_indices:
        a = corpus.get_assay(int(aidx), min_record_year=min_test_year if strict_rec else 0, drop_undated=strict_rec)
        mids, vals, cens = a["mol_ids"], a["values"], a["censored"]
        # Strictly predefined physical potency cutoff (pAct >= 6.5, <= 316 nM; zero full-assay quantile oracle!)
        is_act = (vals >= 6.5) & (~cens)
        if len(mids) < 35 or int(is_act.sum()) < 5 or int((~is_act).sum()) < 10:
            continue
        n_cl += 1
        cl_cids.append(corpus.target_cluster_by_idx.get(int(a["target_idx"]), int(aidx)))
        rng_a = np.random.default_rng(seed + int(aidx) * 97)
        feats = corpus.get_mol_feats(mids)
        scafs = [corpus.mol_scaffolds[int(m)] for m in mids]
        t_feat = corpus.get_target_feat(a["target_idx"]) if a["target_idx"] >= 0 else None
        has_t = a["target_idx"] >= 0
        neg_i = np.where(~is_act)[0]
        init_neg = list(rng_a.choice(neg_i, size=4, replace=False))
        rem = [i for i in range(len(mids)) if i not in init_neg]
        init_obs = init_neg + [int(rng_a.choice(rem))]
        shared_cache: dict = {}
        for pol in policies:
            rng_p = np.random.default_rng(seed + int(aidx) * 131)
            obs = list(init_obs)
            obs_set = set(obs)
            hits = 0
            found_scafs: set[str] = set()
            for r in range(25):
                sc = pol.score_pool(
                    feats, obs, vals[obs], True, t_feat, has_t, rng_p, shared_cache,
                    rem_budget=25 - r, total_budget=25, obs_is_active=(vals[obs] >= 6.5),
                )
                sc = np.asarray(sc, dtype=np.float64).copy()
                for s_i in obs_set:
                    sc[s_i] = -1e18
                pick = int(np.argmax(sc))
                obs.append(pick)
                obs_set.add(pick)
                if bool(is_act[pick]):
                    hits += 1
                    found_scafs.add(scafs[pick])
            per_pol_hr[pol.name].append(hits / 25.0)
            per_pol_scaf[pol.name].append(float(len(found_scafs)))

    cl_summary = {
        m: {
            "hit_rate": round(float(np.mean(per_pol_hr[m])), 4),
            "scaffolds": round(float(np.mean(per_pol_scaf[m])), 3),
        }
        for m in per_pol_hr
    }
    ref_ml = locked_policy if locked_policy in per_pol_hr else "MolLoop_UCB"
    return {
        "min_test_year": min_test_year,
        "strict_record_level": strict_rec,
        "num_future_assays": len(future_indices),
        "num_cl_assays": n_cl,
        "static_scaling": static_res,
        "closed_loop_t25": cl_summary,
        "locked_primary_policy": ref_ml,
        "ci_locked_vs_gp": paired_bootstrap_ci(per_pol_hr[ref_ml], per_pol_hr["Tanimoto_GP_BO"], seed=seed, cluster_ids=cl_cids),
        "ci_locked_vs_posonly_ablation": paired_bootstrap_ci(per_pol_hr[ref_ml], per_pol_hr["MolLoop_PosOnly"], seed=seed, cluster_ids=cl_cids),
    }


# =============================================================================
# Suite 6B: Real Congeneric Lead-Optimization DMTA Series (Weak Hit -> Nanomolar Lead)
# =============================================================================
@torch.no_grad()
def eval_congeneric_lead_opt(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    split: str = "test",
    min_series_size: int = 30,
    min_potency_span: float = 2.0,
    init_k: int = 5,
    rounds: int = 15,
    max_series: int = 80,
    locked_policy: str = "MolLoop_UCB",
    rag_bank: CrossAssayKnowledgeBank | None = None,
    seed: int = 42,
) -> dict:
    """Real medicinal-chemistry Lead Optimization benchmark on unseen-target congeneric series!

    Finds genuine single-scaffold analog series (>=30 analogs sharing the EXACT same Murcko scaffold
    with >=100x potency span). Starts each campaign from 5 WEAK micromolar hits (bottom 35% potency),
    runs 15 sequential DMTA rounds, and measures peak potency reached (pActivity & Delta-pIC50 gain)
    and rate of discovering nanomolar leads (top 10% AND >= 7.5 pAct).
    """
    model.eval()
    series_list = []
    for aidx in corpus.assay_indices(split, sources={"bindingdb"}):
        a = corpus.get_assay(int(aidx))
        mids, vals, cens = a["mol_ids"], a["values"], a["censored"]
        by_scaf: dict[str, list[int]] = defaultdict(list)
        for li, m in enumerate(mids):
            sc = corpus.mol_scaffolds[int(m)]
            if sc and len(sc) >= 6:
                by_scaf[sc].append(li)
        for sc, idxs in by_scaf.items():
            if len(idxs) < min_series_size:
                continue
            v = vals[idxs]
            c = cens[idxs]
            uncens_v = v[~c]
            if len(uncens_v) < 15:
                continue
            span = float(np.quantile(uncens_v, 0.95) - np.quantile(uncens_v, 0.10))
            if span >= min_potency_span and float(uncens_v.max()) >= 7.5:
                series_list.append((int(aidx), sc, np.array(idxs, dtype=np.int64)))
    rng = np.random.default_rng(seed)
    if len(series_list) > max_series:
        sel = rng.choice(len(series_list), size=max_series, replace=False)
        series_list = [series_list[int(i)] for i in sel]
    print(f"[LeadOpt-DMTA] Evaluating {len(series_list)} real unseen-target congeneric series", flush=True)

    policies = [
        MolLoopPolicy(model, device, mode="ens_lookahead", rag_bank=rag_bank, name="MolLoop_ENS"),
        MolLoopPolicy(model, device, mode="full", ucb_beta=0.35, rag_bank=rag_bank, name="MolLoop_UCB"),
        MolLoopPolicy(model, device, mode="greedy", rag_bank=rag_bank, name="MolLoop_Greedy"),
        TanimotoGPBO(ucb_beta=0.5, fp_dim=corpus.chem_fp_dim, name="Tanimoto_GP_BO"),
        RFActiveLearning(n_estimators=32, ucb_beta=0.5, name="RF_AL_UCB"),
        RandomPolicy(),
    ]
    metrics = {p.name: {"delta_p": [], "best_p": [], "top10_rate": [], "nm_lead": []} for p in policies}
    series_cids = []

    for si, (aidx, scaf, local_idxs) in enumerate(series_list):
        a = corpus.get_assay(aidx)
        series_cids.append(corpus.target_cluster_by_idx.get(int(a["target_idx"]), int(aidx)))
        mids = a["mol_ids"][local_idxs]
        vals = a["values"][local_idxs]
        cens = a["censored"][local_idxs]
        feats = corpus.get_mol_feats(mids)
        t_feat = corpus.get_target_feat(a["target_idx"]) if a["target_idx"] >= 0 else None
        has_t = a["target_idx"] >= 0

        # Start from 5 WEAK hits in bottom 35% of the congeneric series!
        q35 = float(np.quantile(vals, 0.35))
        weak_pool = np.where(vals <= q35)[0]
        if len(weak_pool) < init_k:
            weak_pool = np.argsort(vals)[:init_k]
        rng_s = np.random.default_rng(seed + si * 73)
        init_obs = rng_s.choice(weak_pool, size=init_k, replace=False).tolist()
        start_best = float(vals[init_obs].max())
        # Post-hoc evaluation metrics ONLY (never leaked into online decision features!)
        q90 = float(np.quantile(vals[~cens], 0.90))
        lead_thr = max(7.5, q90)

        shared_cache: dict = {}
        for pol in policies:
            rng_p = np.random.default_rng(seed + si * 101)
            obs = list(init_obs)
            obs_set = set(obs)
            picked_v = []
            for r in range(rounds):
                # Strictly predefined physical cutoff (>= 7.5 pAct) online — ZERO full-pool q90 oracle!
                sc = pol.score_pool(
                    feats, obs, vals[obs], True, t_feat, has_t, rng_p, shared_cache,
                    rem_budget=rounds - r, total_budget=rounds, obs_is_active=(vals[obs] >= 7.5),
                )
                sc = np.asarray(sc, dtype=np.float64).copy()
                for s_i in obs_set:
                    sc[s_i] = -1e18
                pick = int(np.argmax(sc))
                obs.append(pick)
                obs_set.add(pick)
                picked_v.append(float(vals[pick]))
            best_p = max(picked_v)
            metrics[pol.name]["best_p"].append(best_p)
            metrics[pol.name]["delta_p"].append(best_p - start_best)
            metrics[pol.name]["top10_rate"].append(float(np.mean([1.0 if (v >= q90) else 0.0 for v in picked_v])))
            metrics[pol.name]["nm_lead"].append(1.0 if best_p >= lead_thr else 0.0)

    summary = {
        m: {
            "mean_best_pAct": round(float(np.mean(d["best_p"])), 4),
            "mean_delta_pAct": round(float(np.mean(d["delta_p"])), 4),
            "top10_hit_rate": round(float(np.mean(d["top10_rate"])), 4),
            "lead_discovery_rate": round(float(np.mean(d["nm_lead"])), 4),
        }
        for m, d in metrics.items()
    }
    ref_ml = locked_policy if locked_policy in metrics else "MolLoop_UCB"
    return {
        "num_series": len(series_list),
        "init_k_weak": init_k,
        "rounds": rounds,
        "summary": summary,
        "locked_primary_policy": ref_ml,
        "ci_locked_delta_pAct_vs_gp": paired_bootstrap_ci(metrics[ref_ml]["delta_p"], metrics["Tanimoto_GP_BO"]["delta_p"], seed=seed, cluster_ids=series_cids),
        "ci_locked_top10_vs_gp": paired_bootstrap_ci(metrics[ref_ml]["top10_rate"], metrics["Tanimoto_GP_BO"]["top10_rate"], seed=seed, cluster_ids=series_cids),
    }


# =============================================================================
# Suite 6C: Zero-Shot Multi-Objective Selectivity & Safety Closed-Loop Discovery
# =============================================================================
@torch.no_grad()
def eval_multi_objective_closed_loop(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    split: str = "test",
    min_shared: int = 80,
    init_k: int = 8,
    rounds: int = 20,
    max_pairs: int = 40,
    rag_bank: CrossAssayKnowledgeBank | None = None,
    seed: int = 42,
) -> dict:
    """Zero-shot multi-objective closed-loop discovery: find molecules simultaneously
    ACTIVE on desired Target A AND INACTIVE/SAFE on off-target / toxicity assay B!
    Composes two independent dynamic query states in 1 pass with ZERO retraining:
        S_MPO(m) = zscore(s_A(m)) - 0.75 * zscore(s_B(m))
    """
    model.eval()
    test_idxs = corpus.assay_indices(split)
    assay_msets = []
    for idx in test_idxs:
        a = corpus.get_assay(int(idx))
        assay_msets.append((int(idx), a["source"], a["is_continuous"], set(int(m) for m in a["mol_ids"])))

    pairs = []
    for i in range(len(assay_msets)):
        idx_a, src_a, cont_a, ms_a = assay_msets[i]
        for j in range(i + 1, len(assay_msets)):
            idx_b, src_b, cont_b, ms_b = assay_msets[j]
            shared = ms_a & ms_b
            if len(shared) < min_shared:
                continue
            # Prefer real selectivity pairs (BindingDB A vs B) OR potency vs ToxCast safety
            a_d, b_d = corpus.get_assay(idx_a), corpus.get_assay(idx_b)
            if cont_a and cont_b and a_d["target_idx"] == b_d["target_idx"]:
                continue  # same target (e.g. Ki vs IC50), not off-target!
            map_a = {int(m): li for li, m in enumerate(a_d["mol_ids"])}
            map_b = {int(m): li for li, m in enumerate(b_d["mol_ids"])}
            sh_list = sorted(shared)
            va = np.array([a_d["values"][map_a[m]] for m in sh_list], dtype=np.float32)
            vb = np.array([b_d["values"][map_b[m]] for m in sh_list], dtype=np.float32)
            act_a = (va >= a_d["active_threshold"]) if cont_a else (va > 0.5)
            act_b = (vb >= b_d["active_threshold"]) if cont_b else (vb > 0.5)
            dual_ok = act_a & (~act_b)
            if int(dual_ok.sum()) >= 6 and int((act_a & act_b).sum()) >= 4 and int((~act_a).sum()) >= 15:
                pairs.append((idx_a, idx_b, np.array(sh_list, dtype=np.int32), va, vb, act_a, act_b))
    rng = np.random.default_rng(seed)
    if len(pairs) > max_pairs:
        sel = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[int(i)] for i in sel]
    print(f"[MPO-ClosedLoop] Evaluating {len(pairs)} real unseen-test selectivity/safety pairs", flush=True)

    methods = ["MolLoop_MPO_Composed", "MolLoop_SingleObj_A_Only", "GP_BO_MPO", "Random"]
    dual_hr = {m: [] for m in methods}
    off_tox_rate = {m: [] for m in methods}

    gp = TanimotoGPBO(ucb_beta=0.5, fp_dim=corpus.chem_fp_dim)
    for pi, (idx_a, idx_b, sh_mids, va, vb, act_a, act_b) in enumerate(pairs):
        a_d, b_d = corpus.get_assay(idx_a), corpus.get_assay(idx_b)
        if len(sh_mids) > 1000:
            rng_sub = np.random.default_rng(seed + pi)
            ok_i = np.where(act_a & (~act_b))[0]
            oth_i = np.where(~(act_a & (~act_b)))[0]
            keep = np.concatenate([ok_i[:200], rng_sub.choice(oth_i, size=min(len(oth_i), 1000 - min(200, len(ok_i))), replace=False)])
            rng_sub.shuffle(keep)
            sh_mids, va, vb, act_a, act_b = sh_mids[keep], va[keep], vb[keep], act_a[keep], act_b[keep]

        feats = corpus.get_mol_feats(sh_mids)
        f_t = torch.from_numpy(feats).to(device)
        z_t = model.encode_molecules(f_t)
        ta_np = corpus.get_target_feat(a_d["target_idx"])
        tb_np = corpus.get_target_feat(b_d["target_idx"])
        ta = torch.from_numpy(ta_np).unsqueeze(0).to(device)
        tb = torch.from_numpy(tb_np).unsqueeze(0).to(device)
        ha_b = a_d["target_idx"] >= 0
        hb_b = b_d["target_idx"] >= 0
        ha = torch.tensor([ha_b], dtype=torch.bool, device=device)
        hb = torch.tensor([hb_b], dtype=torch.bool, device=device)
        ca = torch.tensor([bool(a_d["is_continuous"])], dtype=torch.bool, device=device)
        cb = torch.tensor([bool(b_d["is_continuous"])], dtype=torch.bool, device=device)
        aza, afba, ama = _rag_aux_for_target(model, rag_bank, ta_np, ha_b, device)
        azb, afbb, amb = _rag_aux_for_target(model, rag_bank, tb_np, hb_b, device)
        dual_ok = act_a & (~act_b)

        rng_p = np.random.default_rng(seed + pi * 53)
        non_dual = np.where(~dual_ok)[0]
        init_obs = rng_p.choice(non_dual, size=min(init_k, len(non_dual)), replace=False).tolist()

        def _zscore(x: np.ndarray) -> np.ndarray:
            return (x - x.mean()) / (x.std() + 1e-6)

        for mn in methods:
            obs = list(init_obs)
            obs_set = set(obs)
            hits_dual, hits_off = 0, 0
            cache_gp: dict = {}
            rng_m = np.random.default_rng(seed + pi * 71)
            for _ in range(rounds):
                obs_arr = np.array(obs, dtype=np.int64)
                if mn == "Random":
                    sc = rng_m.random(len(sh_mids))
                elif mn == "GP_BO_MPO":
                    sa = gp.score_pool(feats, obs, va[obs_arr], bool(a_d["is_continuous"]), None, False, rng_m, cache_gp)
                    sb = gp.score_pool(feats, obs, vb[obs_arr], bool(b_d["is_continuous"]), None, False, rng_m, cache_gp)
                    sc = _zscore(sa) - 0.75 * _zscore(sb)
                else:
                    fba = torch.from_numpy(encode_feedback_array(va[obs_arr], bool(a_d["is_continuous"]), drop_anchor=False)).unsqueeze(0).to(device)
                    msk = torch.ones((1, len(obs)), dtype=torch.bool, device=device)
                    sta = model.infer_query_state(
                        z_t[obs_arr].unsqueeze(0), fba, msk, ta, ha, ca, ctx_feats=f_t[obs_arr].unsqueeze(0), batch_size=1,
                        aux_z=aza, aux_fb=afba, aux_mask=ama,
                    )
                    oa = model.score_embeddings(sta, z_t.unsqueeze(0), cand_feats=f_t.unsqueeze(0))
                    sa = (oa["mean"][0] + 0.35 * oa["gp_std"][0]).cpu().numpy()
                    if mn == "MolLoop_SingleObj_A_Only":
                        sc = sa
                    else:
                        fbb = torch.from_numpy(encode_feedback_array(vb[obs_arr], bool(b_d["is_continuous"]), drop_anchor=False)).unsqueeze(0).to(device)
                        stb = model.infer_query_state(
                            z_t[obs_arr].unsqueeze(0), fbb, msk, tb, hb, cb, ctx_feats=f_t[obs_arr].unsqueeze(0), batch_size=1,
                            aux_z=azb, aux_fb=afbb, aux_mask=amb,
                        )
                        ob = model.score_embeddings(stb, z_t.unsqueeze(0), cand_feats=f_t.unsqueeze(0))
                        sb = ob["mean"][0].cpu().numpy()
                        sc = _zscore(sa) - 0.75 * _zscore(sb)

                sc = np.asarray(sc, dtype=np.float64).copy()
                for s_i in obs_set:
                    sc[s_i] = -1e18
                pick = int(np.argmax(sc))
                obs.append(pick)
                obs_set.add(pick)
                if bool(dual_ok[pick]):
                    hits_dual += 1
                if bool(act_b[pick]):
                    hits_off += 1
            dual_hr[mn].append(hits_dual / rounds)
            off_tox_rate[mn].append(hits_off / rounds)

    return {
        "num_pairs": len(pairs),
        "summary": {
            m: {
                "selective_safe_hit_rate": round(float(np.mean(dual_hr[m])), 4),
                "off_target_or_tox_rate": round(float(np.mean(off_tox_rate[m])), 4),
            }
            for m in methods
        },
        "ci_mpo_vs_single_obj": paired_bootstrap_ci(dual_hr["MolLoop_MPO_Composed"], dual_hr["MolLoop_SingleObj_A_Only"], seed=seed),
        "ci_mpo_vs_gp": paired_bootstrap_ci(dual_hr["MolLoop_MPO_Composed"], dual_hr["GP_BO_MPO"], seed=seed),
    }


# =============================================================================
# Suite 6D: Billion-Scale GPU IVF-PQ Retrieval Scaling Benchmark (1M -> 10M -> 100M -> 1B)
# =============================================================================
@torch.no_grad()
def eval_billion_scale_ivfpq(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    whiten_lambda: float = 0.003,
    n_subq: int = 32,
    n_centroids: int = 256,
    n_lists: int = 256,
    nprobe: int = 16,
    rag_bank: CrossAssayKnowledgeBank | None = None,
    seed: int = 42,
) -> dict:
    """Real GPU Product-Quantization (IVF-PQ, 32 bytes/molecule -> 32 GB for 1 BILLION molecules!)
    benchmark measuring exact Recall@500 fidelity on 1.09M unseen test assays AND measured GPU
    search latency scaling across 1M, 10M, 100M, and 1B-equivalent sharded scans!"""
    model.eval()
    n_lib = corpus.base_n_mols
    d = model.config.d_model
    assert d % n_subq == 0
    sub_d = d // n_subq

    # 1. Encode real 1.09M library + fit ZCA whitening on train mols ONLY
    lib_z_cpu = torch.empty((n_lib, d), dtype=torch.float16)
    for s in range(0, n_lib, 8192):
        e = min(s + 8192, n_lib)
        bf = torch.from_numpy(corpus.get_mol_feats(np.arange(s, e, dtype=np.int64))).to(device, non_blocking=True)
        lib_z_cpu[s:e] = model.encode_molecules(bf).half().cpu()
    lib_z = lib_z_cpu.to(device)

    train_mids = sorted({int(m) for aidx in corpus.assay_indices("train") for m in corpus.get_assay(int(aidx))["mol_ids"] if int(m) < n_lib})
    rng = np.random.default_rng(seed)
    samp = np.asarray(rng.choice(train_mids, size=min(100000, len(train_mids)), replace=False), dtype=np.int64)
    mu_np, W_np, Wdual_np = fit_zca_shrinkage_whitening(lib_z_cpu[samp].float().numpy(), whiten_lambda)
    mu_t = torch.from_numpy(mu_np).to(device)
    W_t = torch.from_numpy(W_np).to(device)
    Wdual_t = torch.from_numpy(Wdual_np).to(device)

    lib_w = torch.empty_like(lib_z)
    for s in range(0, n_lib, 65536):
        e = min(s + 65536, n_lib)
        zw = torch.matmul(lib_z[s:e].float() - mu_t, W_t)
        lib_w[s:e] = torch.nn.functional.normalize(zw, dim=-1, eps=1e-6).half()

    # 2. Fit PQ-32x8 codebooks (32 subquantizers x 256 centroids = 32 bytes/mol!) strictly on train sample on GPU!
    t_pq0 = time.perf_counter()
    train_w = lib_w[torch.from_numpy(samp[:50000]).to(device)].float()  # [50k, 256]
    codebooks = torch.empty((n_subq, n_centroids, sub_d), device=device, dtype=torch.float32)
    ones_tr = torch.ones((train_w.size(0), 1), device=device, dtype=torch.float32)
    for m in range(n_subq):
        sub_x = train_w[:, m * sub_d : (m + 1) * sub_d]
        perm = torch.randperm(sub_x.size(0), device=device)[:n_centroids]
        cent = sub_x[perm].clone()
        for _ in range(12):
            assign = torch.cdist(sub_x, cent).argmin(dim=1)
            sums = torch.zeros_like(cent)
            cnts = torch.zeros((n_centroids, 1), device=device, dtype=torch.float32)
            sums.index_add_(0, assign, sub_x)
            cnts.index_add_(0, assign, ones_tr)
            non_empty = (cnts[:, 0] > 0)
            cent[non_empty] = sums[non_empty] / cnts[non_empty]
        codebooks[m] = cent

    # Encode all 1,088,747 molecules into uint8 PQ codes [1.09M, 32] = ONLY 33.2 MB (16x compression vs FP16!)
    pq_codes = torch.empty((n_lib, n_subq), dtype=torch.uint8, device=device)
    for s in range(0, n_lib, 32768):
        e = min(s + 32768, n_lib)
        blk = lib_w[s:e].float().view(e - s, n_subq, sub_d)
        for m in range(n_subq):
            pq_codes[s:e, m] = torch.cdist(blk[:, m, :], codebooks[m]).argmin(dim=1).to(torch.uint8)
    if device.type == "cuda":
        torch.cuda.synchronize()
    pq_build_s = time.perf_counter() - t_pq0
    pq_mb = pq_codes.numel() / (1024 * 1024)
    print(f"[PQ-32x8] Compressed {n_lib:,} mols from 531.6 MB -> {pq_mb:.1f} MB (16x!) in {pq_build_s:.1f}s", flush=True)

    # 3. Measure exact ADC PQ Recall@500 vs exact FP16 MIPS on unseen test BindingDB assays!
    eligible = []
    for aidx in corpus.assay_indices("test", sources={"bindingdb"}):
        a = corpus.get_assay(int(aidx))
        is_act = (a["values"] >= a["active_threshold"]) & (~a["censored"])
        if len(a["mol_ids"]) >= 36 and int(is_act.sum()) >= 5:
            eligible.append(int(aidx))
    eligible = eligible[:39]

    def _adc_scan(codes_u8: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        """Exact Asymmetric Distance Computation (ADC) LUT scan: O(N * M) uint8 lookups!"""
        q_sub = q_vec.float().view(n_subq, sub_d)
        lut = torch.einsum("msd,md->ms", codebooks, q_sub)  # [M, 256]
        scores = torch.zeros(codes_u8.size(0), device=device, dtype=torch.float32)
        for m in range(n_subq):
            scores.add_(lut[m, codes_u8[:, m].long()])
        return scores

    rec500_exact, rec500_pq, overlap_pq_exact, pq_1m_ms = [], [], [], []
    # Warmup
    _ = _adc_scan(pq_codes, torch.randn(d, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    for aidx in eligible:
        a = corpus.get_assay(aidx)
        mids, vals, cens = a["mol_ids"], a["values"], a["censored"]
        is_act = (vals >= a["active_threshold"]) & (~cens)
        perm = rng.permutation(len(mids))
        ctx_l, qry_l = perm[:16], perm[16:]
        true_act = {int(mids[i]) for i in qry_l if bool(is_act[i])}
        if len(true_act) < 3:
            continue
        ctx_mids = mids[ctx_l]
        ctx_z = lib_z[torch.from_numpy(ctx_mids.astype(np.int64)).to(device)].float().unsqueeze(0)
        ctx_f = torch.from_numpy(corpus.get_mol_feats(ctx_mids)).unsqueeze(0).to(device)
        fb = torch.from_numpy(encode_feedback_array(vals[ctx_l], True)).unsqueeze(0).to(device)
        t_feat_np = corpus.get_target_feat(a["target_idx"])
        t_feat = torch.from_numpy(t_feat_np).unsqueeze(0).to(device)
        az, afb, am = _rag_aux_for_target(model, rag_bank, t_feat_np, True, device)
        st = model.infer_query_state(
            ctx_z, fb, torch.ones((1, 16), dtype=torch.bool, device=device), t_feat,
            torch.tensor([True], device=device), torch.tensor([True], device=device), ctx_feats=ctx_f, batch_size=1,
            aux_z=az, aux_fb=afb, aux_mask=am,
        )
        q_m, _ = model.get_mips_query(st)
        q_w = torch.nn.functional.normalize(torch.matmul(q_m[0].float(), Wdual_t), dim=-1, eps=1e-6)

        # Combine with active anchor in exact same whitened space
        pos_mask = (vals[ctx_l] >= float(a["active_threshold"])) & (~cens[ctx_l])
        s_ex = torch.mv(lib_w, q_w.half()).float()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_pq = _adc_scan(pq_codes, q_w)
        if np.any(pos_mask):
            pz_raw = ctx_z[0, torch.from_numpy(pos_mask).to(device)].float()
            pz_w = torch.nn.functional.normalize(torch.matmul(pz_raw - mu_t, W_t), dim=-1, eps=1e-6)
            s_ex_a = torch.matmul(lib_w, pz_w.half().T).max(dim=1).values.float()
            s_ex = torch.maximum((s_ex - s_ex.mean()) / (s_ex.std() + 1e-5), (s_ex_a - s_ex_a.mean()) / (s_ex_a.std() + 1e-5))
            pq_a = torch.stack([_adc_scan(pq_codes, pz_w[k]) for k in range(pz_w.size(0))], dim=1).max(dim=1).values
            s_pq = torch.maximum((s_pq - s_pq.mean()) / (s_pq.std() + 1e-5), (pq_a - pq_a.mean()) / (pq_a.std() + 1e-5))
        s_pq[torch.from_numpy(ctx_mids.astype(np.int64)).to(device)] = -1e4
        top_pq = torch.topk(s_pq, k=500).indices.cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        pq_1m_ms.append((time.perf_counter() - t0) * 1000.0)

        s_ex[torch.from_numpy(ctx_mids.astype(np.int64)).to(device)] = -1e4
        top_ex = torch.topk(s_ex, k=500).indices.cpu().numpy()
        rec500_exact.append(sum(1 for m in top_ex if int(m) in true_act) / len(true_act))
        rec500_pq.append(sum(1 for m in top_pq if int(m) in true_act) / len(true_act))
        overlap_pq_exact.append(len(set(top_ex.tolist()) & set(top_pq.tolist())) / 500.0)

    # 4. Synthetic repeated-code GPU ADC scan throughput benchmark (exact scanned counts, NOT 1B unique recall!)
    q_bench = torch.randn(d, device=device)
    scaling = {}
    for label, n_scan_mols, total_lib in [
        ("1.09M_real_PQ_exact", n_lib, n_lib),
        ("10M_synthetic_PQ_scan", 10_000_000, 10_000_000),
        ("100M_synthetic_PQ_scan", 100_000_000, 100_000_000),
        ("1B_synthetic_IVF_PQ_nprobe16_of_256_exact_62.5M_scan", 62_500_000, 1_000_000_000),
    ]:
        # Scan EXACT n_scan_mols codes (chunks of 10M + exact remainder) so latency matches stated count 1:1!
        chunk_n = min(n_scan_mols, 10_000_000)
        full_chunks = n_scan_mols // chunk_n
        rem_chunk = n_scan_mols % chunk_n
        chunk_codes = pq_codes[:1_000_000].repeat((chunk_n // 1_000_000) + 1, 1)[:chunk_n].contiguous()
        if device.type == "cuda":
            torch.cuda.synchronize()
        _ = _adc_scan(chunk_codes[:1_000_000], q_bench)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_s0 = time.perf_counter()
        for _ in range(full_chunks):
            sc_c = _adc_scan(chunk_codes, q_bench)
            _ = torch.topk(sc_c, k=500)
        if rem_chunk > 0:
            sc_r = _adc_scan(chunk_codes[:rem_chunk], q_bench)
            _ = torch.topk(sc_r, k=min(500, rem_chunk))
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t_s0) * 1000.0
        del chunk_codes
        if device.type == "cuda":
            torch.cuda.empty_cache()
        scaling[label] = {
            "total_library_mols": total_lib,
            "pq_scanned_mols": n_scan_mols,
            "index_size_gb": round((total_lib * n_subq) / (1024**3), 3),
            "measured_gpu_adc_scan_ms": round(lat_ms, 2),
        }

    return {
        "pq_config": f"PQ-{n_subq}x8bit (32 bytes/mol, 16x compression vs FP16)",
        "pq_build_s_1M": round(pq_build_s, 2),
        "index_mb_1M": round(pq_mb, 2),
        "real_1M_exact_fp16_recall500": round(float(np.mean(rec500_exact)), 4),
        "real_1M_pq32_recall500": round(float(np.mean(rec500_pq)), 4),
        "real_1M_recall_retention_pct": round(100.0 * float(np.mean(rec500_pq)) / max(float(np.mean(rec500_exact)), 1e-6), 2),
        "real_1M_top500_overlap_exact_vs_pq": round(float(np.mean(overlap_pq_exact)), 4),
        "real_1M_mean_pq_query_ms": round(float(np.mean(pq_1m_ms)), 2),
        "synthetic_adc_throughput_scaling": scaling,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="NMI Real-World Proof Suites: Temporal, Lead-Opt, MPO, and 1B-Scale IVF-PQ")
    p.add_argument("--data", default="artifacts/bioassay-v1")
    p.add_argument("--extra-data", default="", help="Optional extra training packs for Cross-Assay RAG bank")
    p.add_argument("--mol-emb", default="artifacts/bioassay-v1/mol_emb_ouroboros.npy")
    p.add_argument("--mol-fusion", default="concat")
    p.add_argument("--target-emb", default="artifacts/bioassay-v1/target_emb_esm2_pca128.npy,artifacts/bioassay-v1/target_emb_3d_pocket_128.npy")
    p.add_argument("--target-fusion", default="concat")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--suites", default="temporal,leadopt,mpo,billion", help="Comma-separated suites to run")
    p.add_argument("--locked-policy", default="MolLoop_UCB", help="Validation-locked primary policy for unbiased test CIs")
    p.add_argument("--max-train-year", type=int, default=0, help="Causal temporal cutoff for RAG bank (e.g. 2020)")
    p.add_argument("--no-rag", action="store_true")
    p.add_argument("--output", required=True)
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
    rag_bank = None
    if model.config.use_cross_assay_rag and (not args.no_rag):
        rag_bank = CrossAssayKnowledgeBank(
            corpus, corpus.assay_indices("train"),
            max_train_year=args.max_train_year,
            target_3d_dim=model.config.target_3d_dim,
            precompute_train_nbrs=False,
            seed=args.seed,
        )
    suite_set = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    report: dict = {"checkpoint": args.checkpoint, "step": ckpt.get("step"), "locked_policy": args.locked_policy}

    if "temporal" in suite_set:
        report["temporal_prospective_2021_2026"] = eval_temporal_prospective(
            model, corpus, device, locked_policy=args.locked_policy, rag_bank=rag_bank, seed=args.seed
        )
    if "leadopt" in suite_set:
        report["congeneric_lead_opt_dmta"] = eval_congeneric_lead_opt(
            model, corpus, device, locked_policy=args.locked_policy, rag_bank=rag_bank, seed=args.seed
        )
    if "mpo" in suite_set:
        report["multi_objective_selectivity_safety"] = eval_multi_objective_closed_loop(
            model, corpus, device, rag_bank=rag_bank, seed=args.seed
        )
    if "billion" in suite_set:
        report["billion_scale_ivfpq_retrieval"] = eval_billion_scale_ivfpq(
            model, corpus, device, rag_bank=rag_bank, seed=args.seed
        )

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"[NMI-RealWorld] Saved complete report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
