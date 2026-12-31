from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import BioAssayCorpus, compute_litpcba_exclusions, encode_feedback_array
from .model import MolLoop, build_acquisition_features, compute_frontier_eig, torch_tanimoto_sim
from .train_stage1 import load_checkpoint, save_checkpoint, set_seed


def compute_trajectory_reward(
    picked_values: np.ndarray,
    picked_active: np.ndarray,
    is_cont: bool,
    all_values: np.ndarray,
    picked_scaffolds: list[str] | None = None,
) -> float:
    """Episode-level verifiable discovery reward: hit rate + early discovery AUC + scaffold diversity."""
    t_steps = len(picked_values)
    if t_steps == 0:
        return 0.0
    hits = picked_active.astype(np.float64)
    cum_hits = np.cumsum(hits) / np.arange(1, t_steps + 1)
    div_bonus = 0.0
    if picked_scaffolds is not None:
        active_scafs = {s for s, a in zip(picked_scaffolds, picked_active) if a}
        div_bonus = len(active_scafs) / max(float(t_steps), 1.0)

    if not is_cont:
        return float(0.50 * hits.mean() + 0.35 * cum_hits.mean() + 0.15 * div_bonus)

    lo, hi = float(np.quantile(all_values, 0.20)), float(np.quantile(all_values, 0.98))
    norm_v = np.clip((picked_values - lo) / max(hi - lo, 0.5), 0.0, 1.2)
    running_best = np.maximum.accumulate(norm_v)
    return float(0.35 * hits.mean() + 0.30 * cum_hits.mean() + 0.25 * float(running_best.mean()) + 0.10 * div_bonus)


@torch.no_grad()
def _extract_batched_policy_features(
    model: MolLoop,
    pool_feats: torch.Tensor,
    pool_z: torch.Tensor,
    pool_sim_mat: torch.Tensor,
    obs_batch: list[list[int]],
    values: np.ndarray,
    is_active: np.ndarray,
    is_cont: bool,
    t_feat: torch.Tensor,
    has_t: torch.Tensor,
    is_c: torch.Tensor,
    rem_budget: int,
    total_budget: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen Stage 1 posterior in no_grad and return (policy_feats [G,N,13|15], visited_mask [G,N])."""
    g_size = len(obs_batch)
    k_len = len(obs_batch[0])
    device = pool_z.device

    obs_idx = torch.tensor(obs_batch, dtype=torch.long, device=device)  # [G, K]
    ctx_z = pool_z[obs_idx]
    ctx_f = pool_feats[obs_idx]
    fb_np = np.stack(
        [encode_feedback_array(values[np.array(row, dtype=np.int64)], is_cont, drop_anchor=False) for row in obs_batch],
        axis=0,
    )
    fb_t = torch.from_numpy(fb_np).to(device)
    ctx_mask = torch.ones((g_size, k_len), dtype=torch.bool, device=device)

    # Pre-indexed exact Tanimoto matrices: ctx-ctx [G, K, K] and pool-ctx [G, N, K]
    ctx_sim = pool_sim_mat[obs_idx.unsqueeze(2), obs_idx.unsqueeze(1)]  # [G, K, K]
    cand_sim = pool_sim_mat[:, obs_idx].permute(1, 0, 2)  # [G, N, K]

    state = model.infer_query_state(
        ctx_z,
        fb_t,
        ctx_mask,
        t_feat.expand(g_size, -1),
        has_t.expand(g_size),
        is_c.expand(g_size),
        ctx_feats=ctx_f,
        ctx_chem_sim=ctx_sim,
        batch_size=g_size,
    )
    pool_z_exp = pool_z.unsqueeze(0).expand(g_size, -1, -1)
    pool_f_exp = pool_feats.unsqueeze(0).expand(g_size, -1, -1)
    out = model.score_embeddings(state, pool_z_exp, cand_feats=pool_f_exp, chem_sim=cand_sim)

    obs_is_pos_np = np.stack([is_active[np.array(row, dtype=np.int64)] for row in obs_batch], axis=0)
    obs_is_pos = torch.from_numpy(obs_is_pos_np).to(device)

    use_v5_pf = bool(getattr(model.config, "use_v5_policy_feats", False))
    eig = compute_frontier_eig(pool_z_exp, out["mean"], out["gp_std"]) if use_v5_pf else None

    pfeats = build_acquisition_features(
        mu=out["mean"],
        gp_std=out["gp_std"],
        ens_std=out["ens_std"],
        prior_mean=out["prior_mean"],
        sim_to_obs=cand_sim,
        obs_is_pos=obs_is_pos,
        num_obs=k_len,
        rem_budget=rem_budget,
        total_budget=total_budget,
        is_cont=is_cont,
        eig=eig,
        delta_sar=out.get("delta_sar_mean"),
        include_v5_feats=use_v5_pf,
    )
    visited = torch.zeros((g_size, pool_z.size(0)), dtype=torch.bool, device=device)
    visited.scatter_(1, obs_idx, True)
    return pfeats, visited


@torch.no_grad()
def evaluate_policy_validation(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    max_assays_per_domain: int = 50,
    init_k: int = 5,
    rounds: int = 20,
    use_policy_head: bool = True,
    seed: int = 123,
) -> dict[str, float]:
    """Evaluate closed-loop discovery separately on held-out BindingDB and HTS validation assays."""
    model.eval()
    rng = np.random.default_rng(seed)

    def _eval_domain(sources: set[str]) -> tuple[float, float, float, int]:
        val_indices = [
            idx for idx in corpus.assay_indices("valid", sources=sources)
            if corpus.assay_meta[idx]["num_mols"] >= init_k + rounds + 20
        ]
        if len(val_indices) > max_assays_per_domain:
            val_indices = list(rng.choice(val_indices, size=max_assays_per_domain, replace=False))
        hit_rates, aucs, scafs = [], [], []
        for aidx in val_indices:
            assay = corpus.get_assay(int(aidx))
            mol_ids = assay["mol_ids"]
            values = assay["values"]
            censored = assay["censored"]
            is_cont = bool(assay["is_continuous"])
            thr = float(assay["active_threshold"])
            is_active = (values >= thr) & (~censored) if is_cont else (values > 0.5)
            if is_active.sum() < 4:
                continue

            n_total = len(mol_ids)
            if n_total > 1000:
                pos_i = np.where(is_active)[0]
                neg_i = np.where(~is_active)[0]
                kp = pos_i if len(pos_i) <= 200 else rng.choice(pos_i, size=200, replace=False)
                kn = rng.choice(neg_i, size=min(len(neg_i), 1000 - len(kp)), replace=False)
                sub = np.concatenate([kp, kn])
                rng.shuffle(sub)
            else:
                sub = np.arange(n_total)

            sub_mids = mol_ids[sub]
            sub_vals = values[sub]
            sub_act = is_active[sub]
            sub_scafs = [corpus.mol_scaffolds[int(m)] for m in sub_mids]
            pool_feats = torch.from_numpy(corpus.get_mol_feats(sub_mids)).to(device)
            pool_z = model.encode_molecules(pool_feats)
            pool_sim = torch_tanimoto_sim(pool_feats.unsqueeze(0), pool_feats.unsqueeze(0), model.config.chem_fp_dim)[0]
            has_t = torch.tensor([assay["target_idx"] >= 0], dtype=torch.bool, device=device)
            t_feat = torch.from_numpy(corpus.get_target_feat(assay["target_idx"])).unsqueeze(0).to(device)
            is_c = torch.tensor([is_cont], dtype=torch.bool, device=device)

            neg_sub = np.where(~sub_act)[0]
            if len(neg_sub) >= init_k:
                obs = list(rng.choice(neg_sub, size=init_k - 1, replace=False))
                rem = [i for i in range(len(sub)) if i not in obs]
                obs.append(int(rng.choice(rem)))
            else:
                obs = list(rng.choice(len(sub), size=init_k, replace=False))

            cum_hits = 0
            curve = []
            found_scafs: set[str] = set()
            for r in range(rounds):
                pfeats, visited = _extract_batched_policy_features(
                    model, pool_feats, pool_z, pool_sim, [obs], sub_vals, sub_act, is_cont,
                    t_feat, has_t, is_c, rem_budget=rounds - r, total_budget=rounds,
                )
                if use_policy_head:
                    sc = model.policy_head(pfeats)[0]
                else:
                    sc = pfeats[0, :, 0] + 0.35 * pfeats[0, :, 1] + 0.15 * pfeats[0, :, 2]
                sc = sc.masked_fill(visited[0], -1e9)
                pick = int(torch.argmax(sc).item())
                obs.append(pick)
                if bool(sub_act[pick]):
                    cum_hits += 1
                    found_scafs.add(sub_scafs[pick])
                curve.append(cum_hits)

            hit_rates.append(cum_hits / rounds)
            aucs.append(float(np.mean(curve)) / rounds)
            scafs.append(float(len(found_scafs)))

        return (
            float(np.mean(hit_rates)) if hit_rates else 0.0,
            float(np.mean(aucs)) if aucs else 0.0,
            float(np.mean(scafs)) if scafs else 0.0,
            len(hit_rates),
        )

    bdb_hr, bdb_auc, bdb_scaf, bdb_n = _eval_domain({"bindingdb"})
    hts_hr, hts_auc, hts_scaf, hts_n = _eval_domain({"pcba", "toxcast"})
    composite = 0.5 * (bdb_hr + 0.5 * bdb_auc) + 0.5 * (hts_hr + 0.5 * hts_auc)
    return {
        "val_bdb_hit_rate": bdb_hr,
        "val_bdb_auc": bdb_auc,
        "val_bdb_scafs": bdb_scaf,
        "val_hts_hit_rate": hts_hr,
        "val_hts_auc": hts_auc,
        "val_hts_scafs": hts_scaf,
        "val_hit_rate": 0.5 * (bdb_hr + hts_hr),
        "val_discovery_auc": 0.5 * (bdb_auc + hts_auc),
        "val_composite": composite,
        "val_n_assays": bdb_n + hts_n,
    }


def train_stage2_rl(args: argparse.Namespace) -> None:
    """Stage 2: Fast, calibration-preserving Budget-Aware Non-Myopic GRPO on policy_head."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = BioAssayCorpus(
        args.data,
        mol_emb_path=args.mol_emb or None,
        target_emb_path=args.target_emb or None,
        mol_fusion=args.mol_fusion,
        target_fusion=args.target_fusion,
        extra_dir=args.extra_data or None,
    )
    model, _ = load_checkpoint(args.init_from, device=device)
    # Strictly freeze calibrated Stage 1 posterior; train ONLY the budget-aware non-myopic policy_head!
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.policy_head.parameters():
        p.requires_grad_(True)

    ref_policy = copy.deepcopy(model.policy_head).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    trainable = list(model.policy_head.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    excl_mols: set[int] = set()
    excl_targets: set[int] = set()
    if args.exclude_litpcba:
        excl_mols, excl_targets = compute_litpcba_exclusions(
            args.data, args.exclude_litpcba, extra_dir=args.extra_data or None
        )
        print(
            f"[Stage2-ZeroLeak] Excluding {len(excl_mols):,} LIT-PCBA mols & {len(excl_targets):,} homologous targets",
            flush=True,
        )

    bdb_train = []
    hts_train = []
    min_need = args.init_k + args.max_rounds + 20
    for idx in corpus.assay_indices("train"):
        meta = corpus.assay_meta[idx]
        if int(meta["target_idx"]) in excl_targets:
            continue
        if args.max_train_year > 0 and int(meta.get("median_year", 0) or 0) > args.max_train_year:
            continue
        if meta["num_mols"] < min_need:
            continue
        if excl_mols:
            a = corpus.get_assay(idx)
            keep_n = sum(1 for m in a["mol_ids"] if int(m) not in excl_mols)
            if keep_n < min_need:
                continue
        if meta["is_continuous"]:
            bdb_train.append(idx)
        else:
            hts_train.append(idx)
    print(
        f"[Stage2-BudgetGRPO] Device={device}, PolicyParams={sum(p.numel() for p in trainable):,}, "
        f"EligibleTrain(Cont={len(bdb_train):,}, Bin={len(hts_train):,})",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    log_path = out_dir / "rl_log.jsonl"
    init_val = evaluate_policy_validation(model, corpus, device, max_assays_per_domain=args.val_assays // 2, seed=args.seed + 7)
    best_score = init_val["val_composite"]
    print(
        f"[Stage2-BudgetGRPO] Init valid: bdb_hr={init_val['val_bdb_hit_rate']:.4f} | "
        f"hts_hr={init_val['val_hts_hit_rate']:.4f} | composite={best_score:.4f}",
        flush=True,
    )
    save_checkpoint(out_dir / "best.pt", model, optimizer, 0, init_val)

    t0 = time.time()
    budget_choices = [5, 10, 15, 25]
    n_non_zero_adv = 0

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_rewards, step_losses, step_kls = [], [], []
        updated_groups = 0

        for a_slot in range(args.assays_per_step):
            # Strictly balance 50% continuous BindingDB and 50% binary HTS per gradient step!
            use_hts = (a_slot % 2 == 1) and len(hts_train) > 0
            aidx = int(rng.choice(hts_train if use_hts else bdb_train))
            assay = corpus.get_assay(aidx)
            mol_ids = assay["mol_ids"]
            values = assay["values"]
            censored = assay["censored"]
            if excl_mols:
                keep_m = np.array([int(m) not in excl_mols for m in mol_ids], dtype=np.bool_)
                mol_ids = mol_ids[keep_m]
                values = values[keep_m]
                censored = censored[keep_m]
            is_cont = bool(assay["is_continuous"])
            thr = float(assay["active_threshold"])
            is_active = (values >= thr) & (~censored) if is_cont else (values > 0.5)
            if is_active.sum() < 4 or (~is_active).sum() < args.init_k + 8:
                continue

            total_budget = int(rng.choice(budget_choices))
            n_total = len(mol_ids)
            if n_total > args.pool_size:
                pos_idx = np.where(is_active)[0]
                neg_idx = np.where(~is_active)[0]
                n_pos = min(len(pos_idx), max(8, args.pool_size // 8))
                n_neg = min(len(neg_idx), args.pool_size - n_pos)
                sub = np.concatenate([
                    rng.choice(pos_idx, size=n_pos, replace=False),
                    rng.choice(neg_idx, size=n_neg, replace=False),
                ])
                rng.shuffle(sub)
            else:
                sub = np.arange(n_total)

            sub_mids = mol_ids[sub]
            sub_vals = values[sub]
            sub_act = is_active[sub]
            sub_scafs = [corpus.mol_scaffolds[int(m)] for m in sub_mids]
            pool_feats = torch.from_numpy(corpus.get_mol_feats(sub_mids)).to(device)
            has_t_flag = (assay["target_idx"] >= 0) and (rng.random() >= 0.25)
            t_feat = torch.from_numpy(corpus.get_target_feat(assay["target_idx"])).unsqueeze(0).to(device)
            has_t = torch.tensor([has_t_flag], dtype=torch.bool, device=device)
            is_c = torch.tensor([is_cont], dtype=torch.bool, device=device)

            model.eval()
            with torch.no_grad():
                pool_z = model.encode_molecules(pool_feats)
                pool_sim = torch_tanimoto_sim(pool_feats.unsqueeze(0), pool_feats.unsqueeze(0), model.config.chem_fp_dim)[0]

                # Mix 50% Top-Prior False-Positive Failure starts and 50% random all-negative starts!
                neg_sub = np.where(~sub_act)[0]
                if rng.random() < 0.50 and len(neg_sub) >= args.init_k:
                    st0 = model.infer_query_state(None, None, None, t_feat, has_t, is_c, batch_size=1)
                    s0 = model.score_embeddings(st0, pool_z.unsqueeze(0))["prior_mean"][0].cpu().numpy()
                    init_obs = list(neg_sub[np.argsort(-s0[neg_sub])[:args.init_k]])
                elif len(neg_sub) >= args.init_k:
                    init_obs = list(rng.choice(neg_sub, size=args.init_k, replace=False))
                else:
                    init_obs = list(rng.choice(len(sub), size=args.init_k, replace=False))

                # Roll out G trajectories AND cache frozen per-round policy_feats [G, N, 13] + visited masks!
                obs_batch = [list(init_obs) for _ in range(args.group_size)]
                cached_pfeats: list[torch.Tensor] = []
                cached_visited: list[torch.Tensor] = []
                actions_by_round: list[torch.Tensor] = []
                old_lp_by_round: list[torch.Tensor] = []
                ref_lp_by_round: list[torch.Tensor] = []

                for r in range(total_budget):
                    pfeats, visited = _extract_batched_policy_features(
                        model, pool_feats, pool_z, pool_sim, obs_batch, sub_vals, sub_act, is_cont,
                        t_feat, has_t, is_c, rem_budget=total_budget - r, total_budget=total_budget,
                    )
                    logits = (model.policy_head(pfeats) / args.temperature).masked_fill(visited, -1e9)
                    log_probs = F.log_softmax(logits, dim=-1)
                    acts = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
                    old_lp = log_probs.gather(1, acts.unsqueeze(1)).squeeze(1)

                    ref_logits = (ref_policy(pfeats) / args.temperature).masked_fill(visited, -1e9)
                    ref_lp = F.log_softmax(ref_logits, dim=-1).gather(1, acts.unsqueeze(1)).squeeze(1)

                    cached_pfeats.append(pfeats)
                    cached_visited.append(visited)
                    actions_by_round.append(acts)
                    old_lp_by_round.append(old_lp)
                    ref_lp_by_round.append(ref_lp)
                    for g in range(args.group_size):
                        obs_batch[g].append(int(acts[g].item()))

                acts_mat = torch.stack(actions_by_round, dim=1).cpu().numpy()
                trajs_rewards = [
                    compute_trajectory_reward(
                        sub_vals[acts_mat[g]],
                        sub_act[acts_mat[g]],
                        is_cont,
                        sub_vals,
                        [sub_scafs[i] for i in acts_mat[g]],
                    )
                    for g in range(args.group_size)
                ]

            rew_arr = np.array(trajs_rewards, dtype=np.float64)
            step_rewards.append(float(rew_arr.mean()))
            if float(rew_arr.std()) < 1e-5:
                continue

            adv = torch.tensor((rew_arr - rew_arr.mean()) / (rew_arr.std() + 1e-5), dtype=torch.float32, device=device)
            updated_groups += 1
            n_non_zero_adv += 1

            # Ultra-fast exact GRPO gradient ONLY through lightweight policy_head over cached features!
            model.policy_head.train()
            pfeats_all = torch.stack(cached_pfeats, dim=1)  # [G, R, N, 13]
            visited_all = torch.stack(cached_visited, dim=1)  # [G, R, N]
            acts_all = torch.stack(actions_by_round, dim=1)  # [G, R]
            old_lp_mat = torch.stack(old_lp_by_round, dim=1)
            ref_lp_mat = torch.stack(ref_lp_by_round, dim=1)

            new_logits = (model.policy_head(pfeats_all) / args.temperature).masked_fill(visited_all, -1e9)
            new_lp_mat = F.log_softmax(new_logits, dim=-1).gather(2, acts_all.unsqueeze(-1)).squeeze(-1)

            ratio = torch.exp(new_lp_mat - old_lp_mat)
            clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
            pg_loss = -torch.minimum(ratio * adv.unsqueeze(1), clipped * adv.unsqueeze(1)).mean()
            log_r = ref_lp_mat - new_lp_mat
            kl = (torch.exp(log_r) - log_r - 1.0).mean()
            group_loss = pg_loss + args.kl_beta * kl

            (group_loss / max(args.assays_per_step, 1)).backward()
            step_losses.append(float(group_loss.item()))
            step_kls.append(float(kl.item()))

        if updated_groups > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

        if step % args.log_every == 0 or step == args.steps:
            rec = {
                "step": step,
                "reward_mean": round(float(np.mean(step_rewards)) if step_rewards else 0.0, 4),
                "loss": round(float(np.mean(step_losses)) if step_losses else 0.0, 5),
                "kl": round(float(np.mean(step_kls)) if step_kls else 0.0, 5),
                "gp_c": round(float(model.policy_head.base_gp_beta_cont.item()), 3),
                "gp_b": round(float(model.policy_head.base_gp_beta_bin.item()), 3),
                "neg_c": round(float(model.policy_head.neg_repel_cont.item()), 3),
                "neg_b": round(float(model.policy_head.neg_repel_bin.item()), 3),
                "nz_groups": n_non_zero_adv,
                "elapsed_s": round(time.time() - t0, 1),
            }
            print(
                f"[Stage2-BudgetGRPO] step {step:4d}/{args.steps} | rew={rec['reward_mean']:.4f} | "
                f"kl={rec['kl']:.4f} | gp=(c:{rec['gp_c']:.3f},b:{rec['gp_b']:.3f}) | "
                f"neg=(c:{rec['neg_c']:.3f},b:{rec['neg_b']:.3f}) | {rec['elapsed_s']:.1f}s",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_policy_validation(model, corpus, device, max_assays_per_domain=args.val_assays // 2, seed=args.seed + 7)
            vscore = val_m["val_composite"]
            print(
                f"  [Valid @ RL step {step}] bdb_hr={val_m['val_bdb_hit_rate']:.4f} | "
                f"hts_hr={val_m['val_hts_hit_rate']:.4f} | composite={vscore:.4f}",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps({"step": step, **val_m}) + "\n")
            if vscore > best_score:
                best_score = vscore
                save_checkpoint(out_dir / "best.pt", model, optimizer, step, val_m)
            save_checkpoint(out_dir / "last.pt", model, optimizer, step, val_m)

    print(f"[Stage2-BudgetGRPO] Done. Best val composite={best_score:.4f}. Saved to {out_dir / 'best.pt'}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 Decoupled Budget-Aware Non-Myopic GRPO for MolLoop v3.1")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--extra-data", type=str, default="")
    p.add_argument("--exclude-litpcba", type=str, default="")
    p.add_argument("--max-train-year", type=int, default=0)
    p.add_argument("--init-from", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--mol-emb", type=str, default="")
    p.add_argument("--target-emb", type=str, default="")
    p.add_argument("--mol-fusion", type=str, default="concat", choices=["concat", "replace"])
    p.add_argument("--target-fusion", type=str, default="replace", choices=["replace", "concat"])
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--assays-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--init-k", type=int, default=5)
    p.add_argument("--max-rounds", type=int, default=25)
    p.add_argument("--pool-size", type=int, default=260)
    p.add_argument("--temperature", type=float, default=0.18)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--kl-beta", type=float, default=0.10)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-assays", type=int, default=100)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train_stage2_rl(parse_args())
