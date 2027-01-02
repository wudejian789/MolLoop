from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .data import AssayEpisodeDataset, BioAssayCorpus, compute_litpcba_exclusions, encode_feedback_array
from .losses import unified_stage1_loss
from .model import MolLoop, MolLoopConfig
from .rag import CrossAssayKnowledgeBank


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_validation(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    max_assays: int = 80,
    ctx_k: int = 16,
    closed_loop_rounds: int = 15,
    max_record_year: int = 0,
    rag_bank: CrossAssayKnowledgeBank | None = None,
    seed: int = 123,
) -> dict[str, float]:
    """Evaluate strictly on held-out validation assays (static K-shot + mini closed-loop).
    When max_record_year > 0 (Temporal mode), strictly excludes undated & post-cutoff records!"""
    model.eval()
    rng = np.random.default_rng(seed)
    strict_rec = (max_record_year > 0) and (corpus.rec_max_year is not None)
    val_indices = []
    for idx in corpus.assay_indices("valid"):
        if strict_rec:
            a = corpus.get_assay(int(idx), max_record_year=max_record_year, drop_undated=True)
            if len(a["mol_ids"]) >= ctx_k + 10:
                val_indices.append(int(idx))
        elif max_record_year > 0:
            yr = int(corpus.assay_meta[idx].get("median_year", 0) or 0)
            if 1 <= yr <= max_record_year or corpus.assay_meta[idx]["source"] != "bindingdb":
                val_indices.append(int(idx))
        else:
            val_indices.append(int(idx))
    if len(val_indices) > max_assays:
        val_indices = list(rng.choice(val_indices, size=max_assays, replace=False))

    cont_spearmans: list[float] = []
    bin_aurocs: list[float] = []
    cl_hit_rates: list[float] = []

    for aidx in val_indices:
        assay = corpus.get_assay(int(aidx), max_record_year=max_record_year if strict_rec else 0, drop_undated=strict_rec)
        mol_ids = assay["mol_ids"]
        values = assay["values"]
        is_cont = bool(assay["is_continuous"])
        n = len(mol_ids)
        if n < ctx_k + 10:
            continue

        # Pre-encode all molecules in this validation assay once
        all_feats = torch.from_numpy(corpus.get_mol_feats(mol_ids)).to(device)
        all_z = model.encode_molecules(all_feats)  # [N, D]
        has_target = assay["target_idx"] >= 0
        t_feat_np = corpus.get_target_feat(assay["target_idx"])
        t_feat = torch.from_numpy(t_feat_np).unsqueeze(0).to(device)
        has_t = torch.tensor([has_target], dtype=torch.bool, device=device)
        is_c = torch.tensor([is_cont], dtype=torch.bool, device=device)

        # Optional strictly train-only Cross-Assay RAG retrieval for this held-out validation assay
        tgt_aux_z = tgt_aux_fb = tgt_aux_mask = None
        if rag_bank is not None and model.config.use_cross_assay_rag and has_target:
            af_np, afb_np, am_np = rag_bank.retrieve_by_target(t_feat_np, top_r=3, max_tokens=16)
            if bool(np.any(am_np)):
                tgt_aux_z = model.encode_molecules(torch.from_numpy(af_np).to(device)).unsqueeze(0)
                tgt_aux_fb = torch.from_numpy(afb_np).unsqueeze(0).to(device)
                tgt_aux_mask = torch.from_numpy(am_np).unsqueeze(0).to(device)

        # 1. Static K-shot evaluation
        perm = rng.permutation(n)
        ctx_idx = perm[:ctx_k]
        qry_idx = perm[ctx_k:]
        fb_np = encode_feedback_array(values[ctx_idx], is_cont, drop_anchor=False)
        fb = torch.from_numpy(fb_np).unsqueeze(0).to(device)
        ctx_z = all_z[ctx_idx].unsqueeze(0)
        ctx_f = all_feats[ctx_idx].unsqueeze(0)
        ctx_mask = torch.ones((1, ctx_k), dtype=torch.bool, device=device)
        a_z, a_fb, a_m = tgt_aux_z, tgt_aux_fb, tgt_aux_mask
        if a_z is None and rag_bank is not None and model.config.use_cross_assay_rag:
            af_np, afb_np, am_np = rag_bank.retrieve_by_feedback(all_feats[ctx_idx].cpu().numpy(), fb_np, top_r=2, max_tokens=12)
            if bool(np.any(am_np)):
                a_z = model.encode_molecules(torch.from_numpy(af_np).to(device)).unsqueeze(0)
                a_fb = torch.from_numpy(afb_np).unsqueeze(0).to(device)
                a_m = torch.from_numpy(am_np).unsqueeze(0).to(device)
        state = model.infer_query_state(
            ctx_z, fb, ctx_mask, t_feat, has_t, is_c, ctx_feats=ctx_f, batch_size=1,
            aux_z=a_z, aux_fb=a_fb, aux_mask=a_m,
        )
        scores = model.score_embeddings(state, all_z[qry_idx].unsqueeze(0), cand_feats=all_feats[qry_idx].unsqueeze(0))["mean"][0].cpu().numpy()
        y_q = values[qry_idx]

        if is_cont:
            if np.std(y_q) > 1e-4 and np.std(scores) > 1e-6:
                rho = float(spearmanr(scores, y_q).statistic)
                if math.isfinite(rho):
                    cont_spearmans.append(rho)
        else:
            if len(np.unique(y_q > 0.5)) == 2:
                bin_aurocs.append(float(roc_auc_score(y_q > 0.5, scores)))

        # 2. Mini closed-loop discovery evaluation (start from 4 random molecules, run R rounds)
        thr = float(assay["active_threshold"])
        is_active = (values >= thr) & (~assay["censored"]) if is_cont else (values > 0.5)
        if is_active.sum() >= 3 and n >= 4 + closed_loop_rounds:
            obs = list(rng.choice(n, size=4, replace=False))
            obs_set = set(obs)
            hits = 0
            for _ in range(closed_loop_rounds):
                obs_arr = np.array(obs, dtype=np.int64)
                fb_t_np = encode_feedback_array(values[obs_arr], is_cont, drop_anchor=False)
                fb_t = torch.from_numpy(fb_t_np).unsqueeze(0).to(device)
                cl_az, cl_afb, cl_am = tgt_aux_z, tgt_aux_fb, tgt_aux_mask
                if cl_az is None and rag_bank is not None and model.config.use_cross_assay_rag:
                    af_np, afb_np, am_np = rag_bank.retrieve_by_feedback(all_feats[obs_arr].cpu().numpy(), fb_t_np, top_r=2, max_tokens=12)
                    if bool(np.any(am_np)):
                        cl_az = model.encode_molecules(torch.from_numpy(af_np).to(device)).unsqueeze(0)
                        cl_afb = torch.from_numpy(afb_np).unsqueeze(0).to(device)
                        cl_am = torch.from_numpy(am_np).unsqueeze(0).to(device)
                st = model.infer_query_state(
                    all_z[obs_arr].unsqueeze(0),
                    fb_t,
                    torch.ones((1, len(obs)), dtype=torch.bool, device=device),
                    t_feat,
                    has_t,
                    is_c,
                    ctx_feats=all_feats[obs_arr].unsqueeze(0),
                    batch_size=1,
                    aux_z=cl_az,
                    aux_fb=cl_afb,
                    aux_mask=cl_am,
                )
                out = model.score_embeddings(st, all_z.unsqueeze(0), cand_feats=all_feats.unsqueeze(0))
                ucb = (out["mean"][0] + 0.5 * out["std"][0]).cpu().numpy()
                for seen in obs_set:
                    ucb[seen] = -1e9
                pick = int(np.argmax(ucb))
                obs.append(pick)
                obs_set.add(pick)
                if bool(is_active[pick]):
                    hits += 1
            cl_hit_rates.append(hits / closed_loop_rounds)

    mean_rho = float(np.mean(cont_spearmans)) if cont_spearmans else 0.0
    mean_auc = float(np.mean(bin_aurocs)) if bin_aurocs else 0.5
    mean_cl_hr = float(np.mean(cl_hit_rates)) if cl_hit_rates else 0.0
    # Composite validation selection score balancing prediction and closed-loop discovery
    val_score = 0.40 * mean_rho + 0.30 * mean_auc + 0.30 * mean_cl_hr
    return {
        "val_cont_spearman": mean_rho,
        "val_bin_auroc": mean_auc,
        "val_closed_loop_hit_rate": mean_cl_hr,
        "val_score": val_score,
        "val_n_cont": len(cont_spearmans),
        "val_n_bin": len(bin_aurocs),
        "val_n_cl": len(cl_hit_rates),
    }


def save_checkpoint(path: Path, model: MolLoop, optimizer: torch.optim.Optimizer, step: int, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metadata": model.metadata(),
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[MolLoop, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = MolLoopConfig(**ckpt["metadata"]["config"])
    model = MolLoop(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def train_stage1(args: argparse.Namespace) -> None:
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
    cfg = MolLoopConfig(
        mol_in_dim=corpus.mol_feat_dim,
        target_in_dim=corpus.target_feat_dim,
        chem_fp_dim=corpus.chem_fp_dim,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        n_ensemble=args.n_ensemble,
        n_prototypes=args.n_prototypes,
        use_delta_sar_attn=args.use_delta_sar,
        use_asym_neg_kernel=args.use_asym_neg,
        aux_mol_dim=corpus.aux_mol_dim if args.use_multiview else 0,
        aux_kernel_gamma=args.aux_kernel_gamma if args.use_multiview else 0.0,
        modality_dropout=args.modality_dropout if args.use_multiview else 0.0,
        use_v5_policy_feats=args.use_v5_policy_feats,
        target_3d_dim=args.target_3d_dim,
        target_3d_dropout=args.target_3d_dropout,
        use_decoupled_3d=args.use_decoupled_3d,
        use_surprise_gate=args.use_surprise_gate,
        use_pre_exp_surprise=args.use_pre_exp_surprise,
        use_gated_fail_query=args.use_gated_fail_query,
        use_adaptive_delta_sar=args.use_adaptive_delta_sar,
        use_decoupled_xt_head=args.use_decoupled_xt_head,
        use_domain_kernel=args.use_domain_kernel,
        use_mmp_delta_sar=args.use_mmp_delta_sar,
        use_cross_assay_rag=args.use_cross_assay_rag,
    )
    model = MolLoop(cfg).to(device)
    ema_model = copy.deepcopy(model).eval() if args.ema_decay > 0.0 else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Stage1] Device={device}, Parameters={n_params:,}, Config={cfg}", flush=True)

    excl_mols, excl_tgts = (set(), set())
    if args.exclude_litpcba:
        excl_mols, excl_tgts = compute_litpcba_exclusions(
            args.data, args.exclude_litpcba, extra_dir=args.extra_data or None
        )

    dataset = AssayEpisodeDataset(
        corpus,
        split="train",
        episodes_per_epoch=max(args.steps * args.batch_size, 4096),
        max_ctx=args.max_ctx,
        n_cand=args.n_cand,
        p_zero_shot=args.p_zero_shot,
        p_drop_target=args.p_drop_target,
        exclude_mol_ids=excl_mols,
        exclude_target_idxs=excl_tgts,
        max_train_year=args.max_train_year,
        n_bg_decoys=args.n_bg_decoys,
        p_binarize_cont=args.p_binarize_cont,
        exclude_hist_neg_from_cand=args.exclude_hist_neg_from_cand,
        max_train_assays=args.max_train_assays,
        max_aux=args.max_aux,
        p_aux_dropout=args.p_aux_dropout,
        seed=args.seed,
    )
    rag_bank = None
    if args.use_cross_assay_rag:
        rag_bank = CrossAssayKnowledgeBank(
            corpus,
            dataset.indices,
            exclude_mol_ids=excl_mols,
            max_train_year=args.max_train_year,
            target_3d_dim=args.target_3d_dim,
            precompute_train_nbrs=True,
            seed=args.seed,
        )
        dataset.rag_bank = rag_bank
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(1, min(args.warmup_steps, args.steps // 5))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = (device.type == "cuda") and args.bf16

    log_path = out_dir / "train_log.jsonl"
    best_val = -1e9
    t0 = time.time()
    running = {"loss": 0.0, "loss_bin": 0.0, "loss_cont": 0.0, "n": 0}

    model.train()
    step = 0
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            step += 1
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(
                    cand_feats=batch["cand_feats"],
                    ctx_feats=batch["ctx_feats"],
                    ctx_fb=batch["ctx_fb"],
                    ctx_mask=batch["ctx_mask"],
                    target_feats=batch["target_feats"],
                    has_target=batch["has_target"],
                    assay_is_cont=batch["assay_is_cont"],
                    aux_feats=batch.get("aux_feats"),
                    aux_fb=batch.get("aux_fb"),
                    aux_mask=batch.get("aux_mask"),
                )
                # Compute t=0 target state ONCE for Cross-Target DrugCLIP InfoNCE, Intra-Assay t=0 Ranking, & Context-Delta Loss!
                t0_scores_ens = None
                q_t0 = None
                zf_mask = batch.get("ctx_has_no_pos")
                need_xt = args.cross_target_weight > 0.0 and bool(batch["has_target"].any().item())
                need_t0_intra = args.t0_intra_weight > 0.0 and bool(batch["has_target"].any().item())
                need_delta = args.context_delta_weight > 0.0 and zf_mask is not None and bool(zf_mask.any().item())
                t0_aux_z = None
                if (
                    args.use_cross_assay_rag
                    and batch.get("aux_feats") is not None
                    and batch.get("aux_mask") is not None
                    and bool(batch["aux_mask"].any().item())
                    and (need_xt or need_t0_intra or need_delta)
                ):
                    t0_aux_z = model.encode_molecules(batch["aux_feats"])
                if need_xt or need_t0_intra:
                    st_t0 = model.infer_query_state(
                        None, None, None,
                        target_feats=batch["target_feats"],
                        has_target=batch["has_target"],
                        assay_is_cont=batch["assay_is_cont"],
                        batch_size=batch["cand_feats"].size(0),
                        aux_z=t0_aux_z,
                        aux_fb=batch.get("aux_fb") if t0_aux_z is not None else None,
                        aux_mask=batch.get("aux_mask") if t0_aux_z is not None else None,
                    )
                    q_t0 = model.get_xt_query(st_t0)
                    if need_t0_intra:
                        # Keep gradients attached so st_t0 learns BOTH intra-assay potency & inter-target DrugCLIP!
                        # (Note: Context-Delta Loss inside unified_stage1_loss explicitly detaches t0_scores_ens.)
                        t0_scores_ens = model.score_embeddings(st_t0, out["cand_z"])["scores_ens"]
                    elif need_delta:
                        with torch.no_grad():
                            st_t0_det = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in st_t0.items()}
                            t0_scores_ens = model.score_embeddings(st_t0_det, out["cand_z"].detach())["scores_ens"]
                elif need_delta:
                    with torch.no_grad():
                        st_t0 = model.infer_query_state(
                            None, None, None,
                            target_feats=batch["target_feats"],
                            has_target=batch["has_target"],
                            assay_is_cont=batch["assay_is_cont"],
                            batch_size=batch["cand_feats"].size(0),
                            aux_z=t0_aux_z.detach() if t0_aux_z is not None else None,
                            aux_fb=batch.get("aux_fb") if t0_aux_z is not None else None,
                            aux_mask=batch.get("aux_mask") if t0_aux_z is not None else None,
                        )
                        t0_scores_ens = model.score_embeddings(st_t0, out["cand_z"].detach())["scores_ens"]

                # Optional Cross-Library Background Decoy scoring + v7 In-Batch Hard Stage-A Mimic Mining!
                bg_scores_ens, bg_prior_ens = None, None
                iso_z = out["cand_z"]
                if args.bg_decoy_weight > 0.0 and ("bg_feats" in batch or args.n_hard_bg_decoys > 0):
                    bg_feats_parts = []
                    bg_z_parts = []
                    if "bg_feats" in batch:
                        bg_f_rand = batch["bg_feats"]
                        bg_z_rand = model.encode_molecules(bg_f_rand)
                        bg_feats_parts.append(bg_f_rand)
                        bg_z_parts.append(bg_z_rand)
                        iso_z = torch.cat([out["cand_z"], bg_z_rand], dim=1)
                    if args.n_hard_bg_decoys > 0 and batch["cand_feats"].size(0) >= 4:
                        # Mine top-M highest Stage-A similarity non-target molecules from OTHER episodes in batch!
                        # Directly trains Stage B GP reranker to reject hard Stage-A structural false positives!
                        with torch.no_grad():
                            bsz_b, n_c_b, d_m_b = out["cand_z"].shape
                            flat_z = out["cand_z"].detach().reshape(bsz_b * n_c_b, d_m_b)
                            flat_f = batch["cand_feats"].reshape(bsz_b * n_c_b, -1)
                            flat_mask = batch["cand_mask"].reshape(bsz_b * n_c_b).bool()
                            ep_ids = torch.arange(bsz_b, device=device).unsqueeze(1).expand(bsz_b, n_c_b).reshape(-1)
                            tids_ep = batch["target_idx"]  # [B]
                            flat_tids = tids_ep.unsqueeze(1).expand(bsz_b, n_c_b).reshape(-1)
                            q_mine, _ = model.get_mips_query(out["state"])
                            q_mine = torch.nn.functional.normalize(q_mine.detach(), dim=-1, eps=1e-6)
                            sim_mat = torch.matmul(q_mine.float(), flat_z.float().T)  # [B, B*N]
                            same_ep = ep_ids.unsqueeze(0) == torch.arange(bsz_b, device=device).unsqueeze(1)
                            same_tgt = (tids_ep.unsqueeze(1) >= 0) & (tids_ep.unsqueeze(1) == flat_tids.unsqueeze(0))
                            invalid = same_ep | same_tgt | (~flat_mask.unsqueeze(0))
                            sim_mat = sim_mat.masked_fill(invalid, -1e4)
                            k_hard = min(args.n_hard_bg_decoys, int((~invalid[0]).sum().item()))
                            if k_hard > 0:
                                hard_idx = torch.topk(sim_mat, k=k_hard, dim=1).indices  # [B, k_hard]
                                bg_f_hard = flat_f[hard_idx]  # [B, k_hard, F]
                                bg_z_hard = out["cand_z"].reshape(bsz_b * n_c_b, d_m_b)[hard_idx]
                                bg_feats_parts.append(bg_f_hard)
                                bg_z_parts.append(bg_z_hard)
                    if bg_feats_parts:
                        bg_f_all = torch.cat(bg_feats_parts, dim=1) if len(bg_feats_parts) > 1 else bg_feats_parts[0]
                        bg_z_all = torch.cat(bg_z_parts, dim=1) if len(bg_z_parts) > 1 else bg_z_parts[0]
                        bg_out = model.score_embeddings(out["state"], bg_z_all, cand_feats=bg_f_all)
                        bg_scores_ens = bg_out["scores_ens"]
                        bg_prior_ens = bg_out["prior_ens"]

                losses = unified_stage1_loss(
                    scores_ens=out["scores_ens"],
                    labels=batch["cand_labels"],
                    cand_mask=batch["cand_mask"],
                    assay_is_cont=batch["assay_is_cont"],
                    hard_neg_weight=batch["hard_neg_weight"],
                    prior_ens=out["prior_ens"],
                    ortho_loss=model.prototype_diversity_loss(out["state"]),
                    t0_scores_ens=t0_scores_ens,
                    ctx_has_no_pos=zf_mask,
                    context_delta_weight=args.context_delta_weight,
                    bg_scores_ens=bg_scores_ens,
                    bg_prior_ens=bg_prior_ens,
                    bg_decoy_weight=args.bg_decoy_weight,
                    cand_z=out["cand_z"],
                    iso_z=iso_z,
                    iso_weight=args.iso_weight,
                    q_t0=q_t0,
                    has_target=batch["has_target"],
                    target_ids=batch.get("target_idx"),
                    cross_target_weight=args.cross_target_weight,
                    t0_intra_weight=args.t0_intra_weight,
                )
                loss = losses["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if ema_model is not None:
                d_ema = 0.0 if step <= min(100, warmup) else args.ema_decay
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.data.mul_(d_ema).add_(p_cur.data, alpha=1.0 - d_ema)
                    for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                        b_ema.data.copy_(b_cur.data)

            running["loss"] += float(loss.item())
            running["loss_bin"] += float(losses["loss_bin"].item())
            running["loss_cont"] += float(losses["loss_cont"].item())
            running["n"] += 1

            if step % args.log_every == 0 or step == args.steps:
                avg_loss = running["loss"] / max(running["n"], 1)
                avg_bin = running["loss_bin"] / max(running["n"], 1)
                avg_cont = running["loss_cont"] / max(running["n"], 1)
                elapsed = time.time() - t0
                rec = {
                    "step": step,
                    "loss": round(avg_loss, 5),
                    "loss_bin": round(avg_bin, 5),
                    "loss_cont": round(avg_cont, 5),
                    "lr": scheduler.get_last_lr()[0],
                    "elapsed_s": round(elapsed, 1),
                }
                print(
                    f"[Stage1] step {step:5d}/{args.steps} | loss={avg_loss:.4f} (bin={avg_bin:.4f}, cont={avg_cont:.4f}) "
                    f"| lr={rec['lr']:.2e} | {elapsed:.1f}s",
                    flush=True,
                )
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                running = {"loss": 0.0, "loss_bin": 0.0, "loss_cont": 0.0, "n": 0}

            if step % args.eval_every == 0 or step == args.steps:
                eval_mod = ema_model if ema_model is not None else model
                val_metrics = evaluate_validation(
                    eval_mod,
                    corpus,
                    device,
                    max_assays=args.val_assays,
                    max_record_year=args.max_train_year,
                    rag_bank=rag_bank,
                    seed=args.seed + 7,
                )
                print(
                    f"  [Valid @ step {step}] cont_rho={val_metrics['val_cont_spearman']:.4f} | "
                    f"bin_auroc={val_metrics['val_bin_auroc']:.4f} | cl_hit_rate={val_metrics['val_closed_loop_hit_rate']:.4f} | "
                    f"score={val_metrics['val_score']:.4f}",
                    flush=True,
                )
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps({"step": step, **val_metrics}) + "\n")
                if val_metrics["val_score"] > best_val:
                    best_val = val_metrics["val_score"]
                    save_checkpoint(out_dir / "best.pt", eval_mod, optimizer, step, val_metrics)
                save_checkpoint(out_dir / "last.pt", eval_mod, optimizer, step, val_metrics)
                model.train()

    print(f"[Stage1] Finished. Best validation score={best_val:.4f}. Saved to {out_dir / 'best.pt'}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 unified in-context pretraining for MolLoop")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--mol-emb", type=str, default="", help="Optional external molecule embeddings .npy [N_mols, D]")
    p.add_argument("--target-emb", type=str, default="", help="Optional external target embeddings .npy [N_targets, D]")
    p.add_argument("--mol-fusion", type=str, default="concat", choices=["concat", "replace"])
    p.add_argument("--target-fusion", type=str, default="replace", choices=["replace", "concat"])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=3e-2)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--n-ensemble", type=int, default=4)
    p.add_argument("--n-prototypes", type=int, default=1)
    p.add_argument("--use-delta-sar", action="store_true", help="Enable Stage-B Pairwise Delta-SAR Cross-Attention (MolLoop v4/v5)")
    p.add_argument("--use-asym-neg", action="store_true", help="Enable Asymmetric Positive/Negative Kernel Bandwidth (MolLoop v4/v5)")
    p.add_argument("--use-multiview", action="store_true", help="Enable Modality-Balanced Bottleneck + 4-View PSD GP Kernel (MolLoop v5)")
    p.add_argument("--aux-kernel-gamma", type=float, default=0.0, help="Spherical Gaussian bandwidth for aux kernel (e.g. 3.0; 0=legacy cosine)")
    p.add_argument("--modality-dropout", type=float, default=0.15, help="Per-molecule modality dropout for MultiViewMoleculeEncoder")
    p.add_argument("--use-v5-policy-feats", action="store_true", help="Enable 15-d EIG + DeltaSAR features in Stage 2 policy head")
    p.add_argument("--target-3d-dim", type=int, default=0, help="Trailing 3D pocket embedding dim in target_feats (e.g. 128)")
    p.add_argument("--target-3d-dropout", type=float, default=0.35, help="3D pocket modality dropout during Stage 1 training")
    p.add_argument("--use-decoupled-3d", action="store_true", help="Zero-interference domain-decoupled 3D residual pocket branch (unifies Full + No3D into ONE model!)")
    p.add_argument("--use-surprise-gate", action="store_true", help="Enable Surprise-Gated Binary Failure Falsification Residual (v6/v7/v8)")
    p.add_argument("--use-pre-exp-surprise", action="store_true", help="Enable TRUE Pre-Experiment Surprise for Binary Failure Falsification (v7/v8)")
    p.add_argument("--use-gated-fail-query", action="store_true", help="Enable v8 Surprise-Gated Residual Query Update + Unified Schur-PSD Failure Kernel")
    p.add_argument("--use-adaptive-delta-sar", action="store_true", help="Enable v8 Local-Neighbor-Density-Adaptive DeltaSAR Gate")
    p.add_argument("--use-decoupled-xt-head", action="store_true", help="Enable Decoupled Cross-Target t=0 Projection Head (v6/v7)")
    p.add_argument("--use-domain-kernel", action="store_true", help="Enable Domain-Adaptive Continuous vs Binary 4-View Kernel Mixing (v6/v7)")
    p.add_argument("--use-mmp-delta-sar", action="store_true", help="Enable v10 Directed Substructure-Delta MMP-DeltaSAR R-Group Head")
    p.add_argument("--use-cross-assay-rag", action="store_true", help="Enable v10 Zero-Leakage Cross-Assay RAG-ICL")
    p.add_argument("--max-train-assays", type=int, default=0, help="Optional stratified cap on training assays for Assay Scaling Law (0 = all)")
    p.add_argument("--max-aux", type=int, default=16, help="Max retrieved cross-assay auxiliary tokens per episode")
    p.add_argument("--p-aux-dropout", type=float, default=0.25, help="Dropout probability for cross-assay RAG tokens during training")
    p.add_argument("--p-binarize-cont", type=float, default=0.0, help="Fraction of target-bearing BindingDB episodes binarized at fixed pAct>=6.5 for target+3D binary supervision (v7)")
    p.add_argument("--exclude-hist-neg-from-cand", action="store_true", help="Strictly exclude observed historical negatives from binary candidates (kills Context-Delta shortcut, v7)")
    p.add_argument("--n-hard-bg-decoys", type=int, default=0, help="In-batch Stage-A hard-mimic background decoys per episode for Stage-B rerank alignment (v7)")
    p.add_argument("--max-train-year", type=int, default=0, help="Strict temporal cutoff for prospective evaluation (e.g. 2020)")
    p.add_argument("--extra-data", type=str, default="", help="Optional train-only extra bioassay pack (e.g. artifacts/bioassay-v2-extra)")
    p.add_argument("--context-delta-weight", type=float, default=0.0, help="Weight for 0-positive failure Context-Delta Margin Loss")
    p.add_argument("--n-bg-decoys", type=int, default=0, help="Cross-library random background decoys per episode (e.g. 24)")
    p.add_argument("--bg-decoy-weight", type=float, default=0.0, help="Weight for Cross-Library Background Decoy InfoNCE")
    p.add_argument("--iso-weight", type=float, default=0.0, help="Weight for Hyperspherical Isotropy regularizer")
    p.add_argument("--cross-target-weight", type=float, default=0.0, help="Weight for In-Batch Sequence-DrugCLIP Cross-Target InfoNCE")
    p.add_argument("--t0-intra-weight", type=float, default=0.0, help="Weight for Within-Assay t=0 Potency/Ranking Loss on st_t0")
    p.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA decay (e.g. 0.995)")
    p.add_argument("--exclude-litpcba", type=str, default="", help="Optional LIT-PCBA dir to exclude overlapping mols & homologous targets")
    p.add_argument("--max-ctx", type=int, default=64)
    p.add_argument("--n-cand", type=int, default=64)
    p.add_argument("--p-zero-shot", type=float, default=0.15)
    p.add_argument("--p-drop-target", type=float, default=0.25)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--val-assays", type=int, default=80)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train_stage1(parse_args())
