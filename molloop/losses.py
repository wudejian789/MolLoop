from __future__ import annotations

import torch
import torch.nn.functional as F


def binary_assay_loss(
    scores_ens: torch.Tensor,
    labels: torch.Tensor,
    cand_mask: torch.Tensor,
    hard_neg_weight: torch.Tensor | None = None,
    tau: float = 0.25,
    bce_weight: float = 0.5,
) -> torch.Tensor:
    """Unified contrastive + calibrated BCE loss for binary (0/1) assays and t=0 screening.

    Args:
        scores_ens: [B, E, N] per-ensemble-member scores
        labels: [B, N] binary labels in {0.0, 1.0}
        cand_mask: [B, N] bool mask for valid candidates
        hard_neg_weight: [B, N] optional weight >= 1.0 emphasizing historical/hard negatives
    """
    bsz, n_ens, n_cand = scores_ens.shape
    mean_scores = scores_ens.mean(dim=1)
    total_loss = scores_ens.new_tensor(0.0)
    valid_batches = 0

    for b in range(bsz):
        valid = cand_mask[b].bool()
        if valid.sum() < 2:
            continue
        y = labels[b][valid]
        pos_idx = y > 0.5
        neg_idx = ~pos_idx
        if pos_idx.sum() == 0 or neg_idx.sum() == 0:
            continue
        valid_batches += 1

        # 1. Calibrated balanced BCE on every ensemble member (encourages accurate probs & diversity)
        s_e = scores_ens[b][:, valid]  # [E, N_v]
        pos_w = (neg_idx.sum().float() / pos_idx.sum().float()).clamp(1.0, 10.0)
        bce = F.binary_cross_entropy_with_logits(
            s_e,
            y.unsqueeze(0).expand(n_ens, -1),
            pos_weight=pos_w,
        )

        # 2. Hard-negative-weighted InfoNCE / multi-positive contrastive loss (subsumes DrugCLIP at t=0!)
        s_mean = mean_scores[b][valid] / tau
        pos_scores = s_mean[pos_idx]
        neg_scores = s_mean[neg_idx]
        if hard_neg_weight is not None:
            w_neg = hard_neg_weight[b][valid][neg_idx].clamp(min=1.0)
            neg_lse = torch.logsumexp(neg_scores + torch.log(w_neg), dim=0)
        else:
            neg_lse = torch.logsumexp(neg_scores, dim=0)
        # For each positive, push it cleanly above all negatives (including hard historical negatives)
        denom = torch.logaddexp(pos_scores, neg_lse.expand_as(pos_scores))
        infonce = -(pos_scores - denom).mean()

        total_loss = total_loss + infonce + bce_weight * bce

    if valid_batches == 0:
        return scores_ens.sum() * 0.0
    return total_loss / valid_batches


def continuous_assay_loss(
    scores_ens: torch.Tensor,
    targets: torch.Tensor,
    cand_mask: torch.Tensor,
    tau: float = 0.5,
    nll_weight: float = 0.35,
    margin_min_gap: float = 0.15,
) -> torch.Tensor:
    """Scale-invariant pairwise ranking + calibrated ensemble GaussianNLL for continuous assays.

    Args:
        scores_ens: [B, E, N] per-ensemble-member scores
        targets: [B, N] standardized continuous targets (within-assay z-score or pActivity)
        cand_mask: [B, N] bool mask for valid candidates
    """
    bsz, n_ens, _ = scores_ens.shape
    total_loss = scores_ens.new_tensor(0.0)
    valid_batches = 0

    for b in range(bsz):
        valid = cand_mask[b].bool()
        if valid.sum() < 2:
            continue
        y = targets[b][valid]
        y_std = y.std(unbiased=False)
        if y_std < 1e-4:
            continue
        valid_batches += 1

        # Normalize target within episode so pairwise + NLL are 100% unit/scale invariant
        y_norm = (y - y.mean()) / (y_std + 1e-5)
        s_e = scores_ens[b][:, valid]  # [E, N_v]
        mu = s_e.mean(dim=0)
        var = s_e.var(dim=0, unbiased=False) + 0.05

        # 1. Weighted pairwise logistic ranking loss (directly sharpens activity cliffs!)
        dy = y_norm.unsqueeze(1) - y_norm.unsqueeze(0)  # [N_v, N_v]
        pair_mask = dy > margin_min_gap
        if pair_mask.any():
            ds = (mu.unsqueeze(1) - mu.unsqueeze(0)) / tau
            # Weight larger true potency gaps more heavily (activity cliffs get high gradient)
            weights = dy[pair_mask].clamp(max=3.0)
            rank_loss = (F.softplus(-ds[pair_mask]) * weights).sum() / weights.sum()
        else:
            rank_loss = mu.sum() * 0.0

        # 2. Ensemble Gaussian NLL + per-member smooth L1 (episode-centered so asymmetric failure baselines stay free!)
        mu_shift = mu.mean()
        mu_c = mu - mu_shift
        s_e_c = s_e - mu_shift
        nll = 0.5 * (torch.log(var) + (y_norm - mu_c).pow(2) / var).mean()
        member_mse = F.smooth_l1_loss(s_e_c, y_norm.unsqueeze(0).expand(n_ens, -1))

        total_loss = total_loss + rank_loss + nll_weight * (nll + 0.5 * member_mse)

    if valid_batches == 0:
        return scores_ens.sum() * 0.0
    return total_loss / valid_batches


def hyperspherical_isotropy_loss(z: torch.Tensor, max_samples: int = 512) -> torch.Tensor:
    """Zero-parameter isotropy regularizer preventing anisotropic cone collapse on S^{d-1}.

    Penalizes excess pairwise squared cosine correlation E_{i!=j}[(z_i . z_j)^2] above the
    ideal isotropic floor 1/D, making embeddings naturally whitened for billion-scale ANN!
    """
    flat = z.reshape(-1, z.size(-1)).float()
    n = flat.size(0)
    if n < 8:
        return flat.sum() * 0.0
    if n > max_samples:
        step = max(1, n // max_samples)
        flat = flat[::step][:max_samples]
        n = flat.size(0)
    d = float(flat.size(-1))
    gram = torch.matmul(flat, flat.T)  # [M, M]
    eye = torch.eye(n, device=flat.device, dtype=flat.dtype)
    off_diag_sq = ((gram * (1.0 - eye)).pow(2).sum()) / max(float(n * (n - 1)), 1.0)
    return F.relu(off_diag_sq - (1.0 / d))


def cross_target_infonce_loss(
    q_t0: torch.Tensor,
    cand_z: torch.Tensor,
    labels: torch.Tensor,
    cand_mask: torch.Tensor,
    has_target: torch.Tensor,
    assay_is_cont: torch.Tensor,
    target_ids: torch.Tensor | None = None,
    tau: float = 0.15,
) -> torch.Tensor:
    """Zero-parameter in-batch Sequence-DrugCLIP InfoNCE aligning target prior q_{t=0}(P)
    to target P's true actives against actives of OTHER protein targets in the batch!"""
    bsz = q_t0.size(0)
    q_list, z_list, tid_list = [], [], []
    for b in range(bsz):
        if not bool(has_target[b].item()):
            continue
        valid = cand_mask[b].bool()
        if valid.sum() < 4:
            continue
        y = labels[b][valid]
        z_v = cand_z[b][valid].float()
        if bool(assay_is_cont[b].item()):
            thr = torch.quantile(y.float(), 0.75)
            pos = y >= max(float(thr.item()), 6.5)
            if pos.sum() == 0:
                pos = y >= thr
        else:
            pos = y > 0.5
        if pos.sum() == 0:
            continue
        q_list.append(F.normalize(q_t0[b].float(), dim=-1, eps=1e-6))
        z_list.append(F.normalize(z_v[pos].mean(dim=0), dim=-1, eps=1e-6))
        tid_list.append(int(target_ids[b].item()) if target_ids is not None else b)

    if len(q_list) < 4:
        return q_t0.sum() * 0.0
    Q = torch.stack(q_list, dim=0)  # [M, D]
    Z = torch.stack(z_list, dim=0)  # [M, D]
    logits = torch.matmul(Q, Z.T) / tau  # [M, M]
    m = Q.size(0)
    tids = torch.tensor(tid_list, device=q_t0.device, dtype=torch.long)
    # Mask out off-diagonal entries that happen to share the exact same target_idx in the batch
    same_tgt = (tids.unsqueeze(1) == tids.unsqueeze(0)) & (~torch.eye(m, device=q_t0.device, dtype=torch.bool))
    logits_masked = logits.masked_fill(same_tgt, -1e4)
    targets = torch.arange(m, device=q_t0.device)
    return 0.5 * (F.cross_entropy(logits_masked, targets) + F.cross_entropy(logits_masked.T, targets))


def bg_decoy_contrastive_loss(
    scores_cand: torch.Tensor,
    scores_bg: torch.Tensor,
    labels: torch.Tensor,
    cand_mask: torch.Tensor,
    assay_is_cont: torch.Tensor,
    tau: float = 0.5,
) -> torch.Tensor:
    """Zero-parameter Cross-Library Background Decoy InfoNCE: pushes true assay actives strictly
    above random out-of-assay library molecules so billion-scale Stage-A & Stage-B resist false positives!"""
    mu_c = scores_cand.mean(dim=1).float()  # [B, N]
    mu_bg = scores_bg.mean(dim=1).float()   # [B, N_bg]
    bsz = mu_c.size(0)
    terms = []
    for b in range(bsz):
        valid = cand_mask[b].bool()
        if valid.sum() < 4:
            continue
        y = labels[b][valid]
        s_c = mu_c[b][valid]
        if bool(assay_is_cont[b].item()):
            q75 = float(torch.quantile(y.float(), 0.75).item())
            pos = y >= max(q75, 6.5)
            if pos.sum() == 0:
                pos = y >= q75
        else:
            pos = y > 0.5
        if pos.sum() == 0:
            continue
        pos_s = s_c[pos] / tau
        bg_lse = torch.logsumexp(mu_bg[b] / tau, dim=0)
        denom = torch.logaddexp(pos_s, bg_lse.expand_as(pos_s))
        terms.append(-(pos_s - denom).mean())
    if not terms:
        return scores_cand.sum() * 0.0
    return torch.stack(terms).mean()


def unified_stage1_loss(
    scores_ens: torch.Tensor,
    labels: torch.Tensor,
    cand_mask: torch.Tensor,
    assay_is_cont: torch.Tensor,
    hard_neg_weight: torch.Tensor | None = None,
    prior_ens: torch.Tensor | None = None,
    ortho_loss: torch.Tensor | None = None,
    t0_scores_ens: torch.Tensor | None = None,
    ctx_has_no_pos: torch.Tensor | None = None,
    context_delta_weight: float = 0.0,
    bg_scores_ens: torch.Tensor | None = None,
    bg_prior_ens: torch.Tensor | None = None,
    bg_decoy_weight: float = 0.0,
    cand_z: torch.Tensor | None = None,
    iso_z: torch.Tensor | None = None,
    iso_weight: float = 0.0,
    q_t0: torch.Tensor | None = None,
    has_target: torch.Tensor | None = None,
    target_ids: torch.Tensor | None = None,
    cross_target_weight: float = 0.0,
    t0_intra_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute unified Stage 1 loss across a mixed batch of binary and continuous assays.

    Supervises BOTH the final dual-scale posterior (scores_ens) AND the global prior branch
    (prior_ens, auxiliary weight 0.25), plus optional Context-Delta Margin Loss ensuring pure
    0-positive experimental failures STRICTLY improve ranking over ignoring them (Static t=0).
    """
    is_cont = assay_is_cont.bool()
    is_bin = ~is_cont

    loss_bin = scores_ens.new_tensor(0.0)
    loss_cont = scores_ens.new_tensor(0.0)
    loss_prior = scores_ens.new_tensor(0.0)
    loss_delta = scores_ens.new_tensor(0.0)
    n_bin = int(is_bin.sum().item())
    n_cont = int(is_cont.sum().item())

    if n_bin > 0:
        hnw = hard_neg_weight[is_bin] if hard_neg_weight is not None else None
        loss_bin = binary_assay_loss(scores_ens[is_bin], labels[is_bin], cand_mask[is_bin], hard_neg_weight=hnw)
        if prior_ens is not None:
            loss_prior = loss_prior + (n_bin / max(n_bin + n_cont, 1)) * binary_assay_loss(
                prior_ens[is_bin], labels[is_bin], cand_mask[is_bin], hard_neg_weight=hnw
            )
    if n_cont > 0:
        loss_cont = continuous_assay_loss(scores_ens[is_cont], labels[is_cont], cand_mask[is_cont])
        if prior_ens is not None:
            loss_prior = loss_prior + (n_cont / max(n_bin + n_cont, 1)) * continuous_assay_loss(
                prior_ens[is_cont], labels[is_cont], cand_mask[is_cont]
            )

    # Explicit Context-Delta Margin Loss on pure 0-positive failure episodes (forces s_t > Static t=0!)
    if context_delta_weight > 0.0 and t0_scores_ens is not None and ctx_has_no_pos is not None:
        zf = ctx_has_no_pos.bool()
        if zf.any():
            zf_idx = torch.where(zf)[0]
            delta_terms = []
            for bi in zf_idx.tolist():
                sl = slice(bi, bi + 1)
                if bool(is_cont[bi].item()):
                    l_st = continuous_assay_loss(scores_ens[sl], labels[sl], cand_mask[sl])
                    l_t0 = continuous_assay_loss(t0_scores_ens[sl].detach(), labels[sl], cand_mask[sl])
                else:
                    hnw_i = hard_neg_weight[sl] if hard_neg_weight is not None else None
                    l_st = binary_assay_loss(scores_ens[sl], labels[sl], cand_mask[sl], hard_neg_weight=hnw_i)
                    l_t0 = binary_assay_loss(t0_scores_ens[sl].detach(), labels[sl], cand_mask[sl], hard_neg_weight=hnw_i)
                delta_terms.append(F.relu(l_st - l_t0 + 0.05))
            if delta_terms:
                loss_delta = torch.stack(delta_terms).mean()

    total_n = max(n_bin + n_cont, 1)
    main_loss = (n_bin * loss_bin + n_cont * loss_cont) / total_n
    total = main_loss + 0.25 * loss_prior + context_delta_weight * loss_delta

    loss_bg = scores_ens.new_tensor(0.0)
    if bg_decoy_weight > 0.0 and bg_scores_ens is not None:
        loss_bg = bg_decoy_contrastive_loss(scores_ens, bg_scores_ens, labels, cand_mask, assay_is_cont)
        if bg_prior_ens is not None and prior_ens is not None:
            loss_bg = 0.65 * loss_bg + 0.35 * bg_decoy_contrastive_loss(prior_ens, bg_prior_ens, labels, cand_mask, assay_is_cont)
        total = total + bg_decoy_weight * loss_bg

    loss_iso = scores_ens.new_tensor(0.0)
    z_for_iso = iso_z if iso_z is not None else cand_z
    if iso_weight > 0.0 and z_for_iso is not None:
        loss_iso = hyperspherical_isotropy_loss(z_for_iso)
        total = total + iso_weight * loss_iso

    loss_xt = scores_ens.new_tensor(0.0)
    if cross_target_weight > 0.0 and q_t0 is not None and cand_z is not None and has_target is not None:
        loss_xt = cross_target_infonce_loss(q_t0, cand_z, labels, cand_mask, has_target, assay_is_cont, target_ids=target_ids)
        total = total + cross_target_weight * loss_xt

    # Balance inter-target DrugCLIP contrast with within-assay t=0 potency/ranking supervision on st_t0!
    loss_t0_intra = scores_ens.new_tensor(0.0)
    if t0_intra_weight > 0.0 and t0_scores_ens is not None and has_target is not None:
        ht = has_target.bool()
        t0_bin = ht & is_bin
        t0_cont = ht & is_cont
        n_t0_b = int(t0_bin.sum().item())
        n_t0_c = int(t0_cont.sum().item())
        if n_t0_b + n_t0_c > 0:
            if n_t0_b > 0:
                hnw_t0 = hard_neg_weight[t0_bin] if hard_neg_weight is not None else None
                loss_t0_intra = loss_t0_intra + (n_t0_b / (n_t0_b + n_t0_c)) * binary_assay_loss(
                    t0_scores_ens[t0_bin], labels[t0_bin], cand_mask[t0_bin], hard_neg_weight=hnw_t0
                )
            if n_t0_c > 0:
                loss_t0_intra = loss_t0_intra + (n_t0_c / (n_t0_b + n_t0_c)) * continuous_assay_loss(
                    t0_scores_ens[t0_cont], labels[t0_cont], cand_mask[t0_cont]
                )
            total = total + t0_intra_weight * loss_t0_intra

    if ortho_loss is not None:
        total = total + 0.05 * ortho_loss
    return {
        "loss": total,
        "loss_bin": loss_bin.detach(),
        "loss_cont": loss_cont.detach(),
        "loss_prior": loss_prior.detach(),
        "loss_delta": loss_delta.detach(),
        "loss_bg": loss_bg.detach(),
        "loss_iso": loss_iso.detach(),
        "loss_xt": loss_xt.detach(),
        "loss_t0_intra": loss_t0_intra.detach(),
    }
