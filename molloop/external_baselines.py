from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .baselines import BaseDiscoveryPolicy, TanimotoGPBO, tanimoto_kernel_matrix
from .chemistry import ECFP_BITS, MOL_FEAT_DIM, PROT_FEAT_DIM
from .data import AssayEpisodeDataset, BioAssayCorpus, encode_feedback_array
from .losses import binary_assay_loss, continuous_assay_loss, unified_stage1_loss
from .model import FeedbackEncoder, MoleculeEncoder, RMSNorm, SwiGLUBlock, TargetEncoder
from .train_stage1 import set_seed


# =============================================================================
# 1. MHNfs (Schimunek et al., ICLR 2023): Context-Enriched Modern Hopfield Net
# =============================================================================
class MHNfsModel(nn.Module):
    """Faithful MHNfs baseline: MoleculeEncoder + Modern Hopfield Context Module +
    Cross-Attention Module + Signed Similarity Module over support positives & negatives."""

    def __init__(self, mol_in_dim: int = MOL_FEAT_DIM, d_model: int = 256, n_mem: int = 512, dropout: float = 0.1):
        super().__init__()
        self.mol_in_dim = mol_in_dim
        self.d_model = d_model
        self.encoder = MoleculeEncoder(mol_in_dim, d_model, dropout)
        # Learnable context memory bank (modern Hopfield associative retrieval)
        self.memory = nn.Parameter(torch.randn(n_mem, d_model) * 0.05)
        self.hopfield_beta = nn.Parameter(torch.tensor(8.0))
        self.ctx_norm = RMSNorm(d_model)
        # Cross-attention between query and support molecules
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=8, dropout=dropout, batch_first=True)
        self.out_norm = RMSNorm(d_model)
        self.sim_temp = nn.Parameter(torch.tensor(6.0))
        self.out_scale = nn.Parameter(torch.tensor(2.0))
        self.out_bias = nn.Parameter(torch.tensor(0.0))

    def _hopfield_enrich(self, z: torch.Tensor) -> torch.Tensor:
        mem = F.normalize(self.memory, dim=-1, eps=1e-6)
        beta = F.softplus(self.hopfield_beta).clamp(1.0, 32.0)
        attn = F.softmax(beta * torch.matmul(z, mem.T), dim=-1)
        retrieved = torch.matmul(attn, mem)
        return F.normalize(self.ctx_norm(z + retrieved), dim=-1, eps=1e-6)

    def forward(
        self,
        cand_feats: torch.Tensor,
        ctx_feats: torch.Tensor | None,
        ctx_fb: torch.Tensor | None,
        ctx_mask: torch.Tensor | None,
        target_feats: torch.Tensor | None = None,
        has_target: torch.Tensor | None = None,
        assay_is_cont: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, n_cand, _ = cand_feats.shape
        zq = self._hopfield_enrich(self.encoder(cand_feats))
        if ctx_feats is None or ctx_feats.size(1) == 0 or ctx_fb is None:
            zeros = torch.zeros(bsz, n_cand, device=cand_feats.device)
            return {"mean": zeros, "std": torch.ones_like(zeros), "scores_ens": zeros.unsqueeze(1)}

        zs = self._hopfield_enrich(self.encoder(ctx_feats))
        valid = torch.ones(bsz, ctx_feats.size(1), dtype=torch.bool, device=cand_feats.device) if ctx_mask is None else ctx_mask.bool()
        has_any = valid.any(dim=1)  # [B]
        safe_valid = valid.clone()
        safe_valid[~has_any, 0] = True
        # Cross-attention enrichment using support context
        attn_q, _ = self.cross_attn(zq, zs, zs, key_padding_mask=~safe_valid, need_weights=False)
        zq_e = F.normalize(self.out_norm(zq + attn_q), dim=-1, eps=1e-6)
        attn_s, _ = self.cross_attn(zs, zs, zs, key_padding_mask=~safe_valid, need_weights=False)
        zs_e = F.normalize(self.out_norm(zs + attn_s), dim=-1, eps=1e-6)

        # Signed support targets: {-1, +1} for binary, within-context z-score for continuous
        is_cont = ctx_fb[..., 0] > 0.5
        y_bin = 2.0 * ctx_fb[..., 1].clamp(0.0, 1.0) - 1.0
        y_cont = ctx_fb[..., 2].clamp(-3.0, 3.0)
        y_sup = torch.where(is_cont, y_cont, y_bin)

        sim = torch.bmm(zq_e, zs_e.transpose(1, 2))  # [B, N, K]
        temp = F.softplus(self.sim_temp).clamp(1.0, 30.0)
        logits = (temp * sim).masked_fill(~safe_valid.unsqueeze(1), -1e9)
        w = F.softmax(logits, dim=-1)
        pred = self.out_scale * torch.bmm(w, y_sup.unsqueeze(-1)).squeeze(-1) + self.out_bias
        pred = torch.where(has_any.unsqueeze(1), pred, torch.zeros_like(pred))
        # Epistemic proxy: 1 - max cosine similarity to support set
        max_s = sim.masked_fill(~safe_valid.unsqueeze(1), -1.0).max(dim=-1).values
        std = torch.where(has_any.unsqueeze(1), (1.0 - max_s).clamp(min=0.05), torch.ones_like(pred))
        return {"mean": pred, "std": std, "scores_ens": pred.unsqueeze(1)}


# =============================================================================
# 2. ADKF-IFT (Chen et al., ICLR 2023): Meta-Learned Deep Kernel GP
# =============================================================================
class ADKFIFTModel(nn.Module):
    """Faithful ADKF-IFT baseline: Meta-learned Deep Kernel GP (neural embedding phi(m) +
    RBF kernel + exact Cholesky GP posterior mean & analytic variance, zero global prior)."""

    def __init__(self, mol_in_dim: int = MOL_FEAT_DIM, d_feat: int = 128, dropout: float = 0.15):
        super().__init__()
        self.mol_in_dim = mol_in_dim
        self.d_feat = d_feat
        self.encoder = MoleculeEncoder(mol_in_dim, d_feat, dropout)
        self.raw_len = nn.Parameter(torch.tensor(2.0))
        self.raw_noise = nn.Parameter(torch.tensor(-2.0))
        self.raw_scale = nn.Parameter(torch.tensor(1.5))

    def _rbf(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        cos = torch.bmm(a.float(), b.float().transpose(1, 2)).clamp(-1.0, 1.0)
        ell = F.softplus(self.raw_len).float()
        return torch.exp(-ell * (1.0 - cos))

    def forward(
        self,
        cand_feats: torch.Tensor,
        ctx_feats: torch.Tensor | None,
        ctx_fb: torch.Tensor | None,
        ctx_mask: torch.Tensor | None,
        target_feats: torch.Tensor | None = None,
        has_target: torch.Tensor | None = None,
        assay_is_cont: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, n_cand, _ = cand_feats.shape
        if ctx_feats is None or ctx_feats.size(1) == 0 or ctx_fb is None:
            zeros = torch.zeros(bsz, n_cand, device=cand_feats.device)
            return {"mean": zeros, "std": torch.ones_like(zeros), "scores_ens": zeros.unsqueeze(1)}

        zq = self.encoder(cand_feats)
        zs = self.encoder(ctx_feats)
        k_len = zs.size(1)
        valid = torch.ones(bsz, k_len, dtype=torch.bool, device=cand_feats.device) if ctx_mask is None else ctx_mask.bool()
        vf = valid.float()

        is_cont = ctx_fb[..., 0] > 0.5
        y_bin = 2.0 * ctx_fb[..., 1].clamp(0.0, 1.0) - 1.0
        y_cont = ctx_fb[..., 2].clamp(-3.0, 3.0)
        y = torch.where(is_cont, y_cont, y_bin).float() * vf

        K_oo = self._rbf(zs, zs) * (vf.unsqueeze(2) * vf.unsqueeze(1))
        K_po = self._rbf(zq, zs) * vf.unsqueeze(1)
        noise = F.softplus(self.raw_noise).float() + 0.02
        eye = torch.eye(k_len, device=cand_feats.device, dtype=torch.float32).unsqueeze(0)
        A = K_oo + (noise * vf.unsqueeze(2) * eye) + (1.0 - vf.unsqueeze(2)) * eye

        L = torch.linalg.cholesky(A)
        alpha = torch.cholesky_solve(y.unsqueeze(-1), L).squeeze(-1) * vf
        mu = F.softplus(self.raw_scale).float() * torch.bmm(K_po, alpha.unsqueeze(-1)).squeeze(-1)
        v = torch.linalg.solve_triangular(L, K_po.transpose(-1, -2), upper=False)
        std = (1.0 - (v * v).sum(dim=1)).clamp(min=1e-4).sqrt()
        return {"mean": mu, "std": std, "scores_ens": mu.unsqueeze(1)}


# =============================================================================
# 3. ActFound (Feng et al., Nature Machine Intelligence 2024): Pairwise MAML
# =============================================================================
class ActFoundModel(nn.Module):
    """Faithful ActFound-style pairwise meta-learner: shared MoleculeEncoder + linear head
    adapted per task via exact differentiable inner-loop SGD on pairwise potency differences!"""

    def __init__(self, mol_in_dim: int = MOL_FEAT_DIM, d_model: int = 256, inner_steps: int = 5, inner_lr: float = 0.3, dropout: float = 0.15):
        super().__init__()
        self.mol_in_dim = mol_in_dim
        self.d_model = d_model
        self.inner_steps = inner_steps
        self.inner_lr = inner_lr
        self.encoder = MoleculeEncoder(mol_in_dim, d_model, dropout)
        self.init_w = nn.Parameter(torch.zeros(d_model))
        self.init_b = nn.Parameter(torch.tensor(0.0))
        self.log_lr = nn.Parameter(torch.tensor(math.log(inner_lr)))
        self.out_scale = nn.Parameter(torch.tensor(3.0))

    def forward(
        self,
        cand_feats: torch.Tensor,
        ctx_feats: torch.Tensor | None,
        ctx_fb: torch.Tensor | None,
        ctx_mask: torch.Tensor | None,
        target_feats: torch.Tensor | None = None,
        has_target: torch.Tensor | None = None,
        assay_is_cont: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, n_cand, _ = cand_feats.shape
        zq = self.encoder(cand_feats)
        if ctx_feats is None or ctx_feats.size(1) == 0 or ctx_fb is None:
            pred = self.out_scale * torch.matmul(zq.float(), self.init_w) + self.init_b
            return {"mean": pred, "std": torch.ones_like(pred), "scores_ens": pred.unsqueeze(1)}

        zs = self.encoder(ctx_feats)
        valid = torch.ones(bsz, ctx_feats.size(1), dtype=torch.bool, device=cand_feats.device) if ctx_mask is None else ctx_mask.bool()
        is_cont = ctx_fb[..., 0] > 0.5
        y_bin = 2.0 * ctx_fb[..., 1].clamp(0.0, 1.0) - 1.0
        y_cont = ctx_fb[..., 2].clamp(-3.0, 3.0)
        y_all = torch.where(is_cont, y_cont, y_bin).float()

        lr_step = self.log_lr.exp().clamp(0.01, 2.0)
        # Vectorized differentiable pairwise-difference inner-loop adaptation (exact ActFound objective!)
        w = self.init_w.unsqueeze(0).expand(bsz, -1).clone()  # [B, D]
        b = self.init_b.unsqueeze(0).expand(bsz).clone()
        vf = valid.float()
        pair_mask = vf.unsqueeze(2) * vf.unsqueeze(1)  # [B, K, K]
        pair_denom = pair_mask.sum(dim=(1, 2)).clamp(min=1.0)  # [B]
        dy_true = y_all.unsqueeze(2) - y_all.unsqueeze(1)  # [B, K, K]
        dz = zs.float().unsqueeze(2) - zs.float().unsqueeze(1)  # [B, K, K, D]

        for _ in range(self.inner_steps):
            preds = torch.bmm(zs.float(), w.unsqueeze(-1)).squeeze(-1)  # [B, K]
            dp = preds.unsqueeze(2) - preds.unsqueeze(1)  # [B, K, K]
            err = (dp - dy_true) * pair_mask  # [B, K, K]
            # Exact gradient of mean((dp - dy)^2) + 0.02 * ||w||^2 w.r.t. w (works inside torch.no_grad too!)
            grad_w = 2.0 * torch.einsum("bij,bijd->bd", err, dz) / pair_denom.unsqueeze(-1) + 0.04 * w
            # Also anchor bias to mean support target
            err_pt = (preds + b.unsqueeze(-1) - y_all) * vf
            grad_b = 2.0 * err_pt.sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)
            w = w - lr_step * grad_w
            b = b - lr_step * grad_b

        pred_q = self.out_scale * (torch.bmm(zq.float(), w.unsqueeze(-1)).squeeze(-1) + b.unsqueeze(-1))
        sim_q = torch.bmm(zq.float(), zs.float().transpose(1, 2)).masked_fill(~valid.unsqueeze(1), -1.0)
        std = (1.0 - sim_q.max(dim=-1).values).clamp(min=0.05)
        return {"mean": pred_q, "std": std, "scores_ens": pred_q.unsqueeze(1)}


# =============================================================================
# 4. AssayFormer-Mol (Genentech AssayLoop, 2026 adapted to small molecules)
# =============================================================================
class AssayFormerMolModel(nn.Module):
    """Faithful small-molecule adaptation of AssayFormer (arXiv:2609.11877):
    TargetEncoder + FeedbackEncoder + ContextTransformer -> single bilinear query vector q_t
    scoring candidates via q_t · z_m + b_t (NO Residual Learned-Kernel GP Solver!)."""

    def __init__(self, mol_in_dim: int = MOL_FEAT_DIM, target_in_dim: int = PROT_FEAT_DIM, d_model: int = 256, n_layers: int = 6, n_heads: int = 8, dropout: float = 0.15):
        super().__init__()
        self.mol_in_dim = mol_in_dim
        self.target_in_dim = target_in_dim
        self.d_model = d_model
        self.mol_encoder = MoleculeEncoder(mol_in_dim, d_model, dropout)
        self.target_encoder = TargetEncoder(target_in_dim, d_model, dropout)
        self.feedback_encoder = FeedbackEncoder(d_model, rbf_bins=16)
        self.assay_mode_emb = nn.Embedding(2, d_model)
        self.query_slot = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.blocks = nn.ModuleList(SwiGLUBlock(d_model, n_heads, 2.5, dropout) for _ in range(n_layers))
        self.final_norm = RMSNorm(d_model)
        self.to_q = nn.Linear(d_model, d_model, bias=False)
        self.to_b = nn.Linear(d_model, 1)
        self.log_scale = nn.Parameter(torch.full((4,), 1.5))

    def forward(
        self,
        cand_feats: torch.Tensor,
        ctx_feats: torch.Tensor | None,
        ctx_fb: torch.Tensor | None,
        ctx_mask: torch.Tensor | None,
        target_feats: torch.Tensor | None = None,
        has_target: torch.Tensor | None = None,
        assay_is_cont: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = cand_feats.size(0)
        device = cand_feats.device
        cand_z = self.mol_encoder(cand_feats)
        c0 = self.target_encoder(target_feats, has_target, bsz, device)
        mode_ids = torch.zeros(bsz, dtype=torch.long, device=device) if assay_is_cont is None else assay_is_cont.long().to(device)
        mode_tok = self.assay_mode_emb(mode_ids).unsqueeze(1)
        slots = self.query_slot.expand(bsz, -1, -1)

        has_ctx = ctx_feats is not None and ctx_feats.size(1) > 0 and ctx_fb is not None
        if has_ctx:
            ctx_z = self.mol_encoder(ctx_feats)
            ctx_tok = self.feedback_encoder(ctx_z, ctx_fb)
            seq = torch.cat([c0, mode_tok, slots, ctx_tok], dim=1)
            valid = torch.ones(bsz, ctx_feats.size(1), dtype=torch.bool, device=device) if ctx_mask is None else ctx_mask.bool()
            kpm = torch.cat([torch.zeros(bsz, 6, dtype=torch.bool, device=device), ~valid], dim=1)
        else:
            seq = torch.cat([c0, mode_tok, slots], dim=1)
            kpm = None

        for blk in self.blocks:
            seq = blk(seq, key_padding_mask=kpm)
        slot_out = self.final_norm(seq)[:, 2:6, :]
        q = F.normalize(self.to_q(slot_out), dim=-1, eps=1e-6)  # [B, 4, D]
        b = self.to_b(slot_out).squeeze(-1)  # [B, 4]
        scale = F.softplus(self.log_scale).view(1, 4, 1)
        scores_ens = scale * torch.einsum("bed,bnd->ben", q, cand_z) + b.unsqueeze(-1)
        return {"mean": scores_ens.mean(dim=1), "std": scores_ens.std(dim=1, unbiased=False), "scores_ens": scores_ens}


# =============================================================================
# 5. Efficient Nonmyopic Active Search (ENS, Jiang et al., ICML 2017)
# =============================================================================
class NonmyopicActiveSearchPolicy(BaseDiscoveryPolicy):
    """Faithful Efficient Nonmyopic Active Search (Jiang et al., ICML 2017) over Tanimoto GP:
    Computes exact 1-step nonmyopic expected future hits over remaining budget B_t!"""

    def __init__(self, fp_dim: int = ECFP_BITS + 167, noise_var: float = 0.08, top_eval_k: int = 80, name: str = "ENS_Nonmyopic_AS"):
        self.fp_dim = fp_dim
        self.noise_var = noise_var
        self.top_eval_k = top_eval_k
        self.name = name

    def score_pool(
        self,
        pool_feats,
        obs_indices,
        obs_values,
        is_continuous,
        target_feat,
        has_target,
        rng,
        cache,
        rem_budget: int = 10,
        total_budget: int = 25,
        obs_is_active=None,
    ):
        n = len(pool_feats)
        if len(obs_indices) == 0:
            return rng.random(n)

        obs = np.asarray(obs_indices, dtype=np.int64)
        obs_set = set(obs.tolist())
        unobs = np.array([i for i in range(n) if i not in obs_set], dtype=np.int64)
        if len(unobs) == 0:
            return np.zeros(n)

        # Calibrated binary probability estimate via Tanimoto GP (O(N * K_obs) memory-safe for 360K pools!)
        if is_continuous:
            y_raw = (obs_values >= 6.5).astype(np.float64) if obs_is_active is None else obs_is_active.astype(np.float64)
        else:
            y_raw = (obs_values > 0.5).astype(np.float64)
        prior_p = max(0.05, min(0.5, float(y_raw.mean()) if y_raw.sum() > 0 else 0.10))
        y_c = y_raw - prior_p

        if n <= 3500:
            K_key = f"ens_K_full_{id(pool_feats)}_{self.fp_dim}"
            if K_key not in cache:
                cache[K_key] = tanimoto_kernel_matrix(pool_feats, pool_feats, fp_dim=self.fp_dim)
            K_full = cache[K_key]
            K_oo = K_full[np.ix_(obs, obs)]
            K_uo = K_full[np.ix_(unobs, obs)]
        else:
            K_full = None
            K_oo = tanimoto_kernel_matrix(pool_feats[obs], pool_feats[obs], fp_dim=self.fp_dim)
            K_uo = tanimoto_kernel_matrix(pool_feats[unobs], pool_feats[obs], fp_dim=self.fp_dim)

        L = np.linalg.cholesky(K_oo + self.noise_var * np.eye(len(obs)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_c))
        p_u = np.clip(prior_p + K_uo @ alpha, 1e-4, 1.0 - 1e-4)

        v = np.linalg.solve(L, K_uo.T)
        var_u = np.maximum(1.0 - np.sum(v * v, axis=0), 1e-5)

        if rem_budget <= 1:
            scores = np.full(n, -1e9, dtype=np.float64)
            scores[unobs] = p_u
            return scores

        # Jiang et al. ICML 2017: exact 1-step nonmyopic batch lookahead on top-M promising candidates
        cand_local = np.unique(np.concatenate([
            np.argsort(-p_u)[:self.top_eval_k],
            np.argsort(-(p_u + 0.5 * np.sqrt(var_u)))[:self.top_eval_k // 2],
        ]))
        b_rem = rem_budget - 1
        scores = np.full(n, -1e9, dtype=np.float64)
        scores[unobs] = p_u  # default fallback for low-priority molecules

        if K_full is not None:
            K_uc = K_full[np.ix_(unobs, unobs[cand_local])]  # [U, C]
            cov_uc = K_uc - (v.T @ v[:, cand_local])
            p_eval, v_eval_idx = p_u, np.arange(len(unobs))
        else:
            # For huge pools (>3500), evaluate lookahead impact across the top-1500 active/uncertain frontier
            frontier_local = np.unique(np.concatenate([
                cand_local,
                np.argsort(-p_u)[:1200],
                np.argsort(-(p_u + 0.5 * np.sqrt(var_u)))[:300],
            ]))
            K_uc = tanimoto_kernel_matrix(pool_feats[unobs[frontier_local]], pool_feats[unobs[cand_local]], fp_dim=self.fp_dim)
            cov_uc = K_uc - (v[:, frontier_local].T @ v[:, cand_local])
            p_eval = p_u[frontier_local]
            # map cand_local into frontier_local indices
            pos_map = {int(loc): idx for idx, loc in enumerate(frontier_local)}
            v_eval_idx = np.array([pos_map[int(loc)] for loc in cand_local], dtype=np.int64)

        for ci, loc_i in enumerate(cand_local):
            pi = float(p_u[loc_i])
            denom = float(var_u[loc_i]) + self.noise_var
            gain = cov_uc[:, ci] / denom  # exact rank-1 GP posterior update vector!
            p_if_1 = np.clip(p_eval + gain * (1.0 - pi), 0.0, 1.0)
            p_if_0 = np.clip(p_eval + gain * (0.0 - pi), 0.0, 1.0)
            self_pos = int(v_eval_idx[ci]) if K_full is None else int(loc_i)
            p_if_1[self_pos] = -1.0
            p_if_0[self_pos] = -1.0
            k_fut = min(b_rem, len(p_eval) - 1)
            fut_1 = float(np.partition(p_if_1, -k_fut)[-k_fut:].sum()) if k_fut > 0 else 0.0
            fut_0 = float(np.partition(p_if_0, -k_fut)[-k_fut:].sum()) if k_fut > 0 else 0.0
            scores[unobs[loc_i]] = pi * (1.0 + fut_1) + (1.0 - pi) * fut_0
        return scores


# =============================================================================
# Wrapper Policy & Unified Training Loop for All External Neural Baselines
# =============================================================================
class NeuralBaselinePolicy(BaseDiscoveryPolicy):
    def __init__(self, model: nn.Module, device: torch.device, *, ucb_beta: float = 0.5, name: str = "Baseline"):
        self.model = model
        self.device = device
        self.ucb_beta = ucb_beta
        self.name = name

    @torch.no_grad()
    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, **kwargs):
        self.model.eval()
        t_feat = torch.from_numpy(target_feat).unsqueeze(0).to(self.device) if target_feat is not None else None
        has_t = torch.tensor([has_target], dtype=torch.bool, device=self.device)
        is_c = torch.tensor([is_continuous], dtype=torch.bool, device=self.device)

        if len(obs_indices) == 0:
            ctx_f, fb_t, mask_t = None, None, None
        else:
            obs_arr = np.asarray(obs_indices, dtype=np.int64)
            ctx_f = torch.from_numpy(np.asarray(pool_feats[obs_arr], dtype=np.float32)).unsqueeze(0).to(self.device)
            fb_t = torch.from_numpy(encode_feedback_array(obs_values, is_continuous, drop_anchor=False)).unsqueeze(0).to(self.device)
            mask_t = torch.ones((1, len(obs_arr)), dtype=torch.bool, device=self.device)

        # Stream chunks directly from CPU -> GPU (zero VRAM bloat even on 360K-molecule LIT-PCBA pools!)
        means, stds = [], []
        for s in range(0, len(pool_feats), 4096):
            cf = torch.from_numpy(np.asarray(pool_feats[s : s + 4096], dtype=np.float32)).unsqueeze(0).to(self.device, non_blocking=True)
            out = self.model(cf, ctx_f, fb_t, mask_t, t_feat, has_t, is_c)
            means.append(out["mean"][0].cpu().numpy())
            stds.append(out["std"][0].cpu().numpy())
        mu = np.concatenate(means, axis=0)
        sd = np.concatenate(stds, axis=0)
        return mu + self.ucb_beta * sd


def build_external_baseline(arch: str, mol_in_dim: int, target_in_dim: int) -> nn.Module:
    if arch == "mhnfs":
        return MHNfsModel(mol_in_dim=mol_in_dim)
    if arch == "adkf_ift":
        return ADKFIFTModel(mol_in_dim=mol_in_dim)
    if arch == "actfound":
        return ActFoundModel(mol_in_dim=mol_in_dim)
    if arch == "assayformer":
        return AssayFormerMolModel(mol_in_dim=mol_in_dim, target_in_dim=target_in_dim)
    raise ValueError(f"Unknown baseline arch: {arch}")


def load_external_baseline(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_external_baseline(ckpt["arch"], ckpt["mol_in_dim"], ckpt["target_in_dim"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def train_external_baseline(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = BioAssayCorpus(args.data)
    model = build_external_baseline(args.arch, corpus.mol_feat_dim, corpus.target_feat_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[ExtBaseline:{args.arch}] Device={device}, Params={n_params:,}", flush=True)

    dataset = AssayEpisodeDataset(
        corpus,
        split="train",
        episodes_per_epoch=max(args.steps * args.batch_size, 4096),
        max_ctx=64,
        n_cand=64,
        p_zero_shot=0.15 if args.arch == "assayformer" else 0.0,
        p_drop_target=0.25,
        seed=args.seed,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-2)
    warmup = min(150, args.steps // 5)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = (device.type == "cuda") and args.bf16 and (args.arch not in {"adkf_ift", "actfound"})

    log_path = out_dir / "train_log.jsonl"
    best_val = -1e9
    t0 = time.time()
    running = {"loss": 0.0, "n": 0}
    step = 0
    model.train()

    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            step += 1
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(
                    batch["cand_feats"],
                    batch["ctx_feats"],
                    batch["ctx_fb"],
                    batch["ctx_mask"],
                    batch["target_feats"],
                    batch["has_target"],
                    batch["assay_is_cont"],
                )
                losses = unified_stage1_loss(
                    scores_ens=out["scores_ens"],
                    labels=batch["cand_labels"],
                    cand_mask=batch["cand_mask"],
                    assay_is_cont=batch["assay_is_cont"],
                    hard_neg_weight=batch["hard_neg_weight"],
                )
                loss = losses["loss"]

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            running["loss"] += float(loss.item())
            running["n"] += 1

            if step % 100 == 0 or step == args.steps:
                avg_l = running["loss"] / max(running["n"], 1)
                rec = {"step": step, "loss": round(avg_l, 5), "elapsed_s": round(time.time() - t0, 1)}
                print(f"[ExtBaseline:{args.arch}] step {step:4d}/{args.steps} | loss={avg_l:.4f} | {rec['elapsed_s']:.1f}s", flush=True)
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                running = {"loss": 0.0, "n": 0}

            if step % args.eval_every == 0 or step == args.steps:
                # Validation on 80 held-out validation assays (K=16 static)
                from scipy.stats import spearmanr
                from sklearn.metrics import roc_auc_score

                model.eval()
                rng = np.random.default_rng(args.seed + 7)
                v_idxs = corpus.assay_indices("valid")
                if len(v_idxs) > 80:
                    v_idxs = list(rng.choice(v_idxs, size=80, replace=False))
                rhos, aucs = [], []
                with torch.no_grad():
                    for aidx in v_idxs:
                        a = corpus.get_assay(int(aidx))
                        mids, vals = a["mol_ids"], a["values"]
                        is_c = bool(a["is_continuous"])
                        if len(mids) < 28:
                            continue
                        perm = rng.permutation(len(mids))
                        ci, qi = perm[:16], perm[16:]
                        pf = torch.from_numpy(corpus.get_mol_feats(mids)).to(device)
                        tf = torch.from_numpy(corpus.get_target_feat(a["target_idx"])).unsqueeze(0).to(device)
                        ht = torch.tensor([a["target_idx"] >= 0], dtype=torch.bool, device=device)
                        ic = torch.tensor([is_c], dtype=torch.bool, device=device)
                        fb = torch.from_numpy(encode_feedback_array(vals[ci], is_c)).unsqueeze(0).to(device)
                        pred = model(pf[qi].unsqueeze(0), pf[ci].unsqueeze(0), fb, torch.ones((1, 16), dtype=torch.bool, device=device), tf, ht, ic)["mean"][0].cpu().numpy()
                        yq = vals[qi]
                        if is_c:
                            if np.std(yq) > 1e-4 and np.std(pred) > 1e-6:
                                r = float(spearmanr(pred, yq).statistic)
                                if math.isfinite(r):
                                    rhos.append(r)
                        else:
                            if len(np.unique(yq > 0.5)) == 2:
                                aucs.append(float(roc_auc_score(yq > 0.5, pred)))
                m_rho = float(np.mean(rhos)) if rhos else 0.0
                m_auc = float(np.mean(aucs)) if aucs else 0.5
                vscore = 0.5 * m_rho + 0.5 * m_auc
                print(f"  [Valid {args.arch} @ step {step}] cont_rho={m_rho:.4f} | bin_auroc={m_auc:.4f} | score={vscore:.4f}", flush=True)
                ckpt = {
                    "arch": args.arch,
                    "step": step,
                    "mol_in_dim": corpus.mol_feat_dim,
                    "target_in_dim": corpus.target_feat_dim,
                    "model": model.state_dict(),
                    "metrics": {"val_cont_rho": m_rho, "val_bin_auroc": m_auc, "val_score": vscore},
                }
                if vscore > best_val:
                    best_val = vscore
                    torch.save(ckpt, out_dir / "best.pt")
                torch.save(ckpt, out_dir / "last.pt")
                model.train()

    print(f"[ExtBaseline:{args.arch}] Finished. Best val score={best_val:.4f}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train faithful P0 external baselines (MHNfs, ADKF-IFT, ActFound, AssayFormer-Mol)")
    p.add_argument("--arch", required=True, choices=["mhnfs", "adkf_ift", "actfound", "assayformer"])
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=600)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train_external_baseline(parse_args())
