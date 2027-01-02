from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor

from .chemistry import ECFP_BITS
from .data import encode_feedback_array
from .model import MolLoop, build_acquisition_features, compute_frontier_eig, torch_tanimoto_sim


def tanimoto_kernel_matrix(X: np.ndarray, Y: np.ndarray, fp_dim: int = ECFP_BITS + 167) -> np.ndarray:
    """Exact PSD generalized Tanimoto kernel on fingerprint prefix, or PSD cosine kernel if fp_dim <= 0."""
    if fp_dim <= 0:
        x = X.astype(np.float64, copy=False)
        y = Y.astype(np.float64, copy=False)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-8)
        return np.clip(0.5 * (x @ y.T + 1.0), 0.0, 1.0)
    d = min(fp_dim, X.shape[1], Y.shape[1])
    x = np.maximum(X[:, :d], 0.0).astype(np.float64, copy=False)
    y = np.maximum(Y[:, :d], 0.0).astype(np.float64, copy=False)
    dot = x @ y.T
    nx = np.sum(x * x, axis=1, keepdims=True)
    ny = np.sum(y * y, axis=1, keepdims=True).T
    denom = nx + ny - dot + 1e-8
    return np.clip(dot / denom, 0.0, 1.0)


class BaseDiscoveryPolicy:
    name: str = "base"

    def score_pool(
        self,
        pool_feats: np.ndarray,
        obs_indices: list[int],
        obs_values: np.ndarray,
        is_continuous: bool,
        target_feat: np.ndarray | None,
        has_target: bool,
        rng: np.random.Generator,
        cache: dict,
        rem_budget: int = 10,
        total_budget: int = 25,
        obs_is_active: np.ndarray | None = None,
    ) -> np.ndarray:
        raise NotImplementedError


class RandomPolicy(BaseDiscoveryPolicy):
    name = "Random"

    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, **kwargs):
        return rng.random(len(pool_feats))


class PosOnlyTanimotoPolicy(BaseDiscoveryPolicy):
    """Classic ligand-based similarity search: ignores all negative feedback."""

    def __init__(self, fp_dim: int = ECFP_BITS + 167, name: str = "PosOnly_Tanimoto"):
        self.fp_dim = fp_dim
        self.name = name

    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, **kwargs):
        n = len(pool_feats)
        if not obs_indices:
            return rng.random(n)
        if is_continuous:
            thr = float(np.median(obs_values))
            pos_local = [idx for idx, val in zip(obs_indices, obs_values) if val >= thr]
        else:
            pos_local = [idx for idx, val in zip(obs_indices, obs_values) if val > 0.5]
        if not pos_local:
            return rng.random(n)
        K = tanimoto_kernel_matrix(pool_feats, pool_feats[pos_local], fp_dim=self.fp_dim)  # [N, N_pos]
        return K.max(axis=1)


class TanimotoGPBO(BaseDiscoveryPolicy):
    """Gold-standard Tanimoto-Kernel (or Cosine-Kernel for dense embeddings) GP Bayesian Optimization."""

    def __init__(self, ucb_beta: float = 1.0, noise_var: float = 0.08, fp_dim: int = ECFP_BITS + 167, name: str = "Tanimoto_GP_BO"):
        self.ucb_beta = ucb_beta
        self.noise_var = noise_var
        self.fp_dim = fp_dim
        self.name = name

    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, **kwargs):
        n = len(pool_feats)
        if len(obs_indices) == 0:
            return rng.random(n)

        obs_feats = pool_feats[obs_indices]
        K_oo = tanimoto_kernel_matrix(obs_feats, obs_feats, fp_dim=self.fp_dim)
        K_po = tanimoto_kernel_matrix(pool_feats, obs_feats, fp_dim=self.fp_dim)

        y = obs_values.astype(np.float64)
        y_mean = float(np.mean(y))
        y_std = float(np.std(y))
        y_centered = (y - y_mean) / (y_std + 1e-6) if y_std > 1e-6 else (y - y_mean)

        L = np.linalg.cholesky(K_oo + self.noise_var * np.eye(len(obs_indices)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_centered))
        mu = K_po @ alpha

        v = np.linalg.solve(L, K_po.T)
        var = np.maximum(1.0 - np.sum(v * v, axis=0), 1e-8)
        std = np.sqrt(var)
        return mu + self.ucb_beta * std


class RFActiveLearning(BaseDiscoveryPolicy):
    """Random Forest active learning with ensemble tree-variance UCB."""

    def __init__(self, n_estimators: int = 32, ucb_beta: float = 0.5, name: str = "RF_AL_UCB"):
        self.n_estimators = n_estimators
        self.ucb_beta = ucb_beta
        self.name = name

    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, **kwargs):
        n = len(pool_feats)
        if len(obs_indices) < 2 or float(np.std(obs_values)) < 1e-6:
            return rng.random(n)
        rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_features="sqrt",
            random_state=int(rng.integers(0, 10**6)),
            n_jobs=1,
        )
        X_obs = pool_feats[obs_indices]
        rf.fit(X_obs, obs_values)
        tree_preds = np.stack([est.predict(pool_feats) for est in rf.estimators_], axis=0)
        return tree_preds.mean(axis=0) + self.ucb_beta * tree_preds.std(axis=0)


class MolLoopPolicy(BaseDiscoveryPolicy):
    """MolLoop inference policy supporting exact open-loop, budget-aware RL, and negative-feedback ablations.

    Modes:
      - 'budget_policy': Stage 2 GRPO-trained non-myopic BudgetAwareAcquisitionPolicy
      - 'full': full target prior + all positive & negative feedback + UCB
      - 'greedy': full feedback with ucb_beta = 0.0
      - 'static_t0': frozen t=0 DrugCLIP-style open-loop prior (ignores all feedback!)
      - 'pos_only': drops all negative (0 / below-median) observations from context
      - 'shuffled_neg': randomly shuffles feedback labels inside context
      - 'no_target': drops target prior c_0 to [NULL] (pure feedback-only)
    """

    def __init__(
        self,
        model: MolLoop,
        device: torch.device,
        *,
        mode: str = "full",
        ucb_beta: float = 0.5,
        rag_bank=None,
        name: str | None = None,
    ):
        self.model = model
        self.device = device
        self.mode = mode
        self.ucb_beta = 0.0 if mode == "greedy" else ucb_beta
        self.rag_bank = rag_bank
        self.name = name or f"MolLoop_{mode}"

    @torch.no_grad()
    def _ensure_pool_tensors(self, pool_feats: np.ndarray, cache: dict) -> tuple[torch.Tensor, torch.Tensor]:
        z_key = f"pool_z_{id(self.model)}"
        f_key = f"pool_feats_{self.device}"
        if f_key not in cache:
            cache[f_key] = torch.from_numpy(pool_feats).to(self.device)
        if z_key not in cache:
            zs = []
            pf = cache[f_key]
            for s in range(0, len(pool_feats), 2048):
                zs.append(self.model.encode_molecules(pf[s:s + 2048]))
            cache[z_key] = torch.cat(zs, dim=0)
        return cache[z_key], cache[f_key]

    @torch.no_grad()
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
        obs_is_active: np.ndarray | None = None,
    ):
        self.model.eval()
        pool_z, pool_f = self._ensure_pool_tensors(pool_feats, cache)
        use_target = has_target and (self.mode != "no_target")
        t_feat = torch.from_numpy(target_feat).unsqueeze(0).to(self.device) if target_feat is not None else None
        has_t = torch.tensor([use_target], dtype=torch.bool, device=self.device)
        is_c = torch.tensor([is_continuous], dtype=torch.bool, device=self.device)

        if self.mode == "static_t0" or len(obs_indices) == 0:
            ctx_z, ctx_f, fb_t, ctx_mask = None, None, None, None
            obs_arr = np.empty(0, dtype=np.int64)
            vals_arr = np.empty(0, dtype=np.float32)
        else:
            obs_arr = np.array(obs_indices, dtype=np.int64)
            vals_arr = obs_values.copy()

            if self.mode == "pos_only":
                if is_continuous:
                    thr = float(np.median(vals_arr))
                    keep = vals_arr >= thr
                else:
                    keep = vals_arr > 0.5
                obs_arr = obs_arr[keep]
                vals_arr = vals_arr[keep]
            elif self.mode == "shuffled_neg":
                rng.shuffle(vals_arr)

            if len(obs_arr) == 0:
                ctx_z, ctx_f, fb_t, ctx_mask = None, None, None, None
            else:
                ctx_z = pool_z[obs_arr].unsqueeze(0)
                ctx_f = pool_f[obs_arr].unsqueeze(0)
                fb_t = torch.from_numpy(encode_feedback_array(vals_arr, is_continuous, drop_anchor=False)).unsqueeze(0).to(self.device)
                ctx_mask = torch.ones((1, len(obs_arr)), dtype=torch.bool, device=self.device)

        aux_z = aux_fb = aux_mask = None
        if self.rag_bank is not None and self.model.config.use_cross_assay_rag:
            if use_target and target_feat is not None:
                rag_key = f"rag_tgt_{id(self.model)}_{id(self.rag_bank)}"
                if rag_key not in cache:
                    af_np, afb_np, am_np = self.rag_bank.retrieve_by_target(target_feat, top_r=3, max_tokens=16)
                    if bool(np.any(am_np)):
                        cache[rag_key] = (
                            self.model.encode_molecules(torch.from_numpy(af_np).to(self.device)).unsqueeze(0),
                            torch.from_numpy(afb_np).unsqueeze(0).to(self.device),
                            torch.from_numpy(am_np).unsqueeze(0).to(self.device),
                        )
                    else:
                        cache[rag_key] = (None, None, None)
                aux_z, aux_fb, aux_mask = cache[rag_key]
            elif len(obs_arr) > 0 and self.mode != "static_t0":
                fb_obs_np = encode_feedback_array(vals_arr, is_continuous, drop_anchor=False)
                af_np, afb_np, am_np = self.rag_bank.retrieve_by_feedback(pool_feats[obs_arr], fb_obs_np, top_r=2, max_tokens=12)
                if bool(np.any(am_np)):
                    aux_z = self.model.encode_molecules(torch.from_numpy(af_np).to(self.device)).unsqueeze(0)
                    aux_fb = torch.from_numpy(afb_np).unsqueeze(0).to(self.device)
                    aux_mask = torch.from_numpy(am_np).unsqueeze(0).to(self.device)

        state = self.model.infer_query_state(
            ctx_z, fb_t, ctx_mask, t_feat, has_t, is_c, ctx_feats=ctx_f, batch_size=1,
            aux_z=aux_z, aux_fb=aux_fb, aux_mask=aux_mask,
        )
        cand_sim = torch_tanimoto_sim(pool_f.unsqueeze(0), ctx_f, self.model.config.chem_fp_dim) if ctx_f is not None else None
        out = self.model.score_embeddings(state, pool_z.unsqueeze(0), cand_feats=pool_f.unsqueeze(0), chem_sim=cand_sim)

        if self.mode == "budget_policy":
            if len(obs_arr) > 0:
                if obs_is_active is not None and len(obs_is_active) == len(obs_arr):
                    pos_bool = torch.from_numpy(obs_is_active.astype(bool)).unsqueeze(0).to(self.device)
                elif is_continuous:
                    pos_bool = torch.from_numpy((vals_arr >= 6.5).astype(bool)).unsqueeze(0).to(self.device)
                else:
                    pos_bool = torch.from_numpy((vals_arr > 0.5).astype(bool)).unsqueeze(0).to(self.device)
            else:
                pos_bool = None
            use_v5_pf = bool(getattr(self.model.config, "use_v5_policy_feats", False))
            eig = compute_frontier_eig(pool_z.unsqueeze(0), out["mean"], out["gp_std"]) if use_v5_pf else None
            pfeats = build_acquisition_features(
                mu=out["mean"],
                gp_std=out["gp_std"],
                ens_std=out["ens_std"],
                prior_mean=out["prior_mean"],
                sim_to_obs=cand_sim,
                obs_is_pos=pos_bool,
                num_obs=len(obs_arr),
                rem_budget=rem_budget,
                total_budget=total_budget,
                is_cont=is_continuous,
                eig=eig,
                delta_sar=out.get("delta_sar_mean"),
                include_v5_feats=use_v5_pf,
            )
            scores = self.model.policy_head(pfeats)[0]
        elif self.mode == "ens_lookahead":
            scores = self.model.score_nonmyopic_ens(
                state,
                pool_z,
                pool_f,
                out["mean"][0],
                out["gp_std"][0],
                obs_arr,
                rem_budget=rem_budget,
                prior_mean=out["prior_mean"][0],
                obs_values=vals_arr,
            )
        else:
            scores = out["mean"][0] + self.ucb_beta * out["std"][0]
        return scores.cpu().numpy()


class StaticPriorPlusGPBO(BaseDiscoveryPolicy):
    """Strong hybrid baseline: combines static t=0 DrugCLIP-style prior with Tanimoto GP-BO."""

    def __init__(self, static_policy: MolLoopPolicy, gp_beta: float = 1.0, fp_dim: int = ECFP_BITS + 167, name: str = "StaticPrior_plus_GP_BO"):
        self.static_policy = static_policy
        self.gp = TanimotoGPBO(ucb_beta=gp_beta, fp_dim=fp_dim)
        self.name = name

    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, **kwargs):
        key = f"static_zscore_{id(self.static_policy)}"
        if key not in cache:
            raw = self.static_policy.score_pool(pool_feats, [], np.empty(0), is_continuous, target_feat, has_target, rng, cache)
            cache[key] = (raw - raw.mean()) / (raw.std() + 1e-6)
        s0 = cache[key]
        if len(obs_indices) == 0:
            return s0
        gp_s = self.gp.score_pool(pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache)
        gp_z = (gp_s - gp_s.mean()) / (gp_s.std() + 1e-6)
        w_gp = min(0.85, len(obs_indices) / (len(obs_indices) + 8.0))
        return (1.0 - w_gp) * s0 + w_gp * gp_z
