"""Production inference API and CLI for MolLoop (Unified v10 Foundation Model).

Supports:
  1. Zero-shot open-loop virtual screening (t = 0) with target sequence & optional 3D pocket (Holo X-ray or AlphaFoldDB).
  2. Closed-loop feedback-driven screening (t >= 1) from positive & negative experimental history
     using UCB, Greedy, or zero-parameter non-myopic MolLoop-ENS acquisition (zero fine-tuning).
  3. Zero-shot multi-objective optimization (MPO) by linearly composing standardized assay
     posterior scores across on-target, off-target, and toxicity histories.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .chemistry import MOL_FEAT_DIM, PROT_FEAT_DIM, featurize_molecule, featurize_protein, standardize_smiles
from .data import encode_feedback_array
from .model import MolLoop, MolLoopConfig
from .train_stage1 import load_checkpoint


def _align_feature_dim(vec: np.ndarray, expected_dim: int, trailing_vec: np.ndarray | None = None) -> np.ndarray:
    """Align base chemical/protein features + optional auxiliary embeddings to model input dim."""
    if trailing_vec is not None:
        vec = np.concatenate([vec, trailing_vec.astype(np.float32, copy=False)], axis=-1)
    cur = vec.shape[-1]
    if cur == expected_dim:
        return vec.astype(np.float32, copy=False)
    if cur < expected_dim:
        pad_shape = (*vec.shape[:-1], expected_dim - cur)
        return np.concatenate([vec.astype(np.float32, copy=False), np.zeros(pad_shape, dtype=np.float32)], axis=-1)
    return vec[..., :expected_dim].astype(np.float32, copy=False)


class MolLoopPredictor:
    """High-level zero-fine-tuning inference interface for MolLoop v8."""

    def __init__(self, model: MolLoop, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.cfg: MolLoopConfig = model.config

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path, device: str | torch.device | None = None) -> "MolLoopPredictor":
        dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_checkpoint(checkpoint_path, device=dev)
        return cls(model, device=dev)

    def _featurize_smiles_list(
        self,
        smiles_list: Sequence[str],
        aux_mol_emb: np.ndarray | None = None,
    ) -> tuple[list[int], list[str], np.ndarray]:
        valid_idx: list[int] = []
        canon_list: list[str] = []
        feats: list[np.ndarray] = []
        for i, smi in enumerate(smiles_list):
            canon = standardize_smiles(smi)
            if canon is None:
                continue
            f = featurize_molecule(canon)
            if f is None:
                continue
            valid_idx.append(i)
            canon_list.append(canon)
            feats.append(f)
        if not feats:
            raise ValueError("No valid SMILES could be featurized.")
        arr = np.stack(feats, axis=0)
        aux_sub = aux_mol_emb[valid_idx] if aux_mol_emb is not None else None
        arr = _align_feature_dim(arr, self.cfg.mol_in_dim, trailing_vec=aux_sub)
        return valid_idx, canon_list, arr

    def _build_target_tensor(
        self,
        target_sequence: str | None = None,
        target_emb: np.ndarray | None = None,
        target_3d_emb: np.ndarray | None = None,
        zero_3d_pocket: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        has_target = (target_sequence is not None and len(target_sequence.strip()) > 0) or (target_emb is not None)
        if not has_target:
            t_vec = np.zeros(self.cfg.target_in_dim, dtype=np.float32)
        else:
            if target_emb is not None:
                base = np.asarray(target_emb, dtype=np.float32).reshape(-1)
            else:
                base = featurize_protein(target_sequence or "")
            d3 = int(self.cfg.target_3d_dim)
            seq_dim = self.cfg.target_in_dim - d3
            base_aligned = _align_feature_dim(base, seq_dim)
            if d3 > 0:
                if target_3d_emb is not None and not zero_3d_pocket:
                    p3 = _align_feature_dim(np.asarray(target_3d_emb, dtype=np.float32).reshape(-1), d3)
                else:
                    p3 = np.zeros(d3, dtype=np.float32)
                t_vec = np.concatenate([base_aligned, p3], axis=0)
            else:
                t_vec = base_aligned
        t_feat = torch.from_numpy(t_vec).unsqueeze(0).to(self.device)
        has_t = torch.tensor([has_target], dtype=torch.bool, device=self.device)
        return t_feat, has_t

    @torch.no_grad()
    def predict(
        self,
        candidate_smiles: Sequence[str],
        *,
        history: Sequence[tuple[str, float]] | None = None,
        target_sequence: str | None = None,
        is_continuous: bool = True,
        acquisition: str = "ucb",
        ucb_beta: float = 0.5,
        remaining_budget: int = 10,
        active_threshold: float = 6.5,
        aux_cand_emb: np.ndarray | None = None,
        aux_hist_emb: np.ndarray | None = None,
        target_emb: np.ndarray | None = None,
        target_3d_emb: np.ndarray | None = None,
        zero_3d_pocket: bool = False,
        batch_size: int = 2048,
    ) -> list[dict[str, Any]]:
        """Score & rank candidate molecules given optional target prior and experimental history.

        Args:
            candidate_smiles: Candidate library SMILES strings.
            history: Optional list of (smiles, y) historical observations (positives AND failures!).
                     For continuous assays, y is pActivity (e.g. pIC50 / pKi = 9 - log10(nM)).
                     For binary HTS assays, y is 1.0 (active) or 0.0 (inactive/failure).
            target_sequence: Optional amino-acid sequence of the protein target (None for pocket-free HTS/ADMET).
            is_continuous: True for quantitative affinity (BindingDB/ChEMBL), False for binary HTS/toxicity.
            acquisition: 'ucb' (recommended for binary HTS), 'ens' (recommended for continuous / DUD-E / Temporal),
                         or 'greedy' (pure predicted mean).
            ucb_beta: Exploration coefficient for UCB (default 0.5).
            remaining_budget: Remaining screening rounds for non-myopic MolLoop-ENS lookahead.
            active_threshold: Potency threshold in pActivity for continuous ENS hit probability (default 6.5).
        """
        valid_idx, cand_canon, cand_feats_np = self._featurize_smiles_list(candidate_smiles, aux_mol_emb=aux_cand_emb)
        t_feat, has_t = self._build_target_tensor(
            target_sequence=target_sequence,
            target_emb=target_emb,
            target_3d_emb=target_3d_emb,
            zero_3d_pocket=zero_3d_pocket,
        )
        is_c = torch.tensor([is_continuous], dtype=torch.bool, device=self.device)

        # Build query state Q_t (t=0 if history is empty, else t>=1 in-context adaptation)
        hist_list = list(history) if history else []
        h_feats_t: torch.Tensor | None = None
        h_z_2d: torch.Tensor | None = None
        h_vals: np.ndarray | None = None
        if len(hist_list) == 0:
            state = self.model.infer_query_state(None, None, None, t_feat, has_t, is_c, batch_size=1)
        else:
            h_smis = [h[0] for h in hist_list]
            h_vals_raw = np.array([float(h[1]) for h in hist_list], dtype=np.float32)
            h_idx, _, h_feats_np = self._featurize_smiles_list(h_smis, aux_mol_emb=aux_hist_emb)
            h_vals = h_vals_raw[h_idx]
            h_feats_t = torch.from_numpy(h_feats_np).to(self.device)
            h_z_2d = self.model.encode_molecules(h_feats_t)
            fb = torch.from_numpy(encode_feedback_array(h_vals, is_continuous, drop_anchor=False)).unsqueeze(0).to(self.device)
            mask = torch.ones((1, len(h_idx)), dtype=torch.bool, device=self.device)
            state = self.model.infer_query_state(
                h_z_2d.unsqueeze(0), fb, mask, t_feat, has_t, is_c,
                ctx_feats=h_feats_t.unsqueeze(0),
                batch_size=1,
            )

        # Score candidates in memory-safe batches
        n = len(cand_canon)
        means = np.zeros(n, dtype=np.float32)
        stds = np.zeros(n, dtype=np.float32)
        gp_stds = np.zeros(n, dtype=np.float32)
        prior_means = np.zeros(n, dtype=np.float32)
        acqs = np.zeros(n, dtype=np.float32)
        cand_z_chunks: list[torch.Tensor] = []

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            cf = torch.from_numpy(cand_feats_np[start:end]).to(self.device)
            cz = self.model.encode_molecules(cf)
            if acquisition == "ens" and h_z_2d is not None:
                cand_z_chunks.append(cz)
            out = self.model.score_embeddings(state, cz.unsqueeze(0), cand_feats=cf.unsqueeze(0))
            mu = out["mean"][0]
            sd = out["std"][0]
            means[start:end] = mu.cpu().numpy()
            stds[start:end] = sd.cpu().numpy()
            gp_stds[start:end] = out["gp_std"][0].cpu().numpy()
            prior_means[start:end] = out["prior_mean"][0].cpu().numpy()
            if acquisition == "greedy":
                acqs[start:end] = means[start:end]
            else:
                acqs[start:end] = means[start:end] + float(ucb_beta) * stds[start:end]

        if acquisition == "ens" and h_z_2d is not None and h_feats_t is not None and h_vals is not None:
            k_obs = int(h_z_2d.size(0))
            cand_z_all = torch.cat(cand_z_chunks, dim=0)
            cand_f_all = torch.from_numpy(cand_feats_np).to(self.device)
            h_out = self.model.score_embeddings(state, h_z_2d.unsqueeze(0), cand_feats=h_feats_t.unsqueeze(0))
            pool_z = torch.cat([h_z_2d, cand_z_all], dim=0)
            pool_f = torch.cat([h_feats_t, cand_f_all], dim=0)
            pool_mu = torch.cat([h_out["mean"][0], torch.from_numpy(means).to(self.device)], dim=0)
            pool_gp_sd = torch.cat([h_out["gp_std"][0], torch.from_numpy(gp_stds).to(self.device)], dim=0)
            pool_prior = torch.cat([h_out["prior_mean"][0], torch.from_numpy(prior_means).to(self.device)], dim=0)
            ens_pool = self.model.score_nonmyopic_ens(
                state,
                pool_z,
                pool_f,
                pool_mu,
                pool_gp_sd,
                obs_indices=list(range(k_obs)),
                rem_budget=max(int(remaining_budget), 1),
                prior_mean=pool_prior,
                obs_values=h_vals.tolist(),
            )
            acqs = ens_pool[k_obs:].cpu().numpy()

        order = np.argsort(-acqs)
        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(order, start=1):
            orig_i = valid_idx[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "input_index": orig_i,
                    "input_smiles": candidate_smiles[orig_i],
                    "canonical_smiles": cand_canon[int(idx)],
                    "acq_score": float(acqs[int(idx)]),
                    "mean": float(means[int(idx)]),
                    "std": float(stds[int(idx)]),
                }
            )
        return results

    @torch.no_grad()
    def predict_mpo(
        self,
        candidate_smiles: Sequence[str],
        objectives: Sequence[dict[str, Any]],
        *,
        ucb_beta: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Zero-shot Multi-Objective Optimization (MPO) via linear composition of z-scored posteriors.

        Each item in `objectives` is a dict:
            {
                "name": "on_target",
                "weight": +1.0,              # positive to maximize, negative to penalize (e.g. -0.7 off-target, -0.5 tox)
                "history": [(smi, y), ...],
                "target_sequence": "..." or None,
                "is_continuous": True/False,
            }
        """
        if not objectives:
            raise ValueError("objectives must be non-empty")

        per_obj_scores: dict[str, dict[int, float]] = {}
        canon_map: dict[int, str] = {}
        for obj in objectives:
            res = self.predict(
                candidate_smiles,
                history=obj.get("history"),
                target_sequence=obj.get("target_sequence"),
                is_continuous=bool(obj.get("is_continuous", True)),
                acquisition="ucb" if ucb_beta > 0 else "greedy",
                ucb_beta=ucb_beta,
            )
            arr = np.array([r["acq_score"] for r in res], dtype=np.float32)
            z = (arr - float(arr.mean())) / (float(arr.std()) + 1e-6)
            per_obj_scores[obj["name"]] = {}
            for r, zv in zip(res, z):
                per_obj_scores[obj["name"]][r["input_index"]] = float(zv)
                canon_map[r["input_index"]] = r["canonical_smiles"]

        common_indices = sorted(set.intersection(*(set(m.keys()) for m in per_obj_scores.values())))
        rows: list[dict[str, Any]] = []
        for idx in common_indices:
            comp = 0.0
            obj_breakdown = {}
            for obj in objectives:
                val = per_obj_scores[obj["name"]][idx]
                w = float(obj["weight"])
                comp += w * val
                obj_breakdown[obj["name"]] = round(val, 4)
            rows.append(
                {
                    "input_index": idx,
                    "input_smiles": candidate_smiles[idx],
                    "canonical_smiles": canon_map[idx],
                    "mpo_score": float(comp),
                    "objectives_z": obj_breakdown,
                }
            )
        rows.sort(key=lambda r: r["mpo_score"], reverse=True)
        for rank, r in enumerate(rows, start=1):
            r["rank"] = rank
        return rows


def _load_candidates(path: Path) -> list[str]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if path.suffix.lower() == ".csv":
        rows = list(csv.DictReader(lines))
        if rows and "smiles" in rows[0]:
            return [r["smiles"].strip() for r in rows if r.get("smiles")]
    return [ln.split()[0] for ln in lines if not ln.startswith("#")]


def _load_history(path: Path | None) -> list[tuple[str, float]]:
    if path is None:
        return []
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return [(str(x["smiles"]), float(x["value"])) for x in data]
    hist: list[tuple[str, float]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = (row.get("smiles") or "").strip()
            val = row.get("value") if "value" in row else row.get("y")
            if smi and val is not None:
                hist.append((smi, float(val)))
    return hist


def main() -> None:
    p = argparse.ArgumentParser(description="MolLoop v8 zero-shot & closed-loop inference CLI")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained MolLoop checkpoint (.pt)")
    p.add_argument("--candidates", type=str, required=True, help="Candidate SMILES file (.smi or .csv with 'smiles' column)")
    p.add_argument("--history", type=str, default="", help="Optional experimental feedback file (.csv with smiles,value or .json)")
    p.add_argument("--target-seq", type=str, default="", help="Optional protein amino-acid sequence (or path to .fasta/.txt)")
    p.add_argument("--assay-type", type=str, default="continuous", choices=["continuous", "binary"])
    p.add_argument("--acquisition", type=str, default="ucb", choices=["ucb", "ens", "greedy"])
    p.add_argument("--ucb-beta", type=float, default=0.5)
    p.add_argument("--remaining-budget", type=int, default=10)
    p.add_argument("--zero-3d-pocket", action="store_true", help="Disable 3D pocket branch (recommended on sparse HTS)")
    p.add_argument("--top-k", type=int, default=20, help="Print Top-K ranked molecules to stdout")
    p.add_argument("--output", type=str, default="", help="Optional output CSV path for full ranked table")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    predictor = MolLoopPredictor.from_checkpoint(args.checkpoint, device=device)

    target_seq = args.target_seq.strip()
    if target_seq and Path(target_seq).is_file():
        lines = [ln.strip() for ln in Path(target_seq).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
        target_seq = "".join(lines)

    candidates = _load_candidates(Path(args.candidates))
    history = _load_history(Path(args.history)) if args.history else []
    ranked = predictor.predict(
        candidates,
        history=history,
        target_sequence=target_seq or None,
        is_continuous=(args.assay_type == "continuous"),
        acquisition=args.acquisition,
        ucb_beta=args.ucb_beta,
        remaining_budget=args.remaining_budget,
        zero_3d_pocket=args.zero_3d_pocket,
    )

    print(f"[MolLoop] Scored {len(ranked)} candidates (history={len(history)}, mode={args.assay_type}, acq={args.acquisition})")
    for row in ranked[: args.top_k]:
        print(f"  #{row['rank']:3d} | acq={row['acq_score']:+.4f} | mean={row['mean']:+.4f} | std={row['std']:.4f} | {row['canonical_smiles']}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["rank", "input_index", "canonical_smiles", "acq_score", "mean", "std"])
            writer.writeheader()
            for r in ranked:
                writer.writerow({k: r[k] for k in writer.fieldnames})
        print(f"[MolLoop] Saved full ranking to {out_path}")


if __name__ == "__main__":
    main()
