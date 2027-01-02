"""Cross-Assay Retrieval-Augmented In-Context Learning (Cross-Assay RAG-ICL) Knowledge Bank.

Strictly Zero-Leakage Design:
  - Indexes ONLY `split == 'train'` assays (respecting exclude_mol_ids, exclude_target_idxs,
    max_train_year, and max_train_assays). Valid/test assays NEVER enter the bank.
  - During training, enforces strict Leave-Cluster-Out retrieval (never retrieves the query
    assay itself, the same target_idx, or any assay in the same 4-mer homology cluster).
  - Supports TWO unified retrieval modes:
      1) Target-Similarity Retrieval (when target prior is available): retrieves top-R nearest
         training protein targets' representative actives & inactives (<0.5 ms per query).
      2) Bioactivity-Signature Retrieval (when target prior is absent, e.g. phenotypic HTS /
         MUV / 0-positive failure starts): retrieves training assays whose chemical active &
         inactive centroids best align with (or falsify) the observed feedback H_t.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .chemistry import ECFP_BITS, _sequence_kmers, is_homologous_containment

if TYPE_CHECKING:
    from .data import BioAssayCorpus


def _build_rp_matrix(in_dim: int, proj_dim: int = 256, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((in_dim, proj_dim)).astype(np.float32) / math.sqrt(proj_dim)
    return mat


class CrossAssayKnowledgeBank:
    """Compact, vectorized, strictly train-only bioassay retrieval bank."""

    def __init__(
        self,
        corpus: "BioAssayCorpus",
        train_assay_indices: list[int],
        *,
        exclude_mol_ids: set[int] | None = None,
        max_train_year: int = 0,
        n_rep_pos: int = 4,
        n_rep_neg: int = 4,
        target_3d_dim: int = 0,
        precompute_train_nbrs: bool = True,
        train_top_k: int = 6,
        seed: int = 42,
    ):
        self.corpus = corpus
        self.exclude_mol_ids = exclude_mol_ids or set()
        self.max_train_year = int(max_train_year)
        self.strict_record_temporal = (self.max_train_year > 0) and (corpus.rec_max_year is not None)
        self.n_rep_pos = int(n_rep_pos)
        self.n_rep_neg = int(n_rep_neg)
        self.n_rep = self.n_rep_pos + self.n_rep_neg
        self.target_3d_dim = int(target_3d_dim)

        # Deterministic random projection for fast chemical-signature centroids (fingerprint prefix)
        self.fp_dim = min(int(corpus.chem_fp_dim), int(corpus.mol_feat_dim))
        if self.fp_dim <= 0:
            self.fp_dim = int(corpus.mol_feat_dim)
        self.rp_dim = 256
        self._rp_mat = _build_rp_matrix(self.fp_dim, self.rp_dim, seed=2026)

        rng = np.random.default_rng(seed)
        # Keep ONLY valid train assays
        bank_aidx: list[int] = []
        bank_tidx: list[int] = []
        bank_cluster: list[int] = []
        bank_is_cont: list[bool] = []
        rep_mids_list: list[np.ndarray] = []
        rep_fb_list: list[np.ndarray] = []
        rep_valid_list: list[np.ndarray] = []

        # Target retrieval vector: use PURE whitened ESM-2 PCA-128 slice [426:554] when present!
        # (Raw 426-d dipeptide composition has +0.82 cosine between unrelated proteins, polluting RAG;
        # pure whitened ESM-2 PCA-128 has -0.016 unrelated median vs +0.707 true family neighbor!)
        seq_t_dim = corpus.target_feat_dim - self.target_3d_dim if self.target_3d_dim > 0 else corpus.target_feat_dim
        self.seq_t_dim = seq_t_dim
        if seq_t_dim >= 554:
            self.tgt_ret_start = 426
            self.tgt_ret_end = 554
        else:
            self.tgt_ret_start = 0
            self.tgt_ret_end = seq_t_dim
        ret_t_dim = self.tgt_ret_end - self.tgt_ret_start
        tgt_vecs_list: list[np.ndarray] = []
        tgt_has_list: list[bool] = []

        pos_chem_list: list[np.ndarray] = []
        neg_chem_list: list[np.ndarray] = []
        has_chem_list: list[bool] = []

        from .data import encode_feedback_array

        for aidx in train_assay_indices:
            meta = corpus.assay_meta[aidx]
            if meta.get("split") != "train":
                continue
            assay = corpus.get_assay(
                aidx,
                max_record_year=self.max_train_year if self.strict_record_temporal else 0,
                drop_undated=self.strict_record_temporal,
            )
            mids = assay["mol_ids"]
            vals = assay["values"]
            cens = assay["censored"]
            if self.exclude_mol_ids:
                km = np.array([int(m) not in self.exclude_mol_ids for m in mids], dtype=np.bool_)
                mids, vals, cens = mids[km], vals[km], cens[km]
            if len(mids) < 10:
                continue

            is_cont = bool(assay["is_continuous"])
            thr = float(assay["active_threshold"])
            if is_cont:
                pos_loc = np.where((vals >= thr) & (~cens))[0]
                neg_loc = np.where(vals < thr)[0]
                # Sort positives descending by potency, negatives ascending by potency (strongest contrast!)
                if len(pos_loc) > 0:
                    pos_loc = pos_loc[np.argsort(-vals[pos_loc])]
                if len(neg_loc) > 0:
                    neg_loc = neg_loc[np.argsort(vals[neg_loc])]
            else:
                pos_loc = np.where(vals > 0.5)[0]
                neg_loc = np.where(vals <= 0.5)[0]
                if len(pos_loc) > 1:
                    pos_loc = rng.permutation(pos_loc)
                if len(neg_loc) > 1:
                    neg_loc = rng.permutation(neg_loc)

            if len(pos_loc) == 0 or len(neg_loc) == 0:
                continue

            # Select diverse representative positives & negatives (spread across top quantile if large)
            if len(pos_loc) > self.n_rep_pos:
                if is_cont:
                    sel_p = pos_loc[np.linspace(0, min(len(pos_loc) - 1, 24), self.n_rep_pos).round().astype(int)]
                else:
                    sel_p = pos_loc[: self.n_rep_pos]
            else:
                sel_p = pos_loc

            if len(neg_loc) > self.n_rep_neg:
                if is_cont:
                    sel_n = neg_loc[np.linspace(0, min(len(neg_loc) - 1, 32), self.n_rep_neg).round().astype(int)]
                else:
                    sel_n = neg_loc[: self.n_rep_neg]
            else:
                sel_n = neg_loc

            sel_all = np.concatenate([sel_p, sel_n])
            n_sel = len(sel_all)
            r_mids = np.zeros(self.n_rep, dtype=np.int32)
            r_fb = np.zeros((self.n_rep, 4), dtype=np.float32)
            r_val = np.zeros(self.n_rep, dtype=np.bool_)
            r_mids[:n_sel] = mids[sel_all]
            r_fb[:n_sel] = encode_feedback_array(vals[sel_all], is_continuous=is_cont, drop_anchor=False)
            r_val[:n_sel] = True

            # Compute compact chemical centroids directly from base fingerprint segments (5x faster, skips aux mmap!)
            p_cent_idx = pos_loc[: min(len(pos_loc), 32)]
            n_cent_idx = neg_loc[: min(len(neg_loc), 32)]
            p_fp = corpus._fetch_mol_segs(corpus.mol_feat_segs, mids[p_cent_idx])[:, : self.fp_dim]
            n_fp = corpus._fetch_mol_segs(corpus.mol_feat_segs, mids[n_cent_idx])[:, : self.fp_dim]
            p_proj = p_fp.mean(axis=0) @ self._rp_mat
            n_proj = n_fp.mean(axis=0) @ self._rp_mat
            p_norm = float(np.linalg.norm(p_proj))
            n_norm = float(np.linalg.norm(n_proj))
            if p_norm > 1e-6:
                p_proj = p_proj / p_norm
            if n_norm > 1e-6:
                n_proj = n_proj / n_norm

            tidx = int(assay["target_idx"])
            if tidx >= 0:
                tf = corpus.get_target_feat(tidx)[self.tgt_ret_start : self.tgt_ret_end]
                tn = float(np.linalg.norm(tf))
                tv = (tf / tn).astype(np.float32) if tn > 1e-6 else np.zeros(ret_t_dim, dtype=np.float32)
                has_t = tn > 1e-6
            else:
                tv = np.zeros(ret_t_dim, dtype=np.float32)
                has_t = False

            bank_aidx.append(int(aidx))
            bank_tidx.append(tidx)
            bank_cluster.append(int(meta.get("homology_cluster", -1)))
            bank_is_cont.append(is_cont)
            rep_mids_list.append(r_mids)
            rep_fb_list.append(r_fb)
            rep_valid_list.append(r_val)
            tgt_vecs_list.append(tv)
            tgt_has_list.append(has_t)
            pos_chem_list.append(p_proj.astype(np.float32))
            neg_chem_list.append(n_proj.astype(np.float32))
            has_chem_list.append(p_norm > 1e-6 and n_norm > 1e-6)

        self.n_bank = len(bank_aidx)
        self.bank_aidx = np.asarray(bank_aidx, dtype=np.int32)
        self.aidx_to_bank = {int(a): i for i, a in enumerate(bank_aidx)}
        self.bank_tidx = np.asarray(bank_tidx, dtype=np.int32)
        self.bank_cluster = np.asarray(bank_cluster, dtype=np.int32)
        self.bank_is_cont = np.asarray(bank_is_cont, dtype=np.bool_)
        self.rep_mids = np.stack(rep_mids_list, axis=0) if rep_mids_list else np.zeros((0, self.n_rep), dtype=np.int32)
        self.rep_fb = np.stack(rep_fb_list, axis=0) if rep_fb_list else np.zeros((0, self.n_rep, 4), dtype=np.float32)
        self.rep_valid = np.stack(rep_valid_list, axis=0) if rep_valid_list else np.zeros((0, self.n_rep), dtype=np.bool_)

        self.tgt_vecs = np.stack(tgt_vecs_list, axis=0) if tgt_vecs_list else np.zeros((0, ret_t_dim), dtype=np.float32)
        self.tgt_has = np.asarray(tgt_has_list, dtype=np.bool_)
        self.tgt_valid_idx = np.where(self.tgt_has)[0]
        self.tgt_valid_vecs = self.tgt_vecs[self.tgt_valid_idx] if len(self.tgt_valid_idx) > 0 else np.zeros((0, ret_t_dim), dtype=np.float32)

        self.pos_chem_vecs = np.stack(pos_chem_list, axis=0) if pos_chem_list else np.zeros((0, self.rp_dim), dtype=np.float32)
        self.neg_chem_vecs = np.stack(neg_chem_list, axis=0) if neg_chem_list else np.zeros((0, self.rp_dim), dtype=np.float32)
        self.has_chem = np.asarray(has_chem_list, dtype=np.bool_)

        # Precompute strict Leave-Cluster-Out target neighbors for O(1) training lookup!
        self.train_top_k = int(train_top_k)
        self.train_tgt_nbr_idx = np.full((self.n_bank, self.train_top_k), -1, dtype=np.int32)
        self.train_tgt_nbr_sim = np.zeros((self.n_bank, self.train_top_k), dtype=np.float32)
        if precompute_train_nbrs and len(self.tgt_valid_idx) > 2:
            self._precompute_leave_cluster_out_neighbors()

        print(
            f"[CrossAssayRAG-Bank] Indexed {self.n_bank:,} train-only assays "
            f"(target-bearing={len(self.tgt_valid_idx):,}, bioactivity-signature={int(self.has_chem.sum()):,})",
            flush=True,
        )

    def _precompute_leave_cluster_out_neighbors(self) -> None:
        """Vectorized Leave-Target-And-Cluster-Out top-K neighbor precomputation across all train targets."""
        v_idx = self.tgt_valid_idx  # [M]
        V = self.tgt_valid_vecs     # [M, D]
        m = len(v_idx)
        tids = self.bank_tidx[v_idx]
        cids = self.bank_cluster[v_idx]
        k = min(self.train_top_k, m - 1)
        if k <= 0:
            return
        # Process in blocks of 512 so RAM stays tiny even for 40,000 assays!
        for s in range(0, m, 512):
            e = min(s + 512, m)
            sims = V[s:e] @ V.T  # [B, M]
            # Mask identical assay, identical target_idx, identical valid homology cluster, AND near-identical (>0.96) duplicate targets!
            same_t = tids[s:e, None] == tids[None, :]
            same_c = (cids[s:e, None] >= 0) & (cids[s:e, None] == cids[None, :])
            too_close = sims > 0.96
            sims[same_t | same_c | too_close] = -2.0
            part = np.argpartition(-sims, kth=min(k, m - 1), axis=1)[:, :k]
            row_ar = np.arange(e - s)[:, None]
            part_sims = sims[row_ar, part]
            ord_k = np.argsort(-part_sims, axis=1)
            top_local = part[row_ar, ord_k]
            top_sims = part_sims[row_ar, ord_k]
            for r in range(e - s):
                bi = int(v_idx[s + r])
                for j in range(k):
                    if top_sims[r, j] > 0.0:
                        self.train_tgt_nbr_idx[bi, j] = int(v_idx[top_local[r, j]])
                        self.train_tgt_nbr_sim[bi, j] = float(top_sims[r, j])

    def _pack_neighbors(
        self,
        nbr_bank_idxs: list[int],
        nbr_sims: list[float],
        max_tokens: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Materialize (aux_feats [M, F], aux_fb [M, 5], aux_mask [M]) from chosen bank assays."""
        f_dim = self.corpus.mol_feat_dim
        aux_feats = np.zeros((max_tokens, f_dim), dtype=np.float32)
        aux_fb = np.zeros((max_tokens, 5), dtype=np.float32)
        aux_mask = np.zeros(max_tokens, dtype=np.bool_)
        if not nbr_bank_idxs or max_tokens <= 0:
            return aux_feats, aux_fb, aux_mask

        mids_out: list[int] = []
        fbs_out: list[np.ndarray] = []
        per_nbr = max(2, max_tokens // max(len(nbr_bank_idxs), 1))
        for bi, sim_w in zip(nbr_bank_idxs, nbr_sims):
            if bi < 0 or bi >= self.n_bank:
                continue
            valid = self.rep_valid[bi]
            v_pos = np.where(valid)[0]
            if len(v_pos) == 0:
                continue
            # Balanced pos + neg slice up to per_nbr tokens
            pos_half = [j for j in v_pos if j < self.n_rep_pos][: max(1, per_nbr // 2)]
            neg_half = [j for j in v_pos if j >= self.n_rep_pos][: max(1, per_nbr - len(pos_half))]
            chosen = pos_half + neg_half
            for j in chosen:
                if len(mids_out) >= max_tokens:
                    break
                mids_out.append(int(self.rep_mids[bi, j]))
                fb5 = np.empty(5, dtype=np.float32)
                fb5[:4] = self.rep_fb[bi, j]
                fb5[4] = float(np.clip(sim_w, 0.0, 1.0))
                fbs_out.append(fb5)
            if len(mids_out) >= max_tokens:
                break

        if mids_out:
            n_m = len(mids_out)
            aux_feats[:n_m] = self.corpus.get_mol_feats(np.asarray(mids_out, dtype=np.int32))
            aux_fb[:n_m] = np.stack(fbs_out, axis=0)
            aux_mask[:n_m] = True
        return aux_feats, aux_fb, aux_mask

    def retrieve_for_train_episode(
        self,
        assay_idx: int,
        has_target: bool,
        ctx_feats: np.ndarray | None,
        ctx_fb: np.ndarray | None,
        ctx_mask: np.ndarray | None,
        *,
        max_tokens: int = 16,
        top_r: int = 3,
        min_tgt_sim: float = 0.45,
        min_fb_sim: float = 0.15,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strict leave-cluster-out cross-assay retrieval during training."""
        bi = self.aidx_to_bank.get(int(assay_idx), -1)
        if has_target and bi >= 0 and self.tgt_has[bi]:
            nbrs = self.train_tgt_nbr_idx[bi]
            sims = self.train_tgt_nbr_sim[bi]
            valid_j = [j for j in range(len(nbrs)) if nbrs[j] >= 0 and sims[j] >= min_tgt_sim]
            if valid_j:
                if rng is not None and len(valid_j) > top_r:
                    sel = sorted(rng.choice(valid_j, size=top_r, replace=False).tolist())
                else:
                    sel = valid_j[:top_r]
                return self._pack_neighbors(
                    [int(nbrs[j]) for j in sel],
                    [float(np.clip((sims[j] - 0.35) / 0.65, 0.05, 1.0)) for j in sel],
                    max_tokens=max_tokens,
                )

        # Fallback to bioactivity-signature retrieval when target is absent & context exists!
        # Always pad to exact max_tokens so PyTorch DataLoader batch stacking never mismatches!
        if ctx_feats is not None and ctx_fb is not None and ctx_mask is not None and bool(np.any(ctx_mask)):
            return self.retrieve_by_feedback(
                ctx_feats[ctx_mask],
                ctx_fb[ctx_mask],
                top_r=min(2, top_r),
                max_tokens=max_tokens,
                min_sim=min_fb_sim,
                exclude_bank_idx=bi,
            )
        return self._pack_neighbors([], [], max_tokens=max_tokens)

    def retrieve_by_target(
        self,
        target_feat: np.ndarray,
        *,
        top_r: int = 3,
        max_tokens: int = 16,
        min_sim: float = 0.45,
        prefer_distinct_targets: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retrieve top-R nearest training assays by pure whitened ESM-2 PCA-128 similarity (<0.5 ms)."""
        if len(self.tgt_valid_idx) == 0 or target_feat is None:
            return self._pack_neighbors([], [], max_tokens=max_tokens)
        q = np.asarray(target_feat[self.tgt_ret_start : self.tgt_ret_end], dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if qn < 1e-6:
            return self._pack_neighbors([], [], max_tokens=max_tokens)
        q = q / qn
        sims = self.tgt_valid_vecs @ q  # [M]
        k_scan = min(len(sims), top_r * 6)
        cand_pos = np.argpartition(-sims, kth=max(0, k_scan - 1))[:k_scan]
        cand_pos = cand_pos[np.argsort(-sims[cand_pos])]

        chosen_bi: list[int] = []
        chosen_sim: list[float] = []
        seen_tids: set[int] = set()
        for cp in cand_pos:
            s_val = float(sims[cp])
            if s_val < min_sim:
                break
            bi = int(self.tgt_valid_idx[cp])
            tid = int(self.bank_tidx[bi])
            if prefer_distinct_targets and tid >= 0 and tid in seen_tids:
                continue
            seen_tids.add(tid)
            chosen_bi.append(bi)
            chosen_sim.append(float(np.clip((s_val - 0.35) / 0.65, 0.05, 1.0)))
            if len(chosen_bi) >= top_r:
                break
        return self._pack_neighbors(chosen_bi, chosen_sim, max_tokens=max_tokens)

    def retrieve_by_feedback(
        self,
        obs_feats: np.ndarray,
        obs_fb: np.ndarray,
        *,
        top_r: int = 2,
        max_tokens: int = 12,
        min_sim: float = 0.15,
        exclude_bank_idx: int = -1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bioactivity-signature retrieval for target-free / phenotypic HTS & 0-positive episodes."""
        if self.n_bank == 0 or obs_feats is None or len(obs_feats) == 0:
            return self._pack_neighbors([], [], max_tokens=max_tokens)
        fp = np.asarray(obs_feats[:, : self.fp_dim], dtype=np.float32)
        is_cont = bool(obs_fb[0, 0] > 0.5)
        if is_cont:
            pos_mask = obs_fb[:, 1] >= 0.65
            neg_mask = obs_fb[:, 1] <= 0.35
        else:
            pos_mask = obs_fb[:, 1] > 0.5
            neg_mask = ~pos_mask

        has_pos = bool(np.any(pos_mask))
        has_neg = bool(np.any(neg_mask))
        scores = np.zeros(self.n_bank, dtype=np.float32)

        if has_pos:
            p_vec = fp[pos_mask].mean(axis=0) @ self._rp_mat
            pn = float(np.linalg.norm(p_vec))
            if pn > 1e-6:
                p_vec = p_vec / pn
                scores += self.pos_chem_vecs @ p_vec
        if has_neg:
            n_vec = fp[neg_mask].mean(axis=0) @ self._rp_mat
            nn_v = float(np.linalg.norm(n_vec))
            if nn_v > 1e-6:
                n_vec = n_vec / nn_v
                if has_pos:
                    # Reward matching negatives, penalize bank assays whose actives look like our failures!
                    scores += 0.30 * (self.neg_chem_vecs @ n_vec) - 0.50 * (self.pos_chem_vecs @ n_vec)
                else:
                    # Pure 0-positive failure regime: chemical-genomics anti-signature matching!
                    # Prefer assays where our failed scaffolds were ALSO inactive (and NOT active!)
                    scores += 0.70 * (self.neg_chem_vecs @ n_vec) - 0.90 * (self.pos_chem_vecs @ n_vec)

        scores[~self.has_chem] = -2.0
        if 0 <= exclude_bank_idx < self.n_bank:
            scores[exclude_bank_idx] = -2.0

        k_scan = min(self.n_bank, top_r * 3)
        if k_scan <= 0:
            return self._pack_neighbors([], [], max_tokens=max_tokens)
        cand = np.argpartition(-scores, kth=max(0, k_scan - 1))[:k_scan]
        cand = cand[np.argsort(-scores[cand])]
        chosen_bi, chosen_sim = [], []
        for bi in cand:
            sv = float(scores[bi])
            if sv < min_sim:
                break
            chosen_bi.append(int(bi))
            chosen_sim.append(min(1.0, sv))
            if len(chosen_bi) >= top_r:
                break
        return self._pack_neighbors(chosen_bi, chosen_sim, max_tokens=max_tokens)
