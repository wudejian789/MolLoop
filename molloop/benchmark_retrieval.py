from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import BioAssayCorpus, encode_feedback_array
from .model import MolLoop
from .rag import CrossAssayKnowledgeBank
from .train_stage1 import load_checkpoint


def fit_zca_shrinkage_whitening(train_z: np.ndarray, reg_lambda: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit zero-leakage empirical ZCA Shrinkage Whitening strictly on training molecules:
      W = V (Lambda + reg_lambda * I)^(-1/2) V^T
      W_inv_T = V (Lambda + reg_lambda * I)^(+1/2) V^T (dual transform preserving inner products!)."""
    mu = train_z.mean(axis=0, dtype=np.float64)
    xc = train_z.astype(np.float64) - mu
    cov = (xc.T @ xc) / max(len(xc) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    inv_sqrt = 1.0 / np.sqrt(eigvals + float(reg_lambda))
    pos_sqrt = np.sqrt(eigvals + float(reg_lambda))
    W = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    W_dual = (eigvecs * pos_sqrt[None, :]) @ eigvecs.T
    return mu.astype(np.float32), W.astype(np.float32), W_dual.astype(np.float32)


@torch.no_grad()
def benchmark_million_scale_retrieval(
    model: MolLoop,
    corpus: BioAssayCorpus,
    device: torch.device,
    *,
    split: str = "test",
    num_assays: int = 40,
    ctx_k: int = 16,
    recall_m_list: list[int] = [500, 1000, 2000, 5000],
    whiten_lambda: float | None = None,
    rag_bank: CrossAssayKnowledgeBank | None = None,
    seed: int = 42,
) -> dict:
    """Real 1.09-million-molecule Two-Stage Closed-Loop Retrieval benchmark.

    Stage A (Exact Single-Vector MIPS):
      Offline-encodes all 1,088,747 unique molecules into unit vectors Z [1.09M, D] (float16, ~557 MB).
      Given dynamic feedback history H_t, computes exact MIPS query q_mips in 1 forward pass and
      retrieves Top-M candidates across all 1.09M molecules via exact inner product Z @ q_mips.

    Stage B (Exact Multi-Scale Learned-Kernel Residual GP Reranking):
      Re-ranks ONLY the retrieved Top-M candidates with the exact residual GP posterior
      (yielding O(N_lib * D / GPU_TFLOPS + M * K) per DMTA round instead of brute-force O(N_lib * K)).
    """
    model.eval()
    n_lib = corpus.base_n_mols
    d = model.config.d_model

    # 1. Offline one-time library encoding (amortized across ALL targets and ALL rounds!)
    t_enc0 = time.perf_counter()
    lib_z_cpu = torch.empty((n_lib, d), dtype=torch.float16)
    batch_sz = 8192
    for s in range(0, n_lib, batch_sz):
        e = min(s + batch_sz, n_lib)
        bf = torch.from_numpy(corpus.get_mol_feats(np.arange(s, e, dtype=np.int64))).to(device, non_blocking=True)
        lib_z_cpu[s:e] = model.encode_molecules(bf).half().cpu()
    if device.type == "cuda":
        torch.cuda.synchronize()
    encode_time_s = time.perf_counter() - t_enc0
    # Keep float16 embedding table resident on GPU (~557 MB on RTX 4090 24GB) for exact millisecond MIPS!
    lib_z = lib_z_cpu.to(device)
    index_mb = lib_z.numel() * lib_z.element_size() / (1024 * 1024)
    print(f"[Retrieval-1M] Encoded {n_lib:,} molecules into {tuple(lib_z.shape)} ({index_mb:.1f} MB) in {encode_time_s:.2f}s", flush=True)

    # Optional Zero-Leakage Empirical ZCA Shrinkage Whitening fitted STRICTLY on training molecules!
    lib_z_w = None
    whiten_mu_t = None
    whiten_W_t = None
    whiten_Wdual_t = None
    if whiten_lambda is not None and whiten_lambda >= 0.0:
        t_w0 = time.perf_counter()
        train_mids = sorted({
            int(m) for aidx in corpus.assay_indices("train")
            for m in corpus.get_assay(int(aidx))["mol_ids"]
            if int(m) < n_lib
        })
        rng_w = np.random.default_rng(seed)
        samp = np.asarray(rng_w.choice(train_mids, size=min(100000, len(train_mids)), replace=False), dtype=np.int64)
        mu_np, W_np, Wdual_np = fit_zca_shrinkage_whitening(lib_z_cpu[samp].float().numpy(), whiten_lambda)
        whiten_mu_t = torch.from_numpy(mu_np).to(device)
        whiten_W_t = torch.from_numpy(W_np).to(device)
        whiten_Wdual_t = torch.from_numpy(Wdual_np).to(device)
        # Transform entire 1.09M library ONCE offline on GPU (<0.2s!)
        lib_z_w = torch.empty_like(lib_z)
        for s in range(0, n_lib, 65536):
            e = min(s + 65536, n_lib)
            zw = torch.matmul(lib_z[s:e].float() - whiten_mu_t, whiten_W_t)
            lib_z_w[s:e] = torch.nn.functional.normalize(zw, dim=-1, eps=1e-6).half()
        if device.type == "cuda":
            torch.cuda.synchronize()
        print(f"[Retrieval-1M] Applied ZCA Shrinkage Whitening (lambda={whiten_lambda}) on 1.09M index in {time.perf_counter()-t_w0:.2f}s", flush=True)

    # Select unseen test BindingDB assays with >= 5 actives
    rng = np.random.default_rng(seed)
    eligible = []
    for aidx in corpus.assay_indices(split, sources={"bindingdb"}):
        a = corpus.get_assay(aidx)
        is_act = (a["values"] >= a["active_threshold"]) & (~a["censored"])
        if len(a["mol_ids"]) >= ctx_k + 20 and int(is_act.sum()) >= 5:
            eligible.append(aidx)
    if len(eligible) > num_assays:
        eligible = list(rng.choice(eligible, size=num_assays, replace=False))

    # Warmup GPU MIPS kernel
    dummy_q = torch.randn(d, device=device, dtype=torch.float16)
    _ = torch.mv(lib_z, dummy_q)
    if device.type == "cuda":
        torch.cuda.synchronize()

    per_m = {
        m: {
            "stage_a_ms": [],
            "stage_b_ms": [],
            "total_ms": [],
            "stage_a_recall_m": [],
            "top50_hits_stage_a": [],
            "top50_hits_two_stage": [],
            "top50_hits_two_stage_aligned": [],
            "ef_1pct_two_stage": [],
            "ef_1pct_two_stage_aligned": [],
            "stage_a_t0_recall_m": [],
        }
        for m in recall_m_list
    }

    for aidx in eligible:
        assay = corpus.get_assay(int(aidx))
        mol_ids = assay["mol_ids"]
        values = assay["values"]
        censored = assay["censored"]
        is_act = (values >= assay["active_threshold"]) & (~censored)
        n = len(mol_ids)

        perm = rng.permutation(n)
        ctx_local = perm[:ctx_k]
        qry_local = perm[ctx_k:]
        true_active_mids = set(int(mol_ids[i]) for i in qry_local if bool(is_act[i]))
        ctx_mids_set = set(int(mol_ids[i]) for i in ctx_local)
        if len(true_active_mids) < 3:
            continue

        ctx_mids = mol_ids[ctx_local]
        ctx_feats = torch.from_numpy(corpus.get_mol_feats(ctx_mids)).to(device)
        ctx_z = lib_z[torch.from_numpy(ctx_mids.astype(np.int64)).to(device)].float().unsqueeze(0)
        fb = torch.from_numpy(encode_feedback_array(values[ctx_local], True)).unsqueeze(0).to(device)
        ctx_mask = torch.ones((1, ctx_k), dtype=torch.bool, device=device)
        t_feat_np = corpus.get_target_feat(assay["target_idx"])
        t_feat = torch.from_numpy(t_feat_np).unsqueeze(0).to(device)
        has_t = torch.tensor([True], dtype=torch.bool, device=device)
        is_c = torch.tensor([True], dtype=torch.bool, device=device)

        aux_z = aux_fb = aux_mask = None
        if rag_bank is not None and model.config.use_cross_assay_rag:
            af_np, afb_np, am_np = rag_bank.retrieve_by_target(t_feat_np, top_r=3, max_tokens=16)
            if bool(np.any(am_np)):
                aux_z = model.encode_molecules(torch.from_numpy(af_np).to(device)).unsqueeze(0)
                aux_fb = torch.from_numpy(afb_np).unsqueeze(0).to(device)
                aux_mask = torch.from_numpy(am_np).unsqueeze(0).to(device)

        # Also measure t=0 target-only recall across 1.09M library (uses decoupled xt_head + optional RAG!)
        st0 = model.infer_query_state(None, None, None, t_feat, has_t, is_c, batch_size=1, aux_z=aux_z, aux_fb=aux_fb, aux_mask=aux_mask)
        q0 = model.get_xt_query(st0)
        if lib_z_w is not None:
            q0_w = torch.nn.functional.normalize(torch.matmul(q0[0].float(), whiten_Wdual_t), dim=-1, eps=1e-6).half()
            scores_t0 = torch.mv(lib_z_w, q0_w)
        else:
            scores_t0 = torch.mv(lib_z, q0[0].half())

        # Measure Stage A: infer dynamic state + exact 1.09M MIPS scan (global q_mips + active-anchor MIPS union)!
        if device.type == "cuda":
            torch.cuda.synchronize()
        ta0 = time.perf_counter()
        state = model.infer_query_state(
            ctx_z, fb, ctx_mask, t_feat, has_t, is_c, ctx_feats=ctx_feats.unsqueeze(0), batch_size=1,
            aux_z=aux_z, aux_fb=aux_fb, aux_mask=aux_mask,
        )
        q_mips, _ = model.get_mips_query(state)
        if lib_z_w is not None:
            q_w = torch.nn.functional.normalize(torch.matmul(q_mips[0].float(), whiten_Wdual_t), dim=-1, eps=1e-6).half()
            mips_global = torch.mv(lib_z_w, q_w)
        else:
            mips_global = torch.mv(lib_z, q_mips[0].half())  # [1,088,747] exact MIPS in ~1 ms!
        # Combine with active-anchor MIPS in the EXACT same float16 embedding table (if any strong hits exist in context)
        ctx_vals = values[ctx_local]
        pos_local_mask = (ctx_vals >= float(assay["active_threshold"])) & (~censored[ctx_local])
        if np.any(pos_local_mask):
            if lib_z_w is not None:
                pos_z_raw = ctx_z[0, torch.from_numpy(pos_local_mask).to(device)].float()
                pos_z_h = torch.nn.functional.normalize(torch.matmul(pos_z_raw - whiten_mu_t, whiten_W_t), dim=-1, eps=1e-6).half()
                mips_anchor = torch.matmul(lib_z_w, pos_z_h.T).max(dim=1).values
            else:
                pos_z_h = ctx_z[0, torch.from_numpy(pos_local_mask).to(device)].half()  # [K_pos, D]
                mips_anchor = torch.matmul(lib_z, pos_z_h.T).max(dim=1).values
            # Standardized max-union score in pure embedding space (zero raw-fingerprint scan!)
            mg = (mips_global.float() - mips_global.float().mean()) / (mips_global.float().std() + 1e-5)
            ma = (mips_anchor.float() - mips_anchor.float().mean()) / (mips_anchor.float().std() + 1e-5)
            mips_all = torch.maximum(mg, ma)
        else:
            mips_all = mips_global.float()
        # Mask observed context molecules
        mips_all[torch.from_numpy(ctx_mids.astype(np.int64)).to(device)] = -1e4
        max_m = max(recall_m_list)
        top_max_vals, top_max_idx = torch.topk(mips_all, k=max_m)
        if device.type == "cuda":
            torch.cuda.synchronize()
        stage_a_ms = (time.perf_counter() - ta0) * 1000.0

        top_t0_idx = torch.topk(scores_t0, k=max_m).indices.cpu().numpy()
        top_max_np = top_max_idx.cpu().numpy()
        n_true = len(true_active_mids)

        for m in recall_m_list:
            cand_mids = top_max_np[:m]
            recall_m = sum(1 for mid in cand_mids if int(mid) in true_active_mids) / n_true
            recall_t0_m = sum(1 for mid in top_t0_idx[:m] if int(mid) in true_active_mids) / n_true
            hits_a_50 = sum(1 for mid in cand_mids[:50] if int(mid) in true_active_mids)

            # Measure Stage B: exact Residual Multi-Scale GP rerank on Top-M candidates!
            if device.type == "cuda":
                torch.cuda.synchronize()
            tb0 = time.perf_counter()
            cand_feats_m = torch.from_numpy(corpus.get_mol_feats(cand_mids.astype(np.int32))).to(device, non_blocking=True)
            cand_z_m = lib_z[top_max_idx[:m]].float().unsqueeze(0)
            rerank_scores = model.score_embeddings(state, cand_z_m, cand_feats=cand_feats_m.unsqueeze(0))["mean"][0]
            top50_local = torch.topk(rerank_scores, k=min(50, m)).indices.cpu().numpy()
            # Aligned Two-Stage Reranking: preserves calibrated Stage-A ZCA/anchor evidence + Stage-B exact GP residual!
            sa_m = top_max_vals[:m].float()
            sa_z = (sa_m - sa_m.mean()) / (sa_m.std() + 1e-5)
            sb_z = (rerank_scores.float() - rerank_scores.float().mean()) / (rerank_scores.float().std() + 1e-5)
            aligned_scores = sa_z + 0.5 * sb_z
            top50_aligned = torch.topk(aligned_scores, k=min(50, m)).indices.cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            stage_b_ms = (time.perf_counter() - tb0) * 1000.0

            rerank_top50_mids = cand_mids[top50_local]
            aligned_top50_mids = cand_mids[top50_aligned]
            hits_two_50 = sum(1 for mid in rerank_top50_mids if int(mid) in true_active_mids)
            hits_aligned_50 = sum(1 for mid in aligned_top50_mids if int(mid) in true_active_mids)
            # Enrichment factor at Top-50 out of 1.09M library!
            expected_rand_50 = 50.0 * (n_true / n_lib)
            ef_top50 = hits_two_50 / max(expected_rand_50, 1e-9)
            ef_aligned_50 = hits_aligned_50 / max(expected_rand_50, 1e-9)

            per_m[m]["stage_a_ms"].append(stage_a_ms)
            per_m[m]["stage_b_ms"].append(stage_b_ms)
            per_m[m]["total_ms"].append(stage_a_ms + stage_b_ms)
            per_m[m]["stage_a_recall_m"].append(recall_m)
            per_m[m]["stage_a_t0_recall_m"].append(recall_t0_m)
            per_m[m]["top50_hits_stage_a"].append(hits_a_50)
            per_m[m]["top50_hits_two_stage"].append(hits_two_50)
            per_m[m]["top50_hits_two_stage_aligned"].append(hits_aligned_50)
            per_m[m]["ef_1pct_two_stage"].append(ef_top50)
            per_m[m]["ef_1pct_two_stage_aligned"].append(ef_aligned_50)

    summary = {
        "library_size": n_lib,
        "embedding_dim": d,
        "index_memory_mb": round(index_mb, 2),
        "offline_encode_time_s": round(encode_time_s, 2),
        "throughput_mols_per_sec": round(n_lib / max(encode_time_s, 1e-6), 1),
        "num_unseen_test_assays": len(per_m[recall_m_list[0]]["total_ms"]),
        "ctx_k": ctx_k,
        "by_recall_m": {
            str(m): {
                "stage_a_mips_ms": round(float(np.mean(d_m["stage_a_ms"])), 2),
                "stage_b_gp_rerank_ms": round(float(np.mean(d_m["stage_b_ms"])), 2),
                "total_round_ms": round(float(np.mean(d_m["total_ms"])), 2),
                "stage_a_t0_recall_at_m": round(float(np.mean(d_m["stage_a_t0_recall_m"])), 4),
                "stage_a_feedback_recall_at_m": round(float(np.mean(d_m["stage_a_recall_m"])), 4),
                "top50_true_hits_stage_a_only": round(float(np.mean(d_m["top50_hits_stage_a"])), 3),
                "top50_true_hits_two_stage_gp": round(float(np.mean(d_m["top50_hits_two_stage"])), 3),
                "top50_true_hits_two_stage_aligned": round(float(np.mean(d_m["top50_hits_two_stage_aligned"])), 3),
                "top50_enrichment_factor_over_1M_random": round(float(np.mean(d_m["ef_1pct_two_stage"])), 1),
                "top50_enrichment_factor_aligned": round(float(np.mean(d_m["ef_1pct_two_stage_aligned"])), 1),
            }
            for m, d_m in per_m.items()
        },
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Real 1.09M-molecule two-stage MIPS + Residual GP retrieval benchmark")
    p.add_argument("--data", required=True)
    p.add_argument("--extra-data", default="", help="Optional extra training packs for Cross-Assay RAG bank")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mol-emb", default=None)
    p.add_argument("--mol-fusion", default="concat", choices=["concat", "replace"])
    p.add_argument("--target-emb", default=None)
    p.add_argument("--target-fusion", default="concat", choices=["concat", "replace"])
    p.add_argument("--split", default="test", choices=["valid", "test"])
    p.add_argument("--num-assays", type=int, default=40)
    p.add_argument("--ctx-k", type=int, default=16)
    p.add_argument("--whiten-lambda", type=float, default=None, help="Optional ZCA shrinkage whitening lambda (e.g. 0.05) fitted on train mols")
    p.add_argument("--no-rag", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = BioAssayCorpus(
        args.data,
        extra_dir=args.extra_data or None,
        mol_emb_path=args.mol_emb,
        target_emb_path=args.target_emb,
        mol_fusion=args.mol_fusion,
        target_fusion=args.target_fusion,
    )
    model, _ = load_checkpoint(args.checkpoint, device=device)
    rag_bank = None
    if model.config.use_cross_assay_rag and (not args.no_rag):
        rag_bank = CrossAssayKnowledgeBank(
            corpus, corpus.assay_indices("train"),
            target_3d_dim=model.config.target_3d_dim, precompute_train_nbrs=False, seed=args.seed,
        )
    res = benchmark_million_scale_retrieval(
        model, corpus, device, split=args.split, num_assays=args.num_assays, ctx_k=args.ctx_k,
        whiten_lambda=args.whiten_lambda, rag_bank=rag_bank, seed=args.seed,
    )
    res["whiten_lambda"] = args.whiten_lambda
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
