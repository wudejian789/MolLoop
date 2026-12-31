from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

from .benchmark_vs_libraries import extract_ouroboros_for_smiles, extract_sequence_from_mol2, parse_mol2_atoms


@torch.no_grad()
def extract_esm2_for_sequences(seqs: list[str], device: torch.device, batch_size: int = 8) -> np.ndarray:
    """Extract mean-pooled ESM-2 650M (1280-d) embeddings for a list of protein sequences."""
    from transformers import AutoModel, AutoTokenizer

    model_dir = Path("artifacts/pretrained_weights/esm2_t33_650M_UR50D")
    src = str(model_dir) if model_dir.exists() else "facebook/esm2_t33_650M_UR50D"
    tok = AutoTokenizer.from_pretrained(src)
    mod = AutoModel.from_pretrained(src).to(device).eval()
    out = np.zeros((len(seqs), 1280), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(seqs), batch_size):
        batch_s = [seq[:1022] if seq else "M" for seq in seqs[s : s + batch_size]]
        enc = tok(batch_s, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = mod(**enc).last_hidden_state.float()  # [B, L, 1280]
        mask = enc["attention_mask"].float()
        # Exclude BOS/EOS tokens when length > 2
        mask[:, 0] = 0.0
        for i in range(len(batch_s)):
            last_pos = int(enc["attention_mask"][i].sum().item()) - 1
            if last_pos > 1:
                mask[i, last_pos] = 0.0
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h * mask.unsqueeze(-1)).sum(dim=1) / denom
        out[s : s + len(batch_s)] = pooled.cpu().numpy()
        if (s + batch_size) % 256 == 0 or s + batch_size >= len(seqs):
            print(f"  [ESM2-650M] {min(s+batch_size, len(seqs)):,}/{len(seqs):,} in {time.time()-t0:.1f}s", flush=True)
    return out


def fit_and_apply_pca128(
    v1_esm2: np.ndarray,
    train_mask: np.ndarray,
    extra_esm2: np.ndarray | None = None,
    lit_esm2: np.ndarray | None = None,
    out_dim: int = 128,
    whiten_eps: float = 0.05,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
    """Zero-leakage train-only PCA-128 shrinkage whitening on ESM-2 650M protein embeddings."""
    X_tr = v1_esm2[train_mask].astype(np.float64)
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mu
    # SVD on [N_train, 1280]
    _, s_vals, vt = np.linalg.svd(Xc, full_matrices=False)
    eigvals = (s_vals ** 2) / max(len(X_tr) - 1, 1)
    k = min(out_dim, len(eigvals))
    W = (vt[:k].T / np.sqrt(eigvals[:k] + whiten_eps)[None, :]).astype(np.float32)  # [1280, 128]
    mu_f = mu.astype(np.float32)

    def _proj(X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0, k), dtype=np.float32)
        p = (X.astype(np.float32) - mu_f) @ W
        nrm = np.linalg.norm(p, axis=-1, keepdims=True)
        return (p / np.maximum(nrm, 1e-6)).astype(np.float32)

    v1_p = _proj(v1_esm2)
    ex_p = _proj(extra_esm2) if extra_esm2 is not None else None
    lit_p = _proj(lit_esm2) if lit_esm2 is not None else None
    return v1_p, ex_p, lit_p, {"mu": mu_f, "W": W}


def main() -> None:
    p = argparse.ArgumentParser(description="Extract Ouroboros + ESM-2 PCA-128 for bioassay-v2-extra and LIT-PCBA")
    p.add_argument("--v1-dir", default="artifacts/bioassay-v1")
    p.add_argument("--extra-dir", default="artifacts/bioassay-v2-extra")
    p.add_argument("--litpcba-dir", default="artifacts/litpcba-full")
    p.add_argument("--litpcba-tgz", default="artifacts/raw_vs/LIT-PCBA_full_data.tgz")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v1_dir = Path(args.v1_dir)
    ex_dir = Path(args.extra_dir)
    lit_dir = Path(args.litpcba_dir)

    # 1. Extract Ouroboros_M1c for brand-new molecules in bioassay-v2-extra
    ex_smi_p = ex_dir / "extra_mol_smiles.txt"
    if ex_smi_p.exists():
        ex_smis = [s for s in ex_smi_p.read_text(encoding="utf-8").splitlines() if s.strip()]
        out_ouro = ex_dir / "extra_mol_emb_ouroboros.npy"
        if ex_smis and not out_ouro.exists():
            print(f"[v5-Extract] Extracting Ouroboros_M1c for {len(ex_smis):,} extra mols...", flush=True)
            emb = extract_ouroboros_for_smiles(ex_smis, device, batch_size=512, workers=args.workers)
            np.save(out_ouro, emb)
            print(f"[v5-Extract] Saved {out_ouro} shape={emb.shape}", flush=True)

    # 2. Extract ESM-2 650M for brand-new targets in bioassay-v2-extra AND LIT-PCBA 15 targets
    v1_esm2 = np.load(v1_dir / "target_emb_esm2_650m.npy")
    v1_tmeta = json.loads((v1_dir / "target_meta.json").read_text(encoding="utf-8"))
    train_mask = np.array([t.get("split") == "train" for t in v1_tmeta], dtype=bool)

    ex_esm2 = None
    ex_tmeta_p = ex_dir / "extra_target_meta.json"
    if ex_tmeta_p.exists():
        ex_tmeta = json.loads(ex_tmeta_p.read_text(encoding="utf-8"))
        ex_esm2_p = ex_dir / "extra_target_emb_esm2_650m.npy"
        if ex_esm2_p.exists():
            ex_esm2 = np.load(ex_esm2_p)
        elif ex_tmeta:
            print(f"[v5-Extract] Extracting ESM-2 650M for {len(ex_tmeta):,} extra targets...", flush=True)
            ex_esm2 = extract_esm2_for_sequences([t["sequence"] for t in ex_tmeta], device, batch_size=8)
            np.save(ex_esm2_p, ex_esm2.astype(np.float16))
        else:
            ex_esm2 = np.zeros((0, 1280), dtype=np.float32)

    lit_esm2 = None
    if lit_dir.exists() and Path(args.litpcba_tgz).exists():
        lit_manifest = json.loads((lit_dir / "manifest.json").read_text(encoding="utf-8"))
        by_tgt: dict[str, str] = {}
        with tarfile.open(args.litpcba_tgz, "r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith("_protein.mol2") and "/" in m.name:
                    tname = m.name.split("/", 1)[0]
                    _, _, pr = parse_mol2_atoms(tf.extractfile(m).read().decode("utf-8", errors="replace"))
                    seq = extract_sequence_from_mol2(pr)
                    if len(seq) > len(by_tgt.get(tname, "")):
                        by_tgt[tname] = seq
        lit_seqs = [by_tgt.get(t["target"], "") for t in lit_manifest["targets"]]
        print(f"[v5-Extract] Extracting ESM-2 650M for {len(lit_seqs)} LIT-PCBA targets...", flush=True)
        lit_esm2 = extract_esm2_for_sequences(lit_seqs, device, batch_size=4)
        np.save(lit_dir / "target_emb_esm2_650m.npy", lit_esm2.astype(np.float16))

    # 3. Fit zero-leakage train-only PCA-128 whitening on ESM-2 650M!
    v1_p, ex_p, lit_p, proj = fit_and_apply_pca128(v1_esm2, train_mask, ex_esm2, lit_esm2, out_dim=128)
    np.save(v1_dir / "target_emb_esm2_pca128.npy", v1_p)
    np.savez(v1_dir / "esm2_pca128_proj.npz", **proj)
    if ex_p is not None:
        np.save(ex_dir / "extra_target_emb_esm2_pca128.npy", ex_p)
    if lit_p is not None:
        np.save(lit_dir / "target_emb_esm2_pca128.npy", lit_p)
    print(
        f"[v5-Extract] DONE! Saved target_emb_esm2_pca128.npy: v1={v1_p.shape}, "
        f"extra={ex_p.shape if ex_p is not None else None}, litpcba={lit_p.shape if lit_p is not None else None}",
        flush=True,
    )


if __name__ == "__main__":
    main()
