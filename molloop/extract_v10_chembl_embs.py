"""Extract Ouroboros_M1c (2048-d, multi-GPU shardable) + ESM-2 650M (projected via frozen train-only PCA-128)
for bioassay-v3-chembl37 (zero leakage!)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .benchmark_vs_libraries import extract_ouroboros_for_smiles
from .extract_v5_extras import extract_esm2_for_sequences


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v1-dir", default="artifacts/bioassay-v1")
    p.add_argument("--pack-dir", default="artifacts/bioassay-v3-chembl37")
    p.add_argument("--mode", choices=["ouroboros", "esm2", "merge_ouroboros"], required=True)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    v1_dir = Path(args.v1_dir)
    pack_dir = Path(args.pack_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "ouroboros":
        smis = [s for s in (pack_dir / "extra_mol_smiles.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
        n = len(smis)
        s = (n * args.shard_idx) // args.num_shards
        e = (n * (args.shard_idx + 1)) // args.num_shards
        out_p = (
            pack_dir / f"extra_mol_emb_ouroboros_shard{args.shard_idx}of{args.num_shards}.npy"
            if args.num_shards > 1
            else pack_dir / "extra_mol_emb_ouroboros.npy"
        )
        print(f"[v10-Ouroboros] Shard {args.shard_idx}/{args.num_shards}: [{s:,}:{e:,}) / {n:,} on {device}", flush=True)
        t0 = time.time()
        emb = extract_ouroboros_for_smiles(smis[s:e], device, batch_size=args.batch_size, workers=args.workers)
        np.save(out_p, emb.astype(np.float16))
        print(f"[v10-Ouroboros] Saved {out_p} shape={emb.shape} in {time.time() - t0:.1f}s", flush=True)

    elif args.mode == "merge_ouroboros":
        parts = []
        for i in range(args.num_shards):
            sp = pack_dir / f"extra_mol_emb_ouroboros_shard{i}of{args.num_shards}.npy"
            parts.append(np.load(sp))
        full = np.concatenate(parts, axis=0).astype(np.float16)
        out_p = pack_dir / "extra_mol_emb_ouroboros.npy"
        np.save(out_p, full)
        for i in range(args.num_shards):
            (pack_dir / f"extra_mol_emb_ouroboros_shard{i}of{args.num_shards}.npy").unlink(missing_ok=True)
        print(f"[v10-Ouroboros] Merged {args.num_shards} shards -> {out_p} shape={full.shape}", flush=True)

    elif args.mode == "esm2":
        tmeta = json.loads((pack_dir / "extra_target_meta.json").read_text(encoding="utf-8"))
        seqs = [t["sequence"] for t in tmeta]
        raw_p = pack_dir / "extra_target_emb_esm2_650m.npy"
        if raw_p.exists():
            esm2 = np.load(raw_p).astype(np.float32)
        else:
            print(f"[v10-ESM2] Extracting ESM-2 650M for {len(seqs):,} ChEMBL 37 targets on {device}...", flush=True)
            esm2 = extract_esm2_for_sequences(seqs, device, batch_size=8)
            np.save(raw_p, esm2.astype(np.float16))
        proj = np.load(v1_dir / "esm2_pca128_proj.npz")
        mu = proj["mu"].astype(np.float32)
        W = proj["W"].astype(np.float32)
        p128 = (esm2.astype(np.float32) - mu) @ W
        nrm = np.linalg.norm(p128, axis=-1, keepdims=True)
        p128 = (p128 / np.maximum(nrm, 1e-6)).astype(np.float32)
        out_p = pack_dir / "extra_target_emb_esm2_pca128.npy"
        np.save(out_p, p128)
        print(f"[v10-ESM2] Saved {out_p} shape={p128.shape}", flush=True)


if __name__ == "__main__":
    main()
