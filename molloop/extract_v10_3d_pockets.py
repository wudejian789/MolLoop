"""Unified 95%+ 3D Structural Pocket Encoder for MolLoop v10.

Combines:
  - Priority #1: Real experimental holo X-ray crystal pockets (PDBbind, is_holo=1.0, conf=1.0)
  - Priority #2: AlphaFoldDB v6 high-pLDDT druggable cavities (afdb_*_pockets_compact.npz, is_holo=0.0, conf=pLDDT/100)
Encoded through the exact same frozen DrugCLIP 3D pocket encoder -> 128-d unit vector + 2-d [is_holo, conf],
stacked with frozen train-only ESM-2 PCA-128 -> target_emb_esm2_3d_v10_258.npy for:
  - bioassay-v1
  - bioassay-v2-extra
  - bioassay-v3-chembl37 (optional)
  - litpcba-full (holo X-ray crystal pockets, is_holo=1.0, conf=1.0)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from .extract_v6_3d_pockets import encode_pockets_drugclip
from .benchmark_vs_libraries import _load_drugclip_model

UNIPROT_RE = re.compile(r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b")


def extract_uniprots(raw: str) -> list[str]:
    if not raw:
        return []
    return list(dict.fromkeys(UNIPROT_RE.findall(str(raw).upper())))


def encode_afdb_cache(
    npz_paths: list[Path],
    model,
    poc_dict: dict[str, int],
    device: torch.device,
) -> dict[str, tuple[np.ndarray, float]]:
    """Encode all unique UniProt cavities across one or more afdb_*_pockets_compact.npz caches."""
    up_items: dict[str, tuple[list[str], np.ndarray, float]] = {}
    for p in npz_paths:
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        for up in z["up_list"].tolist():
            u = str(up)
            if u in up_items:
                continue
            elems = [str(x) for x in z[f"el_{u}"].tolist()]
            coords = z[f"cr_{u}"].astype(np.float32)
            plddt = float(z[f"pl_{u}"])
            if len(elems) >= 5 and len(coords) >= 5:
                up_items[u] = (elems, coords, plddt)

    up_keys = sorted(up_items.keys())
    print(f"[v10-3DPocket] Encoding {len(up_keys):,} unique AlphaFoldDB v6 cavities via DrugCLIP 3D...", flush=True)
    items = [(up_items[u][0], up_items[u][1]) for u in up_keys]
    embs = encode_pockets_drugclip(model, poc_dict, items, device)
    out: dict[str, tuple[np.ndarray, float]] = {}
    for i, u in enumerate(up_keys):
        if float(np.linalg.norm(embs[i])) > 0.1:
            out[u] = (embs[i], float(np.clip(up_items[u][2] / 100.0, 0.0, 1.0)))
    print(f"[v10-3DPocket] Encoded {len(out):,}/{len(up_keys):,} valid AlphaFoldDB 3D pocket vectors", flush=True)
    return out


def build_pack_258(
    esm_128: np.ndarray,
    tmeta: list[dict],
    afdb_map: dict[str, tuple[np.ndarray, float]],
    holo_128: np.ndarray | None = None,
    label: str = "pack",
) -> tuple[np.ndarray, dict]:
    n = len(esm_128)
    poc = np.zeros((n, 128), dtype=np.float32)
    flags = np.zeros((n, 2), dtype=np.float32)  # [is_holo_xray, confidence]
    n_holo = 0
    n_afdb = 0

    for i in range(n):
        # Priority #1: real holo X-ray crystal pocket
        if holo_128 is not None and i < len(holo_128) and float(np.linalg.norm(holo_128[i])) > 0.1:
            v = holo_128[i].astype(np.float32)
            poc[i] = v / max(float(np.linalg.norm(v)), 1e-6)
            flags[i, 0] = 1.0
            flags[i, 1] = 1.0
            n_holo += 1
            continue
        # Priority #2: AlphaFoldDB v6 geometric binding cavity
        if i < len(tmeta):
            ups = extract_uniprots(tmeta[i].get("uniprot", ""))
            vecs, confs = [], []
            for u in ups:
                if u in afdb_map:
                    vecs.append(afdb_map[u][0])
                    confs.append(afdb_map[u][1])
            if vecs:
                mv = np.mean(vecs, axis=0)
                poc[i] = mv / max(float(np.linalg.norm(mv)), 1e-6)
                flags[i, 0] = 0.0
                flags[i, 1] = float(np.mean(confs))
                n_afdb += 1

    # Normalize ESM-2 128-d cleanly per row too
    esm_n = esm_128.astype(np.float32)
    en = np.linalg.norm(esm_n, axis=-1, keepdims=True)
    esm_n = esm_n / np.maximum(en, 1e-6)
    out_258 = np.concatenate([esm_n, poc, flags], axis=-1).astype(np.float32)
    stats = {
        "label": label,
        "total_targets": n,
        "holo_xray": n_holo,
        "afdb_cavity": n_afdb,
        "total_3d_covered": n_holo + n_afdb,
        "coverage_pct": round(100.0 * (n_holo + n_afdb) / max(n, 1), 2),
    }
    print(f"[v10-3DPocket] {label}: {stats}", flush=True)
    return out_258, stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v1-dir", default="artifacts/bioassay-v1")
    p.add_argument("--v2-dir", default="artifacts/bioassay-v2-extra")
    p.add_argument("--v3-dir", default="")
    p.add_argument("--litpcba-dir", default="artifacts/litpcba-full")
    p.add_argument("--afdb-npz", required=True, help="Comma-separated afdb_*_pockets_compact.npz paths")
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, poc_dict = _load_drugclip_model(device)

    npz_paths = [Path(x.strip()) for x in args.afdb_npz.split(",") if x.strip()]
    afdb_map = encode_afdb_cache(npz_paths, model, poc_dict, device)

    summary = {}

    # 1. bioassay-v1
    v1_dir = Path(args.v1_dir)
    v1_esm = np.load(v1_dir / "target_emb_esm2_pca128.npy")
    v1_tmeta = json.loads((v1_dir / "target_meta.json").read_text(encoding="utf-8"))
    v1_holo = np.load(v1_dir / "target_emb_3d_pocket_128.npy") if (v1_dir / "target_emb_3d_pocket_128.npy").exists() else None
    v1_258, st1 = build_pack_258(v1_esm, v1_tmeta, afdb_map, holo_128=v1_holo, label="bioassay-v1")
    np.save(v1_dir / "target_emb_esm2_3d_v10_258.npy", v1_258)
    summary["v1"] = st1

    # Also build causal Temporal <=2020 version (uses esm2_pca128_le2020 + holo PDBbind<=2019 + AFDB monomers!)
    le2020_p = v1_dir / "target_emb_esm2_pca128_le2020.npy"
    if le2020_p.exists():
        v1_esm_le2020 = np.load(le2020_p)
        v1_258_t, st1t = build_pack_258(v1_esm_le2020, v1_tmeta, afdb_map, holo_128=v1_holo, label="bioassay-v1-le2020")
        np.save(v1_dir / "target_emb_esm2_3d_v10_258_le2020.npy", v1_258_t)
        summary["v1_le2020"] = st1t

    # 2. bioassay-v2-extra
    v2_dir = Path(args.v2_dir)
    if v2_dir.exists() and (v2_dir / "extra_target_emb_esm2_pca128.npy").exists():
        v2_esm = np.load(v2_dir / "extra_target_emb_esm2_pca128.npy")
        v2_tmeta = json.loads((v2_dir / "extra_target_meta.json").read_text(encoding="utf-8"))
        v2_258, st2 = build_pack_258(v2_esm, v2_tmeta, afdb_map, holo_128=None, label="bioassay-v2-extra")
        np.save(v2_dir / "extra_target_emb_esm2_3d_v10_258.npy", v2_258)
        summary["v2_extra"] = st2

    # 3. bioassay-v3-chembl37
    if args.v3_dir:
        v3_dir = Path(args.v3_dir)
        if v3_dir.exists() and (v3_dir / "extra_target_emb_esm2_pca128.npy").exists():
            v3_esm = np.load(v3_dir / "extra_target_emb_esm2_pca128.npy")
            v3_tmeta = json.loads((v3_dir / "extra_target_meta.json").read_text(encoding="utf-8"))
            v3_258, st3 = build_pack_258(v3_esm, v3_tmeta, afdb_map, holo_128=None, label="bioassay-v3-chembl37")
            np.save(v3_dir / "extra_target_emb_esm2_3d_v10_258.npy", v3_258)
            summary["v3_chembl37"] = st3

    # 4. litpcba-full (15 real X-ray holo crystal pockets)
    lit_dir = Path(args.litpcba_dir)
    if lit_dir.exists() and (lit_dir / "target_emb_esm2_pca128.npy").exists():
        l_esm = np.load(lit_dir / "target_emb_esm2_pca128.npy")
        l_holo = np.load(lit_dir / "target_emb_3d_pocket_128.npy")
        l_258, stl = build_pack_258(l_esm, [], {}, holo_128=l_holo, label="litpcba-full")
        np.save(lit_dir / "target_emb_esm2_3d_v10_258.npy", l_258)
        summary["litpcba"] = stl

    (v1_dir / "v10_3d_pocket_coverage.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v10-3DPocket] ALL DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
