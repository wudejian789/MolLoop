from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset

from .chemistry import (
    MOL_FEAT_DIM,
    PROT_FEAT_DIM,
    _sequence_kmers,
    clean_protein_sequence,
    cluster_proteins_by_homology,
    featurize_molecule,
    featurize_protein,
    generic_scaffold,
    is_homologous_containment,
    stable_hash_int,
    standardize_smiles,
)


def parse_bindingdb_affinity(raw: str) -> tuple[float, bool] | None:
    """Parse BindingDB nM string into (pActivity, is_censored_inactive).

    Examples:
      '10' -> (8.0, False)
      '>10000' -> (5.0, True)
      '<0.5' -> (9.301, False)
    """
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    is_censored = False
    if s[0] == ">":
        is_censored = True
        s = s[1:].strip()
    elif s[0] == "<":
        s = s[1:].strip()
    if s and s[0] == "=":
        s = s[1:].strip()
    try:
        nm = float(s)
    except ValueError:
        return None
    if not math.isfinite(nm) or nm <= 0.0:
        return None
    # pActivity = -log10(nM * 1e-9) = 9 - log10(nM)
    pact = 9.0 - math.log10(nm)
    if pact < 2.0 or pact > 13.0:
        return None
    return float(np.clip(pact, 3.0, 12.0)), is_censored


def parse_year(date_str: str) -> int | None:
    if not date_str:
        return None
    s = date_str.strip()
    if not s:
        return None
    # BindingDB uses MM/DD/YYYY or YYYY-MM-DD
    for part in s.replace("-", "/").split("/"):
        if len(part) == 4 and part.isdigit():
            yr = int(part)
            if 1950 <= yr <= 2030:
                return yr
    return None


def _featurize_chunk(smiles_list: list[str]) -> list[tuple[str, np.ndarray | None, str]]:
    out = []
    for smi in smiles_list:
        feat = featurize_molecule(smi)
        scaf = generic_scaffold(smi) if feat is not None else "invalid"
        out.append((smi, feat, scaf))
    return out


def _standardize_chunk(raw_list: list[str]) -> list[str | None]:
    return [standardize_smiles(s) for s in raw_list]


def load_bindingdb_assays(
    tsv_path: Path,
    *,
    max_rows: int = 0,
    min_assay_mols: int = 30,
    max_assay_mols: int = 2000,
    seed: int = 42,
) -> tuple[list[dict], dict[str, dict]]:
    """Stream BindingDB_All.tsv and group into clean single-target quantitative assays."""
    print(f"[BindingDB] Streaming {tsv_path} ...", flush=True)
    # key: (target_seq, metric_name) -> {raw_smi: list[(pact, censored)]}
    grouped: dict[tuple[str, str], dict[str, list[tuple[float, bool]]]] = defaultdict(lambda: defaultdict(list))
    target_info: dict[str, dict] = {}
    assay_years: dict[tuple[str, str], list[int]] = defaultdict(list)

    # Column indices verified from BindingDB_All.tsv header:
    # 1: Ligand SMILES, 6: Target Name, 8: Ki, 9: IC50, 10: Kd, 11: EC50,
    # 23: Date of publication, 24: Date in BindingDB,
    # 39: Number of Protein Chains in Target, 40: Target Chain Sequence 1,
    # 41: PDB IDs, 44: UniProt Primary ID
    metric_cols = [(8, "Ki"), (9, "IC50"), (10, "Kd"), (11, "EC50")]

    scanned = 0
    kept_rows = 0
    with tsv_path.open("r", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\n").split("\t")
        if len(header) < 45 or "SMILES" not in header[1]:
            raise ValueError(f"Unexpected BindingDB header: {header[:10]}")
        for line in f:
            scanned += 1
            if max_rows and scanned > max_rows:
                break
            if scanned % 500_000 == 0:
                print(f"  scanned {scanned:,} BindingDB rows, kept {kept_rows:,} measurements...", flush=True)
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= 44:
                continue
            if parts[39].strip() != "1":
                continue
            raw_smi = parts[1].strip()
            if not raw_smi or len(raw_smi) > 220 or "." in raw_smi:
                continue
            seq = clean_protein_sequence(parts[40])
            if len(seq) < 50 or len(seq) > 3000:
                continue

            # Parse first available standard affinity metric
            chosen = None
            for col_idx, mname in metric_cols:
                parsed = parse_bindingdb_affinity(parts[col_idx])
                if parsed is not None:
                    chosen = (mname, parsed[0], parsed[1])
                    break
            if chosen is None:
                continue
            mname, pact, is_cens = chosen
            key = (seq, mname)
            grouped[key][raw_smi].append((pact, is_cens))
            kept_rows += 1

            yr = parse_year(parts[23]) or parse_year(parts[24])
            if yr is not None and len(assay_years[key]) < 50:
                assay_years[key].append(yr)
            if seq not in target_info:
                target_info[seq] = {
                    "sequence": seq,
                    "name": parts[6].strip()[:120],
                    "uniprot": parts[44].strip(),
                    "pdb_ids": parts[41].strip()[:120],
                }

    print(f"[BindingDB] Scanned {scanned:,} rows -> {len(grouped):,} raw (target, metric) groups", flush=True)

    # Filter candidate assays by raw size first before RDKit standardization
    candidate_keys = [k for k, m in grouped.items() if len(m) >= min_assay_mols]
    print(f"[BindingDB] {len(candidate_keys):,} groups have >= {min_assay_mols} raw molecules; standardizing SMILES...", flush=True)

    unique_raw = sorted({raw for k in candidate_keys for raw in grouped[k].keys()})
    std_map: dict[str, str] = {}
    chunk_size = 2048
    chunks = [unique_raw[i:i + chunk_size] for i in range(0, len(unique_raw), chunk_size)]
    workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for raw_chunk, std_chunk in zip(chunks, pool.map(_standardize_chunk, chunks)):
            for r, s in zip(raw_chunk, std_chunk):
                if s is not None:
                    std_map[r] = s
    print(f"[BindingDB] Standardized {len(std_map):,} / {len(unique_raw):,} unique SMILES", flush=True)

    rng = random.Random(seed)
    assays: list[dict] = []
    used_targets: dict[str, dict] = {}
    for seq, mname in candidate_keys:
        canon_vals: dict[str, list[tuple[float, bool]]] = defaultdict(list)
        for raw, vals in grouped[(seq, mname)].items():
            smi = std_map.get(raw)
            if smi is not None:
                canon_vals[smi].extend(vals)

        records = []
        for smi, vals in canon_vals.items():
            pacts = [v[0] for v in vals]
            if max(pacts) - min(pacts) > 1.5:
                continue  # noisy conflicting replicate
            med = float(np.median(pacts))
            cens = all(v[1] for v in vals)
            records.append((smi, med, cens))

        if len(records) < min_assay_mols:
            continue
        vals_arr = np.array([r[1] for r in records], dtype=np.float32)
        if float(vals_arr.std()) < 0.40:
            continue

        # Cap huge assays by stratified quantile sampling while keeping full dynamic range
        if len(records) > max_assay_mols:
            records.sort(key=lambda x: x[1])
            idx = np.linspace(0, len(records) - 1, max_assay_mols).round().astype(int)
            records = [records[i] for i in idx]
            rng.shuffle(records)

        # Define meaningful binary active threshold for closed-loop Hit Rate evaluation
        # Active = top 15% AND at least pActivity >= 6.5 (<= 316 nM)
        q85 = float(np.quantile([r[1] for r in records], 0.85))
        active_thr = max(6.5, min(q85, 8.0))
        n_active = sum(1 for r in records if (not r[2]) and r[1] >= active_thr)
        if n_active < 4:
            active_thr = q85
            n_active = sum(1 for r in records if (not r[2]) and r[1] >= active_thr)
        if n_active < 3:
            continue

        yrs = assay_years.get((seq, mname), [])
        med_year = int(np.median(yrs)) if yrs else 0
        used_targets[seq] = target_info[seq]
        assays.append({
            "assay_id": f"bdb_{stable_hash_int(seq + ':' + mname, seed=1) % 10**9}_{mname}",
            "source": "bindingdb",
            "metric": mname,
            "is_continuous": True,
            "target_seq": seq,
            "active_threshold": active_thr,
            "median_year": med_year,
            "records": records,  # (smiles, pActivity, is_censored)
        })

    print(f"[BindingDB] Retained {len(assays):,} clean quantitative assays across {len(used_targets):,} unique targets", flush=True)
    return assays, used_targets


def load_unimol_hts_assays(
    unimol_dir: Path,
    dataset_name: str,
    *,
    max_neg_per_assay: int = 2500,
    min_actives: int = 12,
    min_inactives: int = 50,
    seed: int = 42,
) -> list[dict]:
    """Load real binary (0/1) HTS bioassays (PCBA / MUV / ToxCast) from Uni-Mol LMDBs."""
    ds_dir = unimol_dir / dataset_name
    if not ds_dir.exists():
        print(f"[HTS] Directory not found, skipping: {ds_dir}", flush=True)
        return []

    print(f"[HTS] Loading {dataset_name} from {ds_dir} ...", flush=True)
    # Gather per-task active/inactive raw SMILES across all splits (we split by WHOLE ASSAY!)
    task_pos: dict[int, set[str]] = defaultdict(set)
    task_neg: dict[int, set[str]] = defaultdict(set)
    for split_file in ("train.lmdb", "valid.lmdb", "test.lmdb"):
        sp = ds_dir / split_file
        if not sp.exists():
            continue
        env = lmdb.open(str(sp), subdir=False, readonly=True, lock=False)
        with env.begin() as txn:
            for _, v in txn.cursor():
                obj = pickle.loads(v)
                smi = obj.get("smi")
                target = obj.get("target")
                if not smi or target is None:
                    continue
                if isinstance(target, (int, float, np.number)):
                    targets_iter = [(0, float(target))]
                else:
                    targets_iter = [(idx, float(val)) for idx, val in enumerate(target)]
                for tidx, val in targets_iter:
                    if val == 1.0:
                        task_pos[tidx].add(smi)
                    elif val == 0.0:
                        task_neg[tidx].add(smi)
        env.close()

    rng = random.Random(seed)
    valid_tasks = [
        t for t in sorted(task_pos.keys())
        if len(task_pos[t]) >= min_actives and len(task_neg[t]) >= min_inactives
    ]
    # Subsample negatives before standardization so PCBA (437k mols) stays fast and clean
    sampled_raw_per_task: dict[int, tuple[list[str], list[str], float]] = {}
    unique_raw: set[str] = set()
    for t in valid_tasks:
        pos_list = sorted(task_pos[t])
        neg_list = sorted(task_neg[t])
        orig_prev = len(pos_list) / max(len(pos_list) + len(neg_list), 1)
        if len(neg_list) > max_neg_per_assay:
            neg_list = rng.sample(neg_list, max_neg_per_assay)
        if len(pos_list) > 1500:
            pos_list = rng.sample(pos_list, 1500)
        sampled_raw_per_task[t] = (pos_list, neg_list, orig_prev)
        unique_raw.update(pos_list)
        unique_raw.update(neg_list)

    unique_raw_sorted = sorted(unique_raw)
    std_map: dict[str, str] = {}
    chunk_size = 2048
    chunks = [unique_raw_sorted[i:i + chunk_size] for i in range(0, len(unique_raw_sorted), chunk_size)]
    workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for raw_chunk, std_chunk in zip(chunks, pool.map(_standardize_chunk, chunks)):
            for r, s in zip(raw_chunk, std_chunk):
                if s is not None:
                    std_map[r] = s

    assays: list[dict] = []
    for t in valid_tasks:
        pos_raw, neg_raw, orig_prev = sampled_raw_per_task[t]
        pos_std = {std_map[s] for s in pos_raw if s in std_map}
        neg_std = {std_map[s] for s in neg_raw if s in std_map} - pos_std
        if len(pos_std) < min_actives or len(neg_std) < min_inactives:
            continue
        records = [(s, 1.0, False) for s in sorted(pos_std)] + [(s, 0.0, False) for s in sorted(neg_std)]
        assays.append({
            "assay_id": f"{dataset_name}_task{t:03d}",
            "source": dataset_name,
            "metric": "binary_hts",
            "is_continuous": False,
            "target_seq": None,
            "active_threshold": 0.5,
            "median_year": 0,
            "original_prevalence": orig_prev,
            "records": records,
        })
    print(f"[HTS] Loaded {len(assays)} clean binary assays from {dataset_name}", flush=True)
    return assays


def build_corpus(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    assays: list[dict] = []
    target_info: dict[str, dict] = {}

    if args.bindingdb and Path(args.bindingdb).exists():
        bdb_assays, bdb_targets = load_bindingdb_assays(
            Path(args.bindingdb),
            max_rows=args.max_bdb_rows,
            min_assay_mols=args.min_assay_mols,
            max_assay_mols=args.max_assay_mols,
            seed=args.seed,
        )
        assays.extend(bdb_assays)
        target_info.update(bdb_targets)

    if args.unimol_dir and Path(args.unimol_dir).exists():
        for ds_name in args.hts_datasets:
            hts_assays = load_unimol_hts_assays(
                Path(args.unimol_dir),
                ds_name,
                max_neg_per_assay=args.max_hts_neg,
                seed=args.seed,
            )
            assays.extend(hts_assays)

    if not assays:
        raise RuntimeError("No assays were loaded. Check dataset paths.")

    # 1. Strict protein homology clustering (CD-HIT-style 4-mer containment >= 0.08)
    target_seqs = sorted(target_info.keys())
    seq_to_tid = {seq: idx for idx, seq in enumerate(target_seqs)}
    print(f"[Split] Clustering {len(target_seqs):,} unique protein sequences by homology...", flush=True)
    clusters = cluster_proteins_by_homology(target_seqs, k=4, containment_threshold=0.08) if target_seqs else []
    n_clusters = len(set(clusters))
    print(f"[Split] Formed {n_clusters:,} protein homology clusters", flush=True)

    # Stratified deterministic assignment of entire homology clusters: 80% train, 10% valid, 10% test
    cluster_assay_weight: dict[int, int] = defaultdict(int)
    for assay in assays:
        if assay["source"] == "bindingdb":
            cid = clusters[seq_to_tid[assay["target_seq"]]]
            cluster_assay_weight[cid] += 1
    cluster_split: dict[int, str] = {}
    # Assign largest clusters balanced across splits by target proportions (0.80, 0.10, 0.10)
    split_load = {"train": 0.0, "valid": 0.0, "test": 0.0}
    target_ratio = {"train": 0.80, "valid": 0.10, "test": 0.10}
    sorted_cids = sorted(
        range(n_clusters),
        key=lambda c: (-cluster_assay_weight.get(c, 0), stable_hash_int(f"cluster:{c}", seed=args.seed)),
    )
    for cid in sorted_cids:
        w = float(cluster_assay_weight.get(cid, 1))
        chosen_sp = min(("train", "valid", "test"), key=lambda sp: (split_load[sp] + w) / target_ratio[sp])
        cluster_split[cid] = chosen_sp
        split_load[chosen_sp] += w

    # Assign splits to every assay
    for assay in assays:
        src = assay["source"]
        if src == "bindingdb":
            cid = clusters[seq_to_tid[assay["target_seq"]]]
            assay["homology_cluster"] = cid
            assay["split"] = cluster_split[cid]
        elif src == "muv":
            # Hold out ALL MUV unbiased HTS assays strictly as unseen test benchmark!
            assay["homology_cluster"] = -1
            assay["split"] = "test"
        else:
            # Split whole PCBA / ToxCast assays deterministically (76% train / 12% valid / 12% test)
            assay["homology_cluster"] = -1
            b = stable_hash_int(assay["assay_id"], seed=args.seed) % 100
            if b < 12:
                assay["split"] = "test"
            elif b < 24:
                assay["split"] = "valid"
            else:
                assay["split"] = "train"

    # 2. Featurize all unique molecules in parallel
    unique_smiles = sorted({smi for a in assays for smi, _, _ in a["records"]})
    print(f"[Featurize] Extracting features for {len(unique_smiles):,} unique molecules...", flush=True)
    smi_to_mid: dict[str, int] = {}
    mol_feats_list: list[np.ndarray] = []
    mol_smiles_out: list[str] = []
    mol_scaffolds_out: list[str] = []

    chunk_size = 1024
    chunks = [unique_smiles[i:i + chunk_size] for i in range(0, len(unique_smiles), chunk_size)]
    workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res_chunk in pool.map(_featurize_chunk, chunks):
            for smi, feat, scaf in res_chunk:
                if feat is None:
                    continue
                smi_to_mid[smi] = len(mol_smiles_out)
                mol_smiles_out.append(smi)
                mol_scaffolds_out.append(scaf)
                mol_feats_list.append(feat.astype(np.float16))

    mol_features = np.stack(mol_feats_list, axis=0)  # [N_mols, MOL_FEAT_DIM] float16
    print(f"[Featurize] Molecule feature matrix shape: {mol_features.shape} ({mol_features.nbytes / 1e6:.1f} MB)", flush=True)

    # 3. Featurize all unique targets
    if target_seqs:
        target_features = np.stack([featurize_protein(s) for s in target_seqs], axis=0).astype(np.float32)
    else:
        target_features = np.zeros((0, PROT_FEAT_DIM), dtype=np.float32)

    # 4. Pack assays into compact CSR arrays
    offsets = [0]
    all_mol_ids: list[int] = []
    all_values: list[float] = []
    all_censored: list[bool] = []
    assay_meta: list[dict] = []

    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for assay in assays:
        rows = [(smi_to_mid[s], v, c) for s, v, c in assay["records"] if s in smi_to_mid]
        if len(rows) < 15:
            continue
        all_mol_ids.extend(r[0] for r in rows)
        all_values.extend(r[1] for r in rows)
        all_censored.extend(r[2] for r in rows)
        offsets.append(len(all_mol_ids))

        tid = seq_to_tid[assay["target_seq"]] if assay["target_seq"] is not None else -1
        meta_entry = {
            "assay_id": assay["assay_id"],
            "source": assay["source"],
            "metric": assay["metric"],
            "is_continuous": assay["is_continuous"],
            "split": assay["split"],
            "target_idx": tid,
            "homology_cluster": assay["homology_cluster"],
            "active_threshold": assay["active_threshold"],
            "median_year": assay["median_year"],
            "num_mols": len(rows),
        }
        assay_meta.append(meta_entry)
        split_counts[assay["split"]][assay["source"]] += 1

    # Save everything cleanly
    np.save(out_dir / "mol_features.npy", mol_features)
    np.save(out_dir / "target_features.npy", target_features)
    np.savez_compressed(
        out_dir / "assays.npz",
        offsets=np.array(offsets, dtype=np.int64),
        mol_ids=np.array(all_mol_ids, dtype=np.int32),
        values=np.array(all_values, dtype=np.float32),
        censored=np.array(all_censored, dtype=np.bool_),
    )
    (out_dir / "mol_smiles.txt").write_text("\n".join(mol_smiles_out) + "\n", encoding="utf-8")
    (out_dir / "mol_scaffolds.txt").write_text("\n".join(mol_scaffolds_out) + "\n", encoding="utf-8")
    target_meta = [
        {**target_info[s], "target_idx": i, "homology_cluster": clusters[i], "split": cluster_split[clusters[i]]}
        for i, s in enumerate(target_seqs)
    ]
    (out_dir / "target_meta.json").write_text(json.dumps(target_meta, indent=2), encoding="utf-8")
    (out_dir / "assay_meta.json").write_text(json.dumps(assay_meta, indent=2), encoding="utf-8")

    manifest = {
        "seed": args.seed,
        "num_unique_molecules": len(mol_smiles_out),
        "mol_feat_dim": MOL_FEAT_DIM,
        "num_unique_targets": len(target_seqs),
        "num_homology_clusters": n_clusters,
        "target_feat_dim": PROT_FEAT_DIM,
        "num_assays": len(assay_meta),
        "num_measurements": len(all_mol_ids),
        "split_counts": {k: dict(v) for k, v in split_counts.items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[Done] Corpus manifest:", json.dumps(manifest, indent=2), flush=True)


class BioAssayCorpus:
    """Fast memory-mapped loader for prepared bioassay corpora."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        mol_emb_path: str | Path | None = None,
        target_emb_path: str | Path | None = None,
        mol_fusion: str = "concat",
        target_fusion: str = "replace",
        extra_dir: str | Path | None = None,
    ):
        self.data_dir = Path(data_dir)
        if extra_dir:
            if isinstance(extra_dir, (list, tuple)):
                self.extra_dirs = [Path(p) for p in extra_dir if str(p).strip()]
            else:
                self.extra_dirs = [Path(p.strip()) for p in str(extra_dir).split(",") if p.strip()]
        else:
            self.extra_dirs = []
        self.extra_dir = self.extra_dirs[0] if self.extra_dirs else None
        self.manifest = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assay_meta = json.loads((self.data_dir / "assay_meta.json").read_text(encoding="utf-8"))
        self.mol_features = np.load(self.data_dir / "mol_features.npy", mmap_mode="r")
        self.target_features = np.load(self.data_dir / "target_features.npy")
        self.mol_scaffolds = (self.data_dir / "mol_scaffolds.txt").read_text(encoding="utf-8").splitlines()
        self.mol_smiles = (self.data_dir / "mol_smiles.txt").read_text(encoding="utf-8").splitlines()
        self.base_n_mols = len(self.mol_features)
        self.base_n_targets = len(self.target_features)

        self.mol_fusion = mol_fusion
        self.target_fusion = target_fusion
        # Support single path OR comma-separated multi-modal embeddings (e.g. ouroboros.npy,drugclip_512.npy)!
        if mol_emb_path:
            emb_paths = [p.strip() for p in str(mol_emb_path).split(",") if p.strip()]
            self.mol_embs = [np.load(p, mmap_mode="r") for p in emb_paths]
            self.mol_emb = self.mol_embs[0]
            self.mol_emb_paths = [Path(p) for p in emb_paths]
        else:
            self.mol_embs = []
            self.mol_emb = None
            self.mol_emb_paths = []
        if target_emb_path:
            t_paths = [p.strip() for p in str(target_emb_path).split(",") if p.strip()]
            self.target_embs = [np.load(p) for p in t_paths]
            self.target_emb = self.target_embs[0]
            self.target_emb_paths = [Path(p) for p in t_paths]
        else:
            self.target_embs = []
            self.target_emb = None
            self.target_emb_paths = []

        base_mol_dim = int(self.mol_features.shape[1])
        base_tgt_dim = int(self.target_features.shape[1]) if self.target_features.ndim == 2 else PROT_FEAT_DIM
        if self.mol_embs:
            ext_md = 0
            for em in self.mol_embs:
                if len(em) != len(self.mol_features):
                    raise ValueError(f"mol_emb rows {len(em)} != corpus mols {len(self.mol_features)}")
                ext_md += int(em.shape[1])
            self.mol_feat_dim = ext_md if mol_fusion == "replace" else base_mol_dim + ext_md
            self.chem_fp_dim = 0 if mol_fusion == "replace" else min(2048 + 167, base_mol_dim)
            self.aux_mol_dim = 0 if mol_fusion == "replace" else ext_md
        else:
            self.mol_feat_dim = base_mol_dim
            self.chem_fp_dim = min(2048 + 167, base_mol_dim)
            self.aux_mol_dim = 0

        if self.target_embs:
            ext_td = 0
            for te in self.target_embs:
                if len(te) != len(self.target_features):
                    raise ValueError(f"target_emb rows {len(te)} != corpus targets {len(self.target_features)}")
                ext_td += int(te.shape[1])
            self.target_feat_dim = ext_td if target_fusion == "replace" else base_tgt_dim + ext_td
        else:
            self.target_feat_dim = base_tgt_dim

        packed = np.load(self.data_dir / "assays.npz")
        self.offsets = packed["offsets"]
        self.mol_ids = packed["mol_ids"]
        self.values = packed["values"]
        self.censored = packed["censored"]

        # Load target_meta & homology clusters for cluster-level bootstrap and strict homology audits
        tmeta_p = self.data_dir / "target_meta.json"
        self.target_meta: list[dict] = json.loads(tmeta_p.read_text(encoding="utf-8")) if tmeta_p.exists() else []
        self.target_cluster_by_idx: dict[int, int] = {
            int(t["target_idx"]): int(t.get("cluster_id", t["target_idx"])) for t in self.target_meta
        }

        # Load optional exact per-record publication years (record_years.npz) for zero-leakage temporal splits!
        ry_path = self.data_dir / "record_years.npz"
        if ry_path.exists():
            ry = np.load(ry_path)
            self.rec_min_year: np.ndarray | None = ry["rec_min_year"]
            self.rec_max_year: np.ndarray | None = ry["rec_max_year"]
            self.rec_has_undated: np.ndarray | None = ry["rec_has_undated"]
        else:
            self.rec_min_year = None
            self.rec_max_year = None
            self.rec_has_undated = None

        # Optional strictly train-only extra augmentation pack(s) (supports 1 or comma-separated multiple packs:
        # e.g. bioassay-v2-extra,bioassay-v3-chembl37), each guarded by runtime asymmetric 4-mer containment >= 0.08!
        self.mol_feat_segs: list[tuple[int, int, np.ndarray]] = [(0, self.base_n_mols, self.mol_features)]
        self.mol_emb_segs: list[list[tuple[int, int, np.ndarray]]] = [
            [(0, self.base_n_mols, em)] for em in self.mol_embs
        ]
        self.tgt_feat_segs: list[tuple[int, int, np.ndarray]] = [(0, self.base_n_targets, self.target_features)]
        self.tgt_emb_segs: list[list[tuple[int, int, np.ndarray]]] = [
            [(0, self.base_n_targets, te)] for te in self.target_embs
        ]
        # Keep legacy attributes pointing to first extra pack for backward compatibility
        self.extra_mol_features = None
        self.extra_mol_embs: list[np.ndarray] = []
        self.extra_target_features = None
        self.extra_target_embs: list[np.ndarray] = []
        self.extra_excluded_homologous_targets: set[int] = set()
        self.total_n_mols = self.base_n_mols
        self.total_n_targets = self.base_n_targets

        forb_kmers = (
            [
                _sequence_kmers(t["sequence"], k=4)
                for t in self.target_meta
                if t.get("split") in ("valid", "test") and t.get("sequence")
            ]
            if self.target_meta
            else []
        )

        for pack_idx, ex_dir in enumerate(self.extra_dirs):
            if not (ex_dir / "extra_assays.npz").exists():
                continue
            ex_mf_path = ex_dir / "manifest.json"
            if ex_mf_path.exists():
                ex_mf = json.loads(ex_mf_path.read_text(encoding="utf-8"))
                exp_m_off = int(ex_mf.get("mol_id_offset", ex_mf.get("base_v1_mols", self.total_n_mols)))
                exp_t_off = int(ex_mf.get("target_idx_offset", ex_mf.get("base_v1_targets", self.total_n_targets)))
                if exp_m_off != self.total_n_mols or exp_t_off != self.total_n_targets:
                    raise ValueError(
                        f"Extra pack {ex_dir} offset mismatch: expected (mol={exp_m_off}, tgt={exp_t_off}), "
                        f"current corpus has (mol={self.total_n_mols}, tgt={self.total_n_targets}). "
                        f"Check comma-separated --extra-data pack ordering!"
                    )

            ex_mol_f = np.load(ex_dir / "extra_mol_features.npy", mmap_mode="r")
            ex_smis = (ex_dir / "extra_mol_smiles.txt").read_text(encoding="utf-8").splitlines()
            ex_scafs = (ex_dir / "extra_mol_scaffolds.txt").read_text(encoding="utf-8").splitlines()
            m_start = self.total_n_mols
            m_end = m_start + len(ex_mol_f)
            self.mol_feat_segs.append((m_start, m_end, ex_mol_f))
            self.mol_smiles = self.mol_smiles + ex_smis
            self.mol_scaffolds = self.mol_scaffolds + ex_scafs
            self.total_n_mols = m_end

            cur_ex_mol_embs: list[np.ndarray] = []
            for ei, ep in enumerate(self.mol_emb_paths):
                ex_p = ex_dir / f"extra_{ep.name}"
                if not ex_p.exists():
                    raise FileNotFoundError(f"Missing extra molecule embedding {ex_p} for --extra-data {ex_dir}")
                arr = np.load(ex_p, mmap_mode="r")
                self.mol_emb_segs[ei].append((m_start, m_end, arr))
                cur_ex_mol_embs.append(arr)

            ex_tgt_f = np.load(ex_dir / "extra_target_features.npy")
            t_start = self.total_n_targets
            t_end = t_start + len(ex_tgt_f)
            self.tgt_feat_segs.append((t_start, t_end, ex_tgt_f))
            self.total_n_targets = t_end

            cur_ex_tgt_embs: list[np.ndarray] = []
            for ti, tp in enumerate(self.target_emb_paths):
                ex_tp = ex_dir / f"extra_{tp.name}"
                if ex_tp.exists():
                    t_arr = np.load(ex_tp)
                else:
                    td = int(self.target_embs[ti].shape[1])
                    t_arr = np.zeros((len(ex_tgt_f), td), dtype=np.float32)
                self.tgt_emb_segs[ti].append((t_start, t_end, t_arr))
                cur_ex_tgt_embs.append(t_arr)

            if pack_idx == 0:
                self.extra_mol_features = ex_mol_f
                self.extra_mol_embs = cur_ex_mol_embs
                self.extra_target_features = ex_tgt_f
                self.extra_target_embs = cur_ex_tgt_embs

            # Runtime asymmetric 4-mer containment (>= 0.08) filter against ALL valid & test base targets!
            ex_tmeta_p = ex_dir / "extra_target_meta.json"
            if forb_kmers and ex_tmeta_p.exists():
                ex_tmeta = json.loads(ex_tmeta_p.read_text(encoding="utf-8"))
                for t in ex_tmeta:
                    seq = t.get("sequence") or ""
                    if seq and is_homologous_containment(seq, forb_kmers, k=4, containment_threshold=0.08):
                        self.extra_excluded_homologous_targets.add(int(t["target_idx"]))

            ex_meta = json.loads((ex_dir / "extra_assay_meta.json").read_text(encoding="utf-8"))
            n_ex_drop = 0
            for m in ex_meta:
                if int(m.get("target_idx", -1)) in self.extra_excluded_homologous_targets:
                    m["split"] = "excluded_homologous"
                    n_ex_drop += 1
            ex_pack = np.load(ex_dir / "extra_assays.npz")
            base_len = len(self.mol_ids)
            ex_len = len(ex_pack["mol_ids"])
            self.offsets = np.concatenate([self.offsets, ex_pack["offsets"][1:] + base_len], axis=0)
            self.mol_ids = np.concatenate([self.mol_ids, ex_pack["mol_ids"]], axis=0)
            self.values = np.concatenate([self.values, ex_pack["values"]], axis=0)
            self.censored = np.concatenate([self.censored, ex_pack["censored"]], axis=0)
            if self.rec_min_year is not None:
                self.rec_min_year = np.concatenate([self.rec_min_year, np.zeros(ex_len, dtype=np.int16)], axis=0)
                self.rec_max_year = np.concatenate([self.rec_max_year, np.zeros(ex_len, dtype=np.int16)], axis=0)
                self.rec_has_undated = np.concatenate([self.rec_has_undated, np.ones(ex_len, dtype=np.bool_)], axis=0)
            self.assay_meta = self.assay_meta + ex_meta
            print(
                f"[BioAssayCorpus+{ex_dir.name}] Total assays={len(self.assay_meta):,} (+{len(ex_meta) - n_ex_drop:,} clean train-only, "
                f"excluded {n_ex_drop} assays across {len(self.extra_excluded_homologous_targets)} 4-mer>=0.08 targets), "
                f"total mols={self.total_n_mols:,} (+{len(ex_smis):,}), "
                f"total targets={self.total_n_targets:,} (+{len(ex_tgt_f):,})",
                flush=True,
            )

    def get_assay(
        self,
        idx: int,
        *,
        max_record_year: int = 0,
        min_record_year: int = 0,
        drop_undated: bool = False,
    ) -> dict:
        meta = self.assay_meta[idx]
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
        mids = self.mol_ids[s:e]
        vals = self.values[s:e]
        cens = self.censored[s:e]
        active_thr = float(meta["active_threshold"])
        if (max_record_year > 0 or min_record_year > 0 or drop_undated) and self.rec_max_year is not None:
            keep = np.ones(e - s, dtype=np.bool_)
            if drop_undated and self.rec_has_undated is not None:
                keep &= ~self.rec_has_undated[s:e]
            if max_record_year > 0:
                keep &= (self.rec_max_year[s:e] >= 1) & (self.rec_max_year[s:e] <= max_record_year)
            if min_record_year > 0 and self.rec_min_year is not None:
                keep &= self.rec_min_year[s:e] >= min_record_year
            mids = mids[keep]
            vals = vals[keep]
            cens = cens[keep]
            # v8 P0 fix: strictly recompute active_threshold using ONLY filtered records (ZERO future quantile dependence!)
            if bool(meta.get("is_continuous", False)):
                if len(vals) >= 4:
                    q85 = float(np.quantile(vals, 0.85))
                    thr = max(6.5, min(q85, 8.0))
                    if int(((~cens) & (vals >= thr)).sum()) < 4:
                        thr = q85
                    active_thr = float(thr)
                else:
                    active_thr = 6.5
        return {
            **meta,
            "active_threshold": active_thr,
            "mol_ids": mids,
            "values": vals,
            "censored": cens,
        }

    def assay_indices(self, split: str, sources: set[str] | None = None) -> list[int]:
        out = []
        for idx, m in enumerate(self.assay_meta):
            if m["split"] != split:
                continue
            if sources is not None and m["source"] not in sources:
                continue
            out.append(idx)
        return out

    def _fetch_mol_segs(self, segs: list[tuple[int, int, np.ndarray]], mol_ids: np.ndarray) -> np.ndarray:
        if len(segs) == 1 or len(mol_ids) == 0:
            return np.asarray(segs[0][2][mol_ids], dtype=np.float32)
        mids = np.asarray(mol_ids, dtype=np.int64)
        # Fast path when all mol_ids live inside one segment (most common!)
        mn, mx = int(mids.min()), int(mids.max())
        for s, e, arr in segs:
            if mn >= s and mx < e:
                return np.asarray(arr[mids - s], dtype=np.float32)
        out = np.empty((len(mids), segs[0][2].shape[1]), dtype=np.float32)
        for s, e, arr in segs:
            mask = (mids >= s) & (mids < e)
            if np.any(mask):
                out[mask] = np.asarray(arr[mids[mask] - s], dtype=np.float32)
        return out

    def get_mol_feats(self, mol_ids: np.ndarray) -> np.ndarray:
        if not self.mol_embs:
            return self._fetch_mol_segs(self.mol_feat_segs, mol_ids)
        parts = []
        if self.mol_fusion != "replace":
            parts.append(self._fetch_mol_segs(self.mol_feat_segs, mol_ids))
        for ei in range(len(self.mol_embs)):
            ext = self._fetch_mol_segs(self.mol_emb_segs[ei], mol_ids)
            ext = np.nan_to_num(ext, nan=0.0, posinf=0.0, neginf=0.0)
            norms = np.linalg.norm(ext, axis=-1, keepdims=True)
            parts.append(ext / np.maximum(norms, 1e-6))
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)

    def _fetch_tgt_segs(self, segs: list[tuple[int, int, np.ndarray]], target_idx: int) -> np.ndarray:
        for s, e, arr in segs:
            if s <= target_idx < e:
                return np.asarray(arr[target_idx - s], dtype=np.float32)
        raise IndexError(f"target_idx {target_idx} out of bounds [0, {self.total_n_targets})")

    def get_target_feat(self, target_idx: int) -> np.ndarray:
        if target_idx < 0 or target_idx >= self.total_n_targets:
            return np.zeros(self.target_feat_dim, dtype=np.float32)
        base = self._fetch_tgt_segs(self.tgt_feat_segs, target_idx)
        if not self.target_embs:
            return base
        parts = [] if self.target_fusion == "replace" else [base]
        for ti in range(len(self.target_embs)):
            raw = self._fetch_tgt_segs(self.tgt_emb_segs[ti], target_idx)
            ext = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            # Preserve optional multi-block norm (e.g. 128-d ESM2 + 128-d 3D + 2-d quality flags)
            # NOTE: legacy v6-v9 passed [128-d ESM2 | 128-d 3D] normalized jointly; keep exact behavior for <=256-d,
            # and preserve trailing [is_holo, conf] flags un-distorted for 258-d v10 target embeddings!
            if ext.shape[0] == 258:
                esm_p = ext[:128]
                p3d_p = ext[128:256]
                flg_p = ext[256:258]
                en = float(np.linalg.norm(esm_p))
                pn = float(np.linalg.norm(p3d_p))
                if en > 1e-6:
                    esm_p = esm_p / en
                if pn > 1e-6:
                    p3d_p = p3d_p / pn
                ext = np.concatenate([esm_p, p3d_p, flg_p], axis=0)
            else:
                nrm = float(np.linalg.norm(ext))
                if nrm > 1e-6:
                    ext = ext / nrm
            parts.append(ext)
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)


def encode_feedback_array(
    values: np.ndarray,
    is_continuous: bool,
    *,
    drop_anchor: bool = False,
) -> np.ndarray:
    """Convert raw experimental values into scale-invariant 4-d feedback features [K, 4]."""
    k = len(values)
    fb = np.zeros((k, 4), dtype=np.float32)
    if k == 0:
        return fb
    if not is_continuous:
        fb[:, 0] = 0.0
        pos = (values > 0.5).astype(np.float32)
        fb[:, 1] = pos
        fb[:, 2] = 2.0 * pos - 1.0  # -1 for neg, +1 for pos
        fb[:, 3] = pos
        return fb

    fb[:, 0] = 1.0
    if k == 1:
        fb[:, 1] = 0.5
        fb[:, 2] = 0.0
    else:
        # Exact average-rank within-context quantile in [0, 1] (100% scale/unit AND tied-value permutation invariant!)
        from scipy.stats import rankdata

        avg_ranks = rankdata(np.asarray(values, dtype=np.float64), method="average")
        fb[:, 1] = ((avg_ranks - 1.0) / max(k - 1, 1)).astype(np.float32)
        std = float(np.std(values))
        if std > 1e-4:
            fb[:, 2] = np.clip((values - float(np.mean(values))) / std, -3.0, 3.0)
        else:
            fb[:, 2] = 0.0
    if drop_anchor:
        fb[:, 3] = -1.0  # explicit sentinel for unit-free assay without absolute pActivity anchor
    else:
        # Soft pActivity anchor normalized from [4.0, 10.0] -> [0, 1]
        fb[:, 3] = np.clip((values - 4.0) / 6.0, 0.0, 1.0)
    return fb


def compute_litpcba_exclusions(
    data_dir: str | Path,
    litpcba_dir: str | Path,
    homology_thr: float = 0.08,
    extra_dir: str | Path | None = None,
) -> tuple[set[int], set[int]]:
    """Compute strictly zero-leakage (excluded_mol_ids, excluded_target_idxs) against LIT-PCBA
    using exact asymmetric 4-mer containment >= homology_thr (0.08) + exact SMILES overlap."""
    import tarfile

    data_p = Path(data_dir)
    lit_p = Path(litpcba_dir)
    lit_smiles = set(json.loads((lit_p / "mol_smiles.json").read_text(encoding="utf-8")))
    corpus_smiles = (data_p / "mol_smiles.txt").read_text(encoding="utf-8").splitlines()
    extra_paths = (
        [Path(p.strip()) for p in str(extra_dir).split(",") if p.strip()]
        if extra_dir
        else []
    )
    for ep in extra_paths:
        if (ep / "extra_mol_smiles.txt").exists():
            corpus_smiles = corpus_smiles + (ep / "extra_mol_smiles.txt").read_text(encoding="utf-8").splitlines()
    excl_mols = {i for i, s in enumerate(corpus_smiles) if s in lit_smiles}

    # Extract exact LIT-PCBA protein sequences from manifest OR raw LIT-PCBA_full_data.tgz
    lit_manifest = json.loads((lit_p / "manifest.json").read_text(encoding="utf-8"))
    lit_seqs = [t["sequence"] for t in lit_manifest.get("targets", []) if t.get("sequence")]
    tgz_candidates = [lit_p.parent / "raw_vs" / "LIT-PCBA_full_data.tgz", Path("artifacts/raw_vs/LIT-PCBA_full_data.tgz")]
    if not lit_seqs:
        for tgz_p in tgz_candidates:
            if tgz_p.exists():
                from .benchmark_vs_libraries import extract_sequence_from_mol2, parse_mol2_atoms

                by_tgt: dict[str, str] = {}
                with tarfile.open(tgz_p, "r:gz") as tf:
                    for m in tf.getmembers():
                        if m.isfile() and m.name.endswith("_protein.mol2") and "/" in m.name:
                            tname = m.name.split("/", 1)[0]
                            _, _, pr = parse_mol2_atoms(tf.extractfile(m).read().decode("utf-8", errors="replace"))
                            seq = extract_sequence_from_mol2(pr)
                            if len(seq) > len(by_tgt.get(tname, "")):
                                by_tgt[tname] = seq
                lit_seqs = [s for s in by_tgt.values() if s]
                break

    excl_targets: set[int] = set()
    tmeta_all: list[dict] = []
    tmeta_path = data_p / "target_meta.json"
    if tmeta_path.exists():
        tmeta_all.extend(json.loads(tmeta_path.read_text(encoding="utf-8")))
    for ep in extra_paths:
        if (ep / "extra_target_meta.json").exists():
            tmeta_all.extend(json.loads((ep / "extra_target_meta.json").read_text(encoding="utf-8")))
    if tmeta_all:
        lit_names = {t["target"].split("_")[0].upper() for t in lit_manifest.get("targets", [])}
        lit_kmers = [_sequence_kmers(s, k=4) for s in lit_seqs if s]
        for t in tmeta_all:
            tidx = int(t["target_idx"])
            tname_u = (t.get("name") or "").upper()
            if any(ln in tname_u for ln in lit_names):
                excl_targets.add(tidx)
                continue
            if lit_kmers and t.get("sequence"):
                if is_homologous_containment(t["sequence"], lit_kmers, k=4, containment_threshold=homology_thr):
                    excl_targets.add(tidx)
    return excl_mols, excl_targets


class AssayEpisodeDataset(Dataset):
    """Multi-regime episode sampler for Stage 1 unified in-context pretraining.

    Mixes:
      - t=0 target-only open-loop screening (DrugCLIP regime)
      - Uniform random context K in [1, max_ctx]
      - Top-K Extrapolation (hides top 15% actives from context)
      - Hard-Negative Activity-Cliff Contrast (injects high-similarity weak/inactive analogs)
      - Random target-prior dropping (p_drop_target) for pocket-free generalization
    """

    def __init__(
        self,
        corpus: BioAssayCorpus,
        split: str = "train",
        *,
        episodes_per_epoch: int = 8000,
        max_ctx: int = 64,
        n_cand: int = 64,
        p_zero_shot: float = 0.15,
        p_drop_target: float = 0.25,
        exclude_mol_ids: set[int] | None = None,
        exclude_target_idxs: set[int] | None = None,
        max_train_year: int = 0,
        n_bg_decoys: int = 0,
        p_binarize_cont: float = 0.0,
        exclude_hist_neg_from_cand: bool = False,
        max_train_assays: int = 0,
        rag_bank=None,
        max_aux: int = 16,
        p_aux_dropout: float = 0.25,
        seed: int = 42,
    ):
        self.corpus = corpus
        self.split = split
        self.exclude_mol_ids = exclude_mol_ids or set()
        self.exclude_target_idxs = exclude_target_idxs or set()
        self.max_train_year = int(max_train_year)
        self.strict_record_temporal = (self.max_train_year > 0) and (corpus.rec_max_year is not None)
        self.n_bg_decoys = int(n_bg_decoys)
        self.p_binarize_cont = float(p_binarize_cont)
        self.exclude_hist_neg_from_cand = bool(exclude_hist_neg_from_cand)
        self.max_train_assays = int(max_train_assays)
        self.rag_bank = rag_bank
        self.max_aux = int(max_aux)
        self.p_aux_dropout = float(p_aux_dropout)
        raw_indices = corpus.assay_indices(split)
        if self.max_train_year > 0 and split == "train":
            before = len(raw_indices)
            if self.strict_record_temporal:
                kept = []
                for idx in raw_indices:
                    a = corpus.get_assay(idx, max_record_year=self.max_train_year, drop_undated=True)
                    if len(a["mol_ids"]) >= 12:
                        kept.append(idx)
                raw_indices = kept
                print(
                    f"[StrictRecordTemporal-Filter:train<={self.max_train_year}] Retained {len(raw_indices)}/{before} assays (0 undated, 0 post-{self.max_train_year} records)",
                    flush=True,
                )
            else:
                raw_indices = [
                    idx for idx in raw_indices
                    if int(corpus.assay_meta[idx].get("median_year", 0) or 0) <= self.max_train_year
                ]
                print(
                    f"[Temporal-Filter:train<={self.max_train_year}] Retained {len(raw_indices)}/{before} assays",
                    flush=True,
                )
        if self.exclude_mol_ids or self.exclude_target_idxs:
            self.indices = []
            for idx in raw_indices:
                meta = corpus.assay_meta[idx]
                if int(meta["target_idx"]) in self.exclude_target_idxs:
                    continue
                a = corpus.get_assay(
                    idx,
                    max_record_year=self.max_train_year if self.strict_record_temporal else 0,
                    drop_undated=self.strict_record_temporal,
                )
                keep_n = sum(1 for m in a["mol_ids"] if int(m) not in self.exclude_mol_ids)
                if keep_n >= 12:
                    self.indices.append(idx)
            print(
                f"[ZeroLeak-Filter:{split}] Retained {len(self.indices)}/{len(raw_indices)} assays "
                f"(excluded {len(self.exclude_mol_ids):,} mols, {len(self.exclude_target_idxs):,} targets)",
                flush=True,
            )
        else:
            self.indices = raw_indices
        # Optional deterministic Assay Scaling Law cap (preserves exact source distribution proportions!)
        if self.max_train_assays > 0 and split == "train" and len(self.indices) > self.max_train_assays:
            rng_cap = np.random.default_rng(seed + 99991)
            by_src_cap: dict[str, list[int]] = defaultdict(list)
            for idx in self.indices:
                by_src_cap[corpus.assay_meta[idx]["source"]].append(idx)
            total_avail = len(self.indices)
            kept_cap: list[int] = []
            for s_name in sorted(by_src_cap.keys()):
                s_list = by_src_cap[s_name]
                alloc = max(1, int(round(self.max_train_assays * (len(s_list) / total_avail))))
                alloc = min(alloc, len(s_list))
                kept_cap.extend(rng_cap.choice(s_list, size=alloc, replace=False).tolist())
            if len(kept_cap) > self.max_train_assays:
                kept_cap = rng_cap.choice(kept_cap, size=self.max_train_assays, replace=False).tolist()
            self.indices = sorted(int(x) for x in kept_cap)
            print(f"[AssayScalingLaw:{split}] Stratified subsample -> {len(self.indices):,} / {total_avail:,} assays", flush=True)
        if not self.indices:
            raise ValueError(f"No assays found for split={split}")
        self.episodes_per_epoch = episodes_per_epoch
        self.max_ctx = max_ctx
        self.n_cand = n_cand
        self.p_zero_shot = p_zero_shot
        self.p_drop_target = p_drop_target
        self.base_seed = seed

        # Build strictly train-only background decoy molecule pool (ZERO test/excluded/future molecules!)
        self.bg_mol_pool: np.ndarray | None = None
        if self.n_bg_decoys > 0:
            bg_set: set[int] = set()
            for idx in self.indices:
                a = corpus.get_assay(
                    idx,
                    max_record_year=self.max_train_year if self.strict_record_temporal else 0,
                    drop_undated=self.strict_record_temporal,
                )
                for m in a["mol_ids"]:
                    mi = int(m)
                    if mi not in self.exclude_mol_ids:
                        bg_set.add(mi)
            self.bg_mol_pool = np.array(sorted(bg_set), dtype=np.int32)
            print(f"[CrossLib-Decoys:{split}] Built strictly train-only decoy pool: {len(self.bg_mol_pool):,} unique mols", flush=True)

        # Domain-Balanced Source Sampling: allocate 70% continuous / 30% binary when both domains exist,
        # and cap per-source sqrt weight at sqrt(1500) so massive ChEMBL continuous packs (26K+) never
        # starve BindingDB, PCBA, ToxCast, or PubChem HTS binary screens!
        by_source: dict[str, list[int]] = defaultdict(list)
        for idx in self.indices:
            by_source[corpus.assay_meta[idx]["source"]].append(idx)
        self.sources = sorted(by_source.keys())
        self.by_source = by_source
        cont_srcs = [s for s in self.sources if bool(corpus.assay_meta[by_source[s][0]]["is_continuous"])]
        bin_srcs = [s for s in self.sources if not bool(corpus.assay_meta[by_source[s][0]]["is_continuous"])]
        if cont_srcs and bin_srcs:
            c_raw = {s: math.sqrt(min(len(by_source[s]), 1500)) for s in cont_srcs}
            b_raw = {s: math.sqrt(min(len(by_source[s]), 1000)) for s in bin_srcs}
            c_tot = sum(c_raw.values())
            b_tot = sum(b_raw.values())
            probs = [
                (0.70 * c_raw[s] / c_tot) if s in c_raw else (0.30 * b_raw[s] / b_tot)
                for s in self.sources
            ]
            self.source_probs = np.array(probs, dtype=np.float64)
            self.source_probs /= self.source_probs.sum()
        else:
            raw_w = np.array([math.sqrt(min(len(by_source[s]), 1500)) for s in self.sources], dtype=np.float64)
            self.source_probs = raw_w / raw_w.sum()

    def __len__(self) -> int:
        return self.episodes_per_epoch

    def __getitem__(self, item: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.base_seed + item * 1000003 + random.randrange(1 << 30) if self.split == "train" else self.base_seed + item)
        src = str(rng.choice(self.sources, p=self.source_probs))
        assay_idx = int(rng.choice(self.by_source[src]))
        assay = self.corpus.get_assay(
            assay_idx,
            max_record_year=self.max_train_year if self.strict_record_temporal else 0,
            drop_undated=self.strict_record_temporal,
        )

        mol_ids = assay["mol_ids"]
        values = assay["values"]
        censored = assay["censored"]
        if self.exclude_mol_ids:
            keep_m = np.array([int(m) not in self.exclude_mol_ids for m in mol_ids], dtype=np.bool_)
            mol_ids = mol_ids[keep_m]
            values = values[keep_m]
            censored = censored[keep_m]
        is_cont = bool(assay["is_continuous"])
        n_total = len(mol_ids)
        has_target_avail = assay["target_idx"] >= 0

        # v7: Convert p_binarize_cont fraction of target-bearing continuous assays into
        # target+3D-paired binary screening tasks using FIXED physical cutoff pActivity >= 6.5 (<=316 nM)!
        # Solves zero target+3D binary supervision in v6 (which caused LIT-PCBA 3D OOD reversal!).
        if is_cont and has_target_avail and self.p_binarize_cont > 0.0 and rng.random() < self.p_binarize_cont:
            bin_vals = ((values >= 6.5) & (~censored)).astype(np.float32)
            if int(bin_vals.sum()) >= 4 and int((bin_vals <= 0.5).sum()) >= 8:
                values = bin_vals
                is_cont = False

        # Decide regime: t=0 target-only vs feedback context
        use_zero_shot = has_target_avail and (rng.random() < self.p_zero_shot)
        if use_zero_shot:
            k_ctx = 0
            has_target = True
        else:
            max_k = min(self.max_ctx, max(1, n_total - 10))
            # Log-uniform context length so the model masters small (1..8) AND large (32..64) histories
            k_ctx = int(round(math.exp(rng.uniform(0.0, math.log(max(max_k, 1) + 1e-6)))))
            k_ctx = max(1, min(k_ctx, max_k))
            has_target = has_target_avail and (rng.random() >= self.p_drop_target)

        regime_draw = rng.random()
        all_idx = np.arange(n_total)

        if k_ctx == 0:
            ctx_local = np.empty(0, dtype=np.int64)
            rem_local = all_idx
        elif is_cont and regime_draw < 0.25:
            # Regime 1: Pure Failure-Cluster Falsification (0 actives in context: a failed scaffold cluster!)
            weak_pool = np.where(values < float(assay["active_threshold"]))[0]
            if len(weak_pool) >= k_ctx + 8:
                cand_w = rng.choice(weak_pool, size=256, replace=False) if len(weak_pool) > 256 else weak_pool
                seed_w = int(rng.choice(cand_w))
                seed_f = self.corpus.get_mol_feats(mol_ids[seed_w:seed_w + 1])[0]
                wf = self.corpus.get_mol_feats(mol_ids[cand_w])
                sims = wf @ seed_f / (np.linalg.norm(wf, axis=1) * (np.linalg.norm(seed_f) + 1e-6) + 1e-6)
                n_cluster = min(len(cand_w), max(2, int(round(k_ctx * 0.7))))
                cluster_neg = cand_w[np.argsort(-sims)[:n_cluster]]
                rem_w = np.setdiff1d(weak_pool, cluster_neg, assume_unique=True)
                n_extra = min(len(rem_w), max(0, k_ctx - len(cluster_neg)))
                extra_neg = rng.choice(rem_w, size=n_extra, replace=False) if n_extra > 0 else np.empty(0, dtype=np.int64)
                ctx_local = np.concatenate([cluster_neg, extra_neg])
                rng.shuffle(ctx_local)
                rem_local = np.setdiff1d(all_idx, ctx_local, assume_unique=True)
            else:
                perm = rng.permutation(n_total)
                ctx_local, rem_local = perm[:k_ctx], perm[k_ctx:]
        elif is_cont and regime_draw < 0.55:
            # Regime 2: Top-K Extrapolation — hide top 20% potent molecules from context!
            thr = float(np.quantile(values, 0.80))
            low_pool = np.where(values < thr)[0]
            if len(low_pool) >= k_ctx + 4:
                ctx_local = rng.choice(low_pool, size=k_ctx, replace=False)
                rem_local = np.setdiff1d(all_idx, ctx_local, assume_unique=True)
            else:
                perm = rng.permutation(n_total)
                ctx_local, rem_local = perm[:k_ctx], perm[k_ctx:]
        elif (not is_cont) and regime_draw < 0.75:
            # Regime 3: Binary HTS with realistic failure-cluster / all-negative or mixed pos+neg history
            pos_all = np.where(values > 0.5)[0]
            neg_all = np.where(values <= 0.5)[0]
            if rng.random() < 0.35 and len(neg_all) >= k_ctx + 8:
                # 50% clustered false-positive failures, 50% random all-negative early rounds
                if rng.random() < 0.50:
                    cand_n = rng.choice(neg_all, size=256, replace=False) if len(neg_all) > 256 else neg_all
                    seed_n = int(rng.choice(cand_n))
                    seed_f = self.corpus.get_mol_feats(mol_ids[seed_n:seed_n + 1])[0]
                    nf = self.corpus.get_mol_feats(mol_ids[cand_n])
                    sims = nf @ seed_f / (np.linalg.norm(nf, axis=1) * (np.linalg.norm(seed_f) + 1e-6) + 1e-6)
                    ctx_local = cand_n[np.argsort(-sims)[:k_ctx]]
                else:
                    ctx_local = rng.choice(neg_all, size=k_ctx, replace=False)
            else:
                n_pos_ctx = min(len(pos_all) // 2, max(1, int(round(k_ctx * rng.uniform(0.05, 0.35)))))
                n_neg_ctx = min(len(neg_all) - 4, k_ctx - n_pos_ctx)
                n_pos_ctx = max(0, min(n_pos_ctx, len(pos_all) - 2))
                n_neg_ctx = max(0, min(n_neg_ctx, len(neg_all) - 2))
                p_sel = rng.choice(pos_all, size=n_pos_ctx, replace=False) if n_pos_ctx > 0 else np.empty(0, dtype=np.int64)
                n_sel = rng.choice(neg_all, size=n_neg_ctx, replace=False) if n_neg_ctx > 0 else np.empty(0, dtype=np.int64)
                ctx_local = np.concatenate([p_sel, n_sel])
                rng.shuffle(ctx_local)
            rem_local = np.setdiff1d(all_idx, ctx_local, assume_unique=True)
        elif is_cont and regime_draw < 0.80 and n_total >= k_ctx + 12:
            # Regime 3: Hard-Negative Activity-Cliff Contrast (high-similarity weak analogs in context!)
            top_idx = int(rng.choice(np.where(values >= np.quantile(values, 0.85))[0]))
            weak_pool = np.where(values <= np.quantile(values, 0.45))[0]
            weak_pool = weak_pool[weak_pool != top_idx]
            if len(weak_pool) >= 4:
                # Pick closest weak molecules in feature space (true activity-cliff negatives!)
                anchor_f = self.corpus.get_mol_feats(mol_ids[top_idx:top_idx + 1])[0]
                weak_f = self.corpus.get_mol_feats(mol_ids[weak_pool])
                sims = weak_f @ anchor_f / (np.linalg.norm(weak_f, axis=1) * (np.linalg.norm(anchor_f) + 1e-6) + 1e-6)
                n_hard = min(len(weak_pool), max(2, k_ctx // 3))
                hard_local = weak_pool[np.argsort(-sims)[:n_hard]]
                other_pool = np.setdiff1d(all_idx, np.append(hard_local, top_idx), assume_unique=True)
                n_rest = min(len(other_pool), max(0, k_ctx - len(hard_local)))
                rest_local = rng.choice(other_pool, size=n_rest, replace=False) if n_rest > 0 else np.empty(0, dtype=np.int64)
                ctx_local = np.concatenate([hard_local, rest_local])
                rng.shuffle(ctx_local)
                rem_local = np.setdiff1d(all_idx, ctx_local, assume_unique=True)
            else:
                perm = rng.permutation(n_total)
                ctx_local, rem_local = perm[:k_ctx], perm[k_ctx:]
        else:
            perm = rng.permutation(n_total)
            ctx_local, rem_local = perm[:k_ctx], perm[k_ctx:]

        # Sample candidate query batch (ensuring positives + negatives for binary assays!)
        if not is_cont:
            rem_pos = rem_local[values[rem_local] > 0.5]
            rem_neg = rem_local[values[rem_local] <= 0.5]
            n_q_pos = min(len(rem_pos), max(2, self.n_cand // 4))
            if self.exclude_hist_neg_from_cand:
                # v7: Strictly UNOBSERVED candidates only! Zero shortcut for Context-Delta Margin Loss!
                n_q_neg = min(len(rem_neg), max(1, self.n_cand - n_q_pos))
                q_pos = rng.choice(rem_pos, size=n_q_pos, replace=False) if n_q_pos > 0 else np.empty(0, dtype=np.int64)
                q_neg = rng.choice(rem_neg, size=n_q_neg, replace=False) if n_q_neg > 0 else np.empty(0, dtype=np.int64)
                cand_local = np.concatenate([q_pos, q_neg])
                hnw = np.ones(len(cand_local), dtype=np.float32)
            else:
                ctx_neg = ctx_local[values[ctx_local] <= 0.5] if len(ctx_local) > 0 else np.empty(0, dtype=np.int64)
                n_hist_neg = min(len(ctx_neg), 4, max(0, self.n_cand - n_q_pos - 4))
                n_q_neg = min(len(rem_neg), max(1, self.n_cand - n_q_pos - n_hist_neg))

                q_pos = rng.choice(rem_pos, size=n_q_pos, replace=False) if n_q_pos > 0 else np.empty(0, dtype=np.int64)
                q_neg = rng.choice(rem_neg, size=n_q_neg, replace=False) if n_q_neg > 0 else np.empty(0, dtype=np.int64)
                q_hneg = rng.choice(ctx_neg, size=n_hist_neg, replace=False) if n_hist_neg > 0 else np.empty(0, dtype=np.int64)
                cand_local = np.concatenate([q_pos, q_neg, q_hneg])
                hnw = np.concatenate([
                    np.ones(len(q_pos), dtype=np.float32),
                    np.ones(len(q_neg), dtype=np.float32),
                    np.full(len(q_hneg), 3.0, dtype=np.float32),
                ])
        else:
            if len(rem_local) > self.n_cand:
                cand_local = rng.choice(rem_local, size=self.n_cand, replace=False)
            else:
                cand_local = rem_local
            hnw = np.ones(len(cand_local), dtype=np.float32)

        # Pad context and candidates to fixed shapes
        ctx_feats = np.zeros((self.max_ctx, self.corpus.mol_feat_dim), dtype=np.float32)
        ctx_fb = np.zeros((self.max_ctx, 4), dtype=np.float32)
        ctx_mask = np.zeros(self.max_ctx, dtype=np.bool_)
        actual_k = min(len(ctx_local), self.max_ctx)
        if actual_k > 0:
            ctx_local = ctx_local[:actual_k]
            ctx_feats[:actual_k] = self.corpus.get_mol_feats(mol_ids[ctx_local])
            ctx_fb[:actual_k] = encode_feedback_array(
                values[ctx_local],
                is_continuous=is_cont,
                drop_anchor=bool(rng.random() < 0.15),
            )
            ctx_mask[:actual_k] = True

        cand_feats = np.zeros((self.n_cand, self.corpus.mol_feat_dim), dtype=np.float32)
        cand_labels = np.zeros(self.n_cand, dtype=np.float32)
        cand_mask = np.zeros(self.n_cand, dtype=np.bool_)
        hard_neg_weight = np.ones(self.n_cand, dtype=np.float32)
        actual_n = min(len(cand_local), self.n_cand)
        if actual_n > 0:
            cand_local = cand_local[:actual_n]
            cand_feats[:actual_n] = self.corpus.get_mol_feats(mol_ids[cand_local])
            cand_labels[:actual_n] = values[cand_local]
            cand_mask[:actual_n] = True
            hard_neg_weight[:actual_n] = hnw[:actual_n]

        target_feats = self.corpus.get_target_feat(assay["target_idx"]) if has_target else np.zeros(self.corpus.target_feat_dim, dtype=np.float32)

        # True iff this episode has >= 2 historical failures and ZERO active/positive observations!
        if actual_k >= 2:
            ctx_vals = values[ctx_local]
            ctx_has_no_pos = bool(np.all(ctx_vals < float(assay["active_threshold"]))) if is_cont else bool(np.all(ctx_vals <= 0.5))
        else:
            ctx_has_no_pos = False

        out_item = {
            "ctx_feats": ctx_feats,
            "ctx_fb": ctx_fb,
            "ctx_mask": ctx_mask,
            "cand_feats": cand_feats,
            "cand_labels": cand_labels,
            "cand_mask": cand_mask,
            "hard_neg_weight": hard_neg_weight,
            "target_feats": target_feats,
            "target_idx": np.int64(assay["target_idx"]),
            "has_target": np.bool_(has_target),
            "assay_is_cont": np.bool_(is_cont),
            "ctx_has_no_pos": np.bool_(ctx_has_no_pos),
        }
        if self.rag_bank is not None:
            if self.split == "train" and rng.random() < self.p_aux_dropout:
                aux_feats = np.zeros((self.max_aux, self.corpus.mol_feat_dim), dtype=np.float32)
                aux_fb = np.zeros((self.max_aux, 5), dtype=np.float32)
                aux_mask = np.zeros(self.max_aux, dtype=np.bool_)
            else:
                aux_feats, aux_fb, aux_mask = self.rag_bank.retrieve_for_train_episode(
                    assay_idx=assay_idx,
                    has_target=has_target,
                    ctx_feats=ctx_feats,
                    ctx_fb=ctx_fb,
                    ctx_mask=ctx_mask,
                    max_tokens=self.max_aux,
                    rng=rng,
                )
            out_item["aux_feats"] = aux_feats
            out_item["aux_fb"] = aux_fb
            out_item["aux_mask"] = aux_mask
        if self.n_bg_decoys > 0 and self.bg_mol_pool is not None and len(self.bg_mol_pool) > self.n_bg_decoys:
            assay_m_set = set(int(m) for m in mol_ids)
            picks = rng.choice(self.bg_mol_pool, size=self.n_bg_decoys + 8, replace=False)
            bg_mids = np.array([int(m) for m in picks if int(m) not in assay_m_set][: self.n_bg_decoys], dtype=np.int32)
            if len(bg_mids) < self.n_bg_decoys:
                bg_mids = picks[: self.n_bg_decoys]
            out_item["bg_feats"] = self.corpus.get_mol_feats(bg_mids)
        return out_item


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build leak-free real experimental bioassay corpus for MolLoop")
    p.add_argument("--bindingdb", type=str, default="", help="Path to BindingDB_All.tsv")
    p.add_argument("--unimol-dir", type=str, default="", help="Path to UniMol/molecular_property_prediction")
    p.add_argument("--hts-datasets", nargs="*", default=["pcba", "muv", "toxcast"], help="HTS datasets inside unimol-dir")
    p.add_argument("--output", type=str, required=True, help="Output directory under artifacts/")
    p.add_argument("--max-bdb-rows", type=int, default=0, help="Optional cap on scanned BindingDB rows (0 = full)")
    p.add_argument("--min-assay-mols", type=int, default=30)
    p.add_argument("--max-assay-mols", type=int, default=1500)
    p.add_argument("--max-hts-neg", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    build_corpus(parse_args())
