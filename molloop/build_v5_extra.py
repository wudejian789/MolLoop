from __future__ import annotations

import argparse
import json
import math
import pickle
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .chemistry import (
    MOL_FEAT_DIM,
    PROT_FEAT_DIM,
    _sequence_kmers,
    clean_protein_sequence,
    featurize_molecule,
    featurize_protein,
    generic_scaffold,
    is_homologous_containment,
    stable_hash_int,
    standardize_smiles,
)
from .data import load_unimol_hts_assays, parse_bindingdb_affinity


def _std_chunk(smis: list[str]) -> list[str | None]:
    return [standardize_smiles(s) for s in smis]


def _feat_chunk(smis: list[str]) -> list[tuple[str, np.ndarray | None, str]]:
    out = []
    for s in smis:
        f = featurize_molecule(s)
        sc = generic_scaffold(s) if f is not None else "invalid"
        out.append((s, f, sc))
    return out


def _is_homologous_to_any(seq: str, forbidden_kmers: list[set[str]], thr: float = 0.08) -> bool:
    return is_homologous_containment(seq, forbidden_kmers, k=4, containment_threshold=thr)


def harvest_extra_bindingdb(
    tsv_path: Path,
    existing_assay_ids: set[str],
    forbidden_kmers: list[set[str]],
    *,
    min_mols: int = 12,
    max_mols: int = 1500,
    seed: int = 42,
) -> tuple[list[dict], dict[str, dict]]:
    """Harvest all real ChEMBL/Patent/BindingDB assays omitted by bioassay-v1:
      - single-chain targets with 12..29 mols (or pooled across Ki/IC50/Kd/EC50)
      - multi-chain protein complex targets with >= 12 mols
    Strictly drops ANY protein with 4-mer Jaccard >= 0.25 to ANY valid/test target in bioassay-v1!
    """
    print(f"[Extra-BDB] Streaming {tsv_path} ...", flush=True)
    grouped: dict[tuple[str, str], dict[str, list[tuple[float, bool]]]] = defaultdict(lambda: defaultdict(list))
    target_info: dict[str, dict] = {}
    metric_cols = [(8, "Ki"), (9, "IC50"), (10, "Kd"), (11, "EC50")]

    with tsv_path.open("r", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= 44:
                continue
            chains = parts[39].strip()
            raw_smi = parts[1].strip()
            if not raw_smi or len(raw_smi) > 220 or "." in raw_smi:
                continue
            seq = clean_protein_sequence(parts[40])
            if len(seq) < 50 or len(seq) > 3500:
                continue
            chosen = None
            for col_idx, mname in metric_cols:
                parsed = parse_bindingdb_affinity(parts[col_idx])
                if parsed is not None:
                    chosen = (mname, parsed[0], parsed[1])
                    break
            if chosen is None:
                continue
            mname, pact, is_cens = chosen
            tag = mname if chains == "1" else f"{mname}_mc"
            grouped[(seq, tag)][raw_smi].append((pact, is_cens))
            if seq not in target_info:
                target_info[seq] = {
                    "sequence": seq,
                    "name": parts[6].strip()[:120],
                    "uniprot": parts[44].strip(),
                }

    # Filter candidate keys: >= min_mols raw molecules, NOT already in bioassay-v1, NOT homologous to valid/test!
    seq_homol_cache: dict[str, bool] = {}
    cand_keys = []
    skipped_existing = 0
    skipped_homol = 0
    for seq, tag in grouped:
        if len(grouped[(seq, tag)]) < min_mols:
            continue
        base_mname = tag.replace("_mc", "")
        aid_v1 = f"bdb_{stable_hash_int(seq + ':' + base_mname, seed=1) % 10**9}_{base_mname}"
        if tag == base_mname and aid_v1 in existing_assay_ids:
            skipped_existing += 1
            continue
        if seq not in seq_homol_cache:
            seq_homol_cache[seq] = _is_homologous_to_any(seq, forbidden_kmers, thr=0.25)
        if seq_homol_cache[seq]:
            skipped_homol += 1
            continue
        cand_keys.append((seq, tag))

    print(
        f"[Extra-BDB] Candidate new assays={len(cand_keys):,} "
        f"(skipped_existing={skipped_existing:,}, skipped_homologous_to_val_test={skipped_homol:,})",
        flush=True,
    )

    unique_raw = sorted({raw for k in cand_keys for raw in grouped[k]})
    std_map: dict[str, str] = {}
    chunks = [unique_raw[i : i + 2048] for i in range(0, len(unique_raw), 2048)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for ch, res in zip(chunks, ex.map(_std_chunk, chunks)):
            for raw, cs in zip(ch, res):
                if cs is not None:
                    std_map[raw] = cs

    rng = random.Random(seed)
    assays: list[dict] = []
    used_targets: dict[str, dict] = {}
    for seq, tag in cand_keys:
        canon_vals: dict[str, list[tuple[float, bool]]] = defaultdict(list)
        for raw, vals in grouped[(seq, tag)].items():
            smi = std_map.get(raw)
            if smi is not None:
                canon_vals[smi].extend(vals)
        records = []
        for smi, vals in canon_vals.items():
            pacts = [v[0] for v in vals]
            if max(pacts) - min(pacts) > 1.5:
                continue
            records.append((smi, float(np.median(pacts)), all(v[1] for v in vals)))
        if len(records) < min_mols:
            continue
        vals_arr = np.array([r[1] for r in records], dtype=np.float32)
        if float(vals_arr.std()) < 0.35:
            continue
        if len(records) > max_mols:
            records.sort(key=lambda x: x[1])
            idx = np.linspace(0, len(records) - 1, max_mols).round().astype(int)
            records = [records[i] for i in idx]
            rng.shuffle(records)

        q85 = float(np.quantile([r[1] for r in records], 0.85))
        active_thr = max(6.5, min(q85, 8.0))
        if sum(1 for r in records if (not r[2]) and r[1] >= active_thr) < 2:
            active_thr = q85
        if sum(1 for r in records if (not r[2]) and r[1] >= active_thr) < 2:
            continue

        used_targets[seq] = target_info[seq]
        assays.append({
            "assay_id": f"bdbx_{stable_hash_int(seq + ':' + tag, seed=7) % 10**9}_{tag}",
            "source": "bindingdb_extra",
            "metric": tag,
            "is_continuous": True,
            "target_seq": seq,
            "active_threshold": active_thr,
            "median_year": 0,
            "records": records,
        })

    print(f"[Extra-BDB] Retained {len(assays):,} leak-free new assays across {len(used_targets):,} targets", flush=True)
    return assays, used_targets


def harvest_davis_kiba(
    datasets_root: Path,
    forbidden_kmers: list[set[str]],
    *,
    seed: int = 42,
) -> tuple[list[dict], dict[str, dict]]:
    """Harvest real kinase panels from Davis (442 kinases, Kd) and KIBA (229 kinases),
    strictly dropping ANY kinase with 4-mer Jaccard >= 0.25 to bioassay-v1 valid/test proteins!"""
    assays: list[dict] = []
    used_targets: dict[str, dict] = {}
    rng = random.Random(seed)

    # 1. Davis: Kd in nM (10000 nM = censored inactive) -> pKd = 9 - log10(nM)
    davis_dir = datasets_root / "davis"
    if davis_dir.exists():
        ligs = json.loads((davis_dir / "ligands_can.txt").read_text(encoding="utf-8"))
        prots = json.loads((davis_dir / "proteins.txt").read_text(encoding="utf-8"))
        Y = pickle.load((davis_dir / "Y").open("rb"), encoding="latin1")  # [N_lig, N_prot]
        lig_smis = [standardize_smiles(s) for s in ligs.values()]
        prot_items = list(prots.items())
        kept_d, skip_d = 0, 0
        for pi, (pname, pseq_raw) in enumerate(prot_items):
            seq = clean_protein_sequence(pseq_raw)
            if len(seq) < 50:
                continue
            if _is_homologous_to_any(seq, forbidden_kmers, thr=0.25):
                skip_d += 1
                continue
            records = []
            for li, smi in enumerate(lig_smis):
                if smi is None:
                    continue
                nm = float(Y[li, pi])
                if not math.isfinite(nm) or nm <= 0.0:
                    continue
                pkd = float(np.clip(9.0 - math.log10(nm), 4.0, 11.0))
                cens = nm >= 9999.0
                records.append((smi, pkd, cens))
            if len(records) < 20:
                continue
            vals_arr = np.array([r[1] for r in records], dtype=np.float32)
            if float(vals_arr.std()) < 0.30 or sum(1 for r in records if not r[2]) < 3:
                continue
            used_targets[seq] = {"sequence": seq, "name": f"Davis_{pname}", "uniprot": pname}
            assays.append({
                "assay_id": f"davis_{pname}",
                "source": "davis",
                "metric": "Kd",
                "is_continuous": True,
                "target_seq": seq,
                "active_threshold": 6.5,
                "median_year": 2011,
                "records": records,
            })
            kept_d += 1
        print(f"[Davis] Retained {kept_d} leak-free kinase assays (dropped {skip_d} homologous to val/test)", flush=True)

    # 2. KIBA: continuous kinase bioactivity score (higher = more potent, active ~ >= 12.1)
    kiba_dir = datasets_root / "kiba"
    if kiba_dir.exists():
        ligs = json.loads((kiba_dir / "ligands_can.txt").read_text(encoding="utf-8"))
        prots = json.loads((kiba_dir / "proteins.txt").read_text(encoding="utf-8"))
        Y = pickle.load((kiba_dir / "Y").open("rb"), encoding="latin1")  # [N_lig, N_prot]
        raw_list = list(ligs.values())
        chunks = [raw_list[i : i + 512] for i in range(0, len(raw_list), 512)]
        lig_smis: list[str | None] = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_std_chunk, chunks):
                lig_smis.extend(res)
        prot_items = list(prots.items())
        kept_k, skip_k = 0, 0
        for pi, (pname, pseq_raw) in enumerate(prot_items):
            seq = clean_protein_sequence(pseq_raw)
            if len(seq) < 50:
                continue
            if _is_homologous_to_any(seq, forbidden_kmers, thr=0.25):
                skip_k += 1
                continue
            col = Y[:, pi]
            valid_li = np.where(np.isfinite(col))[0]
            if len(valid_li) < 20:
                continue
            records = []
            for li in valid_li:
                smi = lig_smis[int(li)]
                if smi is None:
                    continue
                # Map KIBA score (~9..16, active >= 12.1) onto pActivity-like scale [4..10] (active >= 6.5)
                sc = float(col[li])
                pact_equiv = float(np.clip((sc - 12.1) * 1.2 + 6.5, 4.0, 11.0))
                records.append((smi, pact_equiv, False))
            if len(records) < 20:
                continue
            vals_arr = np.array([r[1] for r in records], dtype=np.float32)
            if float(vals_arr.std()) < 0.30:
                continue
            if len(records) > 1500:
                records.sort(key=lambda x: x[1])
                idx = np.linspace(0, len(records) - 1, 1500).round().astype(int)
                records = [records[i] for i in idx]
                rng.shuffle(records)
            q85 = float(np.quantile([r[1] for r in records], 0.85))
            used_targets[seq] = {"sequence": seq, "name": f"KIBA_{pname}", "uniprot": pname}
            assays.append({
                "assay_id": f"kiba_{pname}",
                "source": "kiba",
                "metric": "KIBA",
                "is_continuous": True,
                "target_seq": seq,
                "active_threshold": max(6.5, min(q85, 8.0)),
                "median_year": 2014,
                "records": records,
            })
            kept_k += 1
        print(f"[KIBA] Retained {kept_k} leak-free kinase assays (dropped {skip_k} homologous to val/test)", flush=True)

    return assays, used_targets


def build_v5_extra(args: argparse.Namespace) -> None:
    v1_dir = Path(args.v1_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets_root = Path(args.datasets_root)

    # Load bioassay-v1 exact molecule/target/assay registry & build strict valid+test forbidden homology set!
    v1_smiles = (v1_dir / "mol_smiles.txt").read_text(encoding="utf-8").splitlines()
    v1_smi_to_id = {s: i for i, s in enumerate(v1_smiles)}
    v1_tmeta = json.loads((v1_dir / "target_meta.json").read_text(encoding="utf-8"))
    v1_ameta = json.loads((v1_dir / "assay_meta.json").read_text(encoding="utf-8"))
    v1_seq_to_tidx = {t["sequence"]: int(t["target_idx"]) for t in v1_tmeta if t.get("sequence")}
    existing_assay_ids = {a["assay_id"] for a in v1_ameta}

    forbidden_kmers = [
        _sequence_kmers(t["sequence"])
        for t in v1_tmeta
        if t.get("split") in ("valid", "test") and t.get("sequence")
    ]
    print(
        f"[v5-Extra] Loaded bioassay-v1: {len(v1_smiles):,} mols, {len(v1_tmeta):,} targets "
        f"(forbidden valid+test targets for homology guard: {len(forbidden_kmers):,})",
        flush=True,
    )

    all_assays: list[dict] = []
    all_targets: dict[str, dict] = {}

    bdb_path = datasets_root / "BindingDB" / "BindingDB_All.tsv"
    if bdb_path.exists():
        ea, et = harvest_extra_bindingdb(bdb_path, existing_assay_ids, forbidden_kmers, seed=args.seed)
        all_assays.extend(ea)
        all_targets.update(et)

    dk_a, dk_t = harvest_davis_kiba(datasets_root, forbidden_kmers, seed=args.seed)
    all_assays.extend(dk_a)
    for k, v in dk_t.items():
        all_targets.setdefault(k, v)

    # Real binary HTS assays from UniMol (strictly train-only extra tasks, zero overlap with valid/test assay IDs!)
    unimol_dir = datasets_root / "UniMol" / "molecular_property_prediction"
    for ds_name in ("tox21", "hiv", "sider", "clintox", "bbbp"):
        ha = load_unimol_hts_assays(unimol_dir, ds_name, max_neg_per_assay=2500, min_actives=12, min_inactives=40, seed=args.seed)
        all_assays.extend(ha)

    # Identify brand-new molecules not yet in bioassay-v1
    new_smiles_set: set[str] = set()
    for a in all_assays:
        for smi, _, _ in a["records"]:
            if smi not in v1_smi_to_id:
                new_smiles_set.add(smi)
    new_smiles_list = sorted(new_smiles_set)
    print(f"[v5-Extra] Total new assays={len(all_assays):,}, brand-new unique mols={len(new_smiles_list):,}", flush=True)

    # Featurize ONLY the brand-new molecules!
    extra_smiles_out: list[str] = []
    extra_scafs_out: list[str] = []
    extra_feats_list: list[np.ndarray] = []
    smi_to_global_id = dict(v1_smi_to_id)
    base_n_mols = len(v1_smiles)

    chunks = [new_smiles_list[i : i + 1024] for i in range(0, len(new_smiles_list), 1024)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_feat_chunk, chunks):
            for smi, feat, sc in res:
                if feat is None:
                    continue
                gid = base_n_mols + len(extra_smiles_out)
                smi_to_global_id[smi] = gid
                extra_smiles_out.append(smi)
                extra_scafs_out.append(sc)
                extra_feats_list.append(feat.astype(np.float16))

    extra_mol_feats = np.stack(extra_feats_list, axis=0) if extra_feats_list else np.zeros((0, MOL_FEAT_DIM), dtype=np.float16)
    np.save(out_dir / "extra_mol_features.npy", extra_mol_feats)
    (out_dir / "extra_mol_smiles.txt").write_text("\n".join(extra_smiles_out) + ("\n" if extra_smiles_out else ""), encoding="utf-8")
    (out_dir / "extra_mol_scaffolds.txt").write_text("\n".join(extra_scafs_out) + ("\n" if extra_scafs_out else ""), encoding="utf-8")

    # Assign target_idx: reuse v1 target_idx if exact train sequence exists, else assign base_n_tgts + offset
    base_n_tgts = len(v1_tmeta)
    seq_to_global_tidx = dict(v1_seq_to_tidx)
    extra_tmeta: list[dict] = []
    extra_tfeats_list: list[np.ndarray] = []
    for seq, info in sorted(all_targets.items()):
        if seq in seq_to_global_tidx:
            continue
        tidx = base_n_tgts + len(extra_tmeta)
        seq_to_global_tidx[seq] = tidx
        extra_tmeta.append({**info, "target_idx": tidx, "split": "train"})
        extra_tfeats_list.append(featurize_protein(seq).astype(np.float32))

    extra_target_feats = np.stack(extra_tfeats_list, axis=0) if extra_tfeats_list else np.zeros((0, PROT_FEAT_DIM), dtype=np.float32)
    np.save(out_dir / "extra_target_features.npy", extra_target_feats)
    (out_dir / "extra_target_meta.json").write_text(json.dumps(extra_tmeta, indent=2), encoding="utf-8")

    # Pack extra assays (ALL strictly split='train'!)
    offsets = [0]
    mol_ids_all: list[int] = []
    vals_all: list[float] = []
    cens_all: list[bool] = []
    assay_meta_out: list[dict] = []
    by_src: dict[str, int] = defaultdict(int)

    for a in all_assays:
        mids, vals, cens = [], [], []
        for smi, val, is_c in a["records"]:
            gid = smi_to_global_id.get(smi)
            if gid is not None:
                mids.append(gid)
                vals.append(float(val))
                cens.append(bool(is_c))
        if len(mids) < 12:
            continue
        tseq = a.get("target_seq")
        tidx = seq_to_global_tidx[tseq] if (tseq and tseq in seq_to_global_tidx) else -1
        # Double-check target is NEVER in valid/test!
        if tidx >= 0 and tidx < base_n_tgts and v1_tmeta[tidx].get("split") != "train":
            continue
        mol_ids_all.extend(mids)
        vals_all.extend(vals)
        cens_all.extend(cens)
        offsets.append(len(mol_ids_all))
        by_src[a["source"]] += 1
        assay_meta_out.append({
            "assay_id": a["assay_id"],
            "source": a["source"],
            "metric": a["metric"],
            "is_continuous": bool(a["is_continuous"]),
            "target_idx": int(tidx),
            "active_threshold": float(a["active_threshold"]),
            "median_year": int(a.get("median_year", 0)),
            "num_mols": len(mids),
            "split": "train",
        })

    np.savez_compressed(
        out_dir / "extra_assays.npz",
        offsets=np.array(offsets, dtype=np.int64),
        mol_ids=np.array(mol_ids_all, dtype=np.int32),
        values=np.array(vals_all, dtype=np.float32),
        censored=np.array(cens_all, dtype=np.bool_),
    )
    (out_dir / "extra_assay_meta.json").write_text(json.dumps(assay_meta_out, indent=2), encoding="utf-8")

    # Strict automated zero-leakage audit
    max_jacc_check = 0.0
    for t in extra_tmeta:
        qk = _sequence_kmers(t["sequence"])
        for fk in forbidden_kmers:
            inter = len(qk & fk)
            if inter > 0:
                j = inter / float(len(qk | fk))
                if j > max_jacc_check:
                    max_jacc_check = j
    manifest = {
        "base_v1_mols": base_n_mols,
        "base_v1_targets": base_n_tgts,
        "extra_unique_mols": len(extra_smiles_out),
        "extra_unique_targets": len(extra_tmeta),
        "extra_train_assays": len(assay_meta_out),
        "extra_measurements": len(mol_ids_all),
        "by_source": dict(by_src),
        "max_4mer_jaccard_vs_v1_val_test": round(max_jacc_check, 4),
        "zero_homology_leakage_verified": bool(max_jacc_check < 0.25),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[v5-Extra] COMPLETE:", json.dumps(manifest, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v1-dir", default="artifacts/bioassay-v1")
    p.add_argument("--datasets-root", default=r"E:\MyProject\UniMolBERT\datasets")
    p.add_argument("--output", default="artifacts/bioassay-v2-extra")
    p.add_argument("--seed", type=int, default=42)
    build_v5_extra(p.parse_args())


if __name__ == "__main__":
    main()
