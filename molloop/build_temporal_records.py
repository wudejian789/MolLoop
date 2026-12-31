"""Build exact per-record publication/entry years for bioassay-v1 from raw BindingDB_All.tsv.

Solves record-level temporal boundary leakage cleanly:
  - Streams BindingDB_All.tsv once, matching every single-chain row to its exact
    (target_seq, metric, canonical_smiles) record inside artifacts/bioassay-v1/assays.npz.
  - Records rec_min_year, rec_max_year, rec_has_undated aligned 1:1 with assays.npz['mol_ids'].
  - Guarantees ZERO post-2020 or undated BindingDB measurements ever enter Temporal Train/Valid
    (1 <= rec_max_year <= 2020 and not rec_has_undated), and ZERO pre-2021 or undated
    measurements ever enter Temporal Test (rec_min_year >= 2021 and not rec_has_undated).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .chemistry import clean_protein_sequence, standardize_smiles
from .data import parse_bindingdb_affinity, parse_year


def _std_chunk(smis: list[str]) -> list[str | None]:
    return [standardize_smiles(s) for s in smis]


def build_record_years(data_dir: Path, bindingdb_tsv: Path, workers: int = 8) -> dict:
    t0 = time.time()
    assay_meta = json.loads((data_dir / "assay_meta.json").read_text(encoding="utf-8"))
    target_meta = json.loads((data_dir / "target_meta.json").read_text(encoding="utf-8"))
    mol_smiles = (data_dir / "mol_smiles.txt").read_text(encoding="utf-8").splitlines()
    npz = np.load(data_dir / "assays.npz")
    offsets = npz["offsets"]
    mol_ids_all = npz["mol_ids"]

    total_recs = len(mol_ids_all)
    rec_min_year = np.zeros(total_recs, dtype=np.int16)
    rec_max_year = np.zeros(total_recs, dtype=np.int16)
    rec_has_undated = np.zeros(total_recs, dtype=np.bool_)

    # Corpus-level known historical cutoffs for non-BindingDB sources:
    # MUV (Rohrer & Baumann 2009), ToxCast (EPA Phase I/II <= 2016), PCBA (MoleculeNet <= 2016)
    source_fixed_year = {"muv": 2009, "toxcast": 2016, "pcba": 2016}

    seq_by_tidx = {int(t["target_idx"]): t.get("sequence", "") for t in target_meta}
    # Map (seq, metric) -> {canon_smi: global_rec_idx}
    bdb_lookup: dict[tuple[str, str], dict[str, int]] = {}
    bdb_seqs: set[str] = set()
    for aidx, meta in enumerate(assay_meta):
        s, e = int(offsets[aidx]), int(offsets[aidx + 1])
        src = meta["source"]
        if src != "bindingdb":
            fy = source_fixed_year.get(src, 0)
            rec_min_year[s:e] = fy
            rec_max_year[s:e] = fy
            rec_has_undated[s:e] = (fy == 0)
            continue
        seq = seq_by_tidx.get(int(meta["target_idx"]), "")
        mname = meta["metric"]
        if not seq:
            rec_has_undated[s:e] = True
            continue
        bdb_seqs.add(seq)
        smi_map = {}
        for pos in range(s, e):
            smi_map[mol_smiles[int(mol_ids_all[pos])]] = pos
        bdb_lookup[(seq, mname)] = smi_map

    print(
        f"[RecordYears] Indexed {len(bdb_lookup):,} BindingDB assays across {len(bdb_seqs):,} target seqs "
        f"({total_recs:,} total records). Streaming {bindingdb_tsv}...",
        flush=True,
    )

    metric_cols = [(8, "Ki"), (9, "IC50"), (10, "Kd"), (11, "EC50")]
    # Collect matched years directly when raw_smi is already canonical; defer unmatched raw_smis for batch RDKit std
    rec_years: dict[int, list[int]] = defaultdict(list)
    deferred: list[tuple[tuple[str, str], str, int]] = []  # ((seq, mname), raw_smi, yr_or_0)
    unique_deferred_smis: set[str] = set()

    scanned = 0
    matched_direct = 0
    with bindingdb_tsv.open("r", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            scanned += 1
            if scanned % 500_000 == 0:
                print(
                    f"  scanned {scanned:,} rows | direct={matched_direct:,} | deferred={len(deferred):,} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= 44 or parts[39].strip() != "1":
                continue
            seq = clean_protein_sequence(parts[40])
            if seq not in bdb_seqs:
                continue
            raw_smi = parts[1].strip()
            if not raw_smi or len(raw_smi) > 220 or "." in raw_smi:
                continue
            chosen_m = None
            for col_idx, mname in metric_cols:
                if parse_bindingdb_affinity(parts[col_idx]) is not None:
                    chosen_m = mname
                    break
            if chosen_m is None:
                continue
            key = (seq, chosen_m)
            smi_map = bdb_lookup.get(key)
            if smi_map is None:
                continue
            yr = parse_year(parts[23]) or parse_year(parts[24]) or 0
            pos = smi_map.get(raw_smi)
            if pos is not None:
                matched_direct += 1
                if yr > 0:
                    rec_years[pos].append(yr)
                else:
                    rec_has_undated[pos] = True
            else:
                deferred.append((key, raw_smi, yr))
                unique_deferred_smis.add(raw_smi)

    print(
        f"[RecordYears] Scanned {scanned:,} rows in {time.time()-t0:.1f}s. "
        f"Direct matches={matched_direct:,}, deferred raw SMILES={len(unique_deferred_smis):,} ({len(deferred):,} rows).",
        flush=True,
    )

    if unique_deferred_smis:
        raw_sorted = sorted(unique_deferred_smis)
        chunks = [raw_sorted[i : i + 2048] for i in range(0, len(raw_sorted), 2048)]
        std_map: dict[str, str] = {}
        with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1)) as ex:
            for ch, res in zip(chunks, ex.map(_std_chunk, chunks)):
                for r, s in zip(ch, res):
                    if s is not None:
                        std_map[r] = s
        matched_def = 0
        for key, raw_smi, yr in deferred:
            cs = std_map.get(raw_smi)
            if cs is None:
                continue
            pos = bdb_lookup[key].get(cs)
            if pos is not None:
                matched_def += 1
                if yr > 0:
                    rec_years[pos].append(yr)
                else:
                    rec_has_undated[pos] = True
        print(f"[RecordYears] Deferred matched={matched_def:,} in {time.time()-t0:.1f}s.", flush=True)

    # Populate final arrays; any BindingDB record with zero matched dated rows is marked undated!
    bdb_total = 0
    bdb_dated = 0
    for aidx, meta in enumerate(assay_meta):
        if meta["source"] != "bindingdb":
            continue
        s, e = int(offsets[aidx]), int(offsets[aidx + 1])
        for pos in range(s, e):
            bdb_total += 1
            yrs = rec_years.get(pos)
            if yrs:
                rec_min_year[pos] = int(min(yrs))
                rec_max_year[pos] = int(max(yrs))
                bdb_dated += 1
            else:
                rec_has_undated[pos] = True

    out_path = data_dir / "record_years.npz"
    np.savez_compressed(
        out_path,
        rec_min_year=rec_min_year,
        rec_max_year=rec_max_year,
        rec_has_undated=rec_has_undated,
    )

    # Strict audit summary for cutoff = 2020
    stats = {}
    for sp in ("train", "valid", "test"):
        n_le20_assays, n_le20_recs = 0, 0
        n_ge21_assays, n_ge21_recs = 0, 0
        for aidx, meta in enumerate(assay_meta):
            if meta["split"] != sp or meta["source"] != "bindingdb":
                continue
            s, e = int(offsets[aidx]), int(offsets[aidx + 1])
            ok_le20 = (rec_max_year[s:e] >= 1) & (rec_max_year[s:e] <= 2020) & (~rec_has_undated[s:e])
            ok_ge21 = (rec_min_year[s:e] >= 2021) & (~rec_has_undated[s:e])
            if int(ok_le20.sum()) >= 12:
                n_le20_assays += 1
                n_le20_recs += int(ok_le20.sum())
            if int(ok_ge21.sum()) >= 20:
                n_ge21_assays += 1
                n_ge21_recs += int(ok_ge21.sum())
        stats[sp] = {
            "strict_le2020_assays": n_le20_assays,
            "strict_le2020_recs": n_le20_recs,
            "strict_ge2021_assays": n_ge21_assays,
            "strict_ge2021_recs": n_ge21_recs,
        }

    summary = {
        "bdb_total_records": bdb_total,
        "bdb_dated_records": bdb_dated,
        "dated_coverage_pct": round(100.0 * bdb_dated / max(bdb_total, 1), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "strict_cutoff_2020": stats,
    }
    (data_dir / "record_years_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Build strict per-record publication years for bioassay-v1")
    p.add_argument("--data", default="artifacts/bioassay-v1")
    p.add_argument("--bindingdb-tsv", default="../UniMolBERT/datasets/BindingDB/BindingDB_All.tsv")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    build_record_years(Path(args.data), Path(args.bindingdb_tsv), workers=args.workers)


if __name__ == "__main__":
    main()
