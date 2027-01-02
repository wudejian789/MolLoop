"""Fast 64-core AlphaFoldDB v6 proteome tar -> compact high-pLDDT binding cavity extractor.

Reads one or more AlphaFoldDB v6 proteome .tar files (e.g. UP000005640_9606_HUMAN_v6.tar,
UP000000589_10090_MOUSE_v6.tar, UP000002494_10116_RAT_v6.tar) AND optional individual .pdb/.pdb.gz
folder, extracts ONLY the UniProt IDs needed by bioassay-v1 + bioassay-v2-extra + bioassay-v3-chembl37,
runs our deterministic geometric high-pLDDT druggable cavity detector across 64 CPU cores, and writes
a compact afdb_all_pockets_compact.npz (~15 MB for 6,000 proteins!).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

UNIPROT_RE = re.compile(r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b")
AF_MEMBER_RE = re.compile(r"AF-([A-Z0-9]+)-F1-model_v\d+\.pdb\.gz$")


def extract_uniprots(raw: str) -> list[str]:
    if not raw:
        return []
    return list(dict.fromkeys(UNIPROT_RE.findall(str(raw).upper())))


def detect_druggable_cavity_from_pdb(pdb_text: str, max_atoms: int = 256) -> tuple[list[str], np.ndarray, float] | None:
    """Pure-NumPy geometric druggable binding cavity detector on an AlphaFold monomer PDB."""
    ca_coords, ca_plddt = [], []
    heavy_elems, heavy_coords, heavy_plddt = [], [], []

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        elem = line[76:78].strip() if len(line) >= 78 else ""
        if not elem:
            elem = "".join(c for c in atom_name if c.isalpha())[:1]
        elem = elem.upper()
        if elem in ("H", "D"):
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            bfac = float(line[60:66])
        except ValueError:
            continue
        heavy_elems.append(elem)
        heavy_coords.append((x, y, z))
        heavy_plddt.append(bfac)
        if atom_name == "CA":
            ca_coords.append((x, y, z))
            ca_plddt.append(bfac)

    if len(ca_coords) < 30 or len(heavy_coords) < 100:
        return None

    ca_xyz = np.asarray(ca_coords, dtype=np.float32)
    ca_p = np.asarray(ca_plddt, dtype=np.float32)
    h_xyz = np.asarray(heavy_coords, dtype=np.float32)
    h_p = np.asarray(heavy_plddt, dtype=np.float32)

    folded = ca_p >= 65.0
    if int(folded.sum()) < 25:
        folded = ca_p >= float(np.quantile(ca_p, 0.40))
    f_ca = ca_xyz[folded]
    f_p = ca_p[folded]
    if len(f_ca) < 20:
        return None

    seed_ca = f_ca[np.linspace(0, len(f_ca) - 1, 400).round().astype(int)] if len(f_ca) > 400 else f_ca
    diff = seed_ca[:, None, :] - seed_ca[None, :, :]
    dist_mat = np.sqrt((diff * diff).sum(axis=-1))
    iu, ju = np.where((dist_mat >= 7.0) & (dist_mat <= 14.5))
    mu = iu < ju
    iu, ju = iu[mu], ju[mu]

    if len(iu) == 0:
        center = f_ca.mean(axis=0)
    else:
        mids = 0.5 * (seed_ca[iu] + seed_ca[ju])
        if len(mids) > 2500:
            rng = np.random.default_rng(42)
            mids = mids[rng.choice(len(mids), size=2500, replace=False)]
        fh_mask = h_p >= 50.0
        fh_xyz = h_xyz[fh_mask] if int(fh_mask.sum()) >= 100 else h_xyz
        min_d2 = np.full(len(mids), 1e9, dtype=np.float32)
        for s in range(0, len(fh_xyz), 2048):
            blk = fh_xyz[s : s + 2048]
            d2 = ((mids[:, None, :] - blk[None, :, :]) ** 2).sum(axis=-1)
            np.minimum(min_d2, d2.min(axis=1), out=min_d2)
        valid_cav = (min_d2 >= 2.6 ** 2) & (min_d2 <= 5.5 ** 2)
        if not valid_cav.any():
            valid_cav = (min_d2 >= 2.0 ** 2) & (min_d2 <= 7.0 ** 2)
        if valid_cav.any():
            cands = mids[valid_cav]
            v = f_ca[None, :, :] - cands[:, None, :]
            d2_ca = (v * v).sum(axis=-1)
            in_shell = d2_ca <= 10.5 ** 2
            burial = (in_shell * (f_p[None, :] / 100.0)).sum(axis=1)
            oct_bits = (
                ((v[..., 0] > 0).astype(np.int32) << 0)
                | ((v[..., 1] > 0).astype(np.int32) << 1)
                | ((v[..., 2] > 0).astype(np.int32) << 2)
            )
            oct_score = np.zeros(len(cands), dtype=np.float32)
            for oc in range(8):
                oct_score += (in_shell & (oct_bits == oc)).any(axis=1).astype(np.float32)
            total_score = burial * (0.5 + 0.5 * (oct_score / 8.0))
            best_k = min(12, len(cands))
            top_idx = np.argpartition(total_score, -best_k)[-best_k:]
            best_pt = cands[int(np.argmax(total_score))]
            near_best = top_idx[np.linalg.norm(cands[top_idx] - best_pt, axis=1) <= 5.0]
            center = cands[near_best].mean(axis=0)
        else:
            center = f_ca.mean(axis=0)

    dists = np.linalg.norm(h_xyz - center[None, :], axis=1)
    idx = np.where((dists <= 9.5) & (h_p >= 50.0))[0]
    if len(idx) < 25:
        idx = np.argsort(dists)[: min(128, len(dists))]
    elif len(idx) > max_atoms:
        idx = idx[np.argsort(dists[idx])[:max_atoms]]
    else:
        idx = idx[np.argsort(dists[idx])]

    return [heavy_elems[i] for i in idx], h_xyz[idx].astype(np.float32), float(h_p[idx].mean())


def _worker_cavity(item: tuple[str, bytes, bool]) -> tuple[str, list[str] | None, np.ndarray | None, float]:
    up, raw_bytes, is_gz = item
    try:
        txt = gzip.decompress(raw_bytes).decode("ascii", errors="ignore") if is_gz else raw_bytes.decode("ascii", errors="ignore")
        res = detect_druggable_cavity_from_pdb(txt, max_atoms=256)
        if res is None:
            return up, None, None, 0.0
        return up, res[0], res[1], res[2]
    except Exception:
        return up, None, None, 0.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target-metas", required=True, help="Comma-separated target_meta.json paths")
    p.add_argument("--tars", default="", help="Comma-separated AlphaFoldDB .tar paths")
    p.add_argument("--pdb-dir", default="", help="Optional dir of individual AF-{UP}-F1-model_v6.pdb[.gz] files")
    p.add_argument("--prior-npz", default="", help="Optional existing afdb_*_pockets_compact.npz to merge")
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=64)
    args = p.parse_args()

    t0 = time.time()
    needed: set[str] = set()
    for mp in [x.strip() for x in args.target_metas.split(",") if x.strip()]:
        if not Path(mp).exists():
            continue
        tm = json.loads(Path(mp).read_text(encoding="utf-8"))
        for row in tm:
            needed.update(extract_uniprots(row.get("uniprot", "")))
    print(f"[AFDB-Tar] Needed unique UniProts across all packs: {len(needed):,}", flush=True)

    found: dict[str, tuple[list[str], np.ndarray, float]] = {}
    if args.prior_npz and Path(args.prior_npz).exists():
        z = np.load(args.prior_npz, allow_pickle=True)
        for up in z["up_list"].tolist():
            u = str(up)
            found[u] = (z[f"el_{u}"].tolist(), z[f"cr_{u}"].astype(np.float32), float(z[f"pl_{u}"]))
        print(f"[AFDB-Tar] Loaded {len(found):,} cached pockets from {args.prior_npz}", flush=True)

    work_items: list[tuple[str, bytes, bool]] = []
    seen_work: set[str] = set(found.keys())

    # 1. Stream matching .pdb.gz members from AlphaFoldDB proteome .tar archives
    for tp in [x.strip() for x in args.tars.split(",") if x.strip()]:
        if not Path(tp).exists():
            continue
        n_hit = 0
        with tarfile.open(tp, "r:") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                mm = AF_MEMBER_RE.search(m.name)
                if not mm:
                    continue
                up = mm.group(1).upper()
                if up in needed and up not in seen_work:
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        work_items.append((up, fobj.read(), True))
                        seen_work.add(up)
                        n_hit += 1
        print(f"[AFDB-Tar] Matched {n_hit:,} targets from {Path(tp).name}", flush=True)

    # 2. Optional individual pdb/pdb.gz directory
    if args.pdb_dir and Path(args.pdb_dir).exists():
        n_dir = 0
        for fp in Path(args.pdb_dir).iterdir():
            if not fp.is_file():
                continue
            name = fp.name
            m = re.match(r"AF-([A-Z0-9]+)-F1-model_v\d+\.pdb(\.gz)?$", name)
            if not m:
                continue
            up = m.group(1).upper()
            if up in needed and up not in seen_work:
                work_items.append((up, fp.read_bytes(), bool(m.group(2))))
                seen_work.add(up)
                n_dir += 1
        print(f"[AFDB-Tar] Matched {n_dir:,} targets from {args.pdb_dir}", flush=True)

    workers = min(args.workers, os.cpu_count() or 8)
    print(f"[AFDB-Tar] Detecting 3D druggable cavities for {len(work_items):,} AlphaFold structures on {workers} workers...", flush=True)
    if work_items:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for up, elems, coords, plddt in ex.map(_worker_cavity, work_items, chunksize=8):
                if elems is not None and coords is not None:
                    found[up] = (elems, coords, plddt)

    missing = sorted(needed - set(found.keys()))
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, object] = {
        "up_list": np.array(sorted(found.keys()), dtype=object),
    }
    for up, (elems, coords, plddt) in found.items():
        save_dict[f"el_{up}"] = np.array(elems, dtype=object)
        save_dict[f"cr_{up}"] = coords.astype(np.float16)
        save_dict[f"pl_{up}"] = np.float32(plddt)
    np.savez_compressed(out_p, **save_dict)
    (out_p.parent / (out_p.stem + "_missing_uniprots.txt")).write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
    print(
        f"[AFDB-Tar] DONE in {time.time() - t0:.1f}s! Found={len(found):,}/{len(needed):,} "
        f"({100*len(found)/max(len(needed),1):.1f}%), missing={len(missing):,}, saved={out_p} ({out_p.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
