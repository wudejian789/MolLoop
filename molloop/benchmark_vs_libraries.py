from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

from .baselines import (
    BaseDiscoveryPolicy,
    MolLoopPolicy,
    RandomPolicy,
    TanimotoGPBO,
    tanimoto_kernel_matrix,
)
from .chemistry import (
    ECFP_BITS,
    MOL_FEAT_DIM,
    _sequence_kmers,
    featurize_molecule,
    featurize_protein,
    generic_scaffold,
    standardize_smiles,
)
from .data import BioAssayCorpus, encode_feedback_array
from .external_baselines import (
    NeuralBaselinePolicy,
    NonmyopicActiveSearchPolicy,
    load_external_baseline,
)
from .extract_encoders import _PurePyTorchWLN, _featurize_wln_chunk, _segment_softmax
from .model import MolLoop, build_acquisition_features, compute_frontier_eig, torch_tanimoto_sim
from .train_stage1 import load_checkpoint

RDLogger.DisableLog("rdApp.*")

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HID": "H",
    "HIE": "H", "HIP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M", "CYX": "C",
}


# =============================================================================
# Metrics: AUROC, EF%, BEDROC(alpha), Paired Bootstrap CI
# =============================================================================
def compute_ef(labels: np.ndarray, scores: np.ndarray, frac: float = 0.01) -> float:
    n = len(labels)
    n_act = int(labels.sum())
    if n_act == 0 or n == 0:
        return 0.0
    k = max(1, int(math.floor(n * frac)))
    top_idx = np.argpartition(-scores, k - 1)[:k] if k < n else np.arange(n)
    hits = float(labels[top_idx].sum())
    return hits / max(n_act * (k / n), 1e-12)


def compute_bedroc(labels: np.ndarray, scores: np.ndarray, alpha: float = 20.0) -> float:
    n = len(labels)
    n_act = int(labels.sum())
    if n_act == 0 or n_act == n:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.where(labels[order] == 1)[0]
    ri = (ranks + 1.0) / float(n)
    s = float(np.sum(np.exp(-alpha * ri)))
    ra = n_act / float(n)
    rand_s = ra * (1.0 - math.exp(-alpha)) / (math.exp(alpha / float(n)) - 1.0)
    ri_opt = np.arange(1, n_act + 1, dtype=np.float64) / float(n)
    opt_s = float(np.sum(np.exp(-alpha * ri_opt)))
    if abs(opt_s - rand_s) < 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, (s - rand_s) / (opt_s - rand_s))))


def compute_vs_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    y = (labels > 0.5).astype(np.int32)
    auc = float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else 0.5
    order = np.argsort(-scores, kind="mergesort")
    return {
        "auroc": round(auc, 5),
        "ef0_5": round(compute_ef(y, scores, 0.005), 3),
        "ef1": round(compute_ef(y, scores, 0.01), 3),
        "ef5": round(compute_ef(y, scores, 0.05), 3),
        "bedroc20": round(compute_bedroc(y, scores, 20.0), 5),
        "hits_top50": int(y[order[:50]].sum()),
        "hits_top150": int(y[order[:150]].sum()),
    }


def paired_bootstrap_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 42) -> dict:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    valid = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[valid], xb[valid]
    if len(xa) == 0:
        return {"n": 0, "diff": 0.0, "ci95": [0.0, 0.0], "p_gt_0": 0.5}
    diff = xa - xb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    return {
        "n": int(len(diff)),
        "a_mean": float(xa.mean()),
        "b_mean": float(xb.mean()),
        "diff": float(diff.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "p_gt_0": float(np.mean(boot > 0)),
    }


# =============================================================================
# MOL2 Parsing & Exact 6A Crystal Pocket Extraction for DrugCLIP
# =============================================================================
def parse_mol2_atoms(text: str) -> tuple[list[str], np.ndarray, list[tuple[str, str]]]:
    """Parse heavy atoms (element, xyz, (subst_id, subst_name)) from TRIPOS MOL2 text."""
    elems: list[str] = []
    coords: list[list[float]] = []
    res_keys: list[tuple[str, str]] = []
    in_atom = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("@<TRIPOS>ATOM"):
            in_atom = True
            continue
        if s.startswith("@<TRIPOS>"):
            if in_atom:
                break
            continue
        if not in_atom or not s:
            continue
        parts = s.split()
        if len(parts) < 6:
            continue
        sybyl = parts[5]
        elem = sybyl.split(".")[0].strip()
        if elem == "H" or elem.startswith("LP") or elem == "Du":
            continue
        try:
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        sid = parts[6] if len(parts) > 6 else "1"
        sname = parts[7] if len(parts) > 7 else "UNK"
        elems.append(elem)
        coords.append([x, y, z])
        res_keys.append((sid, sname))
    arr = np.asarray(coords, dtype=np.float32) if coords else np.zeros((0, 3), dtype=np.float32)
    return elems, arr, res_keys


def extract_sequence_from_mol2(res_keys: list[tuple[str, str]]) -> str:
    seen: set[tuple[str, str]] = set()
    seq: list[str] = []
    for sid, sname in res_keys:
        key = (sid, sname)
        if key in seen:
            continue
        seen.add(key)
        aa3 = sname[:3].upper()
        if aa3 in AA3_TO_1:
            seq.append(AA3_TO_1[aa3])
    return "".join(seq)


def extract_6a_pocket(
    prot_elems: list[str],
    prot_coords: np.ndarray,
    prot_res: list[tuple[str, str]],
    lig_coords: np.ndarray,
    cutoff: float = 6.0,
    max_atoms: int = 254,
) -> tuple[list[str], np.ndarray]:
    if len(prot_coords) == 0 or len(lig_coords) == 0:
        return [], np.zeros((0, 3), dtype=np.float32)
    dmat = cdist(prot_coords, lig_coords)  # [Np, Nl]
    min_d = dmat.min(axis=1)
    near_res = {prot_res[i] for i in np.where(min_d <= cutoff)[0]}
    keep = [i for i, rk in enumerate(prot_res) if rk in near_res]
    if len(keep) < 10:
        keep = np.argsort(min_d)[: min(128, len(prot_coords))].tolist()
    if len(keep) > max_atoms:
        # Keep closest heavy atoms to ligand
        keep = sorted(keep, key=lambda i: float(min_d[i]))[:max_atoms]
    p_atoms = [prot_elems[i] for i in keep]
    p_coords = prot_coords[keep].astype(np.float32)
    return p_atoms, p_coords


def _std_and_feat_worker(raw_smi: str) -> tuple[str | None, np.ndarray | None, str]:
    cs = standardize_smiles(raw_smi)
    if cs is None:
        return None, None, ""
    f = featurize_molecule(cs)
    if f is None:
        return None, None, ""
    sc = generic_scaffold(cs)
    return cs, f.astype(np.float16), sc


def _conformer_worker(smi: str) -> tuple[list[str], np.ndarray] | None:
    """Fast RDKit ETKDGv3 3D conformer generator for DrugCLIP (1 conformer, 2D fallback)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.numThreads = 1
    params.maxIterations = 200
    params.useRandomCoords = False
    ok = AllChem.EmbedMolecule(mol_h, params)
    if ok != 0:
        params.useRandomCoords = True
        ok = AllChem.EmbedMolecule(mol_h, params)
    if ok == 0:
        try:
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=80)
        except Exception:
            pass
        mol_no_h = Chem.RemoveHs(mol_h)
        if mol_no_h.GetNumConformers() > 0:
            coords = np.asarray(mol_no_h.GetConformer().GetPositions(), dtype=np.float32)
            atoms = [a.GetSymbol() for a in mol_no_h.GetAtoms()]
            return atoms, coords
    # 2D fallback so zero molecules are silently dropped
    try:
        AllChem.Compute2DCoords(mol)
        coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        return atoms, coords
    except Exception:
        return None


def _load_drugclip_model(device: torch.device):
    dc_repo = Path("artifacts/external_repos/drugclip").resolve()
    if str(dc_repo) not in sys.path:
        sys.path.insert(0, str(dc_repo))
    from drugclip import DrugCLIPModel

    def _read_dict_with_mask(path: Path) -> dict[str, int]:
        d = {}
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            t = line.strip()
            if t:
                d[t] = idx
        d["[MASK]"] = len(d)
        return d

    mol_dict = _read_dict_with_mask(Path("artifacts/pretrained_weights/unimol/mol.dict.txt"))
    poc_dict = _read_dict_with_mask(Path("artifacts/pretrained_weights/unimol/poc.dict.txt"))
    model = DrugCLIPModel.from_pretrained("artifacts/pretrained_weights/drugclip")
    model.config.mol_dictionary = mol_dict
    model.config.pocket_dictionary = poc_dict
    model.to(device).eval()
    return model, mol_dict, poc_dict


def _tokenize_centered_3d(atoms: list[str], coords: np.ndarray, dictionary: dict[str, int], max_atoms: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Translation-invariant Uni-Mol / DrugCLIP tokenization: centers coords at origin BEFORE
    adding [CLS]=(0,0,0) and [SEP]=(0,0,0) so crystal-frame offsets NEVER distort distances!"""
    vocab_size = len(dictionary)
    cls_id = dictionary["[CLS]"]
    sep_id = dictionary["[SEP]"]
    unk_id = dictionary["[UNK]"]
    atoms = atoms[: max_atoms - 2]
    coords = coords[: max_atoms - 2].astype(np.float32)
    coords = coords - coords.mean(axis=0, keepdims=True)
    toks = np.array([cls_id] + [dictionary.get(a, unk_id) for a in atoms] + [sep_id], dtype=np.int64)
    zeros = np.zeros((1, 3), dtype=np.float32)
    c_all = np.vstack([zeros, coords, zeros])
    dist = cdist(c_all, c_all).astype(np.float32)
    edge = toks[:, None] * vocab_size + toks[None, :]
    return toks, dist, edge


@torch.no_grad()
def encode_drugclip_batch(model, items: list[tuple[np.ndarray, np.ndarray, np.ndarray]], device: torch.device, is_pocket: bool = False) -> np.ndarray:
    bsz = len(items)
    max_n = max(len(t) for t, _, _ in items)
    tokens = torch.zeros((bsz, max_n), dtype=torch.long)
    dists = torch.zeros((bsz, max_n, max_n), dtype=torch.float32)
    edges = torch.zeros((bsz, max_n, max_n), dtype=torch.long)
    for i, (t, d, e) in enumerate(items):
        n = len(t)
        tokens[i, :n] = torch.from_numpy(t)
        dists[i, :n, :n] = torch.from_numpy(d)
        edges[i, :n, :n] = torch.from_numpy(e)
    tokens = tokens.to(device, non_blocking=True)
    dists = dists.to(device, non_blocking=True)
    edges = edges.to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        emb = model.encode_pocket(tokens, dists, edges) if is_pocket else model.encode_molecule(tokens, dists, edges)
    return emb.float().cpu().numpy()


def _load_ouroboros_encoder(device: torch.device, weights_dir: str | Path = "artifacts/pretrained_weights"):
    w_p = Path(weights_dir)
    ouro_wln = _PurePyTorchWLN(55, 12, 2048, n_layers=4).to(device).eval()
    ouro_enc_sd = torch.load(w_p / "MolEncoder.pt", map_location="cpu", weights_only=False)
    ouro_wln.load_state_dict({k.replace("OBEncoder.", "", 1): v for k, v in ouro_enc_sd.items()}, strict=True)
    gate_nn = torch.nn.Sequential(
        torch.nn.Linear(2048, 2048 * 3),
        torch.nn.BatchNorm1d(2048 * 3),
        torch.nn.Sigmoid(),
        torch.nn.Linear(2048 * 3, 1024),
        torch.nn.BatchNorm1d(1024),
        torch.nn.Sigmoid(),
        torch.nn.Linear(1024, 128),
        torch.nn.Sigmoid(),
        torch.nn.Linear(128, 128),
        torch.nn.Sigmoid(),
        torch.nn.Linear(128, 128),
        torch.nn.Sigmoid(),
        torch.nn.Linear(128, 1),
        torch.nn.Sigmoid(),
    ).to(device).eval()
    pool_sd = torch.load(w_p / "Pooling.pt", map_location="cpu", weights_only=False)
    gate_sd = {k.replace("readout.gate_nn._orig_mod.", "", 1).replace("readout.gate_nn.", "", 1): v for k, v in pool_sd.items()}
    gate_nn.load_state_dict(gate_sd, strict=True)
    return ouro_wln, gate_nn


@torch.no_grad()
def extract_ouroboros_for_smiles(
    smiles_list: list[str],
    device: torch.device,
    batch_size: int = 512,
    workers: int = 16,
    cached_encoder: tuple | None = None,
) -> np.ndarray:
    ouro_wln, gate_nn = cached_encoder if cached_encoder is not None else _load_ouroboros_encoder(device)
    n = len(smiles_list)
    out = np.zeros((n, 2048), dtype=np.float16)
    chunk_sz = 32768
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for cs in range(0, n, chunk_sz):
            ce = min(cs + chunk_sz, n)
            sub_smi = smiles_list[cs:ce]
            sub_chunks = [sub_smi[i : i + 1024] for i in range(0, len(sub_smi), 1024)]
            graphs = []
            for res in ex.map(_featurize_wln_chunk, sub_chunks):
                graphs.extend(res)
            for b0 in range(0, len(graphs), batch_size):
                sub = graphs[b0 : b0 + batch_size]
                nf_l, ef_l, src_l, dst_l, gid_l, valid_pos = [], [], [], [], [], []
                offset = 0
                for idx_in_b, g in enumerate(sub):
                    if g is None:
                        continue
                    nf, ef, src, dst = g
                    nv = len(nf)
                    nf_l.append(nf)
                    ef_l.append(ef)
                    src_l.append(src + offset)
                    dst_l.append(dst + offset)
                    gid_l.append(np.full(nv, len(valid_pos), dtype=np.int64))
                    valid_pos.append(cs + b0 + idx_in_b)
                    offset += nv
                if not valid_pos:
                    continue
                ng = len(valid_pos)
                nf_t = torch.from_numpy(np.concatenate(nf_l, axis=0)).to(device, non_blocking=True)
                ef_t = torch.from_numpy(np.concatenate(ef_l, axis=0)).to(device, non_blocking=True)
                src_t = torch.from_numpy(np.concatenate(src_l, axis=0)).to(device, non_blocking=True)
                dst_t = torch.from_numpy(np.concatenate(dst_l, axis=0)).to(device, non_blocking=True)
                gid_t = torch.from_numpy(np.concatenate(gid_l, axis=0)).to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    h_o = ouro_wln(nf_t, ef_t, src_t, dst_t)
                    gate = gate_nn(h_o.float())
                    alpha = _segment_softmax(gate, gid_t, ng)
                    z_o = torch.zeros((ng, 2048), device=device, dtype=torch.float32)
                    z_o.index_add_(0, gid_t, alpha * h_o.float())
                out[valid_pos] = z_o.cpu().numpy().astype(np.float16)
            if n > 20000:
                print(f"  [Ouroboros-VS] {ce:,}/{n:,} ({100*ce/n:.1f}%) in {time.time()-t0:.1f}s", flush=True)
    return out


# =============================================================================
# 1. Build Full Un-Downsampled LIT-PCBA + Real 3D DrugCLIP + Leakage Audit
# =============================================================================
def build_litpcba(args: argparse.Namespace) -> None:
    t_start = time.time()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    print(f"[LIT-PCBA] Reading {args.tgz} (ZERO downsampling)...", flush=True)
    raw_targets: dict[str, dict] = {}
    unique_raw_smiles: set[str] = set()
    with tarfile.open(args.tgz, "r:gz") as tf:
        members = tf.getmembers()
        target_names = sorted({m.name.split("/")[0] for m in members if "/" in m.name})
        for tname in target_names:
            raw_targets[tname] = {"actives_raw": [], "inactives_raw": [], "pdbs": {}}
        for m in members:
            if not m.isfile() or "/" not in m.name:
                continue
            tname, fname = m.name.split("/", 1)
            if fname == "actives.smi" or fname == "inactives.smi":
                key = "actives_raw" if fname == "actives.smi" else "inactives_raw"
                text = tf.extractfile(m).read().decode("utf-8", errors="replace")
                for line in text.splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    smi = s.split()[0]
                    raw_targets[tname][key].append(smi)
                    unique_raw_smiles.add(smi)
            elif fname.endswith("_protein.mol2") or fname.endswith("_ligand.mol2"):
                pdb_id = fname.split("_")[0]
                kind = "protein" if fname.endswith("_protein.mol2") else "ligand"
                raw_targets[tname]["pdbs"].setdefault(pdb_id, {})[kind] = tf.extractfile(m).read().decode("utf-8", errors="replace")

    raw_list = sorted(unique_raw_smiles)
    print(f"[LIT-PCBA] {len(target_names)} targets, {len(raw_list):,} unique raw SMILES. Standardizing + ECFP ({args.workers} workers)...", flush=True)
    raw_to_mid: dict[str, int] = {}
    canon_to_mid: dict[str, int] = {}
    mol_smiles: list[str] = []
    mol_scaffolds: list[str] = []
    mol_feats_list: list[np.ndarray] = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for raw_smi, (cs, feat, sc) in zip(raw_list, ex.map(_std_and_feat_worker, raw_list, chunksize=512)):
            if cs is None or feat is None:
                continue
            mid = canon_to_mid.get(cs)
            if mid is None:
                mid = len(mol_smiles)
                canon_to_mid[cs] = mid
                mol_smiles.append(cs)
                mol_scaffolds.append(sc)
                mol_feats_list.append(feat)
            raw_to_mid[raw_smi] = mid

    n_mols = len(mol_smiles)
    mol_feats = np.stack(mol_feats_list, axis=0)  # [N, 2227] float16
    np.save(out_dir / "mol_features.npy", mol_feats)
    (out_dir / "mol_smiles.json").write_text(json.dumps(mol_smiles), encoding="utf-8")
    (out_dir / "mol_scaffolds.json").write_text(json.dumps(mol_scaffolds), encoding="utf-8")
    print(f"[LIT-PCBA] Saved {n_mols:,} canonical molecules ({mol_feats.nbytes/1e9:.2f} GB) in {time.time()-t_start:.1f}s", flush=True)

    # Extract Ouroboros_M1c embeddings for ALL unique LIT-PCBA molecules
    print(f"[LIT-PCBA] Extracting Ouroboros_M1c embeddings for {n_mols:,} molecules...", flush=True)
    ouro_emb = extract_ouroboros_for_smiles(mol_smiles, device, batch_size=512, workers=min(args.workers, 16))
    np.save(out_dir / "mol_emb_ouroboros.npy", ouro_emb)

    # Extract 3D crystal pockets, protein sequences, and strict homology audit against bioassay-v1!
    train_corpus = BioAssayCorpus(args.train_data)
    target_meta_train = json.loads((Path(args.train_data) / "target_meta.json").read_text(encoding="utf-8"))
    train_kmers = [
        _sequence_kmers(t["sequence"])
        for t in target_meta_train
        if t.get("split") == "train" and t.get("sequence")
    ]
    train_smiles_set = {
        train_corpus.mol_smiles[int(mid)]
        for aidx in train_corpus.assay_indices("train")
        for mid in train_corpus.get_assay(int(aidx))["mol_ids"]
    }

    print(f"[LIT-PCBA] Loading official Science 2026 DrugCLIP on {device}...", flush=True)
    dc_model, mol_dict, poc_dict = _load_drugclip_model(device)

    target_feats = np.zeros((len(target_names), 426), dtype=np.float32)
    target_meta = []
    pocket_embs_by_target: dict[str, np.ndarray] = {}
    targets_npz: dict[str, np.ndarray] = {}

    for ti, tname in enumerate(target_names):
        td = raw_targets[tname]
        # Map actives and inactives cleanly (active overrides inactive if both occur)
        act_mids = sorted({raw_to_mid[s] for s in td["actives_raw"] if s in raw_to_mid})
        act_set = set(act_mids)
        inact_mids = sorted({raw_to_mid[s] for s in td["inactives_raw"] if s in raw_to_mid and raw_to_mid[s] not in act_set})
        mids = np.array(act_mids + inact_mids, dtype=np.int32)
        labels = np.array([1] * len(act_mids) + [0] * len(inact_mids), dtype=np.int8)
        targets_npz[f"{tname}_mol_ids"] = mids
        targets_npz[f"{tname}_labels"] = labels

        # Parse crystal pockets & longest protein sequence across PDBs
        pdb_pocket_embs = []
        best_seq = ""
        for pdb_id, pdata in sorted(td["pdbs"].items()):
            if "protein" not in pdata or "ligand" not in pdata:
                continue
            pe, pc, pr = parse_mol2_atoms(pdata["protein"])
            _, lc, _ = parse_mol2_atoms(pdata["ligand"])
            seq = extract_sequence_from_mol2(pr)
            if len(seq) > len(best_seq):
                best_seq = seq
            pa, pcoords = extract_6a_pocket(pe, pc, pr, lc, cutoff=6.0, max_atoms=254)
            if len(pa) >= 5:
                tok, dst, edg = _tokenize_centered_3d(pa, pcoords, poc_dict, max_atoms=256)
                emb = encode_drugclip_batch(dc_model, [(tok, dst, edg)], device, is_pocket=True)[0]
                pdb_pocket_embs.append(emb)

        if best_seq:
            target_feats[ti] = featurize_protein(best_seq)
        p_arr = np.stack(pdb_pocket_embs, axis=0) if pdb_pocket_embs else np.zeros((1, 128), dtype=np.float32)
        pocket_embs_by_target[tname] = p_arr
        targets_npz[f"{tname}_pocket_embs"] = p_arr.astype(np.float32)

        # Strict protein-homology leakage audit against bioassay-v1 train!
        q_km = _sequence_kmers(best_seq) if best_seq else set()
        max_jacc = 0.0
        if q_km:
            for tk in train_kmers:
                inter = len(q_km & tk)
                if inter > 0:
                    j = inter / float(len(q_km | tk))
                    if j > max_jacc:
                        max_jacc = j
        act_overlap = sum(1 for m in act_mids if mol_smiles[m] in train_smiles_set) / max(len(act_mids), 1)
        target_meta.append({
            "target": tname,
            "n_actives": len(act_mids),
            "n_inactives": len(inact_mids),
            "n_total": len(mids),
            "n_pdbs": len(pdb_pocket_embs),
            "seq_len": len(best_seq),
            "max_train_protein_4mer_jaccard": round(max_jacc, 4),
            "strictly_unseen_protein": bool(max_jacc < 0.25),
            "active_mol_in_train_frac": round(act_overlap, 4),
        })
        print(
            f"  [Target {tname:9s}] total={len(mids):7,d} (act={len(act_mids):4d}, {100*len(act_mids)/max(len(mids),1):.3f}%) | "
            f"PDBs={len(pdb_pocket_embs):2d} | max_prot_jacc={max_jacc:.3f} ({'UNSEEN' if max_jacc<0.25 else 'HOMOLOG'})",
            flush=True,
        )

    np.save(out_dir / "target_features.npy", target_feats)

    # Encode ALL unique LIT-PCBA molecules in 3D via DrugCLIP (parallel ETKDGv3 across workers + GPU batching!)
    print(f"[LIT-PCBA] Generating 3D conformers & DrugCLIP 128-d embeddings for {n_mols:,} molecules ({args.workers} CPU workers)...", flush=True)
    dc_mol_emb = np.zeros((n_mols, 128), dtype=np.float16)
    chunk_sz = 16384
    t_dc = time.time()
    n_fail_3d = 0
    for cs in range(0, n_mols, chunk_sz):
        ce = min(cs + chunk_sz, n_mols)
        chunk = mol_smiles[cs:ce]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            confs = list(ex.map(_conformer_worker, chunk, chunksize=64))
        valid_ids, tok_items = [], []
        for loc_i, c in enumerate(confs):
            if c is None:
                n_fail_3d += 1
                continue
            atoms, coords = c
            valid_ids.append(loc_i)
            tok_items.append(_tokenize_centered_3d(atoms, coords, mol_dict, max_atoms=256))
        for b0 in range(0, len(tok_items), 256):
            emb_b = encode_drugclip_batch(dc_model, tok_items[b0 : b0 + 256], device, is_pocket=False)
            for k, loc_i in enumerate(valid_ids[b0 : b0 + 256]):
                dc_mol_emb[cs + loc_i] = emb_b[k].astype(np.float16)
        print(f"  [DrugCLIP-3D] {ce:,}/{n_mols:,} ({100*ce/n_mols:.1f}%) in {time.time()-t_dc:.1f}s (failed={n_fail_3d})", flush=True)

    np.save(out_dir / "mol_emb_drugclip_128.npy", dc_mol_emb)

    # Compute exact Real Science 2026 DrugCLIP t=0 Virtual Screening scores on ALL 15 targets!
    dc_f32 = dc_mol_emb.astype(np.float32)
    dc_summary = {}
    for tm in target_meta:
        tname = tm["target"]
        mids = targets_npz[f"{tname}_mol_ids"]
        labels = targets_npz[f"{tname}_labels"]
        p_embs = pocket_embs_by_target[tname]  # [N_pdb, 128]
        m_embs = dc_f32[mids]  # [N_t, 128]
        sims = m_embs @ p_embs.T  # [N_t, N_pdb]
        score_max = sims.max(axis=1).astype(np.float32)
        score_mean = sims.mean(axis=1).astype(np.float32)
        targets_npz[f"{tname}_drugclip_max"] = score_max
        targets_npz[f"{tname}_drugclip_mean"] = score_mean
        m_max = compute_vs_metrics(labels, score_max)
        m_mean = compute_vs_metrics(labels, score_mean)
        dc_summary[tname] = {"max_pdb": m_max, "mean_pdb": m_mean}
        print(
            f"  [DrugCLIP-3D {tname:9s}] MaxPDB: AUROC={m_max['auroc']:.4f} EF1%={m_max['ef1']:5.2f} BEDROC={m_max['bedroc20']:.4f} Hits@150={m_max['hits_top150']:3d} | "
            f"MeanPDB: EF1%={m_mean['ef1']:5.2f}",
            flush=True,
        )

    np.savez_compressed(out_dir / "litpcba_targets.npz", **targets_npz)
    mean_ef1_max = float(np.mean([v["max_pdb"]["ef1"] for v in dc_summary.values()]))
    mean_auc_max = float(np.mean([v["max_pdb"]["auroc"] for v in dc_summary.values()]))
    mean_bed_max = float(np.mean([v["max_pdb"]["bedroc20"] for v in dc_summary.values()]))
    manifest = {
        "n_unique_mols": n_mols,
        "n_targets": len(target_names),
        "n_strictly_unseen_targets": sum(1 for t in target_meta if t["strictly_unseen_protein"]),
        "total_measurements": int(sum(t["n_total"] for t in target_meta)),
        "total_actives": int(sum(t["n_actives"] for t in target_meta)),
        "drugclip_zero_shot_all15": {
            "mean_auroc": round(mean_auc_max, 5),
            "mean_ef1": round(mean_ef1_max, 3),
            "mean_bedroc20": round(mean_bed_max, 5),
        },
        "targets": target_meta,
        "drugclip_per_target": dc_summary,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[LIT-PCBA] COMPLETE in {time.time()-t_start:.1f}s! DrugCLIP 3D All-15 Mean AUROC={mean_auc_max:.4f}, EF1%={mean_ef1_max:.2f}x, BEDROC20={mean_bed_max:.4f}", flush=True)


# =============================================================================
# 2. Fast GPU-Exact Policies for Huge Un-Downsampled Pools (Up to 362K mols!)
# =============================================================================
class FastGPUTanimotoGP(BaseDiscoveryPolicy):
    """Exact Tanimoto GP-BO accelerated with PyTorch GPU matmul (zero approximation, <30ms on 360K mols!)."""

    def __init__(self, device: torch.device, ucb_beta: float = 0.5, noise_var: float = 0.1, fp_dim: int = ECFP_BITS + 167, prior_scores: np.ndarray | None = None, name: str = "Tanimoto_GP_BO"):
        self.device = device
        self.ucb_beta = ucb_beta
        self.noise_var = noise_var
        self.fp_dim = fp_dim
        self.prior_scores = prior_scores
        self.name = name

    @torch.no_grad()
    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, **kwargs):
        n = len(pool_feats)
        if len(obs_indices) == 0:
            return self.prior_scores.copy() if self.prior_scores is not None else rng.random(n)
        key = f"gpu_fp_{id(pool_feats)}"
        if key not in cache:
            # Keep float16 binary fp matrix on GPU (362K x 2215 fp16 = 1.6 GB -> fits effortlessly on RTX 4090!)
            fp = torch.from_numpy(pool_feats[:, : self.fp_dim]).to(self.device, dtype=torch.float16)
            norms = fp.float().sum(dim=1)  # binary 0/1 fingerprint -> sum == ||x||^2
            cache[key] = (fp, norms)
        fp, norms = cache[key]
        obs = torch.as_tensor(obs_indices, dtype=torch.long, device=self.device)
        fp_obs = fp[obs]  # [K, F]
        n_obs = norms[obs]  # [K]

        # Exact Tanimoto kernel K_po [N, K] & K_oo [K, K] in float32 via fp16 GEMM!
        dot_po = torch.matmul(fp, fp_obs.T).float()
        denom_po = (norms.unsqueeze(1) + n_obs.unsqueeze(0) - dot_po).clamp(min=1e-6)
        K_po = dot_po / denom_po  # [N, K]
        K_oo = K_po[obs]  # [K, K]

        y = np.asarray(obs_values, dtype=np.float32)
        if is_continuous:
            y_c = y - y.mean()
            y_s = max(float(y.std()), 0.5)
            y_t = torch.from_numpy(y_c / y_s).to(self.device)
        else:
            # Exact binary GP centered around empirical base rate (0.05 if all-zero so failures repel!)
            y_bin = (y > 0.5).astype(np.float32)
            base = float(y_bin.mean()) if y_bin.sum() > 0 else 0.10
            y_t = torch.from_numpy(y_bin - base).to(self.device)

        L = torch.linalg.cholesky(K_oo + self.noise_var * torch.eye(len(obs), device=self.device))
        alpha = torch.cholesky_solve(y_t.unsqueeze(-1), L).squeeze(-1)
        mu = torch.matmul(K_po, alpha)
        v = torch.linalg.solve_triangular(L, K_po.T, upper=False)
        sd = (1.0 - (v * v).sum(dim=0)).clamp(min=1e-4).sqrt()
        return (mu + self.ucb_beta * sd).cpu().numpy()


class FastGPUENS(BaseDiscoveryPolicy):
    """Exact Nonmyopic Active Search (ENS, Jiang et al. ICML 2017) accelerated with PyTorch GPU Tanimoto kernel."""

    def __init__(self, device: torch.device, noise_var: float = 0.08, top_eval_k: int = 80, fp_dim: int = ECFP_BITS + 167, name: str = "ENS_Nonmyopic_AS"):
        self.device = device
        self.noise_var = noise_var
        self.top_eval_k = top_eval_k
        self.fp_dim = fp_dim
        self.name = name

    @torch.no_grad()
    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, rem_budget: int = 10, total_budget: int = 25, **kwargs):
        n = len(pool_feats)
        if len(obs_indices) == 0:
            return rng.random(n)
        key = f"gpu_fp_{id(pool_feats)}"
        if key not in cache:
            fp = torch.from_numpy(pool_feats[:, : self.fp_dim]).to(self.device, dtype=torch.float16)
            norms = fp.float().sum(dim=1)
            cache[key] = (fp, norms)
        fp, norms = cache[key]

        obs_np = np.asarray(obs_indices, dtype=np.int64)
        obs_t = torch.as_tensor(obs_np, dtype=torch.long, device=self.device)
        fp_obs = fp[obs_t]
        n_obs = norms[obs_t]
        dot_po = torch.matmul(fp, fp_obs.T).float()
        K_po = dot_po / (norms.unsqueeze(1) + n_obs.unsqueeze(0) - dot_po).clamp(min=1e-6)
        K_oo = K_po[obs_t]

        y_raw = (obs_values >= 6.5).astype(np.float32) if is_continuous else (obs_values > 0.5).astype(np.float32)
        prior_p = max(0.05, min(0.5, float(y_raw.mean()) if y_raw.sum() > 0 else 0.10))
        y_c = torch.from_numpy(y_raw - prior_p).to(self.device)

        L = torch.linalg.cholesky(K_oo + self.noise_var * torch.eye(len(obs_np), device=self.device))
        alpha = torch.cholesky_solve(y_c.unsqueeze(-1), L).squeeze(-1)
        p_all = (prior_p + torch.matmul(K_po, alpha)).clamp(1e-4, 1.0 - 1e-4)
        v_all = torch.linalg.solve_triangular(L, K_po.T, upper=False)  # [K, N]
        var_all = (1.0 - (v_all * v_all).sum(dim=0)).clamp(min=1e-5)

        obs_mask = torch.zeros(n, dtype=torch.bool, device=self.device)
        obs_mask[obs_t] = True
        p_masked = p_all.masked_fill(obs_mask, -1.0)
        ucb_masked = (p_all + 0.5 * var_all.sqrt()).masked_fill(obs_mask, -1.0)
        if rem_budget <= 1:
            return p_masked.cpu().numpy()

        # Exact 1-step nonmyopic lookahead on top promising candidates over top-1500 frontier
        c1 = torch.topk(p_masked, k=min(self.top_eval_k, n - len(obs_np))).indices
        c2 = torch.topk(ucb_masked, k=min(self.top_eval_k // 2, n - len(obs_np))).indices
        cand = torch.unique(torch.cat([c1, c2]))
        f1 = torch.topk(p_masked, k=min(1200, n - len(obs_np))).indices
        f2 = torch.topk(ucb_masked, k=min(300, n - len(obs_np))).indices
        frontier = torch.unique(torch.cat([cand, f1, f2]))

        fp_f = fp[frontier]
        fp_c = fp[cand]
        dot_fc = torch.matmul(fp_f, fp_c.T).float()
        K_fc = dot_fc / (norms[frontier].unsqueeze(1) + norms[cand].unsqueeze(0) - dot_fc).clamp(min=1e-6)
        cov_fc = K_fc - torch.matmul(v_all[:, frontier].T, v_all[:, cand])  # [F, C]

        p_f = p_all[frontier].cpu().numpy()
        p_c = p_all[cand].cpu().numpy()
        var_c = var_all[cand].cpu().numpy()
        cov_np = cov_fc.cpu().numpy()
        cand_np = cand.cpu().numpy()
        front_np = frontier.cpu().numpy()
        pos_map = {int(g): i for i, g in enumerate(front_np)}

        scores = p_masked.cpu().numpy().astype(np.float64)
        b_rem = min(rem_budget - 1, len(p_f) - 1)
        for ci in range(len(cand_np)):
            pi = float(p_c[ci])
            gain = cov_np[:, ci] / (float(var_c[ci]) + self.noise_var)
            p1 = np.clip(p_f + gain * (1.0 - pi), 0.0, 1.0)
            p0 = np.clip(p_f + gain * (0.0 - pi), 0.0, 1.0)
            sp = pos_map[int(cand_np[ci])]
            p1[sp] = -1.0
            p0[sp] = -1.0
            fut1 = float(np.partition(p1, -b_rem)[-b_rem:].sum()) if b_rem > 0 else 0.0
            fut0 = float(np.partition(p0, -b_rem)[-b_rem:].sum()) if b_rem > 0 else 0.0
            scores[cand_np[ci]] = pi * (1.0 + fut1) + (1.0 - pi) * fut0
        return scores


class FastGPUMolLoopPolicy(BaseDiscoveryPolicy):
    """Exact MolLoop v3.1 policy optimized for huge 360K-molecule un-downsampled pools!
    Supports optional calibrated 3D DrugCLIP prior injection (DrugCLIP + MolLoop Closed-Loop!)."""

    def __init__(
        self,
        model: MolLoop,
        device: torch.device,
        *,
        ucb_beta: float = 0.5,
        drugclip_prior: np.ndarray | None = None,
        prior_weight: float = 0.5,
        use_budget_policy: bool = False,
        use_ens_lookahead: bool = False,
        rag_bank=None,
        name: str = "MolLoop",
    ):
        self.model = model
        self.device = device
        self.ucb_beta = ucb_beta
        self.drugclip_prior = drugclip_prior
        self.prior_weight = prior_weight
        self.use_budget_policy = use_budget_policy
        self.use_ens_lookahead = use_ens_lookahead
        self.rag_bank = rag_bank
        self.name = name

    @torch.no_grad()
    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, rem_budget: int = 10, total_budget: int = 25, **kwargs):
        self.model.eval()
        n = len(pool_feats)
        # Pre-encode pool_z ONCE per target (takes <0.3s for 360K molecules on RTX 4090!)
        z_key = f"ml_z_{id(self.model)}_{id(pool_feats)}"
        if z_key not in cache:
            zs = []
            for s in range(0, n, 8192):
                bf = torch.from_numpy(np.asarray(pool_feats[s : s + 8192], dtype=np.float32)).to(self.device, non_blocking=True)
                zs.append(self.model.encode_molecules(bf).half())
            cache[z_key] = torch.cat(zs, dim=0)
        pool_z_h = cache[z_key]

        req_t_dim = int(self.model.config.target_in_dim)
        if target_feat is not None and len(target_feat) >= req_t_dim:
            t_feat = torch.from_numpy(target_feat[:req_t_dim].astype(np.float32)).unsqueeze(0).to(self.device)
            eff_has_t = bool(has_target)
        else:
            t_feat = None
            eff_has_t = False
        has_t = torch.tensor([eff_has_t], dtype=torch.bool, device=self.device)
        is_c = torch.tensor([is_continuous], dtype=torch.bool, device=self.device)

        aux_z = aux_fb = aux_mask = None
        if self.rag_bank is not None and self.model.config.use_cross_assay_rag:
            if eff_has_t and target_feat is not None:
                rag_key = f"rag_tgt_{id(self.model)}_{id(self.rag_bank)}"
                if rag_key not in cache:
                    af_np, afb_np, am_np = self.rag_bank.retrieve_by_target(target_feat[:req_t_dim], top_r=3, max_tokens=16)
                    if bool(np.any(am_np)):
                        cache[rag_key] = (
                            self.model.encode_molecules(torch.from_numpy(af_np).to(self.device)).unsqueeze(0),
                            torch.from_numpy(afb_np).unsqueeze(0).to(self.device),
                            torch.from_numpy(am_np).unsqueeze(0).to(self.device),
                        )
                    else:
                        cache[rag_key] = (None, None, None)
                aux_z, aux_fb, aux_mask = cache[rag_key]
            elif len(obs_indices) > 0:
                obs_a = np.asarray(obs_indices, dtype=np.int64)
                fb_np_r = encode_feedback_array(obs_values, is_continuous, drop_anchor=False)
                af_np, afb_np, am_np = self.rag_bank.retrieve_by_feedback(
                    np.asarray(pool_feats[obs_a], dtype=np.float32), fb_np_r, top_r=2, max_tokens=12
                )
                if bool(np.any(am_np)):
                    aux_z = self.model.encode_molecules(torch.from_numpy(af_np).to(self.device)).unsqueeze(0)
                    aux_fb = torch.from_numpy(afb_np).unsqueeze(0).to(self.device)
                    aux_mask = torch.from_numpy(am_np).unsqueeze(0).to(self.device)

        ctx_f = None
        if len(obs_indices) == 0:
            state = self.model.infer_query_state(
                None, None, None, t_feat, has_t, is_c, batch_size=1,
                aux_z=aux_z, aux_fb=aux_fb, aux_mask=aux_mask,
            )
        else:
            obs = np.asarray(obs_indices, dtype=np.int64)
            ctx_z = pool_z_h[torch.from_numpy(obs).to(self.device)].float().unsqueeze(0)
            ctx_f = torch.from_numpy(np.asarray(pool_feats[obs], dtype=np.float32)).unsqueeze(0).to(self.device)
            fb = torch.from_numpy(encode_feedback_array(obs_values, is_continuous, drop_anchor=False)).unsqueeze(0).to(self.device)
            mask = torch.ones((1, len(obs)), dtype=torch.bool, device=self.device)
            state = self.model.infer_query_state(
                ctx_z, fb, mask, t_feat, has_t, is_c, ctx_feats=ctx_f, batch_size=1,
                aux_z=aux_z, aux_fb=aux_fb, aux_mask=aux_mask,
            )

        # Score all N candidates in chunks of 8192 (exact MolLoop prior + residual multi-scale GP!)
        from .model import torch_aux_cos_sim

        need_bma_k = (
            self.use_ens_lookahead
            and (not is_continuous)
            and len(obs_indices) > 0
            and bool((obs_values > 0.5).sum() > 0)
        )
        means, gp_stds, ens_stds, priors, priors_t0, sars, sims, k_po_chunks = [], [], [], [], [], [], [], []
        for s in range(0, n, 8192):
            e = min(s + 8192, n)
            cz = pool_z_h[s:e].float().unsqueeze(0)
            cf = torch.from_numpy(np.asarray(pool_feats[s:e], dtype=np.float32)).unsqueeze(0).to(self.device, non_blocking=True)
            out = self.model.score_embeddings(state, cz, cand_feats=cf)
            means.append(out["mean"][0])
            gp_stds.append(out["gp_std"][0])
            if self.use_budget_policy or self.use_ens_lookahead:
                priors.append(out["prior_mean"][0])
            if need_bma_k:
                priors_t0.append(out.get("prior_t0_mean", out["prior_mean"])[0])
            if self.use_budget_policy:
                ens_stds.append(out["ens_std"][0])
                sars.append(out.get("delta_sar_mean", torch.zeros_like(out["mean"]))[0])
                if ctx_f is not None:
                    sims.append(torch_tanimoto_sim(cf, ctx_f, self.model.config.chem_fp_dim)[0])
            if need_bma_k and ctx_f is not None:
                ch_b = torch_tanimoto_sim(cf, ctx_f, self.model.config.chem_fp_dim)
                ax_b = (
                    torch_aux_cos_sim(cf, ctx_f, self.model.config.aux_mol_dim, gamma=self.model.config.aux_kernel_gamma)
                    if self.model.config.aux_mol_dim > 0
                    else None
                )
                k_po_chunks.append(self.model._compute_psd_kernel(cz, state["ctx_z"], ch_b, aux_sim=ax_b, is_cont_batch=is_c)[0].mean(dim=0))
        mu_t = torch.cat(means, dim=0)
        sd_t = torch.cat(gp_stds, dim=0)
        if self.use_budget_policy and len(obs_indices) > 0:
            use_v5_pf = bool(getattr(self.model.config, "use_v5_policy_feats", False))
            eig = compute_frontier_eig(pool_z_h.float().unsqueeze(0), mu_t.unsqueeze(0), sd_t.unsqueeze(0)) if use_v5_pf else None
            pos_bool = torch.from_numpy((obs_values > 0.5).astype(bool)).unsqueeze(0).to(self.device)
            pfeats = build_acquisition_features(
                mu=mu_t.unsqueeze(0),
                gp_std=sd_t.unsqueeze(0),
                ens_std=torch.cat(ens_stds, dim=0).unsqueeze(0),
                prior_mean=torch.cat(priors, dim=0).unsqueeze(0),
                sim_to_obs=torch.cat(sims, dim=0).unsqueeze(0) if sims else None,
                obs_is_pos=pos_bool,
                num_obs=len(obs_indices),
                rem_budget=rem_budget,
                total_budget=total_budget,
                is_cont=is_continuous,
                eig=eig,
                delta_sar=torch.cat(sars, dim=0).unsqueeze(0),
                include_v5_feats=use_v5_pf,
            )
            score = self.model.policy_head(pfeats)[0].cpu().numpy()
        elif self.use_ens_lookahead and len(obs_indices) > 0:
            # Exact zero-param BIC Bayes-Factor BMA MolLoop-ENS over huge 360K pools (tiny VRAM!)
            pf_cpu = np.asarray(pool_feats, dtype=np.float32)
            obs_t = torch.as_tensor(obs_indices, dtype=torch.long, device=self.device)
            obs_mask = torch.zeros(n, dtype=torch.bool, device=self.device)
            obs_mask[obs_t] = True
            n_unobs = int((~obs_mask).sum().item())
            if rem_budget <= 1 or n_unobs <= 2 or state.get("gp_chol") is None:
                score = (mu_t + self.ucb_beta * sd_t).cpu().numpy()
            elif need_bma_k and k_po_chunks:
                # Strictly out-of-sample pre-experiment t=0 prior for unbiased Schwarz BIC Bayes Factor!
                pr_t = torch.cat(priors_t0, dim=0) if priors_t0 else torch.cat(priors, dim=0)
                y_bin = torch.from_numpy((obs_values > 0.5).astype(np.float32)).to(self.device)
                k_obs = int(y_bin.numel())
                prior_p = max(0.05, min(0.5, float(y_bin.mean().item())))
                b_bar = math.log(prior_p / (1.0 - prior_p))
                s0_f = pr_t.float()
                s0_z = (s0_f - s0_f.mean()) / s0_f.std().clamp(min=0.5)
                p0_cal_obs = torch.sigmoid(b_bar + s0_z[obs_t]).clamp(1e-4, 1.0 - 1e-4)
                ll_m1 = (y_bin * torch.log(p0_cal_obs) + (1.0 - y_bin) * torch.log(1.0 - p0_cal_obs)).sum()
                ll_m0 = (y_bin * math.log(prior_p) + (1.0 - y_bin) * math.log(1.0 - prior_p)).sum()
                log_bf = float((ll_m1 - ll_m0 - 0.5 * math.log(max(k_obs, 1))).clamp(-10.0, 10.0).item())
                w_bma = 1.0 / (1.0 + math.exp(-log_bf))

                K_po_m0 = torch.cat(k_po_chunks, dim=0)
                K_oo_m0 = K_po_m0[obs_t]
                noise_m0 = 0.08
                L0 = torch.linalg.cholesky(K_oo_m0 + noise_m0 * torch.eye(k_obs, device=self.device, dtype=torch.float32))
                alpha0 = torch.cholesky_solve((y_bin - prior_p).unsqueeze(-1), L0).squeeze(-1)
                p_m0 = (prior_p + torch.matmul(K_po_m0, alpha0)).clamp(1e-4, 1.0 - 1e-4)
                v0_all = torch.linalg.solve_triangular(L0, K_po_m0.T, upper=False)
                var0_all = (1.0 - (v0_all * v0_all).sum(dim=0)).clamp(min=1e-5)

                p_m1 = torch.sigmoid(mu_t.float()).clamp(1e-4, 1.0 - 1e-4)
                p_all = (1.0 - w_bma) * p_m0 + w_bma * p_m1
                sd_bma = (1.0 - w_bma) * var0_all.sqrt() + w_bma * sd_t.float()
                p_m = p_all.masked_fill(obs_mask, -1.0)
                u_m = (p_all + 0.5 * sd_bma).masked_fill(obs_mask, -1.0)
                c1 = torch.topk(p_m, k=min(80, n_unobs)).indices
                c2 = torch.topk(u_m, k=min(40, n_unobs)).indices
                cand = torch.unique(torch.cat([c1, c2]))
                f1 = torch.topk(p_m, k=min(1200, n_unobs)).indices
                f2 = torch.topk(u_m, k=min(300, n_unobs)).indices
                frontier = torch.unique(torch.cat([cand, f1, f2]))

                zf = pool_z_h[frontier].float().unsqueeze(0)
                zc = pool_z_h[cand].float().unsqueeze(0)
                ff = torch.from_numpy(pf_cpu[frontier.cpu().numpy()]).unsqueeze(0).to(self.device)
                fc = torch.from_numpy(pf_cpu[cand.cpu().numpy()]).unsqueeze(0).to(self.device)
                ch_fc = torch_tanimoto_sim(ff, fc, self.model.config.chem_fp_dim)
                ax_fc = (
                    torch_aux_cos_sim(ff, fc, self.model.config.aux_mol_dim, gamma=self.model.config.aux_kernel_gamma)
                    if self.model.config.aux_mol_dim > 0
                    else None
                )
                K_fc = self.model._compute_psd_kernel(zf, zc, ch_fc, aux_sim=ax_fc, is_cont_batch=is_c)[0].mean(dim=0)
                cov0_fc = K_fc - torch.matmul(v0_all[:, frontier].T, v0_all[:, cand])
                gain0 = cov0_fc / (var0_all[cand].unsqueeze(0) + noise_m0)

                p0_f = p_m0[frontier].unsqueeze(1)
                p0_c = p_m0[cand].unsqueeze(0)
                p1_m0 = (p0_f + gain0 * (1.0 - p0_c)).clamp(0.0, 1.0)
                p0_m0 = (p0_f + gain0 * (0.0 - p0_c)).clamp(0.0, 1.0)
                amp = float(torch.nn.functional.softplus(self.model.raw_gp_amp_bin).mean().item())
                mu_front = mu_t[frontier].float().unsqueeze(1)
                p1_c = p_m1[cand].unsqueeze(0)
                p1_m1 = torch.sigmoid(mu_front + amp * gain0 * (1.0 - p1_c))
                p0_m1 = torch.sigmoid(mu_front + amp * gain0 * (0.0 - p1_c))

                p1 = (1.0 - w_bma) * p1_m0 + w_bma * p1_m1
                p0 = (1.0 - w_bma) * p0_m0 + w_bma * p0_m1
                p_c = p_all[cand]
                self_m = frontier.unsqueeze(1) == cand.unsqueeze(0)
                p1 = p1.masked_fill(self_m, -1.0)
                p0 = p0.masked_fill(self_m, -1.0)
                b_rem = min(rem_budget - 1, frontier.size(0) - 1)
                fut1 = torch.topk(p1, k=b_rem, dim=0).values.sum(dim=0) if b_rem > 0 else torch.zeros_like(p_c)
                fut0 = torch.topk(p0, k=b_rem, dim=0).values.sum(dim=0) if b_rem > 0 else torch.zeros_like(p_c)
                ens_c = p_c * (1.0 + fut1) + (1.0 - p_c) * fut0
                out_sc = p_m.clone()
                out_sc[cand] = ens_c + 1.0
                score = out_sc.cpu().numpy()
            elif not is_continuous:
                # 0-positive binary cold-start: pure MolLoop falsification UCB
                score = (mu_t + self.ucb_beta * sd_t).cpu().numpy()
            else:
                p_all = torch.sigmoid(mu_t.float()).clamp(1e-4, 1.0 - 1e-4)
                p_m = p_all.masked_fill(obs_mask, -1.0)
                u_m = (mu_t.float() + 0.5 * sd_t.float()).masked_fill(obs_mask, -1e9)
                f1 = torch.topk(p_m, k=min(1200, n_unobs)).indices
                f2 = torch.topk(u_m, k=min(300, n_unobs)).indices
                sub_idx = torch.unique(torch.cat([f1, f2]))
                sub_np = sub_idx.cpu().numpy()
                sub_z = pool_z_h[sub_idx].float()
                sub_f = torch.from_numpy(pf_cpu[sub_np]).to(self.device)
                sub_mu = mu_t[sub_idx]
                sub_sd = sd_t[sub_idx]
                sub_ens = self._score_frontier_ens(state, sub_z, sub_f, sub_mu, sub_sd, rem_budget=rem_budget)
                out_sc = p_all.clone()
                out_sc[sub_idx] = sub_ens + 1.0
                score = out_sc.cpu().numpy()
        else:
            score = (mu_t + self.ucb_beta * sd_t).cpu().numpy()

        if self.drugclip_prior is not None:
            # Standardize both onto comparable z-scale; decay 3D prior gently as real feedback grows
            dc = self.drugclip_prior
            dc_z = (dc - dc.mean()) / (dc.std() + 1e-6)
            sc_z = (score - score.mean()) / (score.std() + 1e-6)
            # At K=0 pure DrugCLIP 3D prior; as K grows, blend calibrated DrugCLIP 3D prior + MolLoop closed-loop!
            w_dc = 1.0 if len(obs_indices) == 0 else self.prior_weight * math.exp(-len(obs_indices) / 60.0)
            score = (1.0 - w_dc) * sc_z + w_dc * dc_z
        return score

    @torch.no_grad()
    def _score_frontier_ens(
        self,
        state: dict,
        sub_z: torch.Tensor,
        sub_f: torch.Tensor,
        sub_mu: torch.Tensor,
        sub_sd: torch.Tensor,
        *,
        rem_budget: int,
        top_eval_k: int = 80,
    ) -> torch.Tensor:
        """Exact vectorized MolLoop-ENS over a pre-selected unobserved frontier [F] (zero VRAM blowup on 360K pools)."""
        from .model import torch_aux_cos_sim

        m = self.model
        f_len = sub_z.size(0)
        p_f = torch.sigmoid(sub_mu.float()).clamp(1e-4, 1.0 - 1e-4)
        u_f = sub_mu.float() + 0.5 * sub_sd.float()
        c1 = torch.topk(p_f, k=min(top_eval_k, f_len)).indices
        c2 = torch.topk(u_f, k=min(max(top_eval_k // 2, 16), f_len)).indices
        cand = torch.unique(torch.cat([c1, c2]))

        zf = sub_z.unsqueeze(0)
        zc = sub_z[cand].unsqueeze(0)
        ff = sub_f.unsqueeze(0)
        fc = sub_f[cand].unsqueeze(0)
        ctx_z = state["ctx_z"]
        ctx_f = state.get("ctx_feats")
        gp_chol = state["gp_chol"]

        is_c_state = state.get("is_cont")
        is_all_neg = state.get("is_all_neg")
        is_all_neg_bin = state.get("is_all_neg_bin")
        ctx_mask = state.get("ctx_mask")

        chem_fc = torch_tanimoto_sim(ff, fc, m.config.chem_fp_dim)
        aux_fc = torch_aux_cos_sim(ff, fc, m.config.aux_mol_dim, gamma=m.config.aux_kernel_gamma) if m.config.aux_mol_dim > 0 else None
        K_fc = m._compute_effective_kernel(
            zf, zc, chem_sim=chem_fc, aux_sim=aux_fc, is_cont_batch=is_c_state,
            is_all_neg=is_all_neg, is_all_neg_bin=is_all_neg_bin, col_mask=None,
        )[0]

        chem_fo = torch_tanimoto_sim(ff, ctx_f, m.config.chem_fp_dim) if ctx_f is not None else None
        aux_fo = torch_aux_cos_sim(ff, ctx_f, m.config.aux_mol_dim, gamma=m.config.aux_kernel_gamma) if (m.config.aux_mol_dim > 0 and ctx_f is not None) else None
        K_fo = m._compute_effective_kernel(
            zf, ctx_z, chem_sim=chem_fo, aux_sim=aux_fo, is_cont_batch=is_c_state,
            is_all_neg=is_all_neg, is_all_neg_bin=is_all_neg_bin, col_mask=ctx_mask,
        )

        chem_co = torch_tanimoto_sim(fc, ctx_f, m.config.chem_fp_dim) if ctx_f is not None else None
        aux_co = torch_aux_cos_sim(fc, ctx_f, m.config.aux_mol_dim, gamma=m.config.aux_kernel_gamma) if (m.config.aux_mol_dim > 0 and ctx_f is not None) else None
        K_co = m._compute_effective_kernel(
            zc, ctx_z, chem_sim=chem_co, aux_sim=aux_co, is_cont_batch=is_c_state,
            is_all_neg=is_all_neg, is_all_neg_bin=is_all_neg_bin, col_mask=ctx_mask,
        )

        v_f = torch.linalg.solve_triangular(gp_chol, K_fo.transpose(-1, -2), upper=False)[0]
        v_c = torch.linalg.solve_triangular(gp_chol, K_co.transpose(-1, -2), upper=False)[0]
        cov_fc = (K_fc - torch.einsum("ekf,ekc->efc", v_f, v_c)).mean(dim=0)
        var_c = (1.0 - (v_c * v_c).sum(dim=1)).clamp(min=1e-4).mean(dim=0)
        noise = float(torch.nn.functional.softplus(m.raw_gp_noise).mean().item()) + float(m.config.gp_noise_floor)
        gain = cov_fc / (var_c.unsqueeze(0) + noise)

        amp = float(torch.nn.functional.softplus(m.raw_gp_amp_bin).mean().item())
        p_c = p_f[cand]
        p1 = torch.sigmoid(sub_mu.float().unsqueeze(1) + amp * gain * (1.0 - p_c.unsqueeze(0)))
        p0 = torch.sigmoid(sub_mu.float().unsqueeze(1) + amp * gain * (0.0 - p_c.unsqueeze(0)))
        self_idx = torch.arange(f_len, device=sub_z.device).unsqueeze(1) == cand.unsqueeze(0)
        p1 = p1.masked_fill(self_idx, -1.0)
        p0 = p0.masked_fill(self_idx, -1.0)

        b_rem = min(rem_budget - 1, f_len - 1)
        fut1 = torch.topk(p1, k=b_rem, dim=0).values.sum(dim=0) if b_rem > 0 else torch.zeros_like(p_c)
        fut0 = torch.topk(p0, k=b_rem, dim=0).values.sum(dim=0) if b_rem > 0 else torch.zeros_like(p_c)
        ens_c = p_c * (1.0 + fut1) + (1.0 - p_c) * fut0
        out = p_f.clone()
        out[cand] = ens_c + 1.0
        return out


class StaticScorePolicy(BaseDiscoveryPolicy):
    def __init__(self, scores: np.ndarray, name: str = "DrugCLIP_Static_3D"):
        self.scores = scores
        self.name = name

    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, **kwargs):
        return self.scores


class FastGPUPosOnlyTanimoto(BaseDiscoveryPolicy):
    def __init__(self, device: torch.device, fp_dim: int = ECFP_BITS + 167, name: str = "PosOnly_Tanimoto"):
        self.device = device
        self.fp_dim = fp_dim
        self.name = name

    @torch.no_grad()
    def score_pool(self, pool_feats, obs_indices, obs_values, is_continuous, target_feat, has_target, rng, cache, **kwargs):
        n = len(pool_feats)
        pos = [obs_indices[i] for i, v in enumerate(obs_values) if v > 0.5]
        if not pos:
            return rng.random(n)
        key = f"gpu_fp_{id(pool_feats)}"
        if key not in cache:
            fp = torch.from_numpy(pool_feats[:, : self.fp_dim]).to(self.device, dtype=torch.float16)
            norms = fp.float().sum(dim=1)
            cache[key] = (fp, norms)
        fp, norms = cache[key]
        pt = torch.as_tensor(pos, dtype=torch.long, device=self.device)
        dot = torch.matmul(fp, fp[pt].T).float()
        sim = dot / (norms.unsqueeze(1) + norms[pt].unsqueeze(0) - dot).clamp(min=1e-6)
        return sim.max(dim=1).values.cpu().numpy()


def simulate_batch_closed_loop(
    policy: BaseDiscoveryPolicy,
    pool_feats: np.ndarray,
    labels: np.ndarray,
    scaffolds: list[str],
    target_feat: np.ndarray | None,
    has_target: bool,
    init_obs: list[int],
    n_rounds: int,
    batch_size: int,
    seed: int = 42,
    shared_cache: dict | None = None,
) -> dict:
    """Realistic multi-round DMTA closed-loop virtual screening over full un-downsampled pool."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    obs = list(init_obs)
    obs_set = set(obs)
    cache = shared_cache if shared_cache is not None else {}

    round_hits: list[int] = []
    first_hit_round: int | None = None
    discovered_scafs: set[str] = set()

    for r in range(n_rounds):
        obs_vals = labels[obs].astype(np.float32)
        scores = policy.score_pool(
            pool_feats,
            obs,
            obs_vals,
            False,
            target_feat,
            has_target,
            rng,
            cache,
            rem_budget=n_rounds - r,
            total_budget=n_rounds,
        )
        scores = np.asarray(scores, dtype=np.float64).copy()
        if obs:
            scores[obs] = -1e18
        k = min(batch_size, n - len(obs))
        if k <= 0:
            break
        picks = np.argpartition(-scores, k - 1)[:k] if k < n else np.arange(n)
        picks = picks[np.argsort(-scores[picks])]
        hits_r = 0
        for p in picks:
            pi = int(p)
            obs.append(pi)
            obs_set.add(pi)
            if labels[pi] > 0.5:
                hits_r += 1
                discovered_scafs.add(scaffolds[pi])
        round_hits.append(hits_r)
        if first_hit_round is None and hits_r > 0:
            first_hit_round = r + 1

    total_tested = n_rounds * batch_size
    total_hits = int(sum(round_hits))
    hit_rate = total_hits / max(total_tested, 1)
    base_rate = float(labels.mean())
    ef_closed = hit_rate / max(base_rate, 1e-12)
    return {
        "total_hits": total_hits,
        "hit_rate": hit_rate,
        "ef_vs_random": ef_closed,
        "n_active_scaffolds": len(discovered_scafs),
        "found_any": 1.0 if total_hits > 0 else 0.0,
        "first_hit_round": first_hit_round if first_hit_round is not None else (n_rounds + 1),
    }


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    """Match BioAssayCorpus.get_mol_feats normalization exactly."""
    x = np.asarray(arr, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-6)


# =============================================================================
# 3. Evaluate All Models on Full Un-Downsampled LIT-PCBA (15 targets, 2.8M pairs)
# =============================================================================
def eval_litpcba(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    lit_dir = Path(args.litpcba_dir)
    manifest = json.loads((lit_dir / "manifest.json").read_text(encoding="utf-8"))
    npz = np.load(lit_dir / "litpcba_targets.npz")
    mol_feats_all = np.load(lit_dir / "mol_features.npy", mmap_mode="r")
    mol_ouro_all = np.load(lit_dir / "mol_emb_ouroboros.npy", mmap_mode="r")
    mol_scafs_all = json.loads((lit_dir / "mol_scaffolds.json").read_text(encoding="utf-8"))
    target_feats = np.load(lit_dir / "target_features.npy")
    v10_258_p = lit_dir / "target_emb_esm2_3d_v10_258.npy"
    esm2_pca_p = lit_dir / "target_emb_esm2_pca128.npy"
    poc_3d_p = lit_dir / "target_emb_3d_pocket_128.npy"
    if v10_258_p.exists():
        v10_258 = np.load(v10_258_p).astype(np.float32)
        if getattr(args, "zero_3d_pocket", False):
            v10_258[:, 128:] = 0.0
        target_feats = np.concatenate([target_feats.astype(np.float32), v10_258], axis=-1)
    else:
        if esm2_pca_p.exists():
            esm2_pca = np.load(esm2_pca_p).astype(np.float32)
            esm2_pca = esm2_pca / np.maximum(np.linalg.norm(esm2_pca, axis=-1, keepdims=True), 1e-6)
            target_feats = np.concatenate([target_feats.astype(np.float32), esm2_pca], axis=-1)
        if poc_3d_p.exists():
            poc_3d = np.load(poc_3d_p).astype(np.float32)
            if getattr(args, "zero_3d_pocket", False):
                poc_3d = np.zeros_like(poc_3d)
            target_feats = np.concatenate([target_feats.astype(np.float32), poc_3d], axis=-1)
    use_bp = bool(getattr(args, "use_budget_policy", False))
    use_ens = bool(getattr(args, "use_ens_lookahead", False))

    # Load MolLoop models & all trained P0 external baselines
    ml_ecfp, _ = load_checkpoint(args.molloop_ecfp, device=device)
    ml_ouro, _ = load_checkpoint(args.molloop_ouro, device=device) if args.molloop_ouro and Path(args.molloop_ouro).exists() else (None, None)
    ml_fused, _ = load_checkpoint(args.molloop_fused, device=device) if getattr(args, "molloop_fused", None) and Path(args.molloop_fused).exists() else (None, None)
    ml_zero, _ = load_checkpoint(args.molloop_zero_litpcba, device=device) if getattr(args, "molloop_zero_litpcba", None) and Path(args.molloop_zero_litpcba).exists() else (None, None)

    # Optional strictly train-only Cross-Assay RAG banks (separate strictly ZeroLeak bank for ml_zero!)
    rag_bank_fused = None
    rag_bank_zero = None
    need_rag_f = ml_fused is not None and ml_fused.config.use_cross_assay_rag and (not getattr(args, "no_rag", False))
    need_rag_z = ml_zero is not None and ml_zero.config.use_cross_assay_rag and (not getattr(args, "no_rag", False))
    if (need_rag_f or need_rag_z) and getattr(args, "rag_data", ""):
        from .data import compute_litpcba_exclusions
        from .rag import CrossAssayKnowledgeBank

        rag_corpus = BioAssayCorpus(
            args.rag_data,
            extra_dir=getattr(args, "rag_extra_data", "") or None,
            mol_emb_path=getattr(args, "rag_mol_emb", "") or None,
            target_emb_path=getattr(args, "rag_target_emb", "") or None,
            mol_fusion="concat",
            target_fusion="concat",
        )
        if need_rag_f:
            rag_bank_fused = CrossAssayKnowledgeBank(
                rag_corpus, rag_corpus.assay_indices("train"),
                target_3d_dim=ml_fused.config.target_3d_dim, precompute_train_nbrs=False, seed=args.seed,
            )
        if need_rag_z:
            ex_m, ex_t = compute_litpcba_exclusions(args.rag_data, args.litpcba_dir, extra_dir=getattr(args, "rag_extra_data", "") or None)
            z_aids = [i for i in rag_corpus.assay_indices("train") if int(rag_corpus.assay_meta[i]["target_idx"]) not in ex_t]
            rag_bank_zero = CrossAssayKnowledgeBank(
                rag_corpus, z_aids, exclude_mol_ids=ex_m,
                target_3d_dim=ml_zero.config.target_3d_dim, precompute_train_nbrs=False, seed=args.seed,
            )

    ext_models = {}
    if not getattr(args, "skip_external_baselines", False):
        for arch in ("mhnfs", "adkf_ift", "actfound", "assayformer"):
            p = Path(args.baselines_dir) / arch / "best.pt"
            if p.exists():
                m, _ = load_external_baseline(p, device=device)
                ext_models[arch] = m
                print(f"[Eval-LITPCBA] Loaded external baseline: {arch} from {p}", flush=True)

    # Evaluate TWO realistic closed-loop scenarios on EVERY un-downsampled target:
    # S1: Start from Real 3D DrugCLIP's Top-5 picks -> run 29 rounds x batch 5 = 145 closed-loop picks (total 150 tested!)
    # S2: Pure Failure Cold-Start: Start from DrugCLIP's Top-10 FALSE POSITIVES (0 actives!) -> run 25 rounds x batch 5 = 125 picks!
    scenarios = ["drugclip_top5_start", "pure_failure_top10_start"]
    results: dict[str, dict] = {sc: {"per_target": []} for sc in scenarios}
    t0_scores_report = []

    for ti, tm in enumerate(manifest["targets"]):
        tname = tm["target"]
        mids = npz[f"{tname}_mol_ids"]
        labels = npz[f"{tname}_labels"]
        # Use stronger MeanPDB DrugCLIP 3D score (4.38x EF1% vs 3.52x MaxPDB) to steelman DrugCLIP!
        dc_scores = npz[f"{tname}_drugclip_mean"]
        dc_scores_max = npz[f"{tname}_drugclip_max"]
        t_feat = target_feats[ti]
        has_t = bool(tm["seq_len"] > 20)

        pool_ecfp = np.asarray(mol_feats_all[mids], dtype=np.float32)
        need_ouro = (ml_ouro is not None) or (ml_fused is not None) or (ml_zero is not None)
        pool_ouro = _l2_normalize_rows(mol_ouro_all[mids]) if need_ouro else None
        pool_fused = np.concatenate([pool_ecfp, pool_ouro], axis=-1) if ((ml_fused is not None or ml_zero is not None) and pool_ouro is not None) else None
        scafs = [mol_scafs_all[int(m)] for m in mids]

        # t=0 zero-shot comparison on full un-downsampled library
        dc_m = compute_vs_metrics(labels, dc_scores)
        dc_m_max = compute_vs_metrics(labels, dc_scores_max)
        ml_ecfp_cache: dict = {}
        ml_t0_scores = FastGPUMolLoopPolicy(ml_ecfp, device).score_pool(pool_ecfp, [], np.array([]), False, t_feat, has_t, np.random.default_rng(0), ml_ecfp_cache)
        ml_t0_m = compute_vs_metrics(labels, ml_t0_scores)
        t0_rec = {"target": tname, "strictly_unseen": tm["strictly_unseen_protein"], "n_total": int(len(mids)), "n_actives": int(labels.sum()), "DrugCLIP_3D_MeanPDB": dc_m, "DrugCLIP_3D_MaxPDB": dc_m_max, "MolLoop_ECFP_t0": ml_t0_m}
        ml_ouro_cache: dict = {}
        if ml_ouro is not None and pool_ouro is not None:
            ml_o_t0 = FastGPUMolLoopPolicy(ml_ouro, device).score_pool(pool_ouro, [], np.array([]), False, t_feat, has_t, np.random.default_rng(0), ml_ouro_cache)
            t0_rec["MolLoop_Ouro_t0"] = compute_vs_metrics(labels, ml_o_t0)
        ml_fused_cache: dict = {}
        if ml_fused is not None and pool_fused is not None:
            ml_f_t0 = FastGPUMolLoopPolicy(ml_fused, device, rag_bank=rag_bank_fused).score_pool(pool_fused, [], np.array([]), False, t_feat, has_t, np.random.default_rng(0), ml_fused_cache)
            t0_rec["MolLoop_Fused_t0"] = compute_vs_metrics(labels, ml_f_t0)
        ml_zero_cache: dict = {}
        if ml_zero is not None and pool_fused is not None:
            ml_z_t0 = FastGPUMolLoopPolicy(ml_zero, device, rag_bank=rag_bank_zero).score_pool(pool_fused, [], np.array([]), False, t_feat, has_t, np.random.default_rng(0), ml_zero_cache)
            t0_rec["MolLoop_ZeroLeak_t0"] = compute_vs_metrics(labels, ml_z_t0)
        t0_scores_report.append(t0_rec)

        dc_order = np.argsort(-dc_scores)
        init_top5 = dc_order[:5].tolist()
        init_fail10 = [int(i) for i in dc_order if labels[i] == 0][:10]

        # Shared GPU fingerprint cache across all ECFP policies for blazing speed!
        fp_cache: dict = {}
        ext_caches = {k: {} for k in ext_models}

        policies_spec: list[tuple[str, BaseDiscoveryPolicy, np.ndarray, dict]] = [
            ("DrugCLIP_Static_3D", StaticScorePolicy(dc_scores), pool_ecfp, {}),
            ("DrugCLIP_3D+MolLoop_ECFP", FastGPUMolLoopPolicy(ml_ecfp, device, ucb_beta=0.35, drugclip_prior=dc_scores, prior_weight=0.5), pool_ecfp, ml_ecfp_cache),
            ("MolLoop_ECFP", FastGPUMolLoopPolicy(ml_ecfp, device, ucb_beta=0.35), pool_ecfp, ml_ecfp_cache),
            ("Tanimoto_GP_BO", FastGPUTanimotoGP(device, ucb_beta=0.5), pool_ecfp, fp_cache),
            ("ENS_Nonmyopic_AS", FastGPUENS(device), pool_ecfp, fp_cache),
            ("PosOnly_Tanimoto", FastGPUPosOnlyTanimoto(device), pool_ecfp, fp_cache),
            ("Random", RandomPolicy(), pool_ecfp, {}),
        ]
        if ml_ouro is not None and pool_ouro is not None:
            policies_spec.insert(2, ("DrugCLIP_3D+MolLoop_Ouro", FastGPUMolLoopPolicy(ml_ouro, device, ucb_beta=0.35, drugclip_prior=dc_scores, prior_weight=0.5), pool_ouro, ml_ouro_cache))
            policies_spec.insert(4, ("MolLoop_Ouro", FastGPUMolLoopPolicy(ml_ouro, device, ucb_beta=0.35), pool_ouro, ml_ouro_cache))
        if ml_fused is not None and pool_fused is not None:
            policies_spec.insert(2, ("DrugCLIP_3D+MolLoop_Fused", FastGPUMolLoopPolicy(ml_fused, device, ucb_beta=0.35, drugclip_prior=dc_scores, prior_weight=0.5, use_budget_policy=use_bp, use_ens_lookahead=use_ens, rag_bank=rag_bank_fused), pool_fused, ml_fused_cache))
            policies_spec.insert(4, ("MolLoop_Fused", FastGPUMolLoopPolicy(ml_fused, device, ucb_beta=0.35, use_budget_policy=use_bp, use_ens_lookahead=use_ens, rag_bank=rag_bank_fused), pool_fused, ml_fused_cache))
        if ml_zero is not None and pool_fused is not None:
            policies_spec.insert(2, ("DrugCLIP_3D+MolLoop_ZeroLeak", FastGPUMolLoopPolicy(ml_zero, device, ucb_beta=0.35, drugclip_prior=dc_scores, prior_weight=0.5, use_budget_policy=use_bp, use_ens_lookahead=use_ens, rag_bank=rag_bank_zero), pool_fused, ml_zero_cache))
            policies_spec.insert(4, ("MolLoop_ZeroLeak", FastGPUMolLoopPolicy(ml_zero, device, ucb_beta=0.35, use_budget_policy=use_bp, use_ens_lookahead=use_ens, rag_bank=rag_bank_zero), pool_fused, ml_zero_cache))
        for arch, m in ext_models.items():
            policies_spec.append((f"Ext_{arch}", NeuralBaselinePolicy(m, device, ucb_beta=0.35, name=arch), pool_ecfp, ext_caches[arch]))

        for sc_name, init_obs, n_rounds, bsz in [
            ("drugclip_top5_start", init_top5, 29, 5),
            ("pure_failure_top10_start", init_fail10, 25, 5),
        ]:
            t_rec = {
                "target": tname,
                "strictly_unseen": tm["strictly_unseen_protein"],
                "n_total": int(len(mids)),
                "n_actives": int(labels.sum()),
                "init_actives": int(labels[init_obs].sum()),
                "methods": {},
            }
            for pname, pol, pfeats, pcache in policies_spec:
                res = simulate_batch_closed_loop(
                    pol, pfeats, labels, scafs, t_feat, has_t, init_obs, n_rounds, bsz, seed=args.seed + ti, shared_cache=pcache
                )
                t_rec["methods"][pname] = res
            results[sc_name]["per_target"].append(t_rec)

        s1_m = results["drugclip_top5_start"]["per_target"][-1]["methods"]
        s2_m = results["pure_failure_top10_start"]["per_target"][-1]["methods"]
        print(
            f"[LIT-PCBA {ti+1:2d}/15 {tname:9s} N={len(mids):7,d}] "
            f"S1 Hits(145): DC_Static={s1_m['DrugCLIP_Static_3D']['total_hits']:3d} | "
            f"DC+ML_ECFP={s1_m['DrugCLIP_3D+MolLoop_ECFP']['total_hits']:3d} | "
            f"DC+ML_Fused={s1_m.get('DrugCLIP_3D+MolLoop_Fused', {}).get('total_hits', -1):3d} | "
            f"DC+ML_Zero={s1_m.get('DrugCLIP_3D+MolLoop_ZeroLeak', {}).get('total_hits', -1):3d} | "
            f"GP={s1_m['Tanimoto_GP_BO']['total_hits']:3d} | ENS={s1_m['ENS_Nonmyopic_AS']['total_hits']:3d} || "
            f"S2(0-pos) Hits: DC={s2_m['DrugCLIP_Static_3D']['total_hits']:2d}, "
            f"DC+ML_ECFP={s2_m['DrugCLIP_3D+MolLoop_ECFP']['total_hits']:2d}, "
            f"DC+ML_Zero={s2_m.get('DrugCLIP_3D+MolLoop_ZeroLeak', {}).get('total_hits', -1):2d}",
            flush=True,
        )
        del pool_ecfp, pool_ouro, pool_fused, fp_cache, ml_ecfp_cache, ml_ouro_cache, ml_fused_cache, ml_zero_cache, ext_caches
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate ALL-15 and STRICTLY-UNSEEN summaries + paired bootstrap CIs
    summary = {"zero_shot_t0": t0_scores_report, "scenarios": {}}
    for sc_name in scenarios:
        pt = results[sc_name]["per_target"]
        method_names = list(pt[0]["methods"].keys())
        agg_all = {}
        agg_unseen = {}
        for mn in method_names:
            for tag, sub in [("all15", pt), ("unseen_only", [r for r in pt if r["strictly_unseen"]])]:
                d = {
                    "n_targets": len(sub),
                    "mean_hits": round(float(np.mean([r["methods"][mn]["total_hits"] for r in sub])), 3),
                    "total_hits_sum": int(sum(r["methods"][mn]["total_hits"] for r in sub)),
                    "mean_ef": round(float(np.mean([r["methods"][mn]["ef_vs_random"] for r in sub])), 2),
                    "mean_scaffolds": round(float(np.mean([r["methods"][mn]["n_active_scaffolds"] for r in sub])), 3),
                    "found_any_rate": round(float(np.mean([r["methods"][mn]["found_any"] for r in sub])), 4),
                    "mean_first_hit_round": round(float(np.mean([r["methods"][mn]["first_hit_round"] for r in sub])), 2),
                }
                if tag == "all15":
                    agg_all[mn] = d
                else:
                    agg_unseen[mn] = d

        # Paired bootstrap vs DrugCLIP Static, GP-BO, ENS, and P0 baselines
        ref_key = (
            "DrugCLIP_3D+MolLoop_ZeroLeak"
            if "DrugCLIP_3D+MolLoop_ZeroLeak" in method_names
            else ("DrugCLIP_3D+MolLoop_Fused" if "DrugCLIP_3D+MolLoop_Fused" in method_names else "DrugCLIP_3D+MolLoop_ECFP")
        )
        ref_hits = [r["methods"][ref_key]["total_hits"] for r in pt]
        ref_ef = [r["methods"][ref_key]["ef_vs_random"] for r in pt]
        paired = {}
        for comp in method_names:
            if comp == ref_key:
                continue
            paired[f"{ref_key}_vs_{comp}_hits"] = paired_bootstrap_ci(ref_hits, [r["methods"][comp]["total_hits"] for r in pt])
            paired[f"{ref_key}_vs_{comp}_ef"] = paired_bootstrap_ci(ref_ef, [r["methods"][comp]["ef_vs_random"] for r in pt])
        summary["scenarios"][sc_name] = {
            "all15": agg_all,
            "strictly_unseen": agg_unseen,
            "paired_bootstrap": paired,
            "per_target": pt,
        }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Eval-LITPCBA] Saved complete un-downsampled LIT-PCBA report to {out_path}", flush=True)


# =============================================================================
# 4. Evaluate All Models on Full 102-Target DUD-E (1.41M compounds!)
# =============================================================================
def eval_dude(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dude_root = Path(args.dude_dir)
    all_targets = sorted([d.name for d in dude_root.iterdir() if d.is_dir() and (d / "actives_final.ism").exists() and (d / "decoys_final.ism").exists()])
    t_start = max(0, int(args.target_start))
    t_end = len(all_targets) if args.target_end is None else min(len(all_targets), int(args.target_end))
    targets = all_targets[t_start:t_end]
    print(f"[Eval-DUDE] Evaluating DUD-E targets [{t_start}:{t_end}] ({len(targets)}/{len(all_targets)} targets, ZERO downsampling)...", flush=True)

    ml_ecfp, _ = load_checkpoint(args.molloop_ecfp, device=device)
    ml_ouro, _ = load_checkpoint(args.molloop_ouro, device=device) if args.molloop_ouro and Path(args.molloop_ouro).exists() else (None, None)
    ml_fused, _ = load_checkpoint(args.molloop_fused, device=device) if getattr(args, "molloop_fused", None) and Path(args.molloop_fused).exists() else (None, None)
    ouro_enc = _load_ouroboros_encoder(device) if (ml_ouro is not None or ml_fused is not None) else None

    rag_bank_dude = None
    if ml_fused is not None and ml_fused.config.use_cross_assay_rag and (not getattr(args, "no_rag", False)) and getattr(args, "rag_data", ""):
        from .rag import CrossAssayKnowledgeBank

        rag_corpus = BioAssayCorpus(
            args.rag_data,
            extra_dir=getattr(args, "rag_extra_data", "") or None,
            mol_emb_path=getattr(args, "rag_mol_emb", "") or None,
            target_emb_path=getattr(args, "rag_target_emb", "") or None,
            mol_fusion="concat",
            target_fusion="concat",
        )
        rag_bank_dude = CrossAssayKnowledgeBank(
            rag_corpus, rag_corpus.assay_indices("train"),
            target_3d_dim=ml_fused.config.target_3d_dim, precompute_train_nbrs=False, seed=args.seed,
        )

    ext_models = {}
    if not getattr(args, "skip_external_baselines", False):
        for arch in ("mhnfs", "adkf_ift", "actfound", "assayformer"):
            p = Path(args.baselines_dir) / arch / "best.pt"
            if p.exists():
                m, _ = load_external_baseline(p, device=device)
                ext_models[arch] = m

    per_target = []
    t0 = time.time()
    for ti, tname in enumerate(targets):
        tdir = dude_root / tname
        act_raw = [l.split()[0] for l in (tdir / "actives_final.ism").read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        dec_raw = [l.split()[0] for l in (tdir / "decoys_final.ism").read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        all_raw = act_raw + dec_raw
        all_lbl = [1] * len(act_raw) + [0] * len(dec_raw)

        # Standardize & featurize cleanly across workers
        with ProcessPoolExecutor(max_workers=min(args.workers, 16)) as ex:
            res_list = list(ex.map(_std_and_feat_worker, all_raw, chunksize=256))

        seen = set()
        smis, feats, scafs, lbls = [], [], [], []
        for lbl, (cs, f, sc) in zip(all_lbl, res_list):
            if cs is None or f is None or cs in seen:
                continue
            seen.add(cs)
            smis.append(cs)
            feats.append(f)
            scafs.append(sc)
            lbls.append(lbl)
        pool_ecfp = np.stack(feats, axis=0).astype(np.float32)
        labels = np.asarray(lbls, dtype=np.int8)

        # Extract Ouroboros embeddings on the fly if available (~0.8s per target!)
        pool_ouro = None
        pool_fused = None
        if ml_ouro is not None or ml_fused is not None:
            pool_ouro = _l2_normalize_rows(
                extract_ouroboros_for_smiles(smis, device, batch_size=512, workers=min(args.workers, 16), cached_encoder=ouro_enc)
            )
            if ml_fused is not None:
                pool_fused = np.concatenate([pool_ecfp, pool_ouro], axis=-1)

        rng = np.random.default_rng(args.seed + ti)
        act_idx = np.where(labels == 1)[0]
        dec_idx = np.where(labels == 0)[0]
        if len(act_idx) < 5 or len(dec_idx) < 20:
            continue
        # Realistic hard-start: 1 random active + 9 random decoys (10% initial hit rate -> discover 50 more!)
        init_obs = np.concatenate([rng.choice(act_idx, size=1, replace=False), rng.choice(dec_idx, size=9, replace=False)]).tolist()

        fp_cache: dict = {}
        ml_ecfp_cache: dict = {}
        ml_ouro_cache: dict = {}
        ml_fused_cache: dict = {}
        ext_caches = {k: {} for k in ext_models}

        policies_spec: list[tuple[str, BaseDiscoveryPolicy, np.ndarray, dict]] = [
            ("MolLoop_ECFP", FastGPUMolLoopPolicy(ml_ecfp, device, ucb_beta=0.35), pool_ecfp, ml_ecfp_cache),
            ("Tanimoto_GP_BO", FastGPUTanimotoGP(device, ucb_beta=0.5), pool_ecfp, fp_cache),
            ("ENS_Nonmyopic_AS", FastGPUENS(device), pool_ecfp, fp_cache),
            ("PosOnly_Tanimoto", FastGPUPosOnlyTanimoto(device), pool_ecfp, fp_cache),
            ("Random", RandomPolicy(), pool_ecfp, {}),
        ]
        if ml_ouro is not None and pool_ouro is not None:
            policies_spec.insert(0, ("MolLoop_Ouro", FastGPUMolLoopPolicy(ml_ouro, device, ucb_beta=0.35), pool_ouro, ml_ouro_cache))
        if ml_fused is not None and pool_fused is not None:
            use_bp_d = bool(getattr(args, "use_budget_policy", False))
            use_ens_d = bool(getattr(args, "use_ens_lookahead", False))
            policies_spec.insert(0, ("MolLoop_Fused", FastGPUMolLoopPolicy(ml_fused, device, ucb_beta=0.35, use_budget_policy=use_bp_d, use_ens_lookahead=use_ens_d, rag_bank=rag_bank_dude), pool_fused, ml_fused_cache))
        for arch, m in ext_models.items():
            policies_spec.append((f"Ext_{arch}", NeuralBaselinePolicy(m, device, ucb_beta=0.35, name=arch), pool_ecfp, ext_caches[arch]))

        rec = {"target": tname, "n_total": int(len(labels)), "n_actives": int(labels.sum()), "methods": {}}
        for pname, pol, pfeats, pcache in policies_spec:
            rec["methods"][pname] = simulate_batch_closed_loop(
                pol, pfeats, labels, scafs, None, False, init_obs, n_rounds=25, batch_size=2, seed=args.seed + ti, shared_cache=pcache
            )
        per_target.append(rec)
        if (ti + 1) % 10 == 0 or ti == len(targets) - 1:
            m_ecfp = float(np.mean([r["methods"]["MolLoop_ECFP"]["hit_rate"] for r in per_target]))
            m_ouro = float(np.mean([r["methods"]["MolLoop_Ouro"]["hit_rate"] for r in per_target])) if ml_ouro is not None else 0.0
            m_fused = float(np.mean([r["methods"]["MolLoop_Fused"]["hit_rate"] for r in per_target])) if ml_fused is not None else 0.0
            m_gp = float(np.mean([r["methods"]["Tanimoto_GP_BO"]["hit_rate"] for r in per_target]))
            m_ens = float(np.mean([r["methods"]["ENS_Nonmyopic_AS"]["hit_rate"] for r in per_target]))
            print(
                f"  [DUDE {ti+1:3d}/{len(targets)} ({time.time()-t0:.0f}s)] Mean HitRate@50: "
                f"ML_Fused={m_fused:.4f} | ML_Ouro={m_ouro:.4f} | ML_ECFP={m_ecfp:.4f} | GP={m_gp:.4f} | ENS={m_ens:.4f}",
                flush=True,
            )

    method_names = list(per_target[0]["methods"].keys())
    agg = {
        mn: {
            "mean_hit_rate": round(float(np.mean([r["methods"][mn]["hit_rate"] for r in per_target])), 5),
            "mean_hits_at_50": round(float(np.mean([r["methods"][mn]["total_hits"] for r in per_target])), 3),
            "mean_ef": round(float(np.mean([r["methods"][mn]["ef_vs_random"] for r in per_target])), 2),
            "mean_scaffolds": round(float(np.mean([r["methods"][mn]["n_active_scaffolds"] for r in per_target])), 3),
        }
        for mn in method_names
    }
    ref_key = "MolLoop_Fused" if "MolLoop_Fused" in method_names else ("MolLoop_Ouro" if "MolLoop_Ouro" in method_names else "MolLoop_ECFP")
    paired = {
        f"{ref_key}_vs_{mn}_hr": paired_bootstrap_ci(
            [r["methods"][ref_key]["hit_rate"] for r in per_target],
            [r["methods"][mn]["hit_rate"] for r in per_target],
        )
        for mn in method_names if mn != ref_key
    }
    out = {"n_targets": len(per_target), "summary": agg, "paired_bootstrap": paired, "per_target": per_target}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Eval-DUDE] Saved complete 102-target DUD-E report to {out_path}", flush=True)


# =============================================================================
# 5. Unified Head-to-Head Evaluation of All External P0 Baselines on bioassay-v1 TEST
# =============================================================================
def eval_bioassay_baselines(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    corpus = BioAssayCorpus(args.data)
    corpus_ouro = BioAssayCorpus(args.data, mol_emb_path=args.mol_emb, mol_fusion="replace") if args.mol_emb and Path(args.mol_emb).exists() else None

    ml_ecfp, _ = load_checkpoint(args.molloop_ecfp, device=device)
    ml_ouro, _ = load_checkpoint(args.molloop_ouro, device=device) if (args.molloop_ouro and Path(args.molloop_ouro).exists() and corpus_ouro is not None) else (None, None)

    ext_models = {}
    for arch in ("mhnfs", "adkf_ift", "actfound", "assayformer"):
        p = Path(args.baselines_dir) / arch / "best.pt"
        if p.exists():
            m, _ = load_external_baseline(p, device=device)
            ext_models[arch] = m

    # 1. Static K=16 & K=64 on ALL unseen test BindingDB (274 assays) + Activity Cliffs + Binary HTS/MUV
    rng = np.random.default_rng(args.seed)
    bdb_test = corpus.assay_indices("test", sources={"bindingdb"})
    hts_test = corpus.assay_indices("test", sources={"pcba", "toxcast"})
    muv_test = corpus.assay_indices("test", sources={"muv"})

    method_keys = ["MolLoop_ECFP", "Tanimoto_GP_BO"] + ([ "MolLoop_Ouro" ] if ml_ouro is not None else []) + [f"Ext_{a}" for a in ext_models]
    static_bdb: dict[int, dict[str, list[float]]] = {k: {m: [] for m in method_keys} for k in (4, 16, 64)}
    static_hts: dict[str, list[float]] = {m: [] for m in method_keys}
    cliffs: dict[str, list[float]] = {m: [] for m in method_keys}

    def _score_static(mname: str, a: dict, ci: np.ndarray, qi: np.ndarray) -> np.ndarray:
        mids, vals = a["mol_ids"], a["values"]
        is_c = bool(a["is_continuous"])
        if mname == "Tanimoto_GP_BO":
            gp = TanimotoGPBO(ucb_beta=0.0)
            pf = corpus.get_mol_feats(mids)
            return gp.score_pool(pf, ci.tolist(), vals[ci], is_c, None, False, np.random.default_rng(0), {})[qi]
        use_ouro = (mname == "MolLoop_Ouro")
        c_use = corpus_ouro if use_ouro else corpus
        pf = torch.from_numpy(c_use.get_mol_feats(mids)).to(device)
        tf = torch.from_numpy(c_use.get_target_feat(a["target_idx"])).unsqueeze(0).to(device)
        ht = torch.tensor([a["target_idx"] >= 0], dtype=torch.bool, device=device)
        ic = torch.tensor([is_c], dtype=torch.bool, device=device)
        fb = torch.from_numpy(encode_feedback_array(vals[ci], is_c)).unsqueeze(0).to(device)
        mask = torch.ones((1, len(ci)), dtype=torch.bool, device=device)
        mod = ml_ouro if use_ouro else (ml_ecfp if mname == "MolLoop_ECFP" else ext_models[mname.replace("Ext_", "")])
        mod.eval()
        with torch.no_grad():
            return mod(pf[qi].unsqueeze(0), pf[ci].unsqueeze(0), fb, mask, tf, ht, ic)["mean"][0].cpu().numpy()

    print(f"[Eval-BioAssay] Static K=4/16/64 on {len(bdb_test)} unseen test BindingDB assays...", flush=True)
    for aidx in bdb_test:
        a = corpus.get_assay(int(aidx))
        vals = a["values"]
        n = len(vals)
        for k in (4, 16, 64):
            if n < k + 15:
                continue
            perm = rng.permutation(n)
            ci, qi = perm[:k], perm[k:]
            yq = vals[qi]
            if np.std(yq) < 1e-4:
                continue
            for mn in method_keys:
                pr = _score_static(mn, a, ci, qi)
                r = float(spearmanr(pr, yq).statistic) if np.std(pr) > 1e-7 else 0.0
                if math.isfinite(r):
                    static_bdb[k][mn].append(r)

        # Activity Cliff accuracy (Tanimoto >= 0.55 and |dpAct| >= 1.5)
        if n >= 30:
            pf = corpus.get_mol_feats(a["mol_ids"])
            K_sim = tanimoto_kernel_matrix(pf, pf)
            np.fill_diagonal(K_sim, 0.0)
            hi_i, hi_j = np.where(K_sim >= 0.55)
            pairs = [(int(i), int(j)) for i, j in zip(hi_i, hi_j) if i < j and abs(float(vals[i] - vals[j])) >= 1.5]
            if pairs:
                pairs = pairs[:25]
                q_set = sorted({x for p in pairs for x in p})
                q_idx = np.array(q_set, dtype=np.int64)
                rem = [i for i in range(n) if i not in set(q_set)]
                if len(rem) >= 12:
                    ci = rng.choice(rem, size=min(32, len(rem)), replace=False)
                    q_pos = {g: idx for idx, g in enumerate(q_set)}
                    for mn in method_keys:
                        pr = _score_static(mn, a, ci, q_idx)
                        acc = np.mean([(pr[q_pos[i]] > pr[q_pos[j]]) == (vals[i] > vals[j]) for i, j in pairs])
                        cliffs[mn].append(float(acc))

    print(f"[Eval-BioAssay] Static K=16 AUROC on {len(hts_test)} unseen test HTS assays...", flush=True)
    for aidx in hts_test:
        a = corpus.get_assay(int(aidx))
        vals = a["values"]
        if len(vals) < 30:
            continue
        perm = rng.permutation(len(vals))
        ci, qi = perm[:16], perm[16:]
        yq = (vals[qi] > 0.5).astype(np.int32)
        if len(np.unique(yq)) < 2:
            continue
        for mn in method_keys:
            pr = _score_static(mn, a, ci, qi)
            static_hts[mn].append(float(roc_auc_score(yq, pr)))

    # 2. Closed-Loop Discovery (T=25 rounds) on BindingDB (60 targets), HTS (50 targets), MUV (all 17 targets!)
    print("[Eval-BioAssay] Closed-Loop Discovery (T=25) across BindingDB / HTS / MUV (incl. ENS!)...", flush=True)
    cl_suites = {
        "bdb_cl": list(rng.choice(bdb_test, size=min(60, len(bdb_test)), replace=False)),
        "hts_cl": list(rng.choice(hts_test, size=min(50, len(hts_test)), replace=False)),
        "muv_cl": list(muv_test),
    }
    cl_methods = method_keys + ["ENS_Nonmyopic_AS", "PosOnly_Tanimoto", "Random"]
    cl_res = {s: {m: {"hr": [], "scafs": []} for m in cl_methods} for s in cl_suites}

    for sname, idxs in cl_suites.items():
        for aidx in idxs:
            a = corpus.get_assay(int(aidx))
            mids, vals = a["mol_ids"], a["values"]
            is_c = bool(a["is_continuous"])
            is_act = ((vals >= a["active_threshold"]) & (~a["censored"])) if is_c else (vals > 0.5)
            if len(mids) < 50 or int(is_act.sum()) < 5:
                continue
            pool_ecfp = corpus.get_mol_feats(mids)
            pool_ouro = corpus_ouro.get_mol_feats(mids) if corpus_ouro is not None else None
            scafs = [corpus.mol_scaffolds[int(m)] for m in mids]
            t_feat = corpus.get_target_feat(a["target_idx"])
            has_t = bool(a["target_idx"] >= 0)

            # Same cold-start 4 random initial observations across all methods
            init_obs = rng.choice(len(mids), size=4, replace=False).tolist()
            pols: list[tuple[str, BaseDiscoveryPolicy, np.ndarray]] = [
                ("MolLoop_ECFP", FastGPUMolLoopPolicy(ml_ecfp, device, ucb_beta=0.35), pool_ecfp),
                ("Tanimoto_GP_BO", FastGPUTanimotoGP(device, ucb_beta=0.5), pool_ecfp),
                ("ENS_Nonmyopic_AS", FastGPUENS(device), pool_ecfp),
                ("PosOnly_Tanimoto", FastGPUPosOnlyTanimoto(device), pool_ecfp),
                ("Random", RandomPolicy(), pool_ecfp),
            ]
            if ml_ouro is not None and pool_ouro is not None:
                pols.insert(0, ("MolLoop_Ouro", FastGPUMolLoopPolicy(ml_ouro, device, ucb_beta=0.35), pool_ouro))
            for arch, m in ext_models.items():
                pols.append((f"Ext_{arch}", NeuralBaselinePolicy(m, device, ucb_beta=0.35, name=arch), pool_ecfp))

            for mn, pol, pfeats in pols:
                obs = list(init_obs)
                hits, dscafs = 0, set()
                cache: dict = {}
                r_rng = np.random.default_rng(args.seed + int(aidx))
                for r in range(25):
                    sc = pol.score_pool(pfeats, obs, vals[obs], is_c, t_feat, has_t, r_rng, cache, rem_budget=25 - r, total_budget=25)
                    sc = np.asarray(sc, dtype=np.float64).copy()
                    sc[obs] = -1e18
                    pick = int(np.argmax(sc))
                    obs.append(pick)
                    if bool(is_act[pick]):
                        hits += 1
                        dscafs.add(scafs[pick])
                cl_res[sname][mn]["hr"].append(hits / 25.0)
                cl_res[sname][mn]["scafs"].append(float(len(dscafs)))

    # 3. Zero-Positive Pure Failure Falsification across ALL unseen test HTS & MUV assays (16 real failures -> 25 picks!)
    print("[Eval-BioAssay] Zero-Positive Failure Falsification (0 pos + 16 neg -> find first active) across test HTS+MUV...", flush=True)
    zf_assays = list(hts_test) + list(muv_test)
    zf_res = {m: {"hit5": [], "hit25": [], "total_hits": []} for m in cl_methods}
    for aidx in zf_assays:
        a = corpus.get_assay(int(aidx))
        mids, vals = a["mol_ids"], a["values"]
        is_act = vals > 0.5
        neg_idx = np.where(~is_act)[0]
        pos_idx = np.where(is_act)[0]
        if len(neg_idx) < 25 or len(pos_idx) < 3:
            continue
        pool_ecfp = corpus.get_mol_feats(mids)
        pool_ouro = corpus_ouro.get_mol_feats(mids) if corpus_ouro is not None else None
        t_feat = corpus.get_target_feat(a["target_idx"])
        has_t = bool(a["target_idx"] >= 0)
        init_fail = rng.choice(neg_idx, size=16, replace=False).tolist()

        pols_zf: list[tuple[str, BaseDiscoveryPolicy, np.ndarray]] = [
            ("MolLoop_ECFP", FastGPUMolLoopPolicy(ml_ecfp, device, ucb_beta=0.35), pool_ecfp),
            ("Tanimoto_GP_BO", FastGPUTanimotoGP(device, ucb_beta=0.5), pool_ecfp),
            ("ENS_Nonmyopic_AS", FastGPUENS(device), pool_ecfp),
            ("PosOnly_Tanimoto", FastGPUPosOnlyTanimoto(device), pool_ecfp),
            ("Random", RandomPolicy(), pool_ecfp),
        ]
        if ml_ouro is not None and pool_ouro is not None:
            pols_zf.insert(0, ("MolLoop_Ouro", FastGPUMolLoopPolicy(ml_ouro, device, ucb_beta=0.35), pool_ouro))
        for arch, m in ext_models.items():
            pols_zf.append((f"Ext_{arch}", NeuralBaselinePolicy(m, device, ucb_beta=0.35, name=arch), pool_ecfp))

        for mn, pol, pfeats in pols_zf:
            obs = list(init_fail)
            hits_5, hits_25 = 0, 0
            cache: dict = {}
            r_rng = np.random.default_rng(args.seed + 777 + int(aidx))
            for r in range(25):
                sc = pol.score_pool(pfeats, obs, vals[obs], False, t_feat, has_t, r_rng, cache, rem_budget=25 - r, total_budget=25)
                sc = np.asarray(sc, dtype=np.float64).copy()
                sc[obs] = -1e18
                pick = int(np.argmax(sc))
                obs.append(pick)
                if bool(is_act[pick]):
                    hits_25 += 1
                    if r < 5:
                        hits_5 += 1
            zf_res[mn]["hit5"].append(1.0 if hits_5 > 0 else 0.0)
            zf_res[mn]["hit25"].append(1.0 if hits_25 > 0 else 0.0)
            zf_res[mn]["total_hits"].append(float(hits_25))

    ref = "MolLoop_Ouro" if "MolLoop_Ouro" in method_keys else "MolLoop_ECFP"
    report = {
        "static_bdb_spearman": {str(k): {m: round(float(np.mean(v)), 4) for m, v in d.items()} for k, d in static_bdb.items()},
        "static_hts_auroc_k16": {m: round(float(np.mean(v)), 4) for m, v in static_hts.items()},
        "activity_cliffs_acc": {m: round(float(np.mean(v)), 4) for m, v in cliffs.items()},
        "closed_loop_t25": {
            s: {m: {"hit_rate": round(float(np.mean(d["hr"])), 4), "scaffolds": round(float(np.mean(d["scafs"])), 3)} for m, d in md.items()}
            for s, md in cl_res.items()
        },
        "zero_pos_failure_falsification_hts_muv": {
            m: {
                "n_assays": len(d["hit5"]),
                "found_in_5": round(float(np.mean(d["hit5"])), 4),
                "found_in_25": round(float(np.mean(d["hit25"])), 4),
                "mean_hits_25": round(float(np.mean(d["total_hits"])), 3),
            }
            for m, d in zf_res.items()
        },
        "paired_vs_baselines": {
            f"{ref}_vs_{m}_bdb_k16": paired_bootstrap_ci(static_bdb[16][ref], static_bdb[16][m]) for m in method_keys if m != ref
        } | {
            f"{ref}_vs_{m}_cliffs": paired_bootstrap_ci(cliffs[ref], cliffs[m]) for m in method_keys if m != ref
        } | {
            f"{ref}_vs_{m}_muv_cl": paired_bootstrap_ci(cl_res["muv_cl"][ref]["hr"], cl_res["muv_cl"][m]["hr"]) for m in cl_methods if m != ref
        } | {
            f"{ref}_vs_{m}_bdb_cl": paired_bootstrap_ci(cl_res["bdb_cl"][ref]["hr"], cl_res["bdb_cl"][m]["hr"]) for m in cl_methods if m != ref
        } | {
            f"{ref}_vs_{m}_zf_hits25": paired_bootstrap_ci(zf_res[ref]["total_hits"], zf_res[m]["total_hits"]) for m in cl_methods if m != ref
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "paired_vs_baselines"}, indent=2), flush=True)
    print(f"[Eval-BioAssay] Saved head-to-head P0 baselines report to {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Un-downsampled LIT-PCBA, DUD-E, Real 3D DrugCLIP & P0 External Baselines Benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-litpcba")
    b.add_argument("--tgz", default="artifacts/raw_vs/LIT-PCBA_full_data.tgz")
    b.add_argument("--train-data", default="artifacts/bioassay-v1")
    b.add_argument("--output", default="artifacts/litpcba-full")
    b.add_argument("--workers", type=int, default=48)
    b.add_argument("--cpu", action="store_true")

    el = sub.add_parser("eval-litpcba")
    el.add_argument("--litpcba-dir", default="artifacts/litpcba-full")
    el.add_argument("--molloop-ecfp", default="artifacts/stage1-v3.1/best.pt")
    el.add_argument("--molloop-ouro", default="artifacts/stage1-v3.1-ouroboros/best.pt")
    el.add_argument("--molloop-fused", default=None)
    el.add_argument("--molloop-zero-litpcba", default=None)
    el.add_argument("--use-budget-policy", action="store_true")
    el.add_argument("--use-ens-lookahead", action="store_true")
    el.add_argument("--zero-3d-pocket", action="store_true", help="Zero out 3D pocket features to ablate sequence-only vs native 3D")
    el.add_argument("--rag-data", default="", help="Optional training bioassay-v1 dir for Cross-Assay RAG bank")
    el.add_argument("--rag-extra-data", default="", help="Optional comma-separated extra training packs for Cross-Assay RAG bank")
    el.add_argument("--rag-mol-emb", default="", help="Optional mol emb path for RAG bank")
    el.add_argument("--rag-target-emb", default="", help="Optional target emb path for RAG bank")
    el.add_argument("--no-rag", action="store_true")
    el.add_argument("--skip-external-baselines", action="store_true")
    el.add_argument("--baselines-dir", default="artifacts/baselines")
    el.add_argument("--output", default="artifacts/eval-v3.1/litpcba_full_test.json")
    el.add_argument("--seed", type=int, default=42)
    el.add_argument("--cpu", action="store_true")

    ed = sub.add_parser("eval-dude")
    ed.add_argument("--dude-dir", default="artifacts/raw_vs/DUDE")
    ed.add_argument("--molloop-ecfp", default="artifacts/stage1-v3.1/best.pt")
    ed.add_argument("--molloop-ouro", default="artifacts/stage1-v3.1-ouroboros/best.pt")
    ed.add_argument("--molloop-fused", default=None)
    ed.add_argument("--use-budget-policy", action="store_true")
    ed.add_argument("--use-ens-lookahead", action="store_true")
    ed.add_argument("--rag-data", default="")
    ed.add_argument("--rag-extra-data", default="")
    ed.add_argument("--rag-mol-emb", default="")
    ed.add_argument("--rag-target-emb", default="")
    ed.add_argument("--no-rag", action="store_true")
    ed.add_argument("--skip-external-baselines", action="store_true")
    ed.add_argument("--baselines-dir", default="artifacts/baselines")
    ed.add_argument("--output", default="artifacts/eval-v3.1/dude_102_test.json")
    ed.add_argument("--workers", type=int, default=32)
    ed.add_argument("--target-start", type=int, default=0)
    ed.add_argument("--target-end", type=int, default=None)
    ed.add_argument("--seed", type=int, default=42)
    ed.add_argument("--cpu", action="store_true")

    eb = sub.add_parser("eval-bioassay-baselines")
    eb.add_argument("--data", default="artifacts/bioassay-v1")
    eb.add_argument("--mol-emb", default="artifacts/bioassay-v1/mol_emb_ouroboros.npy")
    eb.add_argument("--molloop-ecfp", default="artifacts/stage1-v3.1/best.pt")
    eb.add_argument("--molloop-ouro", default="artifacts/stage1-v3.1-ouroboros/best.pt")
    eb.add_argument("--baselines-dir", default="artifacts/baselines")
    eb.add_argument("--output", default="artifacts/eval-v3.1/bioassay_p0_baselines_test.json")
    eb.add_argument("--seed", type=int, default=42)
    eb.add_argument("--cpu", action="store_true")

    args = p.parse_args()
    if args.cmd == "build-litpcba":
        build_litpcba(args)
    elif args.cmd == "eval-litpcba":
        eval_litpcba(args)
    elif args.cmd == "eval-dude":
        eval_dude(args)
    elif args.cmd == "eval-bioassay-baselines":
        eval_bioassay_baselines(args)


if __name__ == "__main__":
    main()
