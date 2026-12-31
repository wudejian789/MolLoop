from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import BioAssayCorpus


def build_encoder_benchmark_subset(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    train_bdb: int = 250,
    train_pcba: int = 25,
    train_tox: int = 50,
    valid_bdb: int = 60,
    test_bdb: int = 100,
    max_mols_per_assay: int = 220,
    seed: int = 42,
) -> dict:
    """Create a strictly leak-free, homology-quarantined subset of bioassay-v1 (~70K unique mols)
    so heavy 2D/3D pretrained foundation encoders (MolMetaLM, Uni-Mol, DrugCLIP, GeminiMol, Ouroboros)
    can be extracted and compared apples-to-apples on identical train/valid/test splits.
    """
    corpus = BioAssayCorpus(src_dir)
    src_path = Path(src_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def _pick(split: str, source: str, cap: int) -> list[int]:
        idxs = corpus.assay_indices(split, sources={source})
        if cap > 0 and len(idxs) > cap:
            return sorted(int(x) for x in rng.choice(idxs, size=cap, replace=False))
        return sorted(int(x) for x in idxs)

    selected_assays: list[int] = []
    selected_assays += _pick("train", "bindingdb", train_bdb)
    selected_assays += _pick("train", "pcba", train_pcba)
    selected_assays += _pick("train", "toxcast", train_tox)
    selected_assays += _pick("valid", "bindingdb", valid_bdb)
    selected_assays += _pick("valid", "pcba", 15)
    selected_assays += _pick("valid", "toxcast", 20)
    selected_assays += _pick("test", "bindingdb", test_bdb)
    selected_assays += _pick("test", "pcba", 10)
    selected_assays += _pick("test", "muv", 17)
    selected_assays += _pick("test", "toxcast", 25)

    kept_records: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]] = []
    used_old_mids: set[int] = set()
    used_old_tids: set[int] = set()

    for aidx in selected_assays:
        a = corpus.get_assay(aidx)
        mids = a["mol_ids"]
        vals = a["values"]
        cens = a["censored"]
        is_cont = bool(a["is_continuous"])
        n = len(mids)
        if n > max_mols_per_assay:
            if is_cont:
                order = np.argsort(vals)
                sub = order[np.linspace(0, n - 1, max_mols_per_assay).round().astype(int)]
                rng.shuffle(sub)
            else:
                pos_i = np.where(vals > 0.5)[0]
                neg_i = np.where(vals <= 0.5)[0]
                kp = pos_i if len(pos_i) <= max_mols_per_assay // 3 else rng.choice(pos_i, size=max_mols_per_assay // 3, replace=False)
                kn = rng.choice(neg_i, size=min(len(neg_i), max_mols_per_assay - len(kp)), replace=False)
                sub = np.concatenate([kp, kn])
                rng.shuffle(sub)
            mids, vals, cens = mids[sub], vals[sub], cens[sub]
        kept_records.append((dict(corpus.assay_meta[aidx]), mids, vals, cens))
        used_old_mids.update(int(m) for m in mids)
        if a["target_idx"] >= 0:
            used_old_tids.add(int(a["target_idx"]))

    old_mids_sorted = sorted(used_old_mids)
    old_to_new_mid = {old: new for new, old in enumerate(old_mids_sorted)}
    old_tids_sorted = sorted(used_old_tids)
    old_to_new_tid = {old: new for new, old in enumerate(old_tids_sorted)}

    mol_feats = np.asarray(corpus.mol_features[np.array(old_mids_sorted, dtype=np.int64)], dtype=np.float16)
    mol_smiles = [corpus.mol_smiles[m] for m in old_mids_sorted]
    mol_scaffolds = [corpus.mol_scaffolds[m] for m in old_mids_sorted]

    target_meta_all = json.loads((src_path / "target_meta.json").read_text(encoding="utf-8"))
    target_feats = corpus.target_features[np.array(old_tids_sorted, dtype=np.int64)].astype(np.float32)
    target_meta = []
    for new_tid, old_tid in enumerate(old_tids_sorted):
        entry = dict(target_meta_all[old_tid])
        entry["orig_target_idx"] = old_tid
        entry["target_idx"] = new_tid
        target_meta.append(entry)

    offsets = [0]
    all_mids, all_vals, all_cens = [], [], []
    assay_meta = []
    split_counts: dict[str, dict[str, int]] = {}

    for meta, mids, vals, cens in kept_records:
        new_mids = [old_to_new_mid[int(m)] for m in mids]
        all_mids.extend(new_mids)
        all_vals.extend(vals.tolist())
        all_cens.extend(cens.tolist())
        offsets.append(len(all_mids))

        m_copy = dict(meta)
        m_copy["target_idx"] = old_to_new_tid[meta["target_idx"]] if meta["target_idx"] >= 0 else -1
        m_copy["num_mols"] = len(new_mids)
        assay_meta.append(m_copy)
        split_counts.setdefault(m_copy["split"], {})
        split_counts[m_copy["split"]][m_copy["source"]] = split_counts[m_copy["split"]].get(m_copy["source"], 0) + 1

    np.save(out_path / "mol_features.npy", mol_feats)
    np.save(out_path / "target_features.npy", target_feats)
    np.save(out_path / "orig_mol_ids.npy", np.array(old_mids_sorted, dtype=np.int32))
    np.save(out_path / "orig_target_ids.npy", np.array(old_tids_sorted, dtype=np.int32))
    np.savez_compressed(
        out_path / "assays.npz",
        offsets=np.array(offsets, dtype=np.int64),
        mol_ids=np.array(all_mids, dtype=np.int32),
        values=np.array(all_vals, dtype=np.float32),
        censored=np.array(all_cens, dtype=np.bool_),
    )
    (out_path / "mol_smiles.txt").write_text("\n".join(mol_smiles) + "\n", encoding="utf-8")
    (out_path / "mol_scaffolds.txt").write_text("\n".join(mol_scaffolds) + "\n", encoding="utf-8")
    (out_path / "target_meta.json").write_text(json.dumps(target_meta, indent=2), encoding="utf-8")
    (out_path / "assay_meta.json").write_text(json.dumps(assay_meta, indent=2), encoding="utf-8")

    manifest = {
        "seed": seed,
        "parent_corpus": str(src_path),
        "num_unique_molecules": len(mol_smiles),
        "mol_feat_dim": int(mol_feats.shape[1]),
        "num_unique_targets": len(target_meta),
        "target_feat_dim": int(target_feats.shape[1]),
        "num_assays": len(assay_meta),
        "num_measurements": len(all_mids),
        "split_counts": split_counts,
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[EncBench] Built subset:", json.dumps(manifest, indent=2), flush=True)
    return manifest


@torch.no_grad()
def extract_esm2_targets(
    data_dir: str | Path,
    out_path: str | Path,
    *,
    model_name: str = "facebook/esm2_t30_150M_UR50D",
    batch_size: int = 16,
    max_len: int = 1022,
) -> None:
    """Extract mean-pooled ESM-2 protein sequence embeddings for all unique targets in data_dir."""
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_meta = json.loads((Path(data_dir) / "target_meta.json").read_text(encoding="utf-8"))
    seqs = [t["sequence"][:max_len] for t in target_meta]
    print(f"[ESM-2] Loading {model_name} on {device} for {len(seqs):,} unique proteins...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    if device.type == "cuda":
        model = model.half()

    t0 = time.time()
    order = np.argsort([len(s) for s in seqs])
    ordered_seqs = [seqs[i] for i in order]
    ordered_embs = []

    for s in range(0, len(ordered_seqs), batch_size):
        batch_seqs = ordered_seqs[s:s + batch_size]
        toks = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
        toks = {k: v.to(device) for k, v in toks.items()}
        out = model(**toks).last_hidden_state.float()
        attn = toks["attention_mask"].float()
        attn[:, 0] = 0.0
        lengths = toks["attention_mask"].sum(dim=1) - 1
        for bi in range(out.size(0)):
            if lengths[bi] > 0:
                attn[bi, lengths[bi]] = 0.0
        denom = attn.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (out * attn.unsqueeze(-1)).sum(dim=1) / denom
        ordered_embs.append(pooled.cpu().numpy().astype(np.float32))
        if (s // batch_size) % 25 == 0:
            print(f"  encoded {min(s + batch_size, len(ordered_seqs)):,}/{len(ordered_seqs):,} ({time.time() - t0:.1f}s)", flush=True)

    mat_ordered = np.concatenate(ordered_embs, axis=0)
    mat = np.zeros_like(mat_ordered)
    mat[order] = mat_ordered
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_p, mat)
    print(f"[ESM-2] Saved {mat.shape} embeddings to {out_p} in {time.time() - t0:.1f}s", flush=True)


_DGLLIFE_ATOM_TYPES = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl",
    "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr",
    "Cr", "Pt", "Hg", "Pb",
]
_DGLLIFE_ATOM_MAP = {s: i for i, s in enumerate(_DGLLIFE_ATOM_TYPES)}


class _PurePyTorchWLN(nn.Module):
    """Exact bit-for-bit pure-PyTorch equivalent of dgllife.model.gnn.wln.WLN (zero DGL dependency!)."""

    def __init__(self, node_in_feats: int = 55, edge_in_feats: int = 12, node_out_feats: int = 2048, n_layers: int = 4):
        super().__init__()
        self.n_layers = n_layers
        self.project_node_in_feats = nn.Sequential(nn.Linear(node_in_feats, node_out_feats, bias=False), nn.ReLU())
        self.project_concatenated_messages = nn.Sequential(nn.Linear(edge_in_feats + node_out_feats, node_out_feats), nn.ReLU())
        self.get_new_node_feats = nn.Sequential(nn.Linear(2 * node_out_feats, node_out_feats), nn.ReLU())
        self.project_edge_messages = nn.Linear(edge_in_feats, node_out_feats, bias=False)
        self.project_node_messages = nn.Linear(node_out_feats, node_out_feats, bias=False)
        self.project_self = nn.Linear(node_out_feats, node_out_feats, bias=False)

    def forward(self, node_feats: torch.Tensor, edge_feats: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        h = self.project_node_in_feats(node_feats)
        has_edges = src.numel() > 0
        for _ in range(self.n_layers):
            if has_edges:
                he = self.project_concatenated_messages(torch.cat([h[src], edge_feats], dim=1))
                hv_new = torch.zeros_like(h)
                hv_new.index_add_(0, dst, he)
            else:
                hv_new = torch.zeros_like(h)
            h = self.get_new_node_feats(torch.cat([h, hv_new], dim=1))

        if not has_edges:
            return torch.zeros_like(h)
        hv = self.project_node_messages(h)
        he = self.project_edge_messages(edge_feats)
        h_nbr = torch.zeros_like(h)
        h_nbr.index_add_(0, dst, hv[src] * he)
        return h_nbr * self.project_self(h)


def _featurize_wln_chunk(smiles_chunk: list[str]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    """Exact dgllife 55-d atom + 12-d canonical bond graph featurization matching GeminiMol & Ouroboros."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 0,
        Chem.rdchem.HybridizationType.SP2: 1,
        Chem.rdchem.HybridizationType.SP3: 2,
        Chem.rdchem.HybridizationType.SP3D: 3,
        Chem.rdchem.HybridizationType.SP3D2: 4,
    }
    chiral_map = {
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED: 0,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW: 2,
        Chem.rdchem.ChiralType.CHI_OTHER: 3,
    }
    bt_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }
    st_map = {
        Chem.rdchem.BondStereo.STEREONONE: 0,
        Chem.rdchem.BondStereo.STEREOANY: 1,
        Chem.rdchem.BondStereo.STEREOZ: 2,
        Chem.rdchem.BondStereo.STEREOE: 3,
        Chem.rdchem.BondStereo.STEREOCIS: 4,
        Chem.rdchem.BondStereo.STEREOTRANS: 5,
    }

    out = []
    for smi in smiles_chunk:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            out.append(None)
            continue
        na = mol.GetNumAtoms()
        nf = np.zeros((na, 55), dtype=np.float32)
        for i, atom in enumerate(mol.GetAtoms()):
            ai = _DGLLIFE_ATOM_MAP.get(atom.GetSymbol())
            if ai is not None:
                nf[i, ai] = 1.0
            hi = hyb_map.get(atom.GetHybridization())
            if hi is not None:
                nf[i, 43 + hi] = 1.0
            nf[i, 48] = float(atom.GetFormalCharge())
            ci = chiral_map.get(atom.GetChiralTag())
            if ci is not None:
                nf[i, 49 + ci] = 1.0
            nf[i, 53] = 1.0 if atom.IsInRing() else 0.0
            nf[i, 54] = 1.0 if atom.GetIsAromatic() else 0.0

        nb = mol.GetNumBonds()
        if nb == 0:
            out.append((nf, np.zeros((0, 12), dtype=np.float32), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)))
            continue
        ef = np.zeros((2 * nb, 12), dtype=np.float32)
        src = np.zeros(2 * nb, dtype=np.int64)
        dst = np.zeros(2 * nb, dtype=np.int64)
        for bi, bond in enumerate(mol.GetBonds()):
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            feat = np.zeros(12, dtype=np.float32)
            bti = bt_map.get(bond.GetBondType())
            if bti is not None:
                feat[bti] = 1.0
            feat[4] = 1.0 if bond.GetIsConjugated() else 0.0
            feat[5] = 1.0 if bond.IsInRing() else 0.0
            sti = st_map.get(bond.GetStereo())
            if sti is not None:
                feat[6 + sti] = 1.0
            src[2 * bi], dst[2 * bi], ef[2 * bi] = u, v, feat
            src[2 * bi + 1], dst[2 * bi + 1], ef[2 * bi + 1] = v, u, feat
        out.append((nf, ef, src, dst))
    return out


def _segment_softmax(scores: torch.Tensor, graph_ids: torch.Tensor, n_graphs: int) -> torch.Tensor:
    """Numerically stable per-graph softmax over node scores [V, 1] in float32."""
    s = scores.squeeze(-1).float()
    max_per_g = torch.full((n_graphs,), -1e9, device=s.device, dtype=torch.float32)
    max_per_g.scatter_reduce_(0, graph_ids, s, reduce="amax", include_self=True)
    exp_s = torch.exp(s - max_per_g[graph_ids])
    sum_per_g = torch.zeros((n_graphs,), device=s.device, dtype=torch.float32)
    sum_per_g.index_add_(0, graph_ids, exp_s)
    return (exp_s / sum_per_g[graph_ids].clamp(min=1e-9)).unsqueeze(-1)


@torch.no_grad()
def extract_geminimol_and_ouroboros(
    data_dir: str | Path,
    weights_dir: str | Path = "artifacts/pretrained_weights",
    *,
    batch_size: int = 256,
    workers: int = 8,
) -> None:
    """Extract BOTH GeminiMol (2048-d) and Ouroboros_M1c (2048-d) in pure PyTorch (zero DGL dependency!)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_p = Path(data_dir)
    w_p = Path(weights_dir)
    smiles_list = (data_p / "mol_smiles.txt").read_text(encoding="utf-8").splitlines()
    n_mols = len(smiles_list)

    # 1. Exact GeminiMol WLN + MeanMLP encoder
    gem_wln = _PurePyTorchWLN(55, 12, 2048, n_layers=4).to(device).eval()
    gem_in = nn.Linear(2048, 2048).to(device).eval()
    gem_out_proj = nn.Linear(2048, 2048).to(device).eval()
    gem_sd = torch.load(w_p / "GeminiMol" / "GeminiMol.pt", map_location="cpu", weights_only=False)
    gem_wln.load_state_dict({k[len("Encoder.GeminiEncoder."):]: v for k, v in gem_sd.items() if k.startswith("Encoder.GeminiEncoder.")}, strict=True)
    gem_in.load_state_dict({k[len("Encoder.readout.in_project."):]: v for k, v in gem_sd.items() if k.startswith("Encoder.readout.in_project.")}, strict=True)
    gem_out_proj.load_state_dict({k[len("Encoder.readout.out_project."):]: v for k, v in gem_sd.items() if k.startswith("Encoder.readout.out_project.")}, strict=True)
    del gem_sd
    print("[GeminiMol] Loaded exact pure-PyTorch WLN + MeanMLP (2048-d)!", flush=True)

    # 2. Exact Ouroboros_M1c WLN + Sigmoid GlobalAttentionPooling
    ouro_wln = _PurePyTorchWLN(55, 12, 2048, n_layers=4).to(device).eval()
    ouro_enc_sd = torch.load(w_p / "MolEncoder.pt", map_location="cpu", weights_only=False)
    ouro_wln.load_state_dict({k.replace("OBEncoder.", "", 1): v for k, v in ouro_enc_sd.items()}, strict=True)

    gate_nn = nn.Sequential(
        nn.Linear(2048, 2048 * 3),
        nn.BatchNorm1d(2048 * 3),
        nn.Sigmoid(),
        nn.Linear(2048 * 3, 1024),
        nn.BatchNorm1d(1024),
        nn.Sigmoid(),
        nn.Linear(1024, 128),
        nn.Sigmoid(),
        nn.Linear(128, 128),
        nn.Sigmoid(),
        nn.Linear(128, 128),
        nn.Sigmoid(),
        nn.Linear(128, 1),
        nn.Sigmoid(),
    ).to(device).eval()
    pool_sd = torch.load(w_p / "Pooling.pt", map_location="cpu", weights_only=False)
    gate_sd = {k.replace("readout.gate_nn._orig_mod.", "", 1).replace("readout.gate_nn.", "", 1): v for k, v in pool_sd.items()}
    gate_nn.load_state_dict(gate_sd, strict=True)
    print("[Ouroboros_M1c] Loaded exact pure-PyTorch WLN + Sigmoid GlobalAttentionPooling (2048-d)!", flush=True)

    # 3. Featurize all molecular graphs in parallel on CPU
    t0 = time.time()
    chunk_sz = 1024
    chunks = [smiles_list[i:i + chunk_sz] for i in range(0, n_mols, chunk_sz)]
    graphs_all = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_featurize_wln_chunk, chunks):
            graphs_all.extend(res)
    print(f"[WLN-Feats] Featurized {n_mols:,} graphs in {time.time() - t0:.1f}s", flush=True)

    gem_out = np.zeros((n_mols, 2048), dtype=np.float16)
    ouro_out = np.zeros((n_mols, 2048), dtype=np.float16)
    t1 = time.time()

    for s in range(0, n_mols, batch_size):
        batch_g = graphs_all[s:s + batch_size]
        nf_l, ef_l, src_l, dst_l, gid_l, counts_l, valid_pos = [], [], [], [], [], [], []
        offset = 0
        for idx_in_b, g in enumerate(batch_g):
            if g is None:
                continue
            nf, ef, src, dst = g
            nv = len(nf)
            nf_l.append(nf)
            ef_l.append(ef)
            src_l.append(src + offset)
            dst_l.append(dst + offset)
            gid_l.append(np.full(nv, len(valid_pos), dtype=np.int64))
            counts_l.append(float(nv))
            valid_pos.append(s + idx_in_b)
            offset += nv
        if not valid_pos:
            continue

        ng = len(valid_pos)
        nf_t = torch.from_numpy(np.concatenate(nf_l, axis=0)).to(device)
        ef_t = torch.from_numpy(np.concatenate(ef_l, axis=0)).to(device)
        src_t = torch.from_numpy(np.concatenate(src_l, axis=0)).to(device)
        dst_t = torch.from_numpy(np.concatenate(dst_l, axis=0)).to(device)
        gid_t = torch.from_numpy(np.concatenate(gid_l, axis=0)).to(device)
        cnt_t = torch.tensor(counts_l, dtype=torch.float32, device=device).unsqueeze(-1)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            # GeminiMol forward (WLN + MeanMLP)
            h_g = gem_wln(nf_t, ef_t, src_t, dst_t)
            h_g = gem_out_proj(F.leaky_relu(gem_in(h_g)))
            z_g = torch.zeros((ng, 2048), device=device, dtype=torch.float32)
            z_g.index_add_(0, gid_t, h_g.float())
            z_g = z_g / cnt_t

            # Ouroboros_M1c forward (WLN + Sigmoid GlobalAttentionPooling)
            h_o = ouro_wln(nf_t, ef_t, src_t, dst_t)
            gate = gate_nn(h_o.float())
            alpha = _segment_softmax(gate, gid_t, ng)
            z_o = torch.zeros((ng, 2048), device=device, dtype=torch.float32)
            z_o.index_add_(0, gid_t, alpha * h_o.float())

        gem_out[valid_pos] = z_g.cpu().numpy().astype(np.float16)
        ouro_out[valid_pos] = z_o.cpu().numpy().astype(np.float16)

        if (s // batch_size) % 50 == 0:
            print(f"  [WLN-GPU] {min(s + batch_size, n_mols):,}/{n_mols:,} ({time.time() - t1:.1f}s)", flush=True)

    np.save(data_p / "mol_emb_geminimol.npy", gem_out)
    np.save(data_p / "mol_emb_ouroboros.npy", ouro_out)
    print(f"[Done] Saved GeminiMol {gem_out.shape} and Ouroboros {ouro_out.shape} in {time.time() - t1:.1f}s GPU time!", flush=True)


@torch.no_grad()
def extract_ouroboros_only(
    data_dir: str | Path,
    weights_dir: str | Path = "artifacts/pretrained_weights",
    *,
    batch_size: int = 512,
    chunk_mols: int = 65536,
    workers: int = 8,
) -> None:
    """Memory-safe streaming Ouroboros_M1c (2048-d) extractor for million-scale corpora (1.09M+ mols)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_p = Path(data_dir)
    w_p = Path(weights_dir)
    smiles_list = (data_p / "mol_smiles.txt").read_text(encoding="utf-8").splitlines()
    n_mols = len(smiles_list)

    ouro_wln = _PurePyTorchWLN(55, 12, 2048, n_layers=4).to(device).eval()
    ouro_enc_sd = torch.load(w_p / "MolEncoder.pt", map_location="cpu", weights_only=False)
    ouro_wln.load_state_dict({k.replace("OBEncoder.", "", 1): v for k, v in ouro_enc_sd.items()}, strict=True)

    gate_nn = nn.Sequential(
        nn.Linear(2048, 2048 * 3),
        nn.BatchNorm1d(2048 * 3),
        nn.Sigmoid(),
        nn.Linear(2048 * 3, 1024),
        nn.BatchNorm1d(1024),
        nn.Sigmoid(),
        nn.Linear(1024, 128),
        nn.Sigmoid(),
        nn.Linear(128, 128),
        nn.Sigmoid(),
        nn.Linear(128, 128),
        nn.Sigmoid(),
        nn.Linear(128, 1),
        nn.Sigmoid(),
    ).to(device).eval()
    pool_sd = torch.load(w_p / "Pooling.pt", map_location="cpu", weights_only=False)
    gate_sd = {k.replace("readout.gate_nn._orig_mod.", "", 1).replace("readout.gate_nn.", "", 1): v for k, v in pool_sd.items()}
    gate_nn.load_state_dict(gate_sd, strict=True)
    print(f"[Ouroboros-1M] Loaded exact WLN + GlobalAttentionPooling on {device} for {n_mols:,} mols", flush=True)

    out_path = data_p / "mol_emb_ouroboros.npy"
    out_mm = np.lib.format.open_memmap(str(out_path), mode="w+", dtype=np.float16, shape=(n_mols, 2048))
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cs in range(0, n_mols, chunk_mols):
            ce = min(cs + chunk_mols, n_mols)
            sub_smi = smiles_list[cs:ce]
            sub_chunks = [sub_smi[i:i + 1024] for i in range(0, len(sub_smi), 1024)]
            graphs_sub = []
            for res in pool.map(_featurize_wln_chunk, sub_chunks):
                graphs_sub.extend(res)

            buf = np.zeros((len(sub_smi), 2048), dtype=np.float16)
            for s in range(0, len(sub_smi), batch_size):
                batch_g = graphs_sub[s:s + batch_size]
                nf_l, ef_l, src_l, dst_l, gid_l, valid_pos = [], [], [], [], [], []
                offset = 0
                for idx_in_b, g in enumerate(batch_g):
                    if g is None:
                        continue
                    nf, ef, src, dst = g
                    nv = len(nf)
                    nf_l.append(nf)
                    ef_l.append(ef)
                    src_l.append(src + offset)
                    dst_l.append(dst + offset)
                    gid_l.append(np.full(nv, len(valid_pos), dtype=np.int64))
                    valid_pos.append(s + idx_in_b)
                    offset += nv
                if not valid_pos:
                    continue
                ng = len(valid_pos)
                nf_t = torch.from_numpy(np.concatenate(nf_l, axis=0)).to(device)
                ef_t = torch.from_numpy(np.concatenate(ef_l, axis=0)).to(device)
                src_t = torch.from_numpy(np.concatenate(src_l, axis=0)).to(device)
                dst_t = torch.from_numpy(np.concatenate(dst_l, axis=0)).to(device)
                gid_t = torch.from_numpy(np.concatenate(gid_l, axis=0)).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    h_o = ouro_wln(nf_t, ef_t, src_t, dst_t)
                    gate = gate_nn(h_o.float())
                    alpha = _segment_softmax(gate, gid_t, ng)
                    z_o = torch.zeros((ng, 2048), device=device, dtype=torch.float32)
                    z_o.index_add_(0, gid_t, alpha * h_o.float())
                buf[valid_pos] = z_o.cpu().numpy().astype(np.float16)

            out_mm[cs:ce] = buf
            out_mm.flush()
            print(f"  [Ouroboros-1M] {ce:,}/{n_mols:,} ({100.0 * ce / n_mols:.1f}%) in {time.time() - t0:.1f}s", flush=True)

    del out_mm
    print(f"[Ouroboros-1M] Done! Saved {out_path} ({n_mols:,} x 2048 float16) in {time.time() - t0:.1f}s", flush=True)


def _conformer_worker(smiles_chunk: list[str]) -> list[tuple[list[str], np.ndarray]]:
    """Fast RDKit ETKDGv3 3D conformer generator with 2D coordinate fallback (100% coverage)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useRandomCoords = False
    params.maxIterations = 200

    params_rand = AllChem.ETKDGv3()
    params_rand.randomSeed = 42
    params_rand.useRandomCoords = True
    params_rand.maxIterations = 100

    out = []
    for smi in smiles_chunk:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            out.append((["C"], np.zeros((1, 3), dtype=np.float32)))
            continue
        # Cap huge molecules for fast embedding
        if mol.GetNumAtoms() <= 120:
            mol_h = Chem.AddHs(mol)
            cid = AllChem.EmbedMolecule(mol_h, params)
            if cid < 0:
                cid = AllChem.EmbedMolecule(mol_h, params_rand)
            if cid >= 0:
                mol_noh = Chem.RemoveHs(mol_h)
                coords = np.array(mol_noh.GetConformer(0).GetPositions(), dtype=np.float32)
                atoms = [a.GetSymbol() for a in mol_noh.GetAtoms()]
                out.append((atoms, coords))
                continue
        # Clean 2D fallback (z=0) if 3D embedding failed
        AllChem.Compute2DCoords(mol)
        coords = np.array(mol.GetConformer(0).GetPositions(), dtype=np.float32)
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        out.append((atoms, coords))
    return out


@torch.no_grad()
def extract_unimol_and_drugclip(
    data_dir: str | Path,
    weights_dir: str | Path = "artifacts/pretrained_weights",
    repos_dir: str | Path = "artifacts/external_repos",
    *,
    batch_size: int = 64,
    workers: int = 8,
    max_atoms: int = 128,
) -> None:
    """Extract Uni-Mol (512-d) AND DrugCLIP (512-d backbone + 128-d proj) in ONE shared 3D conformer pass!"""
    from scipy.spatial.distance import cdist

    sys.path.insert(0, str(Path(repos_dir) / "drugclip"))
    from drugclip import DrugCLIPModel
    from unimol import UniMolConfig, UniMolEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_p = Path(data_dir)
    w_p = Path(weights_dir)
    smiles_list = (data_p / "mol_smiles.txt").read_text(encoding="utf-8").splitlines()
    n_mols = len(smiles_list)

    # Exact 31-token Uni-Mol / DrugCLIP atom dictionary (30 lines + [MASK]=30 -> 31*31=961 edge types!)
    dict_lines = (w_p / "unimol" / "mol.dict.txt").read_text(encoding="utf-8").splitlines()
    mol_dict = {tok.strip(): i for i, tok in enumerate(dict_lines) if tok.strip()}
    if "[MASK]" not in mol_dict:
        mol_dict["[MASK]"] = len(mol_dict)
    vocab_size = len(mol_dict)
    assert vocab_size == 31, f"Expected vocab_size=31, got {vocab_size}"
    cls_idx, sep_idx, unk_idx = mol_dict["[CLS]"], mol_dict["[SEP]"], mol_dict["[UNK]"]

    # 1. Load DrugCLIP (Science 2026) exact pretrained model
    dc_model = DrugCLIPModel.from_pretrained(str(w_p / "drugclip")).to(device).eval()
    print("[DrugCLIP] Loaded exact DrugCLIPModel (512-d CLS + 128-d projection)!", flush=True)

    # 2. Load Uni-Mol (ICLR 2023) exact pretrained weights into identical UniMolEncoder
    um_cfg = UniMolConfig(vocab_size=vocab_size, hidden_size=512, num_hidden_layers=15, num_attention_heads=64, intermediate_size=2048, gbf_kernels=128)
    um_model = UniMolEncoder(um_cfg).to(device).eval()
    um_raw = torch.load(w_p / "unimol" / "mol_pre_no_h_220816.pt", map_location="cpu", weights_only=False)["model"]
    missing, unexpected = um_model.load_state_dict(um_raw, strict=False)
    print(f"[Uni-Mol] Loaded mol_pre_no_h_220816.pt (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    if missing:
        print("  WARNING missing keys:", missing[:10], flush=True)

    # 3. Generate 3D conformers ONCE across CPU workers
    t0 = time.time()
    print(f"[3D-Conf] Generating ETKDGv3 conformers for {n_mols:,} molecules across {workers} workers...", flush=True)
    chunk_sz = 512
    chunks = [smiles_list[i:i + chunk_sz] for i in range(0, n_mols, chunk_sz)]
    confs: list[tuple[list[str], np.ndarray]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_conformer_worker, chunks):
            confs.extend(res)
    print(f"[3D-Conf] Generated {len(confs):,} 3D conformers in {time.time() - t0:.1f}s", flush=True)

    # Sort by heavy atom count for tight padding & maximum GPU throughput!
    order = np.argsort([min(len(c[0]), max_atoms - 2) for c in confs])
    um_out = np.zeros((n_mols, 512), dtype=np.float16)
    dc512_out = np.zeros((n_mols, 512), dtype=np.float16)
    dc128_out = np.zeros((n_mols, 128), dtype=np.float16)

    t1 = time.time()
    for s in range(0, n_mols, batch_size):
        b_idx = order[s:s + batch_size]
        bsz = len(b_idx)
        toks_list, dist_list = [], []
        max_l = 0
        for idx in b_idx:
            atoms, coords = confs[int(idx)]
            atoms = atoms[:max_atoms - 2]
            coords = coords[:max_atoms - 2]
            toks = [cls_idx] + [mol_dict.get(a, unk_idx) for a in atoms] + [sep_idx]
            centroid = coords.mean(axis=0, keepdims=True)
            c_pad = np.vstack([centroid, coords, np.zeros((1, 3), dtype=np.float32)])
            dist = cdist(c_pad, c_pad).astype(np.float32)
            toks_list.append(toks)
            dist_list.append(dist)
            max_l = max(max_l, len(toks))

        tok_arr = np.zeros((bsz, max_l), dtype=np.int64)
        dist_arr = np.zeros((bsz, max_l, max_l), dtype=np.float32)
        for bi, (tk, dm) in enumerate(zip(toks_list, dist_list)):
            l = len(tk)
            tok_arr[bi, :l] = tk
            dist_arr[bi, :l, :l] = dm
        edge_arr = tok_arr[:, :, None] * vocab_size + tok_arr[:, None, :]

        tok_t = torch.from_numpy(tok_arr).to(device)
        dist_t = torch.from_numpy(dist_arr).to(device)
        edge_t = torch.from_numpy(edge_arr).to(device)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            um_cls = um_model(tok_t, dist_t, edge_t)[:, 0, :]
            dc_hidden = dc_model.mol_model(tok_t, dist_t, edge_t)[:, 0, :]
            dc_proj = F.normalize(dc_model.mol_project(dc_hidden), p=2, dim=-1)

        um_out[b_idx] = um_cls.float().cpu().numpy().astype(np.float16)
        dc512_out[b_idx] = dc_hidden.float().cpu().numpy().astype(np.float16)
        dc128_out[b_idx] = dc_proj.float().cpu().numpy().astype(np.float16)

        if (s // batch_size) % 100 == 0:
            print(f"  [3D-GPU] {min(s + batch_size, n_mols):,}/{n_mols:,} ({time.time() - t1:.1f}s)", flush=True)

    np.save(data_p / "mol_emb_unimol.npy", um_out)
    np.save(data_p / "mol_emb_drugclip_512.npy", dc512_out)
    np.save(data_p / "mol_emb_drugclip_128.npy", dc128_out)
    print(f"[Done] Saved Uni-Mol + DrugCLIP embeddings in {time.time() - t1:.1f}s GPU time!", flush=True)


@torch.no_grad()
def extract_molmetalm(
    data_dir: str | Path,
    *,
    ckpt_path: str = r"E:\MyProject\UniMolBERT\saved_models\pretrained\MolMetaLM_base_CollectedSMILES_acc0.467_swa10_s910k_1000k.pkl",
    config_dir: str = r"E:\MyProject\UniMolBERT\bertModel\cus-llama2-base",
    tokenizer_dir: str = r"E:\MyProject\UniMolBERT\bertModel\Tokenizer_final",
    batch_size: int = 128,
    max_len: int = 256,
) -> None:
    """Extract MolMetaLM (1.1B-SMILES Llama2) masked max-pooled embeddings cleanly via HF LlamaModel."""
    from transformers import AutoConfig, AutoTokenizer, LlamaModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_p = Path(data_dir)
    smiles_list = (data_p / "mol_smiles.txt").read_text(encoding="utf-8").splitlines()
    n_mols = len(smiles_list)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True, do_lower_case=False)
    cfg = AutoConfig.from_pretrained(config_dir, trust_remote_code=True)
    raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
    clean_sd = {}
    for k, v in raw_sd.items():
        if k.startswith("backbone.model."):
            clean_sd[k[len("backbone.model."):]] = v
    cfg.vocab_size = int(clean_sd["embed_tokens.weight"].shape[0])
    model = LlamaModel(cfg).to(device).eval()
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    print(f"[MolMetaLM] Loaded {Path(ckpt_path).name} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    if device.type == "cuda":
        model = model.to(torch.bfloat16)

    order = np.argsort([len(s) for s in smiles_list])
    out_arr = np.zeros((n_mols, cfg.hidden_size), dtype=np.float16)
    t0 = time.time()

    for s in range(0, n_mols, batch_size):
        b_idx = order[s:s + batch_size]
        # Exact character-spaced tokenization used in MolMetaLM's FinetuneCollateFunc_final!
        seqs = [" ".join(list(smiles_list[int(i)])) for i in b_idx]
        toks = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        toks.pop("token_type_ids", None)
        toks = {k: v.to(device) for k, v in toks.items()}
        h = model(**toks).last_hidden_state.float()  # [B, L, 768]
        mask = toks["attention_mask"].bool().unsqueeze(-1)
        # Masked max-pool matching BenchmarkForReprDUDE.py without pad pollution
        pooled = h.masked_fill(~mask, -1e4).max(dim=1).values
        out_arr[b_idx] = pooled.cpu().numpy().astype(np.float16)
        if (s // batch_size) % 100 == 0:
            print(f"  [MolMetaLM] {min(s + batch_size, n_mols):,}/{n_mols:,} ({time.time() - t0:.1f}s)", flush=True)

    np.save(data_p / "mol_emb_molmetalm.npy", out_arr)
    print(f"[Done] Saved MolMetaLM {out_arr.shape} in {time.time() - t0:.1f}s", flush=True)


@torch.no_grad()
def extract_drugclip_only(
    data_dir: str | Path,
    weights_dir: str | Path = "artifacts/pretrained_weights",
    repos_dir: str | Path = "artifacts/external_repos",
    *,
    batch_size: int = 256,
    chunk_mols: int = 65536,
    workers: int = 48,
    max_atoms: int = 128,
) -> None:
    """Memory-safe streaming DrugCLIP (512-d backbone + 128-d proj) extractor for million-scale corpora."""
    from scipy.spatial.distance import cdist

    sys.path.insert(0, str(Path(repos_dir) / "drugclip"))
    from drugclip import DrugCLIPModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_p = Path(data_dir)
    w_p = Path(weights_dir)
    smiles_list = (data_p / "mol_smiles.txt").read_text(encoding="utf-8").splitlines()
    n_mols = len(smiles_list)

    dict_lines = (w_p / "unimol" / "mol.dict.txt").read_text(encoding="utf-8").splitlines()
    mol_dict = {tok.strip(): i for i, tok in enumerate(dict_lines) if tok.strip()}
    if "[MASK]" not in mol_dict:
        mol_dict["[MASK]"] = len(mol_dict)
    vocab_size = len(mol_dict)
    cls_idx, sep_idx, unk_idx = mol_dict["[CLS]"], mol_dict["[SEP]"], mol_dict["[UNK]"]

    dc_model = DrugCLIPModel.from_pretrained(str(w_p / "drugclip")).to(device).eval()
    print(f"[DrugCLIP-1M] Loaded DrugCLIPModel on {device} for {n_mols:,} mols ({workers} CPU workers)", flush=True)

    mm512 = np.lib.format.open_memmap(str(data_p / "mol_emb_drugclip_512.npy"), mode="w+", dtype=np.float16, shape=(n_mols, 512))
    mm128 = np.lib.format.open_memmap(str(data_p / "mol_emb_drugclip_128.npy"), mode="w+", dtype=np.float16, shape=(n_mols, 128))
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cs in range(0, n_mols, chunk_mols):
            ce = min(cs + chunk_mols, n_mols)
            sub_smi = smiles_list[cs:ce]
            sub_chunks = [sub_smi[i : i + 512] for i in range(0, len(sub_smi), 512)]
            confs: list[tuple[list[str], np.ndarray]] = []
            for res in pool.map(_conformer_worker, sub_chunks):
                confs.extend(res)

            # Length-sort within chunk for tight padding & maximum RTX 4090 throughput
            order = np.argsort([min(len(c[0]), max_atoms - 2) for c in confs])
            buf512 = np.zeros((len(sub_smi), 512), dtype=np.float16)
            buf128 = np.zeros((len(sub_smi), 128), dtype=np.float16)
            for s in range(0, len(sub_smi), batch_size):
                b_idx = order[s : s + batch_size]
                bsz = len(b_idx)
                toks_list, dist_list = [], []
                max_l = 0
                for idx in b_idx:
                    atoms, coords = confs[int(idx)]
                    atoms = atoms[: max_atoms - 2]
                    coords = coords[: max_atoms - 2].astype(np.float32)
                    # Center coords so [CLS]=(0,0,0) and [SEP]=(0,0,0) are 100% translation-invariant!
                    coords = coords - coords.mean(axis=0, keepdims=True)
                    toks = [cls_idx] + [mol_dict.get(a, unk_idx) for a in atoms] + [sep_idx]
                    zeros = np.zeros((1, 3), dtype=np.float32)
                    c_pad = np.vstack([zeros, coords, zeros])
                    dist = cdist(c_pad, c_pad).astype(np.float32)
                    toks_list.append(toks)
                    dist_list.append(dist)
                    max_l = max(max_l, len(toks))

                tok_arr = np.zeros((bsz, max_l), dtype=np.int64)
                dist_arr = np.zeros((bsz, max_l, max_l), dtype=np.float32)
                for bi, (tk, dm) in enumerate(zip(toks_list, dist_list)):
                    l = len(tk)
                    tok_arr[bi, :l] = tk
                    dist_arr[bi, :l, :l] = dm
                edge_arr = tok_arr[:, :, None] * vocab_size + tok_arr[:, None, :]

                tok_t = torch.from_numpy(tok_arr).to(device, non_blocking=True)
                dist_t = torch.from_numpy(dist_arr).to(device, non_blocking=True)
                edge_t = torch.from_numpy(edge_arr).to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    dc_h = dc_model.mol_model(tok_t, dist_t, edge_t)[:, 0, :]
                    dc_p = F.normalize(dc_model.mol_project(dc_h), p=2, dim=-1)
                buf512[b_idx] = dc_h.float().cpu().numpy().astype(np.float16)
                buf128[b_idx] = dc_p.float().cpu().numpy().astype(np.float16)

            mm512[cs:ce] = buf512
            mm128[cs:ce] = buf128
            mm512.flush()
            mm128.flush()
            print(f"  [DrugCLIP-1M] {ce:,}/{n_mols:,} ({100.0 * ce / n_mols:.1f}%) in {time.time() - t0:.1f}s", flush=True)

    del mm512, mm128
    print(f"[DrugCLIP-1M] Done! Saved mol_emb_drugclip_512.npy & 128.npy in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build encoder ablation subset and extract pretrained embeddings")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-subset")
    pb.add_argument("--src", required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--train-bdb", type=int, default=250)
    pb.add_argument("--train-pcba", type=int, default=25)
    pb.add_argument("--train-tox", type=int, default=50)
    pb.add_argument("--valid-bdb", type=int, default=60)
    pb.add_argument("--test-bdb", type=int, default=100)
    pb.add_argument("--max-mols-per-assay", type=int, default=220)
    pb.add_argument("--seed", type=int, default=42)

    pe = sub.add_parser("esm2")
    pe.add_argument("--data", required=True)
    pe.add_argument("--out", required=True)
    pe.add_argument("--model", default="facebook/esm2_t30_150M_UR50D")
    pe.add_argument("--batch-size", type=int, default=16)

    pg = sub.add_parser("geminimol-ouroboros")
    pg.add_argument("--data", required=True)
    pg.add_argument("--weights-dir", default="artifacts/pretrained_weights")
    pg.add_argument("--batch-size", type=int, default=256)

    po = sub.add_parser("ouroboros-only")
    po.add_argument("--data", required=True)
    po.add_argument("--weights-dir", default="artifacts/pretrained_weights")
    po.add_argument("--batch-size", type=int, default=512)
    po.add_argument("--workers", type=int, default=8)

    pd_only = sub.add_parser("drugclip-only")
    pd_only.add_argument("--data", required=True)
    pd_only.add_argument("--weights-dir", default="artifacts/pretrained_weights")
    pd_only.add_argument("--repos-dir", default="artifacts/external_repos")
    pd_only.add_argument("--batch-size", type=int, default=256)
    pd_only.add_argument("--workers", type=int, default=48)

    pu = sub.add_parser("unimol-drugclip")
    pu.add_argument("--data", required=True)
    pu.add_argument("--weights-dir", default="artifacts/pretrained_weights")
    pu.add_argument("--repos-dir", default="artifacts/external_repos")
    pu.add_argument("--batch-size", type=int, default=64)
    pu.add_argument("--workers", type=int, default=8)

    pm = sub.add_parser("molmetalm")
    pm.add_argument("--data", required=True)
    pm.add_argument("--batch-size", type=int, default=128)

    args = p.parse_args()
    if args.cmd == "build-subset":
        build_encoder_benchmark_subset(
            args.src,
            args.out,
            train_bdb=args.train_bdb,
            train_pcba=args.train_pcba,
            train_tox=args.train_tox,
            valid_bdb=args.valid_bdb,
            test_bdb=args.test_bdb,
            max_mols_per_assay=args.max_mols_per_assay,
            seed=args.seed,
        )
    elif args.cmd == "esm2":
        extract_esm2_targets(args.data, args.out, model_name=args.model, batch_size=args.batch_size)
    elif args.cmd == "geminimol-ouroboros":
        extract_geminimol_and_ouroboros(args.data, args.weights_dir, batch_size=args.batch_size)
    elif args.cmd == "ouroboros-only":
        extract_ouroboros_only(args.data, args.weights_dir, batch_size=args.batch_size, workers=args.workers)
    elif args.cmd == "drugclip-only":
        extract_drugclip_only(args.data, args.weights_dir, args.repos_dir, batch_size=args.batch_size, workers=args.workers)
    elif args.cmd == "unimol-drugclip":
        extract_unimol_and_drugclip(args.data, args.weights_dir, args.repos_dir, batch_size=args.batch_size, workers=args.workers)
    elif args.cmd == "molmetalm":
        extract_molmetalm(args.data, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
