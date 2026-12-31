from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

from .benchmark_vs_libraries import (
    _load_drugclip_model,
    _tokenize_centered_3d,
    extract_6a_pocket,
    parse_mol2_atoms,
)


@torch.no_grad()
def encode_pockets_drugclip(
    model,
    poc_dict: dict[str, int],
    pocket_items: list[tuple[list[str], np.ndarray]],
    device: torch.device,
) -> np.ndarray:
    """Encode list of (atoms, coords) 3D pockets into L2-normalized 128-d DrugCLIP pocket vectors."""
    out = np.zeros((len(pocket_items), 128), dtype=np.float32)
    for i, (atoms, coords) in enumerate(pocket_items):
        if len(atoms) < 5 or len(coords) < 5:
            continue
        toks, dist, edge = _tokenize_centered_3d(atoms, coords, poc_dict, max_atoms=256)
        toks_t = torch.from_numpy(toks).unsqueeze(0).to(device)
        dist_t = torch.from_numpy(dist).unsqueeze(0).to(device)
        edge_t = torch.from_numpy(edge).unsqueeze(0).to(device)
        emb = model.encode_pocket(toks_t, dist_t, edge_t)[0].float().cpu().numpy()
        norm = float(np.linalg.norm(emb))
        if norm > 1e-6:
            out[i] = emb / norm
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, poc_dict = _load_drugclip_model(device)
    print(f"[v6-3DPocket] Loaded DrugCLIP 3D pocket encoder on {device} in {time.time()-t0:.1f}s", flush=True)

    # 1. Encode all matched bioassay-v1 PDBbind 3D pockets
    v1_dir = Path("artifacts/bioassay-v1")
    npz = np.load(v1_dir / "pdbbind_pockets_compact.npz", allow_pickle=True)
    target_pockets: dict[str, list[str]] = json.loads(str(npz["target_pockets_json"].item()))
    pdb_list = [str(x) for x in npz["pdb_list"].tolist()]
    items = [(npz[f"el_{p4}"].tolist(), npz[f"cr_{p4}"].astype(np.float32)) for p4 in pdb_list]
    pdb_embs = encode_pockets_drugclip(model, poc_dict, items, device)
    pdb_map = {p4: pdb_embs[i] for i, p4 in enumerate(pdb_list)}

    esm_v1 = np.load(v1_dir / "target_emb_esm2_pca128.npy").astype(np.float32)  # [3102, 128]
    poc_v1 = np.zeros((len(esm_v1), 128), dtype=np.float32)
    for k_str, p4s in target_pockets.items():
        tidx = int(k_str)
        vecs = [pdb_map[p4] for p4 in p4s if p4 in pdb_map and float(np.linalg.norm(pdb_map[p4])) > 0.1]
        if vecs:
            mean_v = np.mean(vecs, axis=0)
            poc_v1[tidx] = mean_v / max(float(np.linalg.norm(mean_v)), 1e-6)
    n_cov = int((np.abs(poc_v1).sum(axis=-1) > 1e-5).sum())
    np.save(v1_dir / "target_emb_3d_pocket_128.npy", poc_v1)
    np.save(v1_dir / "target_emb_esm2_3d_256.npy", np.concatenate([esm_v1, poc_v1], axis=-1))
    print(f"[v6-3DPocket] Encoded {len(pdb_list)} PDBbind pockets -> {n_cov}/{len(esm_v1)} v1 targets in {time.time()-t0:.1f}s", flush=True)

    # 2. Pad bioassay-v2-extra with zero 3D pocket vectors so concat dimension matches 256 seamlessly
    ex_dir = Path("artifacts/bioassay-v2-extra")
    if (ex_dir / "extra_target_emb_esm2_pca128.npy").exists():
        esm_ex = np.load(ex_dir / "extra_target_emb_esm2_pca128.npy").astype(np.float32)
        poc_ex = np.zeros((len(esm_ex), 128), dtype=np.float32)
        np.save(ex_dir / "extra_target_emb_esm2_3d_256.npy", np.concatenate([esm_ex, poc_ex], axis=-1))
        print(f"[v6-3DPocket] Saved extra_target_emb_esm2_3d_256.npy: {(len(esm_ex), 256)}", flush=True)

    # 3. Encode all 15 LIT-PCBA real X-ray crystal pockets directly from LIT-PCBA_full_data.tgz
    lit_dir = Path("artifacts/litpcba-full")
    tgz_p = Path("artifacts/raw_vs/LIT-PCBA_full_data.tgz")
    if lit_dir.exists() and tgz_p.exists():
        manifest = json.loads((lit_dir / "manifest.json").read_text(encoding="utf-8"))
        tgt_names = [t["target"] for t in manifest["targets"]]
        prot_files: dict[tuple[str, str], tuple[list[str], np.ndarray, list[tuple[str, str]]]] = {}
        lig_files: dict[tuple[str, str], np.ndarray] = {}
        with tarfile.open(tgz_p, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or "/" not in m.name:
                    continue
                tname, fname = m.name.split("/", 1)
                if fname.endswith("_protein.mol2"):
                    pdb = fname.replace("_protein.mol2", "")
                    txt = tf.extractfile(m).read().decode("utf-8", errors="ignore")
                    prot_files[(tname, pdb)] = parse_mol2_atoms(txt)
                elif fname.endswith("_ligand.mol2"):
                    pdb = fname.replace("_ligand.mol2", "")
                    txt = tf.extractfile(m).read().decode("utf-8", errors="ignore")
                    _, lcoords, _ = parse_mol2_atoms(txt)
                    lig_files[(tname, pdb)] = lcoords

        poc_lit = np.zeros((len(tgt_names), 128), dtype=np.float32)
        for ti, tname in enumerate(tgt_names):
            pitems = []
            for (tn, pdb), (pe, pc, pr) in prot_files.items():
                if tn != tname or (tn, pdb) not in lig_files:
                    continue
                pa, pcr = extract_6a_pocket(pe, pc, pr, lig_files[(tn, pdb)])
                if len(pa) >= 10:
                    pitems.append((pa, pcr))
            if pitems:
                embs = encode_pockets_drugclip(model, poc_dict, pitems, device)
                valid = embs[np.linalg.norm(embs, axis=1) > 0.1]
                if len(valid) > 0:
                    mv = valid.mean(axis=0)
                    poc_lit[ti] = mv / max(float(np.linalg.norm(mv)), 1e-6)
        n_lit = int((np.abs(poc_lit).sum(axis=-1) > 1e-5).sum())
        np.save(lit_dir / "target_emb_3d_pocket_128.npy", poc_lit)
        print(f"[v6-3DPocket] Encoded {n_lit}/{len(tgt_names)} LIT-PCBA 3D pockets -> {lit_dir / 'target_emb_3d_pocket_128.npy'}", flush=True)

    print(f"[v6-3DPocket] ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
