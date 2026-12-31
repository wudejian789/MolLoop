from __future__ import annotations

import hashlib
from collections import defaultdict
from functools import lru_cache

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Crippen, Descriptors, Lipinski, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold


MAX_HEAVY = 80
ECFP_BITS = 2048
MACCS_BITS = 167
PHYSCHEM_DIM = 12
MOL_FEAT_DIM = ECFP_BITS + MACCS_BITS + PHYSCHEM_DIM  # 2227

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}
PROT_FEAT_DIM = len(AMINO_ACIDS) + len(AMINO_ACIDS) * len(AMINO_ACIDS) + 6  # 426

_fragment_parent = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_uncharger = rdMolStandardize.Uncharger()
_morgan_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=ECFP_BITS, includeChirality=True)
_morgan_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=ECFP_BITS, includeChirality=True)


def standardize_smiles(smiles: str) -> str | None:
    """Standardize a SMILES string while strictly preserving stereochemistry."""
    if not smiles or not isinstance(smiles, str):
        return None
    smiles = smiles.strip()
    if not smiles:
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
            return None
        try:
            mol = rdMolStandardize.Cleanup(mol)
            mol = _uncharger.uncharge(_fragment_parent.choose(mol))
            Chem.SanitizeMol(mol)
        except (ValueError, RuntimeError):
            return None
        if not 4 <= mol.GetNumHeavyAtoms() <= MAX_HEAVY:
            return None
        if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
            return None
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        if Chem.MolFromSmiles(canonical) is None:
            return None
        return canonical


def generic_scaffold(smiles: str) -> str:
    """Return a generic Murcko scaffold key (or acyclic connectivity key)."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "invalid"
        core = MurckoScaffold.GetScaffoldForMol(mol)
        cyclic = bool(core.GetNumAtoms())
        core = core if cyclic else mol
        topology = Chem.RWMol()
        for _ in range(core.GetNumAtoms()):
            topology.AddAtom(Chem.Atom(0))
        for bond in core.GetBonds():
            topology.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
        return ("ring:" if cyclic else "acyclic:") + Chem.MolToSmiles(topology)


@lru_cache(maxsize=65536)
def morgan_bitvect(smiles: str):
    """Return RDKit chirality-aware Morgan r=2 bit vector for exact Tanimoto similarity."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        return _morgan_r2.GetFingerprint(mol)


def featurize_molecule(smiles: str) -> np.ndarray | None:
    """Extract chirality-aware multi-radius count Morgan + MACCS + normalized physicochemical vector."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # Log-scaled count fingerprints preserve exact functional group multiplicity & stereochemistry
        c2 = _morgan_r2.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        c3 = _morgan_r3.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        ecfp = np.log1p(0.65 * c2 + 0.35 * c3)

        maccs_bv = MACCSkeys.GenMACCSKeys(mol)
        maccs = np.zeros(MACCS_BITS, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(maccs_bv, maccs)

        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        rotb = Lipinski.NumRotatableBonds(mol)
        arom = Lipinski.NumAromaticRings(mol)
        rings = Lipinski.RingCount(mol)
        fsp3 = Lipinski.FractionCSP3(mol)
        heavy = mol.GetNumHeavyAtoms()
        chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        formal_charge = sum(abs(a.GetFormalCharge()) for a in mol.GetAtoms())

        physchem = np.array([
            (mw - 380.0) / 140.0,
            (logp - 3.0) / 2.0,
            (tpsa - 75.0) / 45.0,
            hbd / 5.0,
            hba / 10.0,
            rotb / 10.0,
            arom / 4.0,
            rings / 5.0,
            fsp3,
            heavy / 40.0,
            min(chiral, 6) / 6.0,
            min(formal_charge, 4) / 4.0,
        ], dtype=np.float32)
        physchem = np.clip(physchem, -5.0, 5.0)
        return np.concatenate([ecfp, maccs, physchem], axis=0)


def clean_protein_sequence(seq: str) -> str:
    """Keep canonical 20 amino acids in uppercase."""
    if not seq or not isinstance(seq, str):
        return ""
    return "".join(ch for ch in seq.upper().strip() if ch in AA_INDEX)


def featurize_protein(seq: str) -> np.ndarray:
    """Compute a compact 426-d amino-acid, dipeptide, and physicochemical sequence descriptor.

    Acts as an offline drop-in target prior when ESM-2 / 3D DrugCLIP pocket embeddings
    are not supplied.
    """
    clean = clean_protein_sequence(seq)
    feat = np.zeros(PROT_FEAT_DIM, dtype=np.float32)
    n = len(clean)
    if n == 0:
        return feat
    # 1. Amino acid composition (20)
    counts = np.zeros(20, dtype=np.float32)
    for ch in clean:
        counts[AA_INDEX[ch]] += 1.0
    feat[:20] = counts / n

    # 2. Dipeptide composition (400)
    if n >= 2:
        dipep = np.zeros(400, dtype=np.float32)
        for i in range(n - 1):
            dipep[AA_INDEX[clean[i]] * 20 + AA_INDEX[clean[i + 1]]] += 1.0
        feat[20:420] = np.sqrt(dipep / (n - 1))

    # 3. Sequence length & broad biophysical ratios (6)
    hydrophobic = sum(counts[AA_INDEX[a]] for a in "AILMFWV") / n
    polar = sum(counts[AA_INDEX[a]] for a in "STNQYC") / n
    positive = sum(counts[AA_INDEX[a]] for a in "KRH") / n
    negative = sum(counts[AA_INDEX[a]] for a in "DE") / n
    aromatic = sum(counts[AA_INDEX[a]] for a in "FWY") / n
    feat[420:] = np.array([
        np.log1p(n) / 8.0,
        hydrophobic,
        polar,
        positive,
        negative,
        aromatic,
    ], dtype=np.float32)
    return feat


def _sequence_kmers(seq: str, k: int = 4) -> set[str]:
    clean = clean_protein_sequence(seq)
    if len(clean) < k:
        return {clean} if clean else set()
    return {clean[i:i + k] for i in range(len(clean) - k + 1)}


def is_homologous_containment(
    seq: str,
    forbidden_kmer_sets: list[set[str]],
    *,
    k: int = 4,
    containment_threshold: float = 0.08,
) -> bool:
    """Asymmetric k-mer containment check: |A & B| / min(|A|, |B|) >= thr.

    Matches cluster_proteins_by_homology exactly and reliably catches shared domains
    and long-vs-short subsequence containments that symmetric Jaccard misses!
    """
    qk = _sequence_kmers(seq, k=k)
    if not qk:
        return False
    len_q = len(qk)
    for fk in forbidden_kmer_sets:
        if not fk:
            continue
        inter = len(qk & fk)
        if inter > 0 and (inter / float(min(len_q, len(fk)))) >= containment_threshold:
            return True
    return False


def cluster_proteins_by_homology(
    sequences: list[str],
    k: int = 4,
    containment_threshold: float = 0.08,
) -> list[int]:
    """CD-HIT-style greedy longest-first homology clustering using 4-mer containment.

    Using k=4 (160,000 possible 4-mers) eliminates random collisions between long
    unrelated proteins, and greedy longest-first representative assignment prevents
    multi-domain transitive chaining while grouping >= ~30% sequence-identity homologs
    and shared domains into the same cluster.
    """
    n = len(sequences)
    if n == 0:
        return []
    cleaned = [clean_protein_sequence(s) for s in sequences]
    kmer_sets = [_sequence_kmers(s, k=k) for s in cleaned]
    order = sorted(range(n), key=lambda i: len(cleaned[i]), reverse=True)

    rep_kmers: list[set[str]] = []
    kmer_to_reps: dict[str, list[int]] = defaultdict(list)
    clusters = [-1] * n

    for idx in order:
        km = kmer_sets[idx]
        if not km:
            cid = len(rep_kmers)
            rep_kmers.append(set())
            clusters[idx] = cid
            continue

        overlap_counts: dict[int, int] = defaultdict(int)
        for gram in km:
            for cid in kmer_to_reps.get(gram, ()):
                overlap_counts[cid] += 1

        best_cid = -1
        best_score = 0.0
        len_i = len(km)
        for cid, inter in overlap_counts.items():
            denom = max(min(len_i, len(rep_kmers[cid])), 1)
            cont = inter / denom
            if cont >= containment_threshold and cont > best_score:
                best_score = cont
                best_cid = cid

        if best_cid >= 0:
            clusters[idx] = best_cid
        else:
            new_cid = len(rep_kmers)
            rep_kmers.append(km)
            for gram in km:
                kmer_to_reps[gram].append(new_cid)
            clusters[idx] = new_cid

    return clusters


def stable_hash_int(text: str, seed: int = 42) -> int:
    digest = hashlib.blake2b(f"{seed}:{text}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)
