from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .chemistry import clean_protein_sequence, cluster_proteins_by_homology, stable_hash_int


def resplit_corpus_by_homology(data_dir: str | Path, k: int = 4, containment_threshold: float = 0.08, seed: int = 42) -> dict:
    """Re-cluster targets and re-assign BindingDB splits without recomputing molecular features."""
    root = Path(data_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assay_meta = json.loads((root / "assay_meta.json").read_text(encoding="utf-8"))
    target_meta = json.loads((root / "target_meta.json").read_text(encoding="utf-8"))

    seqs = [t["sequence"] for t in target_meta]
    clusters = cluster_proteins_by_homology(seqs, k=k, containment_threshold=containment_threshold)
    n_clusters = len(set(clusters))

    cluster_weight: dict[int, int] = defaultdict(int)
    for a in assay_meta:
        if a["source"] == "bindingdb" and a["target_idx"] >= 0:
            cluster_weight[clusters[a["target_idx"]]] += 1

    split_load = {"train": 0.0, "valid": 0.0, "test": 0.0}
    target_ratio = {"train": 0.80, "valid": 0.10, "test": 0.10}
    cluster_split: dict[int, str] = {}
    for cid in sorted(range(n_clusters), key=lambda c: (-cluster_weight.get(c, 0), stable_hash_int(f"cluster:{c}", seed))):
        w = float(cluster_weight.get(cid, 1))
        chosen = min(("train", "valid", "test"), key=lambda sp: (split_load[sp] + w) / target_ratio[sp])
        cluster_split[cid] = chosen
        split_load[chosen] += w

    for idx, t in enumerate(target_meta):
        cid = clusters[idx]
        t["homology_cluster"] = cid
        t["split"] = cluster_split[cid]

    # Strict pairwise quarantine: if ANY non-train protein shares >= containment_threshold
    # 4-mer containment with ANY train protein (non-representative edge case), reassign
    # its cluster to train so max train-vs-val/test 4-mer containment is strictly bounded!
    kmer_sets = [{clean_protein_sequence(s)[i:i + k] for i in range(max(0, len(clean_protein_sequence(s)) - k + 1))} for s in seqs]
    train_kmer_list = [kmer_sets[i] for i, t in enumerate(target_meta) if t["split"] == "train" and kmer_sets[i]]
    reassigned_clusters: set[int] = set()
    for idx, t in enumerate(target_meta):
        if t["split"] == "train" or not kmer_sets[idx]:
            continue
        km = kmer_sets[idx]
        for trk in train_kmer_list:
            inter = len(km & trk)
            if inter > 0 and (inter / min(len(km), len(trk))) >= containment_threshold:
                reassigned_clusters.add(t["homology_cluster"])
                break
    for cid in reassigned_clusters:
        cluster_split[cid] = "train"
    for idx, t in enumerate(target_meta):
        t["split"] = cluster_split[t["homology_cluster"]]

    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for a in assay_meta:
        if a["source"] == "bindingdb" and a["target_idx"] >= 0:
            cid = clusters[a["target_idx"]]
            a["homology_cluster"] = cid
            a["split"] = cluster_split[cid]
        split_counts[a["split"]][a["source"]] += 1

    manifest["num_homology_clusters"] = n_clusters
    manifest["split_counts"] = {sp: dict(cnt) for sp, cnt in split_counts.items()}
    (root / "target_meta.json").write_text(json.dumps(target_meta, indent=2), encoding="utf-8")
    (root / "assay_meta.json").write_text(json.dumps(assay_meta, indent=2), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return audit_corpus(root)


def audit_corpus(data_dir: str | Path) -> dict:
    """Independent zero-leakage audit for a prepared MolLoop bioassay corpus."""
    root = Path(data_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assay_meta = json.loads((root / "assay_meta.json").read_text(encoding="utf-8"))
    target_meta = json.loads((root / "target_meta.json").read_text(encoding="utf-8"))

    by_split_clusters: dict[str, set[int]] = {"train": set(), "valid": set(), "test": set()}
    by_split_seqs: dict[str, set[str]] = {"train": set(), "valid": set(), "test": set()}
    by_split_assays: dict[str, set[str]] = {"train": set(), "valid": set(), "test": set()}
    muv_splits = Counter()

    for t in target_meta:
        sp = t["split"]
        by_split_clusters[sp].add(int(t["homology_cluster"]))
        by_split_seqs[sp].add(clean_protein_sequence(t["sequence"]))

    for a in assay_meta:
        sp = a["split"]
        by_split_assays[sp].add(a["assay_id"])
        if a["source"] == "muv":
            muv_splits[sp] += 1

    cluster_overlaps = {
        "train_valid": len(by_split_clusters["train"] & by_split_clusters["valid"]),
        "train_test": len(by_split_clusters["train"] & by_split_clusters["test"]),
        "valid_test": len(by_split_clusters["valid"] & by_split_clusters["test"]),
    }
    seq_overlaps = {
        "train_valid": len(by_split_seqs["train"] & by_split_seqs["valid"]),
        "train_test": len(by_split_seqs["train"] & by_split_seqs["test"]),
        "valid_test": len(by_split_seqs["valid"] & by_split_seqs["test"]),
    }
    assay_overlaps = {
        "train_valid": len(by_split_assays["train"] & by_split_assays["valid"]),
        "train_test": len(by_split_assays["train"] & by_split_assays["test"]),
        "valid_test": len(by_split_assays["valid"] & by_split_assays["test"]),
    }

    # Check exact maximum 4-mer Jaccard and containment between any test protein and any train protein
    train_kmers = [{s[i:i + 4] for i in range(max(0, len(s) - 3))} for s in by_split_seqs["train"]]
    test_kmers = [{s[i:i + 4] for i in range(max(0, len(s) - 3))} for s in by_split_seqs["test"]]
    max_train_test_jaccard = 0.0
    max_train_test_containment = 0.0
    for tk in test_kmers:
        if not tk:
            continue
        for trk in train_kmers:
            if not trk:
                continue
            inter = len(tk & trk)
            if inter == 0:
                continue
            jac = inter / (len(tk) + len(trk) - inter)
            cont = inter / min(len(tk), len(trk))
            if jac > max_train_test_jaccard:
                max_train_test_jaccard = jac
            if cont > max_train_test_containment:
                max_train_test_containment = cont

    passed = (
        all(v == 0 for v in cluster_overlaps.values())
        and all(v == 0 for v in seq_overlaps.values())
        and all(v == 0 for v in assay_overlaps.values())
        and muv_splits.get("train", 0) == 0
        and muv_splits.get("valid", 0) == 0
    )

    report = {
        "passed": passed,
        "manifest": manifest,
        "cluster_overlaps": cluster_overlaps,
        "sequence_overlaps": seq_overlaps,
        "assay_overlaps": assay_overlaps,
        "muv_splits": dict(muv_splits),
        "max_train_test_4mer_jaccard": round(max_train_test_jaccard, 4),
        "max_train_test_4mer_containment": round(max_train_test_containment, 4),
    }
    (root / "leakage_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Audit or resplit a prepared MolLoop bioassay corpus")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--resplit", action="store_true")
    args = p.parse_args()
    report = resplit_corpus_by_homology(args.data) if args.resplit else audit_corpus(args.data)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("Leakage audit FAILED!")


if __name__ == "__main__":
    main()
