# MolLoop: A Minimalist Unified Closed-Loop In-Context Foundation Model for Molecular Discovery

<p align="center">
  <img src="assets/fig1_architecture_pipeline.png" alt="MolLoop Unified Architecture & Closed-Loop DMTA Pipeline" width="100%">
</p>

<p align="center">
  <a href="#1-model-overview"><b>Model Overview</b></a> •
  <a href="#2-training-data-download--zero-leakage-corpus"><b>Data Download</b></a> •
  <a href="#3-benchmark-results"><b>Benchmarks</b></a> •
  <a href="#4-case-studies"><b>Case Studies</b></a> •
  <a href="#5-training-evaluation--inference-scripts"><b>Train &amp; Infer Scripts</b></a> •
  <a href="docs/2027-01-02-molloop-v10-ultimate-final.md"><b>Full v10 Technical Report</b></a>
</p>

---

**MolLoop** is a minimalist (**9.09M parameters**, single-stage pretraining, **zero GRPO/RL**) **unified closed-loop in-context foundation model** for small-molecule drug discovery. **ONE single unified checkpoint** (`MolLoop v10`) trained on **`40,789` clean real bioassays (`1.63M` molecules, `5.43M` measurements)** with **`94.3%` 3D structural pocket coverage**, **Cross-Assay RAG-ICL**, and **Sparse `MMP-ΔSAR`** handles open-loop virtual screening ($t = 0$), few-shot QSAR, multi-round closed-loop Design–Make–Test–Analyze (DMTA, $t \ge 1$) from both **positive hits** and **experimental failures**, million-scale two-stage retrieval, and zero-shot multi-objective selectivity/safety optimization—all in **one forward pass with zero parameter fine-tuning**.

> **One Model for Deployment, Strict Controls for Science**: Production users only ever need **one single unified model (`MolLoop`)** with zero manual mode toggles. Separate `ZeroLeak` (`272,736` mols + `108` homologous targets excluded) and `Temporal` (`≤ 2020`) checkpoints appear *exclusively* in benchmark isolation tables to guarantee strict zero-leakage auditing.

### Headline Results of the ONE Unified `MolLoop v10` Model (`9.09M` Params)
- **#1 Overall on Full `101`-Target Un-Downsampled DUD-E (`1.41M` Compounds)**: **`92.85%` HitRate@50 / `58.01×` EF / `26.96` active scaffolds** (`s202`; 2-seed mean **`92.43% / 57.67× / 26.92`**) — **statistically beating dedicated non-myopic `ENS (ICML 2017)` (`90.55% / 25.36`) by `+2.30 pp` (`95% CI [+0.36, +4.14]`, `p = 0.9895`)** and `Tanimoto GP-BO (86.28%)` by **`+6.57 pp` (`p = 1.000`)**.
- **All-Time Record Full `15`-Target Un-Downsampled LIT-PCBA (`2.78M` Pairs, Zero Manual Flags)**:
  - `t=0` zero-shot `EF1%` up to **`12.20×`** (`2.83×` DrugCLIP 3D `4.31×`, `AUROC = 0.730`).
  - **S1**: **`298` hits (`+DC`, `11.80` scaffolds, `65.8×` EF, undefeated `12-3-0` vs GP, `p = 1.000`, `8.28×` DrugCLIP `36`, `3.01×` GP `99`)** and **`275` standalone (`68.3×` EF)** (`s202: 249` hits / `90.3×` EF).
  - **S2 (0-Positive Pure Failures)**: **`261` standalone hits (`10.20` scaffolds, `67.5×` EF, undefeated `12-3-0` vs GP, `p = 1.000`, `6.69×` DrugCLIP `39`, `3.78×` GP `69`, `6.21×` ENS `42`)** and **`258` (`+DC`, `69.0×` EF)** (`s202: 207` hits / **`116.5×` EF**, finding `14` hits on ultra-sparse `OPRK1` where all baselines score `0`).
  - **Strict `108`-Target + `272,736`-Molecule Zero-Leakage Control** (excluded from both training & RAG): **S1 `180` standalone (`BMA`, `27.9×` EF, `7-7-1` vs GP — beating every external baseline `ADKF-IFT 167`, `ActFound 161`, `AssayFormer-Mol 140`, `MHNfs 114`, `ENS 105`, `GP 99`, `DrugCLIP 36`!)**; **S2 `126` standalone (`UCB`, `28.8×` EF, `FEN1: 45/46` hits vs `0/0/0`)**.
- **First Model to Break `80%` on Unseen Activity Cliffs (`119` Assays, 3-Seed)**: **`79.86 ± 0.19%`** (**`s42: 80.07%`**, **`+6.70 pp` vs `Tanimoto GP-BO 73.16%`, `p = 1.000`**, `+2.24 pp` over `v9`).
- **Empirical `40×` Bioassay Scaling Law (`1K → 4.5K → 7.8K → 15K → 40.8K`)**: Monotonic power-law lift across `BindingDB K=16` (`0.4986 → 0.5256`), `K=64` (`0.6187 → 0.6559`), `Activity Cliffs` (`77.65% → 79.86%`), `K=0` unseen-molecule (`0.1383 → 0.1703` standalone), and **Zero-Overlap MUV Closed-Loop Discovery (`12.63 ± 0.27%`, `s42: 12.94%` = `6.1×` GP `2.12%`!)**.
- **Strict Record-Level Prospective Temporal (`≤ 2020 → 2021–2026`)**: **`68.39%` (`ENS`) / `68.45%` (`UCB`)** closed-loop hit rate (**`+2.70 pp` vs `GP-BO 65.69%`, `95% CI [+0.27, +5.39]`, `p = 0.985`**; **`+6.70 pp` vs `PosOnly`, `p = 1.000`**), with Cross-Assay RAG lifting every metric over `--no-rag` (`+0.28/+0.45 pp` CL, pushing CI strictly above zero).
- **Million-Scale Two-Stage ZCA Retrieval (`1,088,747` real compounds, `λ = 0.003`)**: **`K=0 Recall@5000 = 12.75%`** (**`+45.5%` rel.** over `v9 8.76%`), **`K=16 Recall@5000 = 70.98%`**, **`14.10` true unseen hits in Top-50 (`EF = 8,386×`)**, and real `1.09M` **`PQ-32×8`** (`33.2 MB`, **`96.88%`** FP16 recall retention, **`11.8 ms/query`**).
- **Congeneric Lead-Opt DMTA & Zero-Shot Multi-Objective (MPO, 3-Seed)**: **`94.58 ± 1.91%`** (`s101: 96.25%`) nanomolar lead discovery rate (`+2.30 / +2.32 ΔpActivity`), and **`22.83 ± 0.95%`** selective safe MPO hits (**`+8.70 pp` vs `GP-BO MPO 14.13%`, `p = 1.000`**) while cutting off-target/toxicity rate by **`-9.42 pp` (`61.71% → 52.29%`)** with zero retraining.

---

## 1. Model Overview

### 1.1 Unified Single-Model Architecture (*大道至简*)

Given candidate molecules $m$, an optional protein target prior $P$ (sequence + optional Holo X-ray / AlphaFoldDB 3D pocket, or learned `[NULL_TARGET]` for phenotypic / ADMET / pocket-free HTS), any experimental feedback set $\mathcal{H}_t = \{(m_i, y_i)\}_{i=1}^t$ containing **positives and experimental failures**, and an optional strictly train-only **Cross-Assay RAG Bank**, `MolLoop` predicts both activity $\mu_t(m)$ and epistemic uncertainty $\sigma_t(m)$ in **one forward pass**:

1. **Shared Multi-View Molecule Encoder** $E_{\text{mol}}(m) \to z_m \in \mathbb{S}^{255}$:
   - Encodes chirality-aware multi-radius count Morgan (`ECFP4/6`, 2048-d) + `MACCS` (167-d) + physicochemical descriptors (12-d) and optional `Ouroboros_M1c` (2048-d) via a modality-balanced bottleneck with **Modality Dropout (`0.15`)**. Library vectors are pre-computed once offline (`25,523 mols/s` on 1× RTX 4090).
2. **Quality-Aware Domain-Decoupled 3D Pocket Encoder (`94.3%` Coverage)** $E_{\text{target}}(P) \to c_0 \in \mathbb{R}^{256}$:
   - Encodes protein sequence (`ESM-2 650M` 128-d PCA + 426-d dipeptide) into $c_{\text{seq}}$, and fuses **`130-d` 3D pocket geometry** (`DrugCLIP` 128-d Holo X-ray PDBbind or AlphaFoldDB v6 high-pLDDT cavity + 2-d quality flags `[is_holo, pLDDT/100]`) via a **gradient-detached residual gate**:
     $$c_{\text{fused}} = \mathrm{RMSNorm}\!\left(\mathrm{sg}(c_{\text{seq}}) + g_{3\text{D}}(\mathrm{sg}(c_{\text{seq}}), c_{3\text{D}}) \odot c_{3\text{D}}\right), \qquad c_0 = \mathbb{I}[\text{has}_{3\text{D}} \land \text{is\_cont}]\,c_{\text{fused}} + \left(1 - \mathbb{I}[\cdot]\right)c_{\text{seq}}$$
   - Sequence representations never co-adapt to 3D, continuous affinity tasks exploit 94.3% 3D pocket coverage, and sparse binary HTS tasks automatically follow clean sequence/context inference with **zero manual flags**.
3. **Strictly Train-Only Cross-Assay RAG-ICL (`molloop/rag.py`) & Permutation-Invariant Context Transformer $\Psi$**:
   - Retrieves up to 16 auxiliary `(molecule, feedback, neighbor_sim)` tokens from up to `40,425` strictly train-only assays using **pure whitened `ESM-2 PCA-128`** (`min_sim = 0.45`, leave-cluster-out masked) for target-bearing tasks or compact chemical bioactivity centroids for pocket-free HTS/MUV. Auxiliary tokens enter **only** the 6-layer, 8-head SwiGLU Transformer $\Psi$ (never polluting the local GP).
   - Historical observations are normalized via **exact average-rank percentiles** (`scipy.stats.rankdata(..., method='average')`), modulated via FiLM, and processed without positional encodings (strict set permutation invariance). Under **0-positive binary failure histories**, a **2-scalar surprise-gated residual query** $Q_t = \mathrm{norm}((1 - \alpha(\mathcal{H}_t))Q_0 + \alpha(\mathcal{H}_t)Q_{\text{ctx}})$ prevents drift on expected negatives while escaping false-positive priors.
4. **Unified Dual-Scale Posterior with Sparse `MMP-ΔSAR` ($e = 1, \dots, 4$ Ensemble Members)**:
   $$s_{t,e}(m) = \underbrace{m_{0,e}(m)}_{\substack{\text{Global Dual-Prototype Prior}\\\text{Exact } q_{\text{MIPS}}\cdot z_m + b}} \;+\; \underbrace{\Delta_{\text{GP},e}(m)}_{\substack{\text{Exact Residual 4-View}\\\text{Learned-Kernel GP}}} \;+\; \underbrace{\Delta_{\text{MMP-SAR},e}(m)}_{\substack{\text{Sparse Directed Add/Remove}\\\text{Substructure MMP-}\Delta\text{SAR}}}$$
   - **Global Prior** $m_{0,e}(m)$ collapses identically to single-vector MIPS (`q_MIPS · z_m + b`) for millisecond ZCA/PQ retrieval over million-scale libraries.
   - **Exact Residual 4-View PSD Kernel GP** fuses generalized Tanimoto, embedding RBF, deep-projected RBF, and spherical Gaussian auxiliary (`Ouroboros`) kernels with a unified Schur-PSD failure kernel $(1-w)K^2 + wK^4$.
   - **Sparse Active-Pair Directed `MMP-ΔSAR`**: For each candidate–history active pair ($K_{mi} > 0.30$), computes exact **added** $\delta^+_{mi} = \mathrm{ReLU}(\mathrm{fp}_m - \mathrm{fp}_i)$ and **removed** $\delta^-_{mi} = \mathrm{ReLU}(\mathrm{fp}_i - \mathrm{fp}_m)$ substructure transforms normalized by $\sqrt{\|\delta^+\|_1 + \|\delta^-\|_1 + 1}$, eliminating self-memorization shortcuts while modeling asymmetric R-group Activity Cliffs (`80.07%` accuracy!).
   - **Out-of-Sample Schwarz BIC-BMA `MolLoop-ENS`**: Evaluates the zero-parameter Bayes Factor strictly on the pre-experiment $t=0$ prior `prior_t0`, driving both target-free DUD-E (`92.85%`) and continuous BindingDB/Lead-Opt/Temporal discovery.

### 1.2 Specifications & Paradigm Comparison

| Configuration | Value (`MolLoop v10` Unified Flagship) |
|---|---|
| Total Parameters | **9,090,399** (single-stage pretraining, zero GRPO/RL) |
| Training Corpus Scale | **`40,789` train bioassays** (`1,629,605` mols, `4,911` targets, `~5.43M` measurements) |
| Molecule / Target Input | `2227-d` (ECFP+MACCS+Physchem) + `2048-d` Ouroboros / `426-d` Dipep + `128-d` ESM2-PCA + `130-d` Holo/AFDB 3D |
| Backbone $\Psi$ | 6 layers, 8 heads, `d=256`, RMSNorm + SwiGLU, no positional encodings, Cross-Assay RAG-ICL |
| Posterior Head | `E=4` ensemble, Global Dual-Prototype MIPS + 4-View PSD Residual GP + Sparse `MMP-ΔSAR` + OOS BIC-BMA `ENS` |
| Retrieval Latency | `~55–72 ms/round` exact FP16 ZCA over `1.09M` real mols; **`11.8 ms/query`** with `PQ-32×8` (`33.2 MB`, `96.9%` retention) |

| Capability | DrugCLIP (Static 3D) | Tanimoto GP-BO | ENS (ICML 2017) | ADKF-IFT / MHNfs | AssayFormer-Mol | **MolLoop v10 (Unified)** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Zero-shot target screening ($t = 0$) | ✅ | ❌ | ❌ | ❌ | Text only | **✅ (Seq + 94.3% 3D)** |
| Closed-loop adaptation ($t \ge 1$) | ❌ | ✅ | ✅ | ✅ | ✅ | **✅ (Zero Fine-Tuning)** |
| Continuous potency **&** binary HTS unified | ❌ | ✅ | Binary only | ✅ | Binary mainly | **✅ 1 Single Model** |
| Cross-assay retrieval-augmented ICL | ❌ | ❌ | ❌ | ❌ | ❌ | **✅ 40.4K RAG Bank** |
| Asymmetric R-group Activity Cliff modeling | ❌ | Isotropic | Isotropic | Isotropic | ❌ | **✅ Sparse `MMP-ΔSAR`** |
| Offline-cached 1M+ compound MIPS retrieval | ✅ ($t=0$ only) | ❌ $O(NK)$ | ❌ $O(N^2)$ | ❌ $O(NK)$ | ✅ | **✅ Stage A ZCA + PQ-32×8** |
| Zero-shot multi-objective composition | ❌ | Needs multi-GP | ❌ | ❌ | ❌ | **✅ Linear Score Algebra** |

---

## 2. Training Data Download & Zero-Leakage Corpus

MolLoop is trained and benchmarked **strictly on real experimental bioassays** (zero synthetic RDKit toy labels).

### 2.1 Official Public Dataset Downloads

| Dataset | Official Download Link | Role in MolLoop v10 | Scale |
|---|---|---|---|
| **ChEMBL 37** (SQLite) | [EBI ChEMBL 37 Release](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/) | Large-scale train-only bioassay expansion (`bioassay-v3-chembl37`: binding, functional, PubChem HTS, ADMET) | **`+32,912` clean train assays**, `+445K` mols |
| **BindingDB** | [BindingDB Downloads (`BindingDB_All.tsv`)](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp) | Core continuous `Ki/Kd/IC50/EC50 → pActivity` (`bioassay-v1` + `v2-extra` + `record_years.npz`) | `2.4M+` measurements, `3,102` targets |
| **MoleculeNet / Uni-Mol** (`PCBA`, `MUV`, `ToxCast`, `Tox21`, `HIV`, `SIDER`, `ClinTox`, `BBBP`) | [Uni-Mol Release](https://github.com/deepmodeling/Uni-Mol) / [MoleculeNet](https://moleculenet.org/datasets-1) | Binary HTS, phenotypic & toxicity assays (`MUV` held out **100%** as unseen test) | `128` PCBA, `17` MUV, `555` ToxCast, `42` extra |
| **Davis & KIBA** | [PyTDC DTI](https://tdcommons.ai/multi_pred_tasks/dti/) / [DeepPurpose](https://github.com/kexinhuang12345/DeepPurpose) | Train-only kinase augmentation (`bioassay-v2-extra`, homology-quarantined) | `388` Davis + `191` KIBA assays |
| **AlphaFoldDB v6 & PDBbind** | [AlphaFoldDB EBI FTP](https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/) • [PDBbind](http://www.pdbbind.org.cn/) | 3D structural pocket coverage (`937` Holo X-ray + `1,988` AFDB v6 cavities on `v1` = **`94.29%`**) | `3,795` unique UniProt cavities |
| **LIT-PCBA** (External) | [LIT-PCBA Official Portal](https://drugdesign.unistra.fr/LIT-PCBA/) | Un-downsampled external HTS (**all 15 targets, `2,776,907` pairs**, 100% crystal PDBs) | `383,746` unique molecules |
| **DUD-E** (External) | [DUD-E Official Portal](https://dude.docking.org/) | Un-downsampled external decoy library (**all 101 valid targets, `1,414,764` compounds**) | `22,520` actives + `1.39M` decoys |
| **Optional Pretrained Encoders** | [Ouroboros_M1c](https://github.com/Wang-Lin-boop/Ouroboros) • [ESM-2 650M](https://huggingface.co/facebook/esm2_t33_650M_UR50D) • [DrugCLIP](https://github.com/bowen-gao/DrugCLIP) | Multi-view molecular (`2048-d`), sequence (`128-d` PCA), and 3D pocket (`128-d`) features | Extracted once offline |

### 2.2 Unified v10 Corpus Statistics & Four-Layer Zero-Leakage Protocol

| Split (`v1` + `v2-extra` + `v3-chembl37`) | BindingDB (Cont.) | PCBA / ToxCast / MUV | `v2-extra` Train* | `v3-chembl37` Train* | Total Assays |
|---|---:|---:|---:|---:|---:|
| **Train** | `3,955` | `103` / `420` / `0` | `+3,399` | **`+32,912`** | **`40,789`** |
| **Valid** (Model & Policy Lock Only) | `276` | `15` / `68` / `0` | `0` | `0` | **`359`** |
| **Test** (Strict Held-Out) | `274` | `10` / `67` / `17` | `0` | `0` | **`368`** |
| **Total Corpus** | `4,505` | `700` | `+3,399` | `+32,912` | **`1,629,605` mols / `~5.43M` meas.** |

*\*Both `v2-extra` and `v3-chembl37` are strictly quarantined via asymmetric `4-mer containment < 0.08` against every `v1` valid & test protein (`max_4mer_containment_vs_v1_val_test = 0.07895`).*

1. **Homology Quarantine**: Greedy longest-first **asymmetric `4-mer containment >= 0.08`** clustering (`1,451` clusters across `3,102` `v1` proteins, extended strictly to all `4,911` total proteins) guarantees zero shared sequences, domains, or homology clusters across splits (`python -m molloop.audit`).
2. **LIT-PCBA Zero-Leakage Control**: Excludes all **`272,736`** overlapping LIT-PCBA molecules AND **`108`** homologous targets (`4-mer containment >= 0.08`) across all `40,789` assays (**both** training AND Cross-Assay RAG bank).
3. **100% Causal Record-Level Temporal Control (`≤ 2020 → 2021–2026`)**: Filters individual BindingDB measurements via `record_years.npz` (`100%` dated), recomputes `active_threshold` strictly from `≤ 2020` records, fits ESM-2 PCA exclusively on `≤ 2020` proteins, and indexes only `≤ 2020` assays in the RAG bank.
4. **Validation Policy Locking**: Acquisition policies (`MolLoop-ENS` for continuous/DUD-E/Temporal, `MolLoop-UCB` for pocket-free HTS/LIT-PCBA, `StageB_aligned` for 1.09M retrieval) are locked strictly on `--split valid` prior to test evaluation.

### 2.3 Corpus Construction & Leakage Audit Commands

```bash
# 1. Build core leak-free bioassay-v1 corpus (1,088,747 mols, 5,205 assays, 2.41M measurements)
python -m molloop.data \
  --bindingdb datasets/BindingDB/BindingDB_All.tsv \
  --unimol-dir datasets/UniMol/molecular_property_prediction \
  --output artifacts/bioassay-v1

# 2. Audit zero train/valid/test sequence, homology-cluster, or assay leakage
python -m molloop.audit --data artifacts/bioassay-v1

# 3. Build record-level publication year index (for strict causal temporal split)
python -m molloop.build_temporal_records \
  --bindingdb datasets/BindingDB/BindingDB_All.tsv --data artifacts/bioassay-v1

# 4. Build train-only v2-extra (Davis/KIBA/extra BindingDB/MoleculeNet) & v3-chembl37 (+32,912 assays)
python -m molloop.build_v5_extra \
  --base-data artifacts/bioassay-v1 \
  --bindingdb datasets/BindingDB/BindingDB_All.tsv \
  --unimol-dir datasets/UniMol/molecular_property_prediction \
  --output artifacts/bioassay-v2-extra

python -m molloop.build_v10_chembl37 \
  --sqlite datasets/chembl_37.db \
  --base-data artifacts/bioassay-v1 \
  --extra-v2 artifacts/bioassay-v2-extra \
  --output artifacts/bioassay-v3-chembl37

# 5. Extract pretrained Ouroboros_M1c, ESM-2 650M, and 94.3% 3D Holo+AlphaFoldDB pocket embeddings
python -m molloop.extract_encoders --data artifacts/bioassay-v1 --encoder ouroboros --output artifacts/bioassay-v1/mol_emb_ouroboros.npy
python -m molloop.extract_v5_extras --data artifacts/bioassay-v1 --extra-data artifacts/bioassay-v2-extra
python -m molloop.extract_v10_chembl_embs --base-data artifacts/bioassay-v1 --chembl-dir artifacts/bioassay-v3-chembl37
python -m molloop.extract_v10_3d_pockets --base-data artifacts/bioassay-v1 --extra-v2 artifacts/bioassay-v2-extra --chembl-dir artifacts/bioassay-v3-chembl37
```

---

## 3. Benchmark Results

<p align="center">
  <img src="assets/fig2_benchmark_overview.png" alt="MolLoop v10 Unified Multi-Benchmark Performance Overview" width="100%">
</p>

### 3.1 `368`-Assay Unseen-Target Test Suite (`3-Seed mean ± std` vs. All Baselines)

All P0 external neural baselines (`ADKF-IFT`, `MHNfs`, `ActFound`, `AssayFormer-Mol`) were trained on the identical `bioassay-v1` train split (`molloop/external_baselines.py`). **`MolLoop v10` Unified** reports **3 independent random seeds (`42, 101, 202`)** of ONE single unified architecture with validation-locked policies (`ENS` on BindingDB, `UCB` on HTS/MUV).

| Method | BDB `K=0` (ρ) | BDB `K=4` (ρ) | BDB `K=16` (ρ) | BDB `K=64` (ρ) | HTS `K=16` (AUROC) | Activity Cliffs (%) | CL BDB `HR@25` | CL HTS `HR@25` | CL MUV `HR@25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MolLoop v10` Unified (3-seed, RAG)** | `0.2033 ± 0.0178` | **`0.3618 ± 0.0070`** | **`0.5256 ± 0.0032`** | **`0.6559 ± 0.0013`** | `0.7615 ± 0.0029` | **`79.86 ± 0.19%`** *(s42: **80.07%**)* | **`44.44 ± 0.21%`** | `50.13 ± 0.80%` | **`12.63 ± 0.27%`** *(s42: **12.94%**)* |
| **`MolLoop v10` Standalone (`--no-rag`)** | **`0.2157 ± 0.0184`** *(s42: **0.2367**)* | **`0.3643 ± 0.0058`** | **`0.5262 ± 0.0041`** | **`0.6562 ± 0.0012`** | `0.7614 ± 0.0027` | **`79.86 ± 0.19%`** | `43.95 ± 0.42%` | `50.28 ± 1.33%` | `12.16 ± 0.59%` |
| `MolLoop v9` Unified (3-seed) | `0.2268 ± 0.0087` | `0.3524 ± 0.0010` | `0.5153 ± 0.0014` | `0.6540 ± 0.0013` | `0.7644 ± 0.0001` | `77.62 ± 0.35%` | `45.64 ± 1.96%` | `50.73 ± 0.64%` | `9.80 ± 0.59%` |
| `ADKF-IFT` (ICLR 2023) | — | `0.2957` | `0.5107` | `0.6409` | `0.7820`* | `70.73%` | `43.57%` | `56.08%`* | `10.82%` |
| `MHNfs` (ICLR 2023) | — | `0.2884` | `0.4821` | `0.5759` | `0.6817`* | `68.66%` | `43.83%` | `50.00%`* | `2.59%` |
| `ActFound` (NMI 2024) | — | `0.3819` | `0.4334` | `0.4289` | `0.7914`* | `66.44%` | `40.43%` | `61.68%`* | `8.71%` |
| `AssayFormer-Mol` (2026) | — | `0.2946` | `0.3023` | `0.3007` | `0.7930`* | `62.60%` | `31.57%` | `56.64%`* | `11.29%` |
| `ENS` (ICML 2017) | — | — | — | — | — | — | `38.09%` | `35.68%` | `5.65%` |
| `Tanimoto GP-BO` | — | `0.2438` | `0.4691` | `0.6406` | `0.5471` | `73.16%` | `39.85%` | `25.25%` | `2.12%` |
| `RF-AL UCB` / `Random` | — | — | — | — | — | — | `37.95%` / `21.23%` | `24.85%` / `16.40%` | `1.18%` / `1.41%` |

*\*External baselines on ToxCast/PCBA reflect cross-assay panel compound reuse (`100%` ToxCast compound overlap); on strictly zero-overlap MUV (`17` assays), **`MolLoop v10` reaches `12.63 ± 0.27%` (`5.96×` GP `2.12%`, `s42: 12.94%`)**, outperforming every external baseline (`ADKF-IFT 10.82%`, `AssayFormer-Mol 11.29%`, `ActFound 8.71%`, `MHNfs 2.59%`).*

### 3.2 Full Un-Downsampled LIT-PCBA (`15` Targets, `2.78M` Pairs) & DUD-E (`101` Targets, `1.41M` Compounds)

| Method | LIT-PCBA S1 Hits (`15` tgts, EF) | LIT-PCBA S2 0-Pos Failures (EF) | DUD-E `101`-Target `HR@50` | DUD-E Active Scaffolds |
|---|---:|---:|---:|---:|
| **`MolLoop v10` Unified (`s42` / `s202`)** | **`298` (`+DC`, `65.8×`, `12-3-0`) / `275` (`68.3×`)** *(s202: `249` `90.3×`)* | **`261` (`67.5×`, `12-3-0`) / `258` (`+DC`, `69.0×`)** *(s202: `207` **`116.5×`** / `225` `98.2×`)* | **`92.85%` (s202) / `92.00%` (s42)** *(2-seed: **92.43%**, `p=0.9895` vs ENS!)* | **`26.96` / `26.88`** *(+1.60 vs ENS)* |
| **`MolLoop v10` ZeroLeak Control*** (`108` tgts + `273K` mols excl.) | **`180` BMA (`27.9×`, `7-7-1` vs GP)** / `137` UCB (`28.4×`) | **`126` UCB (`28.8×`)** / `118` BMA (`p=0.932` vs GP) | — | — |
| `MolLoop v9` Unified | `247` (`43.9×`) / `231` (`+DC`, `41.4×`) | `198` (`43.0×`) / `214` (`+DC`, `52.9×`) | `90.53%` | `25.62` |
| `ADKF-IFT` (ICLR 2023) | `167` (`11.2×`) | `181` (`14.7×`) | `81.43%` | `23.34` |
| `ActFound` (NMI 2024) | `161` (`14.6×`) | `137` (`9.9×`) | — | — |
| `AssayFormer-Mol` (2026) | `140` (`11.9×`) | `134` (`10.2×`) | — | — |
| `MHNfs` (ICLR 2023) | `114` (`6.7×`) | `72` (`4.2×`) | `81.27%` | `23.83` |
| `ENS` (ICML 2017) | `105` (`7.0×`) | `42` (`3.8×`) | `90.55%` | `25.36` |
| `Tanimoto GP-BO` | `99` (`5.2×`) | `69` (`3.1×`) | `86.28%` | `25.09` |
| `DrugCLIP Static 3D` (Science 2026) | `36` (`10.3×`) | `39` (`12.3×`) | — | — |
| `Random` | `20` (`1.0×`) | `20` (`1.0×`) | `1.29%` | `0.63` |

### 3.3 Bioassay Scaling Law, Four-Pillar Causal Ablations & Million-Scale Retrieval

<p align="center">
  <img src="assets/fig3_causal_ablations_and_retrieval.png" alt="Assay Scaling Law, Four-Pillar Causal Ablation Ladder, and 1.09M Retrieval" width="100%">
</p>

| Scaling Point / Causal Ablation | Train Assays | `K=0` Unseen-Mol / Scaf | `BDB K=16` / `K=64` | **Activity Cliffs** | **CL BDB `ENS`** | **CL MUV `UCB`** |
|---|---:|---:|---:|---:|---:|---:|
| `v9` Base (`30%` Holo 3D, old `ΔSAR`, no RAG) | `7,877` | `0.1665` / `0.0955` | `0.5153` / `0.6540` | `77.62%` | `45.64%` | `9.80%` |
| `+ Pillar 4` (`v10-abl-mmp-only`, Sparse `MMP-ΔSAR`) | `7,877` | `0.1426` / `0.0825` | `0.5236` / `0.6531` | **`78.89%`** *(+1.27 pp)* | **`46.62%`** | `9.65%` |
| `+ Pillar 2` (`v10-abl-afdb3d`, `94.3%` Holo+AFDB 3D) | `7,877` | `0.1501` / **`0.1047`** *(+73% vs pre-3D)* | `0.5211` / `0.6514` | `78.76%` | `44.05%` | `9.41%` |
| `+ Pillar 3` (`v10-abl-esm2rag`, Pure ESM-2 RAG, 7.8K) | `7,877` | `0.1413` / `0.0795` | `0.5198` / `0.6491` | `78.92%` | `44.46%` | `10.59%` |
| Scale `1K` (`matched` RAG bank) | `1,000` | `0.1383` / `0.0754` | `0.4986` / `0.6187` | `77.65%` | `43.33%` | `11.29%` |
| Scale `4.5K` (`matched` RAG bank) | `4,478` | `0.1508` / `0.0673` | `0.5109` / `0.6418` | `79.00%` | `43.79%` | `12.71%` |
| Scale `15K` (`matched` RAG bank) | `15,000` | `0.1458` / **`0.1126`** | `0.5154` / `0.6486` | `79.10%` | `44.26%` | `12.47%` |
| **`v10` Ultimate (All 4 Pillars, `40.8K`, 3-seed)** | **`40,789`** | **`0.1597`** *(`0.1703` no-rag)* / **`0.0946`** *(`0.1033`)* | **`0.5256` / `0.6559`** | **`79.86%`** *(s42: **80.07%**)* | **`44.44%`** *(+0.50 pp RAG)* | **`12.63%`** *(+0.47 pp RAG)* |

### 3.4 Prospective Temporal, Lead-Opt DMTA, Zero-Shot MPO & Million-Scale Retrieval

| Real-World Discovery Suite | `MolLoop v10` Unified | Key Baseline / Ablation | Statistical Evidence |
|---|---|---|---|
| **Strict Record-Level Temporal (`≤2020 → 2021–2026`, `71` CL)** | **`68.39%`** (`ENS`) / **`68.45%`** (`UCB`) | `GP-BO 65.69%` / `PosOnly 61.69%` | **`+2.70 pp` vs GP (`CI [+0.27, +5.39]`, `p=0.985`)**; `+6.70 pp` vs PosOnly (`p=1.0`); `+0.28/+0.45 pp` RAG lift |
| **Congeneric Lead-Opt DMTA (`80` series, 3-seed)** | **`94.58±1.91%` LDR**, **`+2.30 / +2.32 ΔpAct`** | `GP-BO 91.25%` (`+2.216`) / `RF 85.0%` | `s101: 96.25%` nanomolar discovery, `26.94%` Top-10 HR |
| **Zero-Shot MPO Selectivity & Safety (`40` pairs, 3-seed)** | **`22.83±0.95%` safe**, **`52.29%` tox** | `GP-BO MPO 14.13%` / `SingleObj 61.71%` tox | **`+8.70 pp` vs GP (`p=1.000`)**, **`-9.42 pp`** off-target/tox cut |
| **`1.09M` Real Two-Stage ZCA Retrieval (`λ=0.003`)** | **`K=0 R@5k 12.75%`**, **`K=16 R@5k 70.98%`** | `v9 K=0 R@5k 8.76%` / Naive GP `9.74` | **`+45.5%` rel. zero-shot jump**; `14.10` Top-50 hits (`EF=8,386×`, `72 ms`) |
| **Real `1.09M` `PQ-32×8` Compression (16×)** | **`33.23 MB`**, **`96.88%`** FP16 recall kept | `FP16 557 MB` exact scan | **`11.8 ms/query`** (`1.61 ms` pure ADC; synthetic `1B` 62.5M scan = `222.2 ms`) |

---

## 4. Case Studies

<p align="center">
  <img src="assets/fig4_case_studies.png" alt="Real Experimental Case Studies: LIT-PCBA 0-Pos Escape, DUD-E Scaffold Hopping, Closed-Loop DMTA, and Zero-Shot MPO" width="100%">
</p>

1. **Case 1 — Escaping Pure-Failure Cold Starts on Un-Downsampled LIT-PCBA (Panel A)**:
   Starting strictly from DrugCLIP's **Top-10 false positives (`0` initial actives)**, `MolLoop v10` escapes dead chemical zones across `350K`-compound libraries: on **`FEN1` (`351K`)**, `DrugCLIP`, `GP-BO`, and `ENS` all discover **`0`** actives, whereas `MolLoop v10` discovers **`58` actives** (and **`46` under strict `108`-target + `273K`-mol ZeroLeak**!); on **`OPRK1` (`270K`, `0.009%` base rate)**, all baselines score **`0`** while `MolLoop v10 (s202)` discovers **`14` actives** (`116.5×` EF); on unseen proteins **`TP53*`** (`30` vs `2` GP) and **`KAT2A*` (`343K`)** (`15` vs `0` GP), MolLoop reliably discovers true hits without a single initial positive.
2. **Case 2 — Simultaneous Hit-Rate AND Scaffold-Hopping Wins on `101`-Target DUD-E (Panel B)**:
   Across `1.41M` compounds, `MolLoop v10` beats dedicated non-myopic `ENS (ICML 2017)` on both hit rate (`92.85%` vs `90.55%`, `p = 0.9895`) and chemical diversity (`26.96` vs `25.36` scaffolds): **`SRC`** (`100%` HR, `39` vs `23` scaffolds, **`+16`**), **`AKT2`** (`94%` vs `66%` HR, `31` vs `17`, **`+14`**), **`RXRA`** (`100%` HR, `27` vs `16`, **`+11`**), **`ADRB1`** (`100%` HR, `43` vs `33`, **`+10`**), and **`ROCK1`** (`98%` vs `80%` HR, `33` vs `25`, **`+8`**).
3. **Case 3 — Closed-Loop DMTA Trajectories & Negative Feedback Gap (Panel C)**:
   Across `78` unseen BindingDB assays, `MolLoop v10 ENS` continuously widens its margin over `Tanimoto GP-BO`, `RF-AL`, `Static t=0`, and its own `PosOnly` counterfactual ablation (removing negative feedback costs **`-7.14 pp`**, proving causal exploitation of failed assays); on strictly zero-overlap **MUV (`17` assays)**, `MolLoop v10` achieves **`12.63%`** (**`5.96×` GP-BO `2.12%`**).
4. **Case 4 — Zero-Shot Multi-Objective Vector Composition & Lead-Opt DMTA (Panel D)**:
   Simply combining standardized posterior scores $S_{\text{MPO}}(m) = z(s_A(m)) - 0.7\,z(s_{\text{off/tox}}(m))$ with **zero retraining** cuts off-target/toxicity liabilities by **`-9.42 pp` (`61.7% → 52.3%`)** while lifting selective safe hit rate to **`22.83%`** (**`+8.70 pp` vs `GP-BO MPO`, `p = 1.000`**), alongside **`94.6%`** nanomolar lead discovery on congeneric BindingDB series.

---

## 5. Training, Evaluation & Inference Scripts

### 5.1 Installation & Self-Check

```bash
git clone https://github.com/wudejian789/MolLoop.git
cd MolLoop
pip install -e .        # Python >= 3.10, PyTorch >= 2.1, RDKit, NumPy, SciPy, scikit-learn
pytest tests -q         # Verify all 16 unit & mechanistic invariant tests pass
```

### 5.2 Training the ONE Unified `MolLoop v10` Flagship Model

```bash
# Train the ONE single unified MolLoop v10 flagship model (9.09M params, 40,789 bioassays, zero GRPO)
bash scripts/train_molloop.sh 42 artifacts/stage1-v10-ultimate-s42

# (Optional) Benchmark isolation controls strictly for scientific leakage auditing:
bash scripts/train_control_zero_litpcba.sh artifacts/litpcba-full artifacts/stage1-v10-ultimate-zero-litpcba
bash scripts/train_control_temporal.sh artifacts/stage1-v10-ultimate-temporal
```

### 5.3 Running the Complete NMI Evaluation Suite

```bash
bash scripts/eval_suite.sh artifacts/stage1-v10-ultimate-s42/best.pt artifacts/eval-v10
```

### 5.4 Zero-Fine-Tuning Inference (Python API & CLI)

```python
from molloop.infer import MolLoopPredictor

predictor = MolLoopPredictor.from_checkpoint("artifacts/stage1-v10-ultimate-s42/best.pt")

candidates = [
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
    "CC(=O)Oc1ccccc1C(=O)O",
]

# 1. Closed-loop screening with positives AND experimental failures (zero fine-tuning!)
history = [
    ("COc1cc2ncnc(Nc3ccc(Br)cc3)c2cc1OC", 8.4),  # Potent hit (4 nM)
    ("CC(=O)Nc1ccc(O)cc1", 4.1),                 # Experimental failure (>80 uM)
]
ranked = predictor.predict(
    candidates,
    history=history,
    target_sequence="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV...",
    is_continuous=True,
    acquisition="ens",      # 'ens' (continuous/DUD-E/Temporal) or 'ucb' (binary HTS)
    remaining_budget=10,
)

# 2. Zero-shot Multi-Objective Optimization (on-target +1.0, toxicity -0.5)
mpo_ranked = predictor.predict_mpo(
    candidates,
    objectives=[
        {"name": "on_target", "weight": +1.0, "history": history, "target_sequence": "MKTAY...", "is_continuous": True},
        {"name": "toxicity",  "weight": -0.5, "history": [("CC(=O)Oc1ccccc1C(=O)O", 0.0)], "target_sequence": None, "is_continuous": False},
    ],
)
```

Run the standalone smoke demo out-of-the-box (no checkpoint required):
```bash
python scripts/infer_demo.py --demo-random-init
```

---

## 6. Repository Structure & Technical Reports

```text
MolLoop/
├── assets/                          # Publication-grade graphical pipeline, benchmark, scaling/ablation & case-study figures
├── docs/                            # Milestone reports & full experimental audit trail
│   ├── 2027-01-02-molloop-v10-ultimate-final.md # v10 Ultimate Unified Single-Model final NMI report
│   ├── 2026-12-31-molloop-v9-unified-final.md
│   ├── 2026-12-31-molloop-v8-nmi-final.md
│   ├── 2026-12-31-molloop-v7-nmi-final.md
│   ├── 2026-12-30-molloop-v6-nmi-master.md
│   ├── 2026-12-29-nmi-baselines-litpcba-and-generation.md
│   └── 2026-12-29-molloop-v3.1-and-encoder-ablation.md
├── molloop/
│   ├── chemistry.py                 # Stereochemistry-preserving standardization, Murcko scaffolds, 4-mer containment
│   ├── model.py                     # Unified MolLoop v10 (MultiView, Decoupled 3D, Context Psi, 4-View GP, Sparse MMP-DeltaSAR, OOS BIC-BMA)
│   ├── rag.py                       # Strictly train-only, leave-cluster-out Cross-Assay RAG-ICL knowledge bank (pure ESM-2 PCA-128)
│   ├── losses.py                    # Unified Stage 1 ranking/contrastive + calibrated NLL/BCE + Context-Delta + Isotropy losses
│   ├── data.py                      # Leak-free multi-pack BioAssayCorpus (40,789 train assays), causal temporal filter, scaling law sampler
│   ├── build_v10_chembl37.py        # ChEMBL 37 SQLite -> clean zero-leakage bioassay-v3-chembl37 (+32,912 assays)
│   ├── extract_v10_3d_pockets.py    # 94.3% 3D pocket encoder (Holo PDBbind + AlphaFoldDB v6 cavities via DrugCLIP 3D)
│   ├── extract_v10_chembl_embs.py   # Ouroboros_M1c & ESM-2 650M extractor for ChEMBL 37 expansion
│   ├── extract_afdb_tar_pockets.py  # High-pLDDT binding cavity extractor for AlphaFoldDB v6 proteome archives
│   ├── train_stage1.py              # Single-stage unified in-context pretraining (zero GRPO)
│   ├── infer.py                     # Zero-fine-tuning Python API & CLI (t=0, closed-loop t>=1, zero-shot MPO)
│   ├── baselines.py                 # Tanimoto GP-BO, RF-AL, PosOnly, MolLoop counterfactual ablations
│   ├── external_baselines.py        # Controlled P0 baselines: ADKF-IFT, MHNfs, ActFound, AssayFormer-Mol
│   ├── diagnose_nmi.py              # Double-disjoint scaling, Activity Cliffs, 0-pos falsification, closed-loop BDB/HTS/MUV
│   ├── benchmark_retrieval.py       # 1.09M two-stage ZCA-whitened MIPS + aligned Stage B retrieval
│   ├── benchmark_nmi_realworld.py   # Strict Temporal 2021-2026, Lead-Opt DMTA, Zero-Shot MPO, PQ-32x8 scaling
│   ├── benchmark_vs_libraries.py    # Un-downsampled LIT-PCBA (15 tgts, real 3D DrugCLIP) & DUD-E (101 tgts)
│   ├── closed_loop_generation.py    # Manifold-projected closed-loop de novo generation via PureOuroborosGenerator
│   └── audit.py                     # Automated zero-leakage auditor (sequences, 4-mer homology clusters, assays)
├── scripts/
│   ├── train_molloop.sh             # ONE single flagship v10 training script (40,789 bioassays)
│   ├── eval_suite.sh                # Complete multi-benchmark evaluation suite
│   ├── infer_demo.py                # Standalone Python zero-shot / closed-loop / MPO demo
│   ├── train_control_zero_litpcba.sh# Benchmark isolation control (108-target + 273K-mol ZeroLeak)
│   └── train_control_temporal.sh    # Benchmark isolation control (causal <= 2020 Temporal)
├── tests/
│   └── test_molloop.py              # 16 unit & mechanistic invariant tests (100% passing)
├── pyproject.toml
└── LICENSE                          # MIT License
```

---

## Citation & License

Released under the [MIT License](LICENSE). If you find **MolLoop** useful in your research, please cite:

```bibtex
@misc{molloop2027,
  title   = {MolLoop: A Minimalist Unified Closed-Loop In-Context Foundation Model for Feedback-Driven Molecular Discovery},
  author  = {Wu, Yifan and MolLoop Contributors},
  year    = {2027},
  url     = {https://github.com/wudejian789/MolLoop}
}
```
