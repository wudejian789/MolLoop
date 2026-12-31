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
  <a href="docs/2026-12-31-molloop-v9-unified-final.md"><b>Full Technical Report</b></a>
</p>

---

**MolLoop** is a minimalist (**8.74M parameters**, single-stage pretraining, **zero GRPO/RL**) **unified closed-loop in-context foundation model** for small-molecule drug discovery. **ONE single unified checkpoint** (`MolLoop`) handles open-loop structure/sequence-based virtual screening ($t = 0$), few-shot QSAR, multi-round closed-loop Design–Make–Test–Analyze (DMTA, $t \ge 1$) from both **positive hits** and **experimental failures**, million-scale two-stage retrieval, and zero-shot multi-objective selectivity/safety optimization—all in **one forward pass with zero parameter fine-tuning**.

> **One Model for Deployment, Strict Controls for Science**: Production users only ever need **one single unified model (`MolLoop`)** trained on all clean experimental data (with automatic domain-decoupled 3D crystal pocket gating and zero manual mode toggles). Separate `ZeroLeak` and `Temporal` checkpoints appear *exclusively* in benchmark isolation tables to satisfy zero-overlap / prospective time-split auditing.

### Headline Results of the ONE Unified `MolLoop` Model (`8.74M` Params)
- **All-Time Record Validation Composite**: **`0.5996`** (`cont_rho = 0.5083`, `bin_auroc = 0.7908`, `cl_hit_rate = 53.00%`) — single-stage supervised pretraining, zero RL, **`2.24×` continuous CPU speedup (`15.56 ms`)**.
- **#1 Overall on Full `101`-Target Un-Downsampled DUD-E (`1.41M` Compounds)**: **`90.53%` HitRate@50 / `56.50×` EF / `25.62` active scaffolds** — simultaneously **beating dedicated non-myopic `ENS (ICML 2017)` (`90.36% / 56.34× / 25.08`) on HitRate, EF, AND scaffold diversity**, and beating `Tanimoto GP-BO (84.65%)` by **`+5.88 pp` (`p = 1.0000`)**.
- **Full `15`-Target Un-Downsampled LIT-PCBA (`2.78M` Pairs, Zero Manual Flags)**:
  - All-time high **`t=0` AUROC `0.7656`** (`EF1% = 10.54×`, `2.45×` DrugCLIP `4.31×`).
  - **S1**: **`247` standalone hits** (`12/15` targets, `11.13` scaffolds, **`11-3-1` vs GP, `p = 1.0000`**, `2.49×` GP, `2.35×` ENS, **`6.86×` DrugCLIP**).
  - **S2 (0-Positive Pure Failures)**: **`214` hits (`+DC`) / `198` standalone** (**undefeated `11-4-0` vs GP, `p = 1.0000`**, **`3.10×` GP**, **`5.10×` ENS**, **`5.49×` DrugCLIP**).
  - **Strict `107`-Target + `182K`-Molecule Zero-Leakage Control**: `t=0` AUROC `0.6597`, S1 `156–157` (`12/15`), S2 **`131`** (`12/15`, `10-4-1` vs GP, `p = 0.962`, `1.90×` GP, `3.12×` ENS, `3.36×` DrugCLIP).
- **All-Time Record Congeneric Lead-Opt DMTA (`80` real BindingDB series, 3-seed)**: **`MolLoop-ENS = +2.3395 ± 0.0005 ΔpActivity`** (**`p = 0.989`** vs `GP-BO +2.2161`), **`MolLoop-UCB = +2.3351 ± 0.0102`** with **`94.58% ± 1.44%` (`s42: 96.25%`) nanomolar lead discovery rate**.
- **All-Time Record Zero-Shot Multi-Objective Selectivity & Safety (`40` pairs, 3-seed)**: **`23.13% ± 0.63%`** selective safe hits (beating both `SingleObj 22.46%` and `GP-BO MPO 14.13%`, **`p = 1.000`**) while cutting off-target/toxicity liabilities by **`-9.05 pp` (`62.17% → 53.12%`)** with zero retraining.
- **100% Causal Record-Level Prospective Temporal (`Train/Valid/Thresholds/ESM2-PCA ≤ 2020 → Test 2021–2026`)**: **`70.82%` closed-loop hit rate** (`+5.07 pp` vs `GP-BO 65.75%`, cluster `p = 0.995`; `+9.41 pp` vs `PosOnly`, `p = 1.000`).
- **Million-Scale Two-Stage Retrieval (`1,088,747` real compounds, ZCA `λ = 0.003`)**: **`14.56` true unseen-target hits in Top-50** (**`EF = 8,482×`** in `~76 ms`, `R@5k = 69.20%`), plus real `1.09M` **`PQ-32×8`** compression (`33.2 MB`, **`95.31%`** FP16 recall retention, `18.17 ms/query`).

---

## 1. Model Overview

### 1.1 Unified Single-Model Architecture (*大道至简*)

Given candidate molecules $m$, an optional protein target prior $P$ (sequence + optional 3D crystal pocket, or learned `[NULL_TARGET]` for phenotypic / ADMET / pocket-free HTS), and any experimental feedback set $\mathcal{H}_t = \{(m_i, y_i)\}_{i=1}^t$ containing **positives and experimental failures**, `MolLoop` predicts both activity $\mu_t(m)$ and epistemic uncertainty $\sigma_t(m)$ in **one forward pass**:

1. **Shared Multi-View Molecule Encoder** $E_{\text{mol}}(m) \to z_m \in \mathbb{S}^{255}$:
   - Encodes chirality-aware multi-radius count Morgan (`ECFP4/6`, 2048-d) + `MACCS` (167-d) + physicochemical descriptors (12-d) and optional `Ouroboros_M1c` (2048-d) via a modality-balanced bottleneck with **Modality Dropout (`0.15`)**. Library vectors are pre-computed once offline.
2. **Zero-Interference Domain-Decoupled 3D Pocket Encoder** $E_{\text{target}}(P) \to c_0 \in \mathbb{R}^{256}$:
   - Encodes protein sequence (`ESM-2 650M` 128-d PCA + 426-d dipeptide) into $c_{\text{seq}}$, and injects 3D crystal pocket geometry (`DrugCLIP` 128-d) via a **gradient-detached residual gate**:
     $$c_{\text{fused}} = \mathrm{RMSNorm}\!\left(\mathrm{sg}(c_{\text{seq}}) + g_{3\text{D}}(\mathrm{sg}(c_{\text{seq}}), c_{3\text{D}}) \odot c_{3\text{D}}\right), \qquad c_0 = \mathbb{I}[\text{has}_{3\text{D}} \land \text{is\_cont}]\,c_{\text{fused}} + \left(1 - \mathbb{I}[\cdot]\right)c_{\text{seq}}$$
   - **Why this unifies everything into 1 model**: Sequence features never lazily co-adapt to 3D, continuous holo-structure assays retain full 3D crystal-pocket transfer (`+17.1%` across all 3 seeds on 98 real-3D BindingDB targets), and noisy binary HTS assays (e.g., LIT-PCBA) automatically follow the exact clean sequence identity with **zero manual flags**.
3. **Exact Tied-Value Permutation-Invariant FiLM Feedback Encoder & Context Transformer $\Psi$**:
   - Normalizes continuous (`pActivity`) or binary (`{0, 1}`) observations via **exact average-rank percentiles** (`scipy.stats.rankdata(..., method='average')`), modulates historical embeddings via FiLM, and processes `[c_0, mode_tok, proto_slots, x_1, ..., x_t]` through a 6-layer, 8-head pre-norm SwiGLU Transformer **without positional embeddings** (strict set permutation invariance).
   - Under **0-positive binary failure histories**, a **2-scalar surprise-gated residual query** $Q_t = \mathrm{norm}((1 - \alpha(\mathcal{H}_t))Q_0 + \alpha(\mathcal{H}_t)Q_{\text{ctx}})$ prevents drift on expected negatives while escaping confidently wrong priors when high-prior false positives accumulate.
4. **Unified Dual-Scale Posterior ($e = 1, \dots, 4$ Ensemble Members)**:
   $$s_{t,e}(m) = \underbrace{m_{0,e}(m)}_{\substack{\text{Global Dual-Prototype Prior}\\\text{Exact } q_{\text{MIPS}}\cdot z_m + b}} \;+\; \underbrace{\Delta_{\text{GP},e}(m)}_{\substack{\text{Exact Residual 4-View}\\\text{Learned-Kernel GP}}} \;+\; \underbrace{\Delta_{\text{SAR},e}(m)}_{\substack{\text{Local-Density-Adaptive}\\\text{Directional }\Delta\text{SAR}}}$$
   - **Global Prior** $m_{0,e}(m)$ reduces identically to single-vector MIPS (`q_MIPS · z_m + b`) for millisecond ZCA/PQ retrieval over million-scale libraries.
   - **Exact Residual 4-View PSD Kernel GP** combines generalized Tanimoto, embedding RBF, deep-projected RBF, and spherical Gaussian auxiliary (`Ouroboros`) kernels, with a **unified Schur-PSD failure kernel** $(1-w)K^2 + wK^4$ shared identically across scoring and lookahead (`< 1e-6` variance discrepancy).
   - **Local-Density-Adaptive Directional `ΔSAR`** adds local gradient projections $g_i(h_i)\cdot (z_m - z_i)$ smoothly attenuated by $1 / (1 + \mathrm{softplus}(c_e)\,d_{\text{eff}}(m))$.
   - **Out-of-Sample Schwarz BIC-BMA `MolLoop-ENS`**: Evaluates the zero-parameter Bayes Factor $\log\mathrm{BF}_{10} = \ell(M_1; \mathcal{H}_t) - \ell(M_0; \mathcal{H}_t) - \frac{1}{2}\log K$ strictly on the **pre-experiment out-of-sample $t=0$ prior `prior_t0`** (eliminating in-sample $Q_t$ overfitting), seamlessly driving both target-free DUD-E (`90.53%`) and continuous BindingDB/Lead-Opt (`+2.34 ΔpAct`).

### 1.2 Specifications & Paradigm Comparison

| Configuration | Value (`MolLoop` Unified Flagship) |
|---|---|
| Total Parameters | **8,739,295** (single-stage pretraining, zero GRPO/RL) |
| Molecule / Target Input | `2227-d` (ECFP+MACCS+Physchem) + `2048-d` Ouroboros / `426-d` Dipep + `128-d` ESM2-PCA + `128-d` Decoupled 3D |
| Backbone $\Psi$ | 6 layers, 8 heads, `d=256`, RMSNorm + SwiGLU, no positional encodings |
| Posterior Head | `E=4` ensemble, Global Dual-Prototype MIPS + 4-View PSD Residual GP + Adaptive `ΔSAR` + OOS BIC-BMA `ENS` |
| Inference Latency | `15.56 ms` continuous CPU (`2.24×` speedup); `~76 ms` / `18.2 ms` (`PQ-32×8`) over `1.09M` real compounds |

| Capability | DrugCLIP (Static 3D) | Tanimoto GP-BO | ENS (ICML 2017) | ADKF-IFT / MHNfs | AssayFormer-Mol | **MolLoop (Unified)** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Zero-shot target screening ($t = 0$) | ✅ | ❌ | ❌ | ❌ | Text only | **✅ (Seq + Decoupled 3D)** |
| Closed-loop adaptation ($t \ge 1$) | ❌ | ✅ | ✅ | ✅ | ✅ | **✅ (Zero Fine-Tuning)** |
| Continuous potency **&** binary HTS unified | ❌ | ✅ | Binary only | ✅ | Binary mainly | **✅ 1 Single Model** |
| Explicit 0-positive failure falsification | ❌ | Weak / Blind | Weak | Partial | Partial | **✅ Surprise-Gated + ΔSAR** |
| Offline-cached 1M+ compound MIPS retrieval | ✅ ($t=0$ only) | ❌ $O(NK)$ | ❌ $O(N^2)$ | ❌ $O(NK)$ | ✅ | **✅ Stage A ZCA + Stage B** |
| Zero-shot multi-objective composition | ❌ | Needs multi-GP | ❌ | ❌ | ❌ | **✅ Linear Score Algebra** |

---

## 2. Training Data Download & Zero-Leakage Corpus

MolLoop is trained and benchmarked **strictly on real experimental bioassays** (zero synthetic RDKit toy labels).

### 2.1 Official Public Dataset Downloads

| Dataset | Official Download Link | Role in MolLoop | Scale |
|---|---|---|---|
| **BindingDB** | [BindingDB Downloads (`BindingDB_All.tsv`)](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp) | Core continuous `Ki/Kd/IC50/EC50 → pActivity` (`bioassay-v1` + `v2-extra` + `record_years.npz`) | `2.4M+` measurements, `3,102` targets |
| **MoleculeNet / Uni-Mol** (`PCBA`, `MUV`, `ToxCast`, `Tox21`, `HIV`, `SIDER`, `ClinTox`, `BBBP`) | [Uni-Mol Release](https://github.com/deepmodeling/Uni-Mol) / [MoleculeNet](https://moleculenet.org/datasets-1) | Binary HTS, phenotypic & toxicity assays (`MUV` held out **100%** as unseen test) | `128` PCBA, `17` MUV, `555` ToxCast, `42` extra |
| **Davis & KIBA** | [PyTDC DTI](https://tdcommons.ai/multi_pred_tasks/dti/) / [DeepPurpose](https://github.com/kexinhuang12345/DeepPurpose) | Train-only kinase augmentation (`bioassay-v2-extra`, homology-quarantined) | `388` Davis + `191` KIBA assays |
| **LIT-PCBA** (External) | [LIT-PCBA Official Portal](https://drugdesign.unistra.fr/LIT-PCBA/) | Un-downsampled external HTS (**all 15 targets, `2,776,907` pairs**, crystal PDBs) | `383,746` unique molecules |
| **DUD-E** (External) | [DUD-E Official Portal](https://dude.docking.org/) | Un-downsampled external decoy library (**all 101 valid targets, `1,414,764` compounds**) | `22,520` actives + `1.39M` decoys |
| **Optional Pretrained Encoders** | [Ouroboros_M1c](https://github.com/Wang-Lin-boop/Ouroboros) • [ESM-2 650M](https://huggingface.co/facebook/esm2_t33_650M_UR50D) • [DrugCLIP](https://github.com/bowen-gao/DrugCLIP) | Optional multi-view molecular (`2048-d`), sequence (`128-d` PCA), and 3D pocket (`128-d`) features | Extracted once offline |

### 2.2 Corpus Statistics & Four-Layer Zero-Leakage Protocol

| Split (`artifacts/bioassay-v1` + `v2-extra`) | BindingDB (Cont.) | PCBA (Bin.) | ToxCast (Bin.) | MUV (Bin.) | Extra Train (`v2-extra`)* | Total Assays |
|---|---:|---:|---:|---:|---:|---:|
| **Train** | `3,955` | `103` | `420` | `0` | `+3,399` | **`7,877`** |
| **Valid** (Model & Policy Lock Only) | `276` | `15` | `68` | `0` | `0` | **`359`** |
| **Test** (Strict Held-Out) | `274` | `10` | `67` | `17` | `0` | **`368`** |
| **Total Corpus** | `4,505` | `128` | `555` | `17` | `+3,399` clean extra | **`1,184,535` mols / `2.78M` meas.** |

*\*Strictly filtered via asymmetric `4-mer containment >= 0.08`, excluding 74 assays across 56 homologous targets overlapping `v1` valid/test.*

1. **Homology Quarantine**: Greedy longest-first **asymmetric `4-mer containment >= 0.08`** clustering (`1,451` clusters across `3,102` proteins) guarantees zero shared sequences, domains, or homology clusters across splits (`python -m molloop.audit`).
2. **LIT-PCBA Zero-Leakage Control**: Excludes all `182,114` overlapping LIT-PCBA molecules AND `107` homologous targets (`4-mer containment >= 0.08`) across both `v1` and `v2-extra`.
3. **100% Causal Record-Level Temporal Control (`≤ 2020 → 2021–2026`)**: Filters individual BindingDB measurements via `record_years.npz` (`100%` dated), recomputes `active_threshold` strictly from `≤ 2020` records, and fits ESM-2 PCA exclusively on `≤ 2020` proteins.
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

# 4. Build train-only extra bioassay pack (Davis + KIBA + extra BindingDB + MoleculeNet)
python -m molloop.build_v5_extra \
  --base-data artifacts/bioassay-v1 \
  --bindingdb datasets/BindingDB/BindingDB_All.tsv \
  --unimol-dir datasets/UniMol/molecular_property_prediction \
  --output artifacts/bioassay-v2-extra

# 5. (Optional) Extract pretrained Ouroboros_M1c, ESM-2 650M, and 3D DrugCLIP crystal pocket embeddings
python -m molloop.extract_encoders --data artifacts/bioassay-v1 --encoder ouroboros --output artifacts/bioassay-v1/mol_emb_ouroboros.npy
python -m molloop.extract_v5_extras --data artifacts/bioassay-v1 --extra-data artifacts/bioassay-v2-extra
python -m molloop.extract_v6_3d_pockets --data artifacts/bioassay-v1 --pdb-dir datasets/PDB
```

---

## 3. Benchmark Results

<p align="center">
  <img src="assets/fig2_benchmark_overview.png" alt="MolLoop Unified Multi-Benchmark Performance Overview" width="100%">
</p>

### 3.1 `368`-Assay Unseen-Target Test Suite (`3-Seed mean ± std` vs. All Baselines)

All P0 external neural baselines (`ADKF-IFT`, `MHNfs`, `ActFound`, `AssayFormer-Mol`) were trained on the identical `bioassay-v1` train split (`molloop/external_baselines.py`). **`MolLoop` Unified** reports **3 independent random seeds (`42, 101, 202`)** of ONE single unified architecture with validation-locked policies (`ENS` on BindingDB, `UCB` on HTS/MUV).

| Method | BDB `K=0` (ρ) | BDB `K=4` (ρ) | BDB `K=16` (ρ) | BDB `K=64` (ρ) | HTS `K=16` (AUROC) | Activity Cliffs (%) | CL BDB `HR@25` | CL HTS `HR@25` | CL MUV `HR@25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MolLoop` Unified (3-seed)** | **`0.2268 ± 0.0087`** | **`0.3524 ± 0.0010`** | **`0.5153 ± 0.0014`** | **`0.6540 ± 0.0013`** | **`0.7644 ± 0.0001`** | **`77.62 ± 0.35%`** | **`45.64 ± 1.96%`** *(s42: **47.90%**)* | **`50.73 ± 0.64%`** | **`9.80 ± 0.59%`** |
| `MolLoop v3.1` (ECFP only) | `0.2812` | `0.3604` | `0.5075` | `0.6445` | `0.7846` | `78.48%` | `44.62%` | `52.75%` | `12.24%` |
| `ADKF-IFT` (ICLR 2023) | — | `0.2957` | `0.5107` | `0.6409` | `0.7820`* | `70.73%` | `43.57%` | `56.08%`* | `10.82%` |
| `MHNfs` (ICLR 2023) | — | `0.2884` | `0.4821` | `0.5759` | `0.6817`* | `68.66%` | `43.83%` | `50.00%`* | `2.59%` |
| `ActFound` (NMI 2024) | — | `0.3819` | `0.4334` | `0.4289` | `0.7914`* | `66.44%` | `40.43%` | `61.68%`* | `8.71%` |
| `AssayFormer-Mol` (2026) | — | `0.2946` | `0.3023` | `0.3007` | `0.7930`* | `62.60%` | `31.57%` | `56.64%`* | `11.29%` |
| `ENS` (ICML 2017) | — | — | — | — | — | — | `38.09%` | `35.68%` | `5.65%` |
| `Tanimoto GP-BO` | — | `0.2438` | `0.4691` | `0.6406` | `0.5471` | `73.16%` | `39.85%` | `25.25%` | `2.12%` |
| `RF-AL (UCB)` | — | — | — | — | — | — | `37.85%` | `33.65%` | `2.82%` |
| `PosOnly Tanimoto` | — | — | — | — | — | — | `21.30%` | `32.32%` | `2.12%` |
| `Random` | — | — | — | — | — | — | `21.38%` | `16.40%` | `1.41%` |

*\*P0 neural baselines were evaluated on the `v3.1` 77-assay HTS subset (`docs/2026-12-29-nmi-baselines-litpcba-and-generation.md`), where `MolLoop v3.1` achieved `64.00%` HTS / `48.43%` BDB on identical assays; `MolLoop` Unified 3-seed metrics use the hardened 94/80-assay HTS & 78-assay BDB protocol (`+5.8` to `+8.1 pp` vs GP on BDB, **`2.01×`** GP on HTS, **`4.62×`** GP on MUV, `+4.46 pp` on Activity Cliffs).*

### 3.2 Full `15`-Target Un-Downsampled LIT-PCBA (`2,776,907` Pairs)

Evaluated over **all 15 un-downsampled LIT-PCBA libraries** (up to `359,102` molecules/target) with **real *Science* 2026 3D `DrugCLIP`** crystal pockets—**ZERO manual `--zero-3d-pocket` toggles** required:
- **S1 (`DrugCLIP Top-5 Start`)**: Start from DrugCLIP's Top-5 picks $\to$ 29 closed-loop rounds $\times$ 5 = 145 tested/target.
- **S2 (`Pure 0-Positive Failure Start`)**: Start from **10 DrugCLIP top-ranked FALSE POSITIVES (0 actives!)** $\to$ 25 rounds $\times$ 5 = 125 tested/target.

| Model | `t=0` AUROC | `t=0` EF1% | S1 Total Hits | S1 Targets / 1st Rd | S2 (0-Pos) Hits | S2 Targets / 1st Rd | Paired vs GP (`p`, W-T-L) |
|---|---:|---:|---:|---|---:|---|---|
| **`MolLoop` Unified (1 Model, Standalone)** | **`0.7656`** | **`10.54×`** | **`247`** | **`12/15` (`9.4`)** | `198` | `11/15` (`8.9`) | **S1 `11-3-1`, S2 `11-4-0`, `p = 1.0000`** |
| **`MolLoop` Unified (`+DrugCLIP 3D`)** | **`0.7656`** | **`10.54×`** | `231` | **`12/15` (`8.3`)** | **`214`** | **`11/15` (`8.5`)** | **S1 `p = 0.9996`, S2 `11-4-0`, `p = 1.0000`** |
| `MolLoop ZeroLeak` *(Control: `107` tgts + `182K` mols excl.)* | `0.6597` | `6.27×` | **`156`** *(BMA `157`)* | **`12/15` (`9.7`)** | **`131`** | **`12/15` (`10.2`)** | **S2 `10-4-1`, `p = 0.9619` (`1.90×` GP, `3.36×` DC)** |
| `ADKF-IFT` (ICLR 2023) | — | — | `167` | `11/15` | `181` | `11/15` | Baseline |
| `ActFound` (NMI 2024) | — | — | `161` | `11/15` | `137` | `10/15` | Baseline |
| `AssayFormer-Mol` (2026) | — | — | `140` | `10/15` | `134` | `10/15` | Baseline |
| `MHNfs` (ICLR 2023) | — | — | `114` | `8/15` | `72` | `7/15` | Baseline |
| `ENS` (ICML 2017) | — | — | `105` | `7/15` | `42` | `8/15` | Baseline |
| `Tanimoto GP-BO` | — | — | `99` | `8/15` | `69` | `6/15` | Baseline |
| `DrugCLIP Static 3D` (*Science* 2026) | `0.5187` | `4.31×` | `36` | `9/15` | `39` | `9/15` | Baseline |
| `Random` | `0.5000` | `1.00×` | `20` | `4/15` | `20` | `4/15` | Baseline |

### 3.3 Full `101`-Target Un-Downsampled DUD-E (`1,414,764` Compounds)

Hard-start protocol: 1 active + 9 decoys $\to$ 25 rounds $\times$ 2 = 50 tested/target (zero target sequence prior, out-of-sample BIC-BMA `MolLoop-ENS`).

| Method | Mean `HitRate@50` | Mean EF | Unique Active Scaffolds / Target | Paired Bootstrap vs. Baselines |
|---|---:|---:|---:|---|
| **`MolLoop` Unified (1 Model, OOS BIC-BMA)** | **`90.53%`** | **`56.50×`** | **`25.62`** | **#1 overall!** Beats `ENS` on HR, EF, & Scaffolds; **`+5.88 pp` vs GP (`p = 1.0000`)** |
| `ENS` (ICML 2017, dedicated non-myopic active search) | `90.36%` | `56.34×` | `25.08` | Strong 2D analog exploiter; collapses on unbiased HTS (`LIT-PCBA S2 42`, `MUV 5.7%`) |
| `PosOnly Tanimoto` | `86.36%` | `53.90×` | `24.79` | Pure nearest-analog baseline |
| `Tanimoto GP-BO` | `84.65%` | `52.71×` | `24.91` | Standard Bayesian optimization baseline |
| `MolLoop v3.1 (Only Ouroboros)` | `82.48%` | `51.60×` | `24.10` | #1 zero-fingerprint neural model |
| `ADKF-IFT` (ICLR 2023) | `81.43%` | `50.90×` | `23.34` | Neural meta-GP baseline |
| `MHNfs` (ICLR 2023) | `81.27%` | `50.80×` | `23.83` | Hopfield context baseline |
| `ActFound` (NMI 2024) | `58.42%` | `36.40×` | `18.47` | Pairwise affinity meta-learner |
| `AssayFormer-Mol` (2026) | `4.14%` | `2.70×` | `1.60` | Pure Transformer bilinear query without local GP |
| `Random` | `1.41%` | `0.86×` | `0.69` | Chance baseline |

### 3.4 Real-World DMTA, Strict Prospective Temporal (`2021–2026`) & Million-Scale Retrieval

| Benchmark Suite | **`MolLoop` Unified (3-Seed `mean ± std`)** | Strongest Baseline | Statistical Verification |
|---|---:|---:|---|
| **Congeneric Lead-Opt DMTA (`80` real BindingDB series)** | **`+2.3395 ± 0.0005` (`ENS`)** / **`+2.3351` (`UCB`)**, **`94.58%` nM leads** (`s42: 96.25%`) | `+2.2161` (`GP-BO`) / `+2.1967` (`RF-AL`) | **`+0.1234 ΔpAct` vs GP (`CI [+0.017, +0.234]`, `p = 0.989`)** |
| **Zero-Shot MPO Selectivity & Toxicity (`40` pairs)** | **`23.13 ± 0.63%`** safe hits (**`53.12%` off-target/tox**) | `22.46%` (`SingleObj`, **`62.17%` tox**) / `14.13%` (`GP-BO MPO`) | **`+9.00 pp` vs GP-BO (`p = 1.000`)**, **`-9.05 pp` off-target/tox** with zero retraining |
| **Strict Record-Level Temporal (`2021–2026`, Control)** | **`70.82%`** (`ENS`) / `69.63%` (`UCB`) | `65.75%` (`GP-BO`) / `64.62%` (`RF-AL`) / `61.41%` (`PosOnly`) | **`+5.07 pp` vs GP (`p = 0.995`)**; **`+9.41 pp` vs PosOnly (`p = 1.000`)** |
| **Top-Prior Multi-Round Failure Falsification (`HR@25`)** | **`44.47 ± 1.13%`** (`+8.50 ± 0.93 pp` vs `t=0`) | `35.97%` (`Static t=0`) / `39.3%` (`OtherAssay`) | All 3 seeds **`p = 1.000`** |
| **1.09M Real Compound Two-Stage Retrieval (ZCA `λ=0.003`)** | **`14.56`** (`M=1000`) / **`14.64`** (`M=5000`) Top-50 hits (**`EF = 8,482×`**) | `14.21` (`Stage A`) / `7.0` (`Pure GP`) | **`~76 ms/round`**, `R@5k = 69.20%`; `StageB_aligned` strictly beats `StageA` |
| **Real `1.09M` `PQ-32×8` Compression** *(vs. Synthetic `1B` ADC)* | **`33.23 MB`** (`16×`), **`95.31%`** FP16 recall kept, **`18.17 ms`** | Exact FP16: `531.6 MB` | *Note: `1B` IVF-PQ (`62.5M` scanned, `306 ms`) is synthetic ADC throughput; `1.09M` recall is real.* |

### 3.5 Mechanistic Causal Ablations & Pretrained Encoder Study

<p align="center">
  <img src="assets/fig3_causal_ablations_and_retrieval.png" alt="Mechanistic Causal Proofs and Million-Scale Retrieval" width="100%">
</p>

1. **Zero-Interference Decoupled 3D Pocket Transfer (`98` real-3D BindingDB targets, `ablation_3d_98real_v9_test.json`)**:
   - All 3 unified seeds (`0.2141 / 0.2226 / 0.2377`, mean **`0.2248`**) outperform trained `No3D (0.1920)` (`+0.0328`, `+17.1%` rel.) and zero-3D inference (`0.2025`), while automatically masking 3D on noisy binary HTS so the **exact same single checkpoint** jumps `+37` S1 / `+35` S2 hits on LIT-PCBA and `+3.26 pp` on DUD-E over coupled `v8-Full`.
2. **Matched-History Causal `ΔSAR` Verification (`v8_mechanistic_checks.json`)**:
   - Feeding identical frozen histories to all models: at `K=4` (`276` assays), **`+0.0173` (`p = 0.985`)**; on **16 high-prior failures (`275` assays)**, **`0.7142` vs. trained No-ΔSAR `0.6803` (`+0.0340`, `p = 1.000`)**.
3. **Controlled 14-Model Pretrained Encoder Ablation** ([full report](docs/2026-12-29-molloop-v3.1-and-encoder-ablation.md)):
   - Self-supervised structure/SMILES encoders (`Uni-Mol`, `MolMetaLM`) lose fine-grained SAR standalone (`-0.06` to `-0.07` ρ, `-4%` to `-11%` Activity Cliffs), whereas **pharmacophore-aligned `Ouroboros_M1c`** is the only standalone encoder beating `ECFP+MACCS` across all 9 metrics and synergizes cleanly with `ECFP` inside MolLoop's multi-view bottleneck.

---

## 4. Case Studies

<p align="center">
  <img src="assets/fig4_case_studies.png" alt="Real Experimental Case Studies" width="100%">
</p>

### Case 1: Ultra-Sparse 0-Positive Cold-Start Escape on Un-Downsampled LIT-PCBA (Scenario 2)

Starting from **10 DrugCLIP top-ranked false positives (0 actives)** across un-downsampled libraries up to **351,453 compounds**, our ONE unified `MolLoop` model (and even the strict `107`-target `ZeroLeak` control) escapes dead-ends where `DrugCLIP`, `GP-BO`, and `ENS` find **zero** hits:

| LIT-PCBA Target (`*` = Strictly Unseen Protein) | Pool Size (`Actives`, Base Rate) | `DrugCLIP 3D` | `GP-BO` | `ENS` | `ZeroLeak` Control (`Scafs`, 1st Rd) | **`MolLoop` Unified (`+DC`)** (`Scafs`, 1st Rd) | Key Takeaway |
|---|---:|---:|---:|---:|---:|---:|---|
| **`FEN1`** | `351,453` (`360`, `0.10%`) | `0` | `0` | `0` | **`47`** (`31 scafs`, **Rd 1**) | **`50`** *(Solo `48`, `31 scafs`, **Rd 1**)* | Escapes 0/0/0 dead-end on Rd 1 (`351K` haystack!) |
| **`ALDH1`** | `142,874` (`7,145`, `5.0%`) | `18` | `38` | `18` | **`42`** (`33 scafs`, **Rd 1**) | **`46`** (`29 scafs`, **Rd 1**) | Rapidly unlocks ~30+ active scaffolds |
| **`TP53*`** *(unseen)* | `3,417` (`64`, `1.87%`) | `2` | `2` | `14` | `7` (`4 scafs`, Rd 6) | **`28`** *(Solo `27`, `15 scafs`, **Rd 2**)* | `14×` DrugCLIP & `14×` GP-BO on unseen protein |
| **`ESR1_ant`** | `3,921` (`88`, `2.24%`) | `3` | `18` | `1` | `9` (`7 scafs`, **Rd 1**) | **`25`** *(Solo, `17 scafs`, **Rd 1**)* | `25×` ENS & `8.3×` DrugCLIP from 10 failures |
| **`VDR`** | `350,370` (`871`, `0.25%`) | `2` | `9` | `4` | **`13`** (`9 scafs`, **Rd 2**) | **`22`** *(Solo, `14 scafs`, **Rd 1**)* | `11×` DrugCLIP over `350K` molecules |
| **`KAT2A*`** *(unseen)* | `343,438` (`194`, `0.06%`) | `0` | `0` | `1` | `4` (`3 scafs`, Rd 9) | **`16`** (`12 scafs`, **Rd 1**) | Strictly unseen protein, `0.06%` active rate |
| **`PPARG`** | `4,104` (`24`, `0.58%`) | `7` | `0` | `0` | `1` (`1 scaf`, Rd 3) | **`14`** (**`14/14` scafs**, **Rd 1**) | **100% unique scaffold diversity** (`14/14` cores!) |

### Case 2: Simultaneous HitRate & Multi-Series Scaffold Wins on DUD-E (`1.41M` Compounds)

Across all 101 DUD-E targets, `MolLoop` Unified achieves **`90.53%`** overall HitRate@50 while outperforming dedicated `ENS` on **both HitRate AND unique active Murcko scaffolds** across diverse kinases, proteases, and GPCRs:

| DUD-E Target (Library Size) | **`MolLoop` Unified** HitRate / **Scaffolds** | `ENS (ICML 2017)` HitRate / Scaffolds | `Tanimoto GP-BO` HitRate / Scaffolds | **Gain vs. `ENS`** |
|---|---:|---:|---:|---:|
| **`DYR`** (`17,418` mols) | **`98.0%` / `28`** | `96.0%` / `16` | `98.0%` / `33` | **`+12` scaffolds** (`+2.0 pp` HR) |
| **`ADRB1`** (`16,088` mols) | **`98.0%` / `43`** | `96.0%` / `33` | `90.0%` / `41` | **`+10` scaffolds** (`+2.0 pp` HR) |
| **`AKT2`** (`7,012` mols) | **`98.0%` / `26`** | `66.0%` / `17` | `60.0%` / `18` | **`+9` scaffolds (`+32.0 pp` HR!)** |
| **`RXRA`** (`7,079` mols) | **`100.0%` / `24`** | `96.0%` / `15` | `94.0%` / `25` | **`+9` scaffolds** (`+4.0 pp` HR) |
| **`MP2K1`** (`8,267` mols) | **`90.0%` / `19`** | `66.0%` / `11` | `86.0%` / `19` | **`+8` scaffolds (`+24.0 pp` HR!)** |
| **`TRY1`** (`26,383` mols) | **`100.0%` / `40`** | `96.0%` / `32` | `96.0%` / `36` | **`+8` scaffolds** (`+4.0 pp` HR) |
| **`CDK2`** (`28,315` mols) | **`100.0%` / `38`** | `96.0%` / `30` | `94.0%` / `34` | **`+8` scaffolds** (`+4.0 pp` HR) |
| **`KIT`** (`10,611` mols) | **`100.0%` / `32`** | `84.0%` / `26` | `92.0%` / `31` | **`+6` scaffolds (`+16.0 pp` HR!)** |

### Case 3: Negative-Feedback Trajectory Divergence (Fig. 4C)
- On 78 unseen BindingDB targets over 25 closed-loop rounds, removing experimental failures (`MolLoop PosOnly`: `9.3` hits) drops performance **below** `Tanimoto GP-BO` (`10.0` hits), whereas full positive+negative **`MolLoop` Unified (`ENS`)** climbs steadily to **`11.4` hits (`s42: 12.0` hits / `47.9%`)**—with the identical `-9.41 pp` negative-feedback causality reproduced on strict `2021–2026` Temporal data (`70.82%` vs. `61.41%`, `p = 1.000`).
- On zero-overlap **MUV (`17` unbiased HTS assays, inset of Fig. 4C)**, `Tanimoto GP-BO` stalls at `0.53` hits in 25 rounds (`2.1%`), whereas `MolLoop` Unified discovers **`4.62×` more hits (`9.8%`)**.

### Case 4: Record Congeneric Lead Optimization & Zero-Shot Multi-Objective Safety (Fig. 4D)
- **Congeneric Lead-Opt DMTA (`80` real BindingDB series, starting from 5 weak $\mu\text{M}$ hits)**: Across 3 seeds, `MolLoop-ENS` delivers **`+2.3395 ± 0.0005` $\Delta\text{pActivity}$** (`> 218×` potency jump, mean best `pAct = 8.76`, **`p = 0.989`** vs `GP-BO +2.2161`), and `MolLoop-UCB` reaches **`94.58% ± 1.44%` (`s42: 96.25%`) nanomolar lead discovery rate**!
- **Zero-Shot Multi-Objective Optimization (`40` real target + toxicity/off-target pairs)**: Without training any multi-objective head, composing standardized assay posteriors $S_{\text{MPO}} = z(S_{\text{target}}) - 0.7\,z(S_{\text{off-target/tox}})$ achieves an all-time high **`23.13 ± 0.63%`** selective safe hit rate (beating both `SingleObj 22.46%` and `GP-BO MPO 14.13%`, `p = 1.000`) while slashing off-target/toxicity liabilities by **`-9.05 pp` (`62.17% → 53.12%`)**.

---

## 5. Training, Evaluation & Inference Scripts

### 5.1 Installation & Unit Tests

```bash
git clone https://github.com/wudejian789/MolLoop.git
cd MolLoop

python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[test]"

# Verify all 14 unit & invariant tests (stereochemistry, 4-mer homology, tied-value permutation invariance,
# temporal threshold causality, unified ENS GP variance identity, decoupled 3D isolation & OOS BIC-BMA)
pytest -q
```

### 5.2 Training Scripts (`ONE Single Unified Model`)

```bash
# Train THE flagship unified MolLoop model (8.74M params, single-stage zero-GRPO)
bash scripts/train_molloop.sh 42 artifacts/stage1-molloop-unified-s42

# (Optional) Multi-seed reproducibility runs
bash scripts/train_molloop.sh 101 artifacts/stage1-molloop-unified-s101
bash scripts/train_molloop.sh 202 artifacts/stage1-molloop-unified-s202

# (Benchmark Leakage Controls ONLY — not for deployment)
bash scripts/train_control_zero_litpcba.sh artifacts/litpcba-full artifacts/stage1-control-zero-litpcba
bash scripts/train_control_temporal.sh artifacts/stage1-control-temporal
```

> **Minimal Pure-ECFP Quickstart (Zero Pretrained Embeddings Needed)**:
> ```bash
> python -m molloop.train_stage1 \
>   --data artifacts/bioassay-v1 \
>   --use-delta-sar --use-adaptive-delta-sar --use-asym-neg \
>   --use-surprise-gate --use-pre-exp-surprise --use-gated-fail-query \
>   --use-decoupled-xt-head --use-domain-kernel --exclude-hist-neg-from-cand \
>   --p-binarize-cont 0.0 --n-bg-decoys 24 --bg-decoy-weight 0.25 \
>   --context-delta-weight 0.30 --iso-weight 0.10 --cross-target-weight 0.25 \
>   --t0-intra-weight 0.35 --dropout 0.18 --ema-decay 0.995 \
>   --steps 2700 --workers 4 --bf16 --output artifacts/stage1-molloop-ecfp
> ```

### 5.3 Complete Evaluation Suite

```bash
# Evaluates ONE checkpoint across Valid Lock, 368-Assay Test, 1.09M Retrieval, Lead-Opt/MPO/PQ, LIT-PCBA & DUD-E
bash scripts/eval_suite.sh artifacts/stage1-molloop-unified-s42/best.pt
```

### 5.4 Inference Scripts & Python API (`Zero Fine-Tuning`)

#### A. Command-Line Inference (`python -m molloop.infer`)

```bash
# Zero-shot open-loop screening (t = 0) from SMILES + target protein sequence
python -m molloop.infer \
  --checkpoint artifacts/stage1-molloop-unified-s42/best.pt \
  --candidates candidates.smi \
  --target-seq target.fasta \
  --assay-type continuous \
  --acquisition greedy \
  --output ranked_t0.csv

# Closed-loop screening (t >= 1) from historical positives AND experimental failures (MolLoop-ENS)
python -m molloop.infer \
  --checkpoint artifacts/stage1-molloop-unified-s42/best.pt \
  --candidates candidates.smi \
  --history lab_feedback.csv \
  --target-seq target.fasta \
  --assay-type continuous \
  --acquisition ens \
  --remaining-budget 10 \
  --output ranked_round_t.csv

# Sparse binary HTS screening (same single checkpoint! Decoupled 3D automatically isolates binary HTS)
python -m molloop.infer \
  --checkpoint artifacts/stage1-molloop-unified-s42/best.pt \
  --candidates hts_library.smi \
  --history hts_feedback.csv \
  --assay-type binary \
  --acquisition ucb \
  --output ranked_hts.csv
```

*`lab_feedback.csv` format:*
```csv
smiles,value
COc1cc2ncnc(Nc3ccc(Br)cc3)c2cc1OC,8.4
CC(=O)Nc1ccc(O)cc1,4.1
```

#### B. Python API (`molloop.infer.MolLoopPredictor` — see [`scripts/infer_demo.py`](scripts/infer_demo.py))

```python
from molloop.infer import MolLoopPredictor

predictor = MolLoopPredictor.from_checkpoint("artifacts/stage1-molloop-unified-s42/best.pt")

candidates = [
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
    "CC(=O)Oc1ccccc1C(=O)O",
]

# 1. Closed-loop screening with positives AND failures (zero fine-tuning!)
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
├── assets/                          # Publication-grade graphical pipeline, benchmark, ablation & case-study figures
├── docs/                            # Milestone reports & full experimental audit trail
│   ├── 2026-12-31-molloop-v9-unified-final.md   # Unified single-model flagship final report
│   ├── 2026-12-31-molloop-v8-nmi-final.md
│   ├── 2026-12-31-molloop-v7-nmi-final.md
│   ├── 2026-12-30-molloop-v6-nmi-master.md
│   ├── 2026-12-29-nmi-baselines-litpcba-and-generation.md
│   └── 2026-12-29-molloop-v3.1-and-encoder-ablation.md
├── molloop/
│   ├── chemistry.py                 # Stereochemistry-preserving standardization, Murcko scaffolds, 4-mer containment
│   ├── model.py                     # Unified MolLoop architecture (MultiView, Decoupled 3D, Context Psi, 4-View GP, Adaptive DeltaSAR, OOS BIC-BMA)
│   ├── losses.py                    # Unified Stage 1 ranking/contrastive + calibrated NLL/BCE + Context-Delta + Isotropy losses
│   ├── data.py                      # Leak-free BioAssayCorpus, strict temporal thresholds, tied-value average-rank feedback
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
│   ├── train_molloop.sh             # ONE single flagship training script
│   ├── eval_suite.sh                # Complete 8-benchmark evaluation suite
│   ├── infer_demo.py                # Standalone Python zero-shot / closed-loop / MPO demo
│   ├── train_control_zero_litpcba.sh# Benchmark isolation control (107-target ZeroLeak)
│   └── train_control_temporal.sh    # Benchmark isolation control (causal <= 2020 Temporal)
├── tests/
│   └── test_molloop.py              # 14 unit & mechanistic invariant tests (100% passing)
├── pyproject.toml
└── LICENSE                          # MIT License
```

---

## Citation & License

Released under the [MIT License](LICENSE). If you find **MolLoop** useful in your research, please cite:

```bibtex
@misc{molloop2026,
  title   = {MolLoop: A Minimalist Unified Closed-Loop In-Context Foundation Model for Feedback-Driven Molecular Discovery},
  author  = {Wu, Yifan and MolLoop Contributors},
  year    = {2026},
  url     = {https://github.com/wudejian789/MolLoop}
}
```
