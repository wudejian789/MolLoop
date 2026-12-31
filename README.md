# MolLoop v8: Minimalist Closed-Loop In-Context Foundation Model for Molecular Discovery

<p align="center">
  <img src="assets/fig1_architecture_pipeline.png" alt="MolLoop v8 Architecture & Closed-Loop DMTA Pipeline" width="100%">
</p>

<p align="center">
  <a href="#1-model-overview"><b>Model Overview</b></a> •
  <a href="#2-training-data-download--zero-leakage-corpus"><b>Data Download</b></a> •
  <a href="#3-benchmark-results"><b>Benchmarks</b></a> •
  <a href="#4-case-studies"><b>Case Studies</b></a> •
  <a href="#5-training-evaluation--inference-scripts"><b>Train &amp; Infer Scripts</b></a> •
  <a href="docs/2026-12-31-molloop-v8-nmi-final.md"><b>Full v8 Technical Report</b></a>
</p>

---

**MolLoop v8** is a minimalist (**8.74M parameters**, single-stage, **zero GRPO/RL**) **closed-loop in-context foundation model** for small-molecule drug discovery. Rather than treating virtual screening ($t = 0$) and iterative wet-lab Design–Make–Test–Analyze (DMTA, $t \ge 1$) as separate pipelines, MolLoop unifies both inside **one shared molecule space, one permutation-invariant context Transformer, and one dual-scale posterior**—adapting to both **positive hits** and **experimental failures** in a single forward pass with **zero parameter fine-tuning**.

### Key Highlights (`MolLoop v8`)
- **Minimalism (*大道至简*)**: **8.74M parameters** (`8.51M` sequence-only `v8-No3D`), **single-stage supervised in-context pretraining** (eliminating GRPO after proving zero validation gain), and **`55.4%` continuous CPU latency reduction (`2.24×` speedup, `15.56 ms`)** with bit-exact outputs.
- **Un-Downsampled LIT-PCBA Breakthrough (`15` targets, `2.78M` pairs)**:
  - **`v8-No3D`**: **`t=0` AUROC `0.7529` / `EF1% = 12.99×`** (`3.0×` DrugCLIP `4.31×`), **`280` hits** in Scenario 1 (undefeated **`14-1-0`**, `14/15` targets found with `+DC`, `p = 1.000`) and **`243` hits** from **0-positive pure failure starts** (`13/15` targets, `p = 1.000`).
  - **Strict `107`-Target Zero-Leakage (`v8-ZeroLeak`, excluding `107` homologous targets + `182,114` LIT-PCBA molecules)**: **`215` S1 hits (`13/15`, `p = 1.000`)** and **`160` S2 hits (`12/15`, `p = 0.987`, `2.32×` GP-BO, `3.81×` ENS, `4.10×` DrugCLIP)**.
- **Full `101`-Target Un-Downsampled DUD-E (`1.41M` compounds)**: **`88.55%` HitRate@50** (`+3.68 pp` vs GP-BO, `p = 1.000`) while discovering **`26.81` unique active Murcko scaffolds/target** (**`+1.95` over dedicated non-myopic `ENS`**, `p = 0.998`; `v7-Full BMA`: `90.38%` / `27.06` scaffolds).
- **100% Causal Record-Level Prospective Temporal (`Train/Valid/Thresholds/ESM2-PCA ≤ 2020 → Test 2021–2026`)**: Validation-locked **`MolLoop-ENS` achieves `70.82%` closed-loop hit rate** (`+5.07 pp` vs `Tanimoto GP-BO 65.75%`, cluster `p = 0.995`; `+9.41 pp` vs `PosOnly`, `p = 1.000`).
- **Training-Level Causal Proofs**:
  - **3D Crystal Pockets** on `98` real-3D BindingDB test targets: `+0.0467` (`p = 0.991`), surging to **`+0.1056` (`+138.4%` relative gain, `p = 0.999`)** on strictly double-disjoint unseen scaffolds (`65` targets).
  - **Matched-History Directional `ΔSAR`**: **`+0.0340` AUROC (`p = 1.000`)** over trained No-ΔSAR on identical 16-failure histories.
- **Million-Scale Two-Stage Retrieval (`1,088,747` real compounds, ZCA `λ = 0.003`)**: **`14.62` (`v8-Full`) / `14.72` (`v8-ZeroLeak`) true unseen-target hits in Top-50** (**`EF = 8,634×` / `8,751×`** in `~76 ms`), plus real `1.09M` **`PQ-32×8`** compression (`33.2 MB`, `94.9%` FP16 recall retained, `18.2 ms/query`).

---

## 1. Model Overview

### 1.1 Mathematical Formulation

Given a candidate molecule $m$, an optional protein target prior $P$ (sequence + optional 3D crystal pocket, or learned `[NULL_TARGET]` for phenotypic / ADMET / pocket-free HTS), and a historical experimental set $\mathcal{H}_t = \{(m_i, y_i)\}_{i=1}^t$ containing both **positives and experimental failures**, `MolLoop v8` computes a unified posterior over every candidate in **one forward pass**:

1. **Shared Multi-View Molecule Encoder** $E_{\text{mol}}(m) \to z_m \in \mathbb{S}^{255}$:
   - Encodes chirality-aware multi-radius count Morgan (`ECFP4/6`, 2048-d) + `MACCS` (167-d) + physicochemical descriptors (12-d) and optional `Ouroboros_M1c` (2048-d) through a modality-balanced bottleneck with **Modality Dropout (`0.15`)**. All library molecules are pre-encoded once offline.
2. **Exact Tied-Value Permutation-Invariant FiLM Feedback Encoder**:
   - Standardizes continuous (`pActivity`) or binary (`{0, 1}`) feedback using exact **average-rank percentiles** (`scipy.stats.rankdata(..., method='average')`, guaranteeing exact set permutation invariance even under tied measurements), then modulates each historical embedding via FiLM:
     $$x_i = \mathrm{RMSNorm}\!\left(z_i \odot \left(1 + 0.5\tanh(\gamma(f_i))\right) + \beta(f_i)\right)$$
3. **Permutation-Invariant Context Transformer $\Psi$ & Surprise-Gated Residual Query**:
   - A 6-layer, 8-head pre-norm SwiGLU Transformer with **no positional encodings** processes `[c_0, mode_tok, proto_slots, x_1, ..., x_t]`.
   - Under pure **0-positive binary failure histories**, a **2-scalar surprise-gated residual query** prevents global drift when failures were already predicted inactive, while escaping confidently wrong priors when high-prior false positives accumulate:
     $$Q_t = \mathrm{norm}\!\left((1 - \alpha(\mathcal{H}_t))\,Q_0 + \alpha(\mathcal{H}_t)\,Q_{\text{ctx}}\right)$$
4. **Unified Dual-Scale Posterior ($e = 1, \dots, 4$ Ensemble Members)**:
   $$s_{t,e}(m) = \underbrace{m_{0,e}(m)}_{\substack{\text{Global Dual-Prototype Prior}\\\text{Exact } q_{\text{MIPS}}\cdot z_m + b}} \;+\; \underbrace{\Delta_{\text{GP},e}(m)}_{\substack{\text{Exact Residual 4-View}\\\text{Learned-Kernel GP}}} \;+\; \underbrace{\Delta_{\text{SAR},e}(m)}_{\substack{\text{Local-Density-Adaptive}\\\text{Directional }\Delta\text{SAR}}}$$
   - **Global Prior** $m_{0,e}(m)$ reduces exactly to a single inner product `q_MIPS · z_m + b_MIPS`, enabling millisecond ZCA-whitened MIPS & PQ retrieval over million-scale libraries.
   - **Exact Residual 4-View PSD Kernel GP** blends generalized Tanimoto, embedding RBF, deep-projected RBF, and spherical Gaussian auxiliary (`Ouroboros`) kernels—with a **unified Schur-PSD failure kernel** $(1 - w)K^2 + wK^4$ shared identically across inference and non-myopic lookahead (`< 1e-6` variance discrepancy).
   - **Local-Density-Adaptive Directional `ΔSAR`** computes local gradient projections $g_i(h_i)\cdot (z_m - z_i)$ gated smoothly by $1 / (1 + \mathrm{softplus}(c_e)\,d_{\text{eff}}(m))$ (`+4` scalars), delivering sharp low-$K$ / activity-cliff / failure falsification without over-correcting dense regimes.
   - **Zero-Parameter Acquisition & MPO**: Posterior mean $\mu_t(m)$ and epistemic uncertainty $\sigma_t(m)$ natively drive **Zero-Parameter Schwarz BIC-BMA `MolLoop-ENS`** (continuous, DUD-E, Temporal), **`MolLoop-UCB`** (pocket-free HTS, LIT-PCBA), and **Zero-Shot Multi-Objective Composition** $S_{\text{MPO}}(m) = S_A(m) - \lambda_B S_B(m) - \lambda_{\text{tox}} S_{\text{tox}}(m)$.

### 1.2 Architecture Specifications & Paradigm Comparison

| Configuration / Parameter | `MolLoop v8-Full` | `MolLoop v8-No3D` |
|---|---:|---:|
| Total Parameters | **8,739,295** | **8,508,383** |
| Molecule Input | `2227-d` (ECFP+MACCS+Physchem) + `2048-d` Ouroboros | Same |
| Target Prior Input | `426-d` Dipep + `512-d` ESM2-PCA + **`128-d` 3D Pocket** | `426-d` Dipep + `512-d` ESM2-PCA (`3D = 0`) |
| Context Transformer $\Psi$ | 6 layers, 8 heads, `d=256`, RMSNorm + SwiGLU | Same |
| Ensemble & Posterior | `E=4` members, 4-View PSD GP + Adaptive `ΔSAR` + Gated `Q_t` | Same |
| Training Stages | **Single-Stage In-Context Pretraining (Zero GRPO)** | Same |
| Continuous CPU Context Latency (`48` assays) | **`15.56 ms`** (`2.24×` faster than `v7` `34.93 ms`) | **`~15 ms`** |

| Capability | DrugCLIP (Static 3D) | Tanimoto GP-BO | ENS (ICML 2017) | ADKF-IFT / MHNfs | AssayFormer-Mol | **MolLoop v8** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Zero-shot target screening ($t = 0$) | ✅ | ❌ | ❌ | ❌ | Text only | **✅ (Seq + Opt. 3D)** |
| Few-shot & closed-loop adaptation ($t \ge 1$) | ❌ | ✅ | ✅ | ✅ | ✅ | **✅ (Zero Fine-Tuning)** |
| Continuous potency **&** binary HTS unified | ❌ | ✅ | Binary only | ✅ | Binary mainly | **✅ Unified** |
| Explicit 0-positive failure falsification | ❌ | Weak / Blind on HTS | Weak | Partial | Partial | **✅ Surprise-Gated + ΔSAR** |
| Offline-cached 1M+ compound MIPS retrieval | ✅ ($t=0$ only) | ❌ $O(NK)$ | ❌ $O(N^2)$ | ❌ $O(NK)$ | ✅ | **✅ Stage A ZCA + Stage B** |
| Zero-shot multi-objective composition | ❌ | Needs multi-GP | ❌ | ❌ | ❌ | **✅ Linear Score Algebra** |

---

## 2. Training Data Download & Zero-Leakage Corpus

MolLoop is trained and evaluated **strictly on real experimental bioassays** (zero synthetic RDKit toy labels).

### 2.1 Official Public Dataset Downloads

| Dataset | Official Source / Download Link | Role in MolLoop | Raw Size / Scale |
|---|---|---|---|
| **BindingDB** | [BindingDB Downloads (`BindingDB_All.tsv`)](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp) | Core continuous `Ki/Kd/IC50/EC50 → pActivity` (`bioassay-v1` + `v2-extra` + `record_years.npz`) | `2.4M+` measurements, `3,102` targets |
| **MoleculeNet / Uni-Mol** (`PCBA`, `MUV`, `ToxCast`, `Tox21`, `HIV`, `SIDER`, `ClinTox`, `BBBP`) | [Uni-Mol Molecular Property Prediction Release](https://github.com/deepmodeling/Uni-Mol) / [MoleculeNet](https://moleculenet.org/datasets-1) | Binary HTS, phenotypic & toxicity assays (`MUV` held out **100%** as unseen test) | `128` PCBA, `17` MUV, `555` ToxCast, `42` extra |
| **Davis & KIBA** (Kinase Profiling) | [PyTDC DTI Datasets](https://tdcommons.ai/multi_pred_tasks/dti/) / [Davis (2011) & Tang (2014)](https://github.com/kexinhuang12345/DeepPurpose) | Train-only kinase augmentation (`bioassay-v2-extra`, homology-filtered) | `388` Davis + `191` KIBA assays |
| **LIT-PCBA** (External Benchmark) | [LIT-PCBA Official Portal](https://drugdesign.unistra.fr/LIT-PCBA/) | Un-downsampled external HTS benchmark (**all 15 targets, `2,776,907` pairs**, crystal PDBs) | `383,746` unique compounds |
| **DUD-E** (External Benchmark) | [DUD-E Official Portal](https://dude.docking.org/) | Un-downsampled external decoy benchmark (**all 101 valid targets, `1,414,764` compounds**) | `22,520` actives + `1.39M` decoys |
| **Optional Pretrained Encoders** | [Ouroboros_M1c](https://github.com/Wang-Lin-boop/Ouroboros) • [ESM-2 650M (`facebook/esm2_t33_650M_UR50D`)](https://huggingface.co/facebook/esm2_t33_650M_UR50D) • [DrugCLIP](https://github.com/bowen-gao/DrugCLIP) | Optional multi-view molecular (`2048-d`), sequence (`512-d` PCA), and 3D crystal pocket (`128-d`) features | Extracted once offline |

### 2.2 Processed Corpus Statistics & Zero-Leakage Protocol

| Corpus Split (`artifacts/bioassay-v1` + `v2-extra`) | BindingDB (Cont.) | PCBA (Bin.) | ToxCast (Bin.) | MUV (Bin.) | Extra Train (`v2-extra`) | Total Assays |
|---|---:|---:|---:|---:|---:|---:|
| **Train** | `3,955` | `103` | `420` | `0` | `+3,399`* (`BDB+Davis+KIBA+Tox21/HIV/SIDER`) | **`7,877`** |
| **Valid** (Model & Policy Lock Only) | `276` | `15` | `68` | `0` | `0` | **`359`** |
| **Test** (Strict Held-Out) | `274` | `10` | `67` | `17` | `0` | **`368`** |
| **Total (`bioassay-v1` core)** | `4,505` | `128` | `555` | `17` | `+3,399` clean extra | **`1,184,535` unique mols / `2.78M` meas.** |

*\*After strict asymmetric `4-mer containment >= 0.08` filtering removes `56` homologous extra targets overlapping `v1` valid/test.*

**Four-Layer Zero-Leakage Guarantees**:
1. **Homology Quarantine**: Greedy longest-first **asymmetric `4-mer containment >= 0.08`** clustering (`1,451` clusters across `3,102` proteins) guarantees zero shared sequences, domains, or homology clusters across train/valid/test (`python -m molloop.audit`).
2. **Strict `107`-Target LIT-PCBA Zero-Leakage (`v8-ZeroLeak`)**: Excludes **all `182,114` overlapping LIT-PCBA molecules** AND **all `107` homologous targets (`4-mer containment >= 0.08`)** across both `v1` and `v2-extra`.
3. **100% Causal Record-Level Temporal Split (`v8-Temporal`)**: Filters individual BindingDB records via `record_years.npz` (`100.0%` dated coverage: train/valid `≤ 2020`, test `2021–2026`), **recomputes `active_threshold` strictly from `≤ 2020` records**, and fits ESM-2 PCA exclusively on `≤ 2020` targets.
4. **Validation Policy Locking**: All acquisition policies (`MolLoop-ENS` for continuous, `MolLoop-UCB` for pocket-free HTS, `StageB_aligned` for 1.09M retrieval) are locked strictly on `--split valid` **prior to touching `--split test`**.

### 2.3 Corpus Construction & Leakage Audit Commands

```bash
# 1. Build core leak-free bioassay-v1 corpus (1,088,747 mols, 5,205 assays, 2.41M measurements)
python -m molloop.data \
  --bindingdb datasets/BindingDB/BindingDB_All.tsv \
  --unimol-dir datasets/UniMol/molecular_property_prediction \
  --output artifacts/bioassay-v1

# 2. Verify zero train/valid/test sequence, homology-cluster, or assay leakage
python -m molloop.audit --data artifacts/bioassay-v1

# 3. Build record-level publication year index (for 100% causal temporal 2021-2026 split)
python -m molloop.build_temporal_records \
  --bindingdb datasets/BindingDB/BindingDB_All.tsv \
  --data artifacts/bioassay-v1

# 4. Build train-only extra bioassay pack (Davis + KIBA + extra BindingDB + MoleculeNet, homology-quarantined)
python -m molloop.build_v5_extra \
  --base-data artifacts/bioassay-v1 \
  --bindingdb datasets/BindingDB/BindingDB_All.tsv \
  --unimol-dir datasets/UniMol/molecular_property_prediction \
  --output artifacts/bioassay-v2-extra

# 5. (Optional) Extract pretrained Ouroboros_M1c, ESM-2 650M, and 3D DrugCLIP crystal pocket features
python -m molloop.extract_encoders --data artifacts/bioassay-v1 --encoder ouroboros --output artifacts/bioassay-v1/ouroboros_m1c_2048.npy
python -m molloop.extract_v5_extras --data artifacts/bioassay-v1 --extra-data artifacts/bioassay-v2-extra
python -m molloop.extract_v6_3d_pockets --data artifacts/bioassay-v1 --pdb-dir datasets/PDB
```

---

## 3. Benchmark Results

<p align="center">
  <img src="assets/fig2_benchmark_overview.png" alt="MolLoop v8 Multi-Benchmark Performance Overview" width="100%">
</p>

### 3.1 `368`-Assay Unseen-Target Test Suite (`3-Seed mean ± std` vs. All Baselines)

All neural baselines (`ADKF-IFT`, `MHNfs`, `ActFound`, `AssayFormer-Mol`) were trained on the exact same `bioassay-v1` train split (`molloop/external_baselines.py`). `MolLoop v8-Full` reports **3 independent training seeds (`42, 101, 202`)** at step `2700` with validation-locked policies (`ENS` on BindingDB, `UCB` on HTS/MUV).

| Method | BDB `K=0` (ρ) | BDB `K=4` (ρ) | BDB `K=16` (ρ) | BDB `K=64` (ρ) | HTS `K=16` (AUROC) | Activity Cliffs (%) | CL BDB `HR@25` | CL HTS `HR@25` | CL MUV `HR@25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MolLoop v8-Full` (3-seed)** | **`0.2253 ± 0.0044`** | **`0.3484 ± 0.0014`** | **`0.5155 ± 0.0041`** | **`0.6551 ± 0.0004`** | **`0.7643 ± 0.0021`** | **`78.93 ± 0.80%`** *(s42: **79.62%**)* | **`47.21 ± 1.67%`** *(s42: **48.67%**)* | **`51.57 ± 0.38%`** | **`10.67 ± 0.36%`** |
| `MolLoop v3.1 (ECFP only)` | `0.2812` | `0.3604` | `0.5075` | `0.6445` | `0.8042` | `78.48%` | `44.62%` | `52.75%` | `12.24%` |
| `ADKF-IFT` (ICLR 2023) | — | `0.2957` | `0.5107` | `0.6409` | `0.7820` | `70.73%` | `43.57%` | `56.08%`* | `10.82%` |
| `MHNfs` (ICLR 2023) | — | `0.2884` | `0.4821` | `0.5759` | `0.6817` | `68.66%` | `43.83%` | `50.00%` | `2.59%` |
| `ActFound` (NMI 2024) | — | `0.3819` | `0.4334` | `0.4289` | `0.7914` | `66.44%` | `40.43%` | `61.68%`* | `8.71%` |
| `AssayFormer-Mol` (2026) | — | `0.2946` | `0.3023` | `0.3007` | `0.7930` | `62.60%` | `31.57%` | `56.64%`* | `11.29%` |
| `ENS` (ICML 2017) | — | — | — | — | — | — | `38.09%` | `35.68%` | `5.65%` |
| `Tanimoto GP-BO` | — | `0.2438` | `0.4691` | `0.6406` | `0.5471` | `73.16%` | `39.85%` | `25.25%` | `2.12%` |
| `RF-AL (UCB)` | — | — | — | — | — | — | `37.85%` | `33.65%` | `2.82%` |
| `PosOnly Tanimoto` | — | — | — | — | — | — | `21.30%` | `32.32%` | `2.12%` |
| `Random` | — | — | — | — | — | — | `21.38%` | `16.40%` | `1.41%` |

*\*Note: P0 external neural baselines in the middle block were evaluated on the `v3.1` 77-assay HTS subset (`eval-v3.1/bioassay_p0_baselines_test.json`), where `MolLoop v3.1` achieved `64.00%` HTS / `11.53%` MUV / `48.43%` BDB on identical assays; `MolLoop v8-Full` 3-seed metrics are evaluated on the hardened `v8` union-disjoint 80-assay HTS / 78-assay BDB / 17-assay MUV protocol (`+7.36 pp` vs GP on BDB, **`2.04×`** GP on HTS, **`5.03×`** GP on MUV, **`+5.77 pp`** on Activity Cliffs).*

### 3.2 Complete `2×2` Factorial & Strict `107`-Target Zero-Leakage LIT-PCBA (`15` Targets, `2.78M` Pairs)

Evaluated over **all 15 un-downsampled LIT-PCBA libraries** (`2,776,907` compound–target pairs, up to `359,102` molecules/target) with **real *Science* 2026 3D `DrugCLIP`** crystal pockets:
- **S1 (`DrugCLIP Top-5 Start`)**: Start from DrugCLIP's Top-5 picks $\to$ 29 closed-loop rounds $\times$ 5 = 145 tested/target.
- **S2 (`Pure 0-Positive Failure Start`)**: Start from **10 DrugCLIP top-ranked FALSE POSITIVES (0 actives!)** $\to$ 25 rounds $\times$ 5 = 125 tested/target.

| Model | `t=0` AUROC | `t=0` EF1% | S1 Total Hits | S1 Targets / 1st Rd | S2 (0-Pos) Hits | S2 Targets / 1st Rd | Paired vs GP (`p`, W-T-L) |
|---|---:|---:|---:|---|---:|---|---|
| **`MolLoop v8-No3D` (`3D OFF, p_bin=0%`, UCB)** | `0.7529` | **`12.99×`** | **`280`** *(+DC: `271`)* | `13/15` *(+DC **`14/15`**, `8.6`)* | **`243`** *(+DC: `232`)* | **`13/15` (`8.3`)** | **S1 `13-2-0` (+DC `14-1-0`), S2 `13-2-0`, `p=1.000`** |
| **`MolLoop v8-Full` (`--zero-3d-pocket` Toggle)** | **`0.7602`** | `11.58×` | **`241`** *(+DC: `233`)* | `12/15` *(+DC `13/15`, `7.9`)* | `197` *(+DC **`214`**)* | `12/15` (`9.9`) | **S1 `p=1.000`; S2 `12-3-0`, `p=1.000`** |
| **`MolLoop v8-Full` (`3D ON, p_bin=0%`, UCB)** | `0.7596` | `10.35×` | `210` *(+DC **`227`**)* | `11/15` (`10.9`) | `179` *(+DC `175`)* | `11/15` (`12/15` +DC) | **S1 +DC `p=0.992`; S2 `11-4-0`, `p=1.000`** |
| **`MolLoop v8-ZeroLeak`* (`107` cont. tgts + `182K` mols excl., 3D BMA +DC)** | `0.6411` | `5.96×` | **`215`** *(Solo `171`)* | **`13/15` (`9.8`)** | **`160`** *(Solo `118`)* | **`12/15` (`9.4`)** | **S1 `+7.73`, `p=1.000`; S2 `+6.07`, `p=0.987` (`2.32×` GP)** |
| **`MolLoop v8-ZeroLeak`* (`SeqOnly BMA`)** | `0.6372` | `6.46×` | **`189`** *(+DC **`215`**)* | **`13/15` (`9.5`)** | `115` *(+DC **`140`**)* | **`13/15` (`8.7`)** | **S1 Solo `+6.00`, `p=0.996`; +DC `p=0.998`** |
| `MolLoop v7-No3D` (`3D OFF, p_bin=10%`) | `0.6715` | `6.58×` | `243` | `11/15` (`14.2`) | `167` | `11/15` (`11.3`) | S1 `11-3-1`, S2 `10-3-2` |
| `MolLoop v7-Full` (`3D ON, p_bin=10%`) | `0.6458` | `5.30×` | `166` | `9/15` (`15.5`) | `121` | `9/15` (`14.0`) | S1 `7-5-3`, S2 `7-6-2` |
| `ADKF-IFT` (ICLR 2023) | — | — | `167` | `11/15` | `181` | `11/15` | Baseline |
| `ActFound` (NMI 2024) | — | — | `161` | `11/15` | `137` | `10/15` | Baseline |
| `AssayFormer-Mol` (2026) | — | — | `140` | `10/15` | `134` | `10/15` | Baseline |
| `MHNfs` (ICLR 2023) | — | — | `114` | `8/15` | `72` | `7/15` | Baseline |
| `ENS` (ICML 2017) | — | — | `110` | `7/15` | `42` | `8/15` | Baseline |
| `Tanimoto GP-BO` | — | — | `99` | `8/15` | `69` | `6/15` | Baseline |
| `DrugCLIP Static 3D` (*Science* 2026) | `0.5187` | `4.31×` | `36` | `9/15` | `39` | `9/15` | Baseline |
| `Random` | `0.5000` | `1.00×` | `20` | `4/15` | `18` | `4/15` | Baseline |

### 3.3 Full `101`-Target Un-Downsampled DUD-E (`1,414,764` Compounds)

Hard-start protocol: 1 active + 9 decoys $\to$ 25 rounds $\times$ 2 = 50 tested/target (zero target sequence prior).

| Method | Mean `HitRate@50` | Mean EF | Unique Active Scaffolds / Target | Notes vs. `ENS` & `GP-BO` |
|---|---:|---:|---:|---|
| **`MolLoop v7-Full` (BIC-BMA ENS)** | **`90.38%`** | **`56.39×`** | **`27.06`** | Matches `ENS` HR while **`+2.20` scaffolds** |
| **`MolLoop v8-No3D` (BIC-BMA ENS)** | **`88.55%`** | **`55.20×`** | **`26.81`** | **`+3.68 pp` vs GP (`p=1.000`); `+1.95` scaffolds vs `ENS` (`p=0.998`)** |
| **`MolLoop v8-Full` (BIC-BMA ENS)** | `87.27%` | `54.32×` | `26.08` | `+2.40 pp` vs GP (`p=0.988`); `+1.22` scaffolds vs `ENS` (`p=0.982`) |
| `ENS` (ICML 2017, non-myopic active search) | `90.26%` | `56.26×` | `24.86` | Strong 2D analog exploiter; collapses on unbiased HTS (`MUV 5.7%`, `LIT-PCBA S2 42`) |
| `PosOnly Tanimoto` | `86.14%` | `53.73×` | `24.74` | Pure nearest-analog heuristic |
| `Tanimoto GP-BO` | `84.87%` | `52.93×` | `25.34` | Baseline |
| `MolLoop v3.1 (Only Ouroboros)` | `82.48%` | `51.60×` | `24.10` | #1 zero-fingerprint neural model |
| `ADKF-IFT` (ICLR 2023) | `81.43%` | `50.90×` | `23.34` | Neural meta-GP baseline |
| `MHNfs` (ICLR 2023) | `81.27%` | `50.80×` | `23.83` | Hopfield context baseline |
| `ActFound` (NMI 2024) | `58.42%` | `36.40×` | `18.47` | Pairwise affinity meta-learner |
| `AssayFormer-Mol` (2026) | `4.14%` | `2.70×` | `1.60` | Pure Transformer bilinear query without local GP |
| `Random` | `1.41%` | `0.86×` | `0.69` | Chance baseline |

### 3.4 Strict Prospective Temporal (`2021–2026`), Real-World DMTA & Million-Scale Retrieval

| Benchmark Suite | `MolLoop v8` | Strongest Baseline | Paired Bootstrap / Statistical Proof |
|---|---:|---:|---|
| **Strict Record-Level Temporal (`2021–2026`, `71` CL assays)** | **`70.82%`** (`ENS`) / `69.63%` (`UCB`) | `65.75%` (`GP-BO`) / `64.62%` (`RF-AL`) / `61.41%` (`PosOnly`) | **`+5.07 pp` vs GP** (`CI [+1.00, +9.29]`, **`p=0.995`**); **`+9.41 pp` vs PosOnly** (`p=1.000`) |
| **Congeneric Lead-Opt DMTA (`80` series, 15 rds from weak hits)** | **`+2.315 ± 0.014` (`UCB`)** / **`+2.286` (`ENS`)**, **`92.9%` nM leads** | `+2.216` (`GP-BO`) / `+2.197` (`RF-AL`) | Consistent `+0.07` to `+0.10 ΔpAct` gain across all 3 seeds |
| **Zero-Shot MPO Selectivity & Toxicity (`40` target–tox pairs)** | **`22.79 ± 0.44%`** safe hits (**`53.5%` off-target/tox**) | `22.59%` (`SingleObj`, **`62.6%` tox**) / `14.13%` (`GP-BO MPO`) | **`+8.66 pp` vs GP-BO (`p=1.000`)**, **`-9.2 pp` off-target/tox** with zero retraining |
| **Top-Prior Multi-Round Failure Falsification (`HR@25`)** | **`45.48 ± 1.62%`** (`s42: 46.85%`) | `37.08%` (`Static t=0`) / `40.85%` (`GP`) / `40.80%` (`OtherAssay`) | **`+8.40 ± 0.95 pp` vs `Static t=0`** (all 3 seeds **`p = 1.000`**) |
| **1.09M Real Compound Two-Stage Retrieval (ZCA `λ=0.003`, `M=1000`)** | **`14.62`** (`v8-Full`) / **`14.72`** (`v8-ZeroLeak`) Top-50 hits (**`EF = 8,634× / 8,751×`**) | `14.23` (`Stage A`) / `6.59` (`Pure GP`) / `0.007` (`t=0` R@500) | **`75.6 ms/round`**, `R@5000 = 69.61%`; `StageB_aligned` beats `StageA` by `+2.7%` |
| **Real `1.09M` `PQ-32×8` Compression** *(vs. Synthetic `1B` ADC)* | **`33.23 MB`** (`16×`), **`Recall@500 = 0.4776`** (`94.9%` of FP16), **`18.2 ms`** | Exact FP16: `531.6 MB`, `0.5033` | *Note: `1B` IVF-PQ (`62.5M` scanned, `322 ms`) is synthetic ADC throughput; `1.09M` recall is real.* |

### 3.5 Training-Level Causal Ablations & Pretrained Encoder Study

<p align="center">
  <img src="assets/fig3_causal_ablations_and_retrieval.png" alt="Mechanistic Causal Proofs and Million-Scale Retrieval" width="100%">
</p>

1. **Training-Level 3D Crystal Pocket Proof (`98` real-3D BindingDB test targets, `ablation_3d_98real_test.json`)**:
   - All `98` real-3D targets ($K=0$): `v8-Full (s42) = 0.2387` (`s101 = 0.2409`) vs. trained `v8-No3D = 0.1920` (**`+0.0467`, cluster `CI [+0.0075, +0.0893]`, `p = 0.991`**).
   - Strictly double-disjoint **Unseen Scaffolds (`65` real-3D targets)**: **`v8-Full (s42) = 0.1819`** vs. trained `v8-No3D = 0.0763` (**`+0.1056` / `+138.4%` relative gain, cluster `CI [+0.0410, +0.1693]`, `p = 0.999`**).
   - *Honest Domain Boundary*: On BindingDB holo pockets, 3D geometry drives massive unseen-scaffold transfer; on noisy ultra-sparse binary HTS (LIT-PCBA), disabling 3D (`--zero-3d-pocket` or `v8-No3D`) prevents noisy apo/ensemble pocket priors from hurting binary calibration (`179 → 214 → 243` S2 hits).
2. **Matched-History Causal `ΔSAR` Verification (`v8_mechanistic_checks.json`)**:
   - Feeding **identical frozen-`v6` histories** to all models: at `K=4` (`276` assays), `v8-Full = 0.3379` vs. trained `v7-NoDeltaSAR = 0.3206` (**`+0.0173`, `p = 0.985`**); on **16 high-prior failures (`275` assays)**, **`v8-Full = 0.7142`** (`+0.0286` above `t=0`) vs. trained `v7-NoDeltaSAR = 0.6803` (**`+0.0340`, `CI [+0.0216, +0.0470]`, `p = 1.000`**).
3. **Controlled 14-Model Pretrained Encoder Ablation Summary** ([full report](docs/2026-12-29-molloop-v3.1-and-encoder-ablation.md)):
   - Self-supervised structure/SMILES encoders (`Uni-Mol`, `MolMetaLM`) lose quantitative SAR standalone (`-0.06` to `-0.07` ρ, `-4%` to `-11%` Activity Cliffs), while **pharmacophore-aligned `Ouroboros_M1c`** is the only standalone encoder beating `ECFP+MACCS` across all 9 metrics and pairs cleanly with `ECFP` inside `MolLoop v8`'s multi-view bottleneck.

---

## 4. Case Studies

<p align="center">
  <img src="assets/fig4_case_studies.png" alt="Real Experimental Case Studies" width="100%">
</p>

### Case 1: Ultra-Sparse 0-Positive Cold-Start Escape on Un-Downsampled LIT-PCBA (Scenario 2)

Starting from **10 DrugCLIP top-ranked false positives (0 known actives)** across real libraries up to **351,453 compounds**, `MolLoop v8` escapes blind failure traps where `DrugCLIP`, `Tanimoto GP-BO`, and `ENS` find **zero** hits—even under **strict `107`-target + `182K`-molecule zero-leakage (`v8-ZeroLeak`)**:

| LIT-PCBA Target (`*` = Strictly Unseen Protein) | Pool Size (`Actives`, Base Rate) | `DrugCLIP 3D` | `GP-BO` | `ENS` | **`v8-ZeroLeak` (+DC)** (`Scafs`, 1st Rd) | **`v8-No3D`** (`Scafs`, 1st Rd) | Key Mechanistic Takeaway |
|---|---:|---:|---:|---:|---:|---:|---|
| **`FEN1`** | `351,453` (`360`, `0.10%`) | `0` | `0` | `0` | **`35`** (`21 scafs`, **Rd 1**) | **`48`** (`22 scafs`, **Rd 1**) | Escapes 0/0/0 dead-end on Rd 1 (`351K` haystack!) |
| **`PKM2`** | `245,321` (`546`, `0.22%`) | `1` | `0` | `0` | **`30`** (`5 scafs`, Rd 7) | `3` (`3 scafs`, Rd 11) | 3D + BIC-BMA rescues deep-buried allosteric series |
| **`KAT2A*`** *(unseen)* | `343,438` (`194`, `0.06%`) | `0` | `0` | `1` | **`6`** *(SeqOnly **`9`**)* | **`15`** (`8 scafs`, **Rd 2**) | Unseen histone acetyltransferase, `0.06%` hit rate |
| **`TP53*`** *(unseen)* | `3,417` (`64`, `1.87%`) | `2` | `2` | `14` | **`17`** (`10 scafs`, Rd 4) | **`34`** (`20 scafs`, **Rd 1**) | `17×` DrugCLIP & `17×` GP-BO on unseen protein |
| **`ALDH1`** | `142,874` (`7,145`, `5.0%`) | `18` | `38` | `18` | **`54`** (`30 scafs`, **Rd 2**) | **`68`** (`42 scafs`, **Rd 1**) | Rapidly unlocks 42 distinct active scaffolds |
| **`VDR`** | `350,370` (`871`, `0.25%`) | `2` | `9` | `4` | `5` (`5 scafs`, **Rd 1**) | **`21`** (`15 scafs`, **Rd 1**) | `10.5×` DrugCLIP, `5.3×` ENS over `350K` mols |
| **`PPARG`** | `4,104` (`24`, `0.58%`) | `7` | `0` | `0` | `1` (`1 scaf`, Rd 5) | **`12`** (**`12 scafs`**, Rd 4) | **100% unique scaffold ratio** (`12/12` distinct cores!) |

### Case 2: Multi-Series Scaffold Hopping on Un-Downsampled DUD-E (`1.41M` Compounds)

In real medicinal chemistry, discovering **multiple distinct chemical series** (for IP freedom and backup series) is as critical as raw hit rate. Across all 101 DUD-E targets, `MolLoop v8-No3D BMA` beats dedicated `ENS` on **54 vs. 37 targets** (`10` ties, `+1.95` scaffolds/target, `p = 0.998`):

| DUD-E Target (Library Size) | `MolLoop v8-No3D` HitRate / **Scaffolds** | `ENS (ICML 2017)` HitRate / Scaffolds | `Tanimoto GP-BO` HitRate / Scaffolds | **Extra Active Scaffolds vs. `ENS`** |
|---|---:|---:|---:|---:|
| **`DRD3`** (`34,485` mols) | **`92.0%` / `39`** | `18.0%` / `7` | `72.0%` / `28` | **`+32` scaffolds** (`+74.0 pp` HR) |
| **`BRAF`** (`10,098` mols) | `98.0%` / **`42`** | `100.0%` / `24` | `94.0%` / `22` | **`+18` scaffolds** (at matched HR!) |
| **`AKT2`** (`7,012` mols) | **`92.0%` / `35`** | `76.0%` / `18` | `64.0%` / `19` | **`+17` scaffolds** (`+16.0 pp` HR) |
| **`ACES`** (`26,680` mols) | **`100.0%` / `45`** | `96.0%` / `31` | `90.0%` / `41` | **`+14` scaffolds** (`+4.0 pp` HR) |
| **`FGFR1`** (`8,835` mols) | **`100.0%` / `41`** | `100.0%` / `27` | `86.0%` / `30` | **`+14` scaffolds** (at `100%` HR!) |
| **`KIT`** (`10,611` mols) | **`100.0%` / `40`** | `82.0%` / `27` | `92.0%` / `33` | **`+13` scaffolds** (`+18.0 pp` HR) |
| **`VGFR2`** (`25,349` mols) | **`100.0%` / `39`** | `100.0%` / `27` | `92.0%` / `26` | **`+12` scaffolds** (at `100%` HR!) |
| **`EGFR`** (`35,567` mols) | **`100.0%` / `37`** | `100.0%` / `25` | `98.0%` / `24` | **`+12` scaffolds** (at `100%` HR!) |

### Case 3: Negative-Feedback Trajectory Divergence & Activity Cliff Resolution

- **Cumulative DMTA Trajectories (Fig. 4C)**: On 78 unseen BindingDB targets over 25 rounds, stripping negative feedback (`MolLoop PosOnly`: `9.4` hits / `37.6%`) drops performance **below** `Tanimoto GP-BO` (`10.0` hits / `39.9%`), whereas full positive+negative **`MolLoop v8-ENS`** climbs steadily to **`11.8` hits (`47.2%`, `s42: 12.2` hits / `48.7%`)**—with the exact same `-9.41 pp` negative-feedback causality reproduced on strict `2021–2026` Temporal data (`70.82%` vs. `61.41%`, `p = 1.000`).
- **Unbiased MUV Zero-Overlap (`17` assays, inset of Fig. 4C)**: `Tanimoto GP-BO` stalls at `0.53` hits in 25 rounds (`2.1%`), while `MolLoop v8-UCB` discovers **`2.67` hits (`10.7%`, `5.03×` GP)**.
- **Activity Cliffs (`119` unseen targets, Tanimoto ≥ 0.55, ≥ 30× shift)**: `MolLoop v8-Full` achieves **`78.93 ± 0.80%`** (`s42: 79.62%`) vs. `Tanimoto GP-BO 73.16%` (`+5.77 pp`, `p >= 0.999`) and `MolLoop PosOnly 70.3%` (`+8.6 pp`, `p = 1.000`).

### Case 4: Congeneric Lead Optimization & Zero-Shot Multi-Objective Selectivity (Fig. 4D)

- **Congeneric Lead-Opt DMTA (`80` real BindingDB series, starting from 5 weak $\mu\text{M}$ hits)**: Over 15 optimization rounds, `MolLoop v8-UCB` boosts potency by **`+2.315 ± 0.014` $\Delta\text{pActivity}$** (`> 200×` affinity gain, **`92.9%` nanomolar lead discovery rate**, mean best `pAct = 8.74`) vs. `Tanimoto GP-BO +2.216` and `RF-AL +2.197`.
- **Zero-Shot Multi-Objective Optimization (`40` real target + toxicity/off-target pairs)**: Without training any multi-objective head, linearly composing standardized assay posteriors $S_{\text{MPO}} = z(S_{\text{target}}) - 0.7\,z(S_{\text{off-target/tox}})$ maintains/increases selective safe hit rate (**`22.79%`** vs. `SingleObj 22.59%` and `GP-BO MPO 14.13%`, `p = 1.000`) while slashing off-target/toxicity liabilities by **`-9.2 pp` (`62.6% → 53.5%`)**!

---

## 5. Training, Evaluation & Inference Scripts

### 5.1 Installation & Verification

```bash
git clone https://github.com/wudejian789/MolLoop.git
cd MolLoop

# Create Python 3.11+ environment with PyTorch >= 2.7 & RDKit >= 2024.9
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[test]"

# Verify all 13 unit tests (stereochemistry, 4-mer homology, tied-value permutation invariance,
# temporal threshold causality, unified ENS/prediction GP variance identity, and v8 gradients)
pytest -q
```

### 5.2 Training Scripts (`MolLoop v8`, Single-Stage Zero-GRPO)

Ready-to-run shell scripts are provided in [`scripts/`](scripts/):

```bash
# 1. Flagship MolLoop v8-Full (ECFP+Ouroboros + ESM2-650M + 3D Crystal Pockets, 8.74M params)
bash scripts/train_v8_full.sh 42 artifacts/stage1-v8-full-s42
bash scripts/train_v8_full.sh 101 artifacts/stage1-v8-full-s101
bash scripts/train_v8_full.sh 202 artifacts/stage1-v8-full-s202

# 2. Sequence-Only / Pocket-Free Flagship (recommended for sparse HTS / LIT-PCBA & DUD-E)
bash scripts/train_v8_no3d.sh 42 artifacts/stage1-v8-no3d-s42

# 3. Strict 107-Target + 182K-Molecule Zero-Leakage LIT-PCBA Model
bash scripts/train_v8_zero_litpcba.sh artifacts/litpcba-full artifacts/stage1-v8-zero-litpcba

# 4. 100% Causal Record-Level Temporal Model (Train/Valid/Thresholds/ESM2-PCA <= 2020)
bash scripts/train_v8_temporal.sh artifacts/stage1-v8-temporal
```

> **Minimal Pure-ECFP Quickstart (Zero External Pretrained Embeddings Required)**:
> ```bash
> python -m molloop.train_stage1 \
>   --data artifacts/bioassay-v1 \
>   --use-delta-sar --use-adaptive-delta-sar --use-asym-neg \
>   --use-surprise-gate --use-pre-exp-surprise --use-gated-fail-query \
>   --use-decoupled-xt-head --use-domain-kernel --exclude-hist-neg-from-cand \
>   --p-binarize-cont 0.0 --n-bg-decoys 24 --bg-decoy-weight 0.25 \
>   --context-delta-weight 0.30 --iso-weight 0.10 --cross-target-weight 0.25 \
>   --t0-intra-weight 0.35 --ema-decay 0.995 --steps 2700 --bf16 \
>   --output artifacts/stage1-v8-ecfp
> ```

### 5.3 Evaluation Scripts

Run the complete benchmark suite (Validation Policy Lock $\to$ 368-Assay Unseen Test $\to$ 1.09M ZCA Retrieval $\to$ Lead-Opt / MPO / PQ-32×8 $\to$ Temporal 2021–2026 $\to$ LIT-PCBA $\to$ DUD-E):

```bash
bash scripts/eval_v8_suite.sh \
  artifacts/stage1-v8-full-s42/best.pt \
  artifacts/stage1-v8-no3d-s42/best.pt \
  artifacts/stage1-v8-zero-litpcba/best.pt \
  artifacts/stage1-v8-temporal/best.pt
```

### 5.4 Inference Scripts & Python API (`Zero Fine-Tuning`)

#### A. Command-Line Inference (`python -m molloop.infer`)

```bash
# Zero-shot open-loop screening (t = 0) from SMILES + protein sequence
python -m molloop.infer \
  --checkpoint artifacts/stage1-v8-full-s42/best.pt \
  --candidates candidates.smi \
  --target-seq target.fasta \
  --assay-type continuous \
  --acquisition greedy \
  --output ranked_t0.csv

# Closed-loop screening (t >= 1) using historical positives AND experimental failures (MolLoop-ENS)
python -m molloop.infer \
  --checkpoint artifacts/stage1-v8-full-s42/best.pt \
  --candidates candidates.smi \
  --history lab_feedback.csv \
  --target-seq target.fasta \
  --assay-type continuous \
  --acquisition ens \
  --remaining-budget 10 \
  --output ranked_round_t.csv

# Sparse binary HTS screening (recommended: --zero-3d-pocket --acquisition ucb)
python -m molloop.infer \
  --checkpoint artifacts/stage1-v8-no3d-s42/best.pt \
  --candidates hts_library.smi \
  --history hts_feedback.csv \
  --assay-type binary \
  --acquisition ucb \
  --zero-3d-pocket \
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

predictor = MolLoopPredictor.from_checkpoint("artifacts/stage1-v8-full-s42/best.pt")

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
print(ranked[0])  # {'rank': 1, 'canonical_smiles': ..., 'acq_score': ..., 'mean': ..., 'std': ...}

# 2. Zero-shot Multi-Objective Optimization (on-target +1.0, toxicity -0.5)
mpo_ranked = predictor.predict_mpo(
    candidates,
    objectives=[
        {"name": "on_target", "weight": +1.0, "history": history, "target_sequence": "MKTAY...", "is_continuous": True},
        {"name": "toxicity",  "weight": -0.5, "history": [("CC(=O)Oc1ccccc1C(=O)O", 0.0)], "target_sequence": None, "is_continuous": False},
    ],
)
```

Try the standalone smoke demo immediately (no checkpoint required):
```bash
python scripts/infer_demo.py --demo-random-init
```

---

## 6. Repository Structure & Technical Reports

```text
MolLoop/
├── assets/                          # Publication-grade architecture, benchmark, ablation & case-study figures
├── docs/                            # Milestone reports & full MolLoop v8 audit/results archive
│   ├── 2026-12-31-molloop-v8-nmi-final.md
│   ├── 2026-12-31-molloop-v7-nmi-final.md
│   ├── 2026-12-30-molloop-v6-nmi-master.md
│   ├── 2026-12-29-nmi-baselines-litpcba-and-generation.md
│   └── 2026-12-29-molloop-v3.1-and-encoder-ablation.md
├── molloop/
│   ├── chemistry.py                 # Stereochemistry-preserving standardization, Murcko scaffolds, 4-mer containment
│   ├── model.py                     # MolLoop v8 architecture (MultiView, Context Psi, 4-View GP, Adaptive DeltaSAR, BIC-BMA ENS)
│   ├── losses.py                    # Unified Stage 1 ranking/contrastive + calibrated NLL/BCE + Context-Delta + Isotropy losses
│   ├── data.py                      # Leak-free BioAssayCorpus, strict temporal thresholds, tied-value average-rank feedback
│   ├── train_stage1.py              # Single-stage unified in-context pretraining (v8 flagship)
│   ├── infer.py                     # Zero-fine-tuning Python API & CLI (t=0, closed-loop t>=1, zero-shot MPO)
│   ├── baselines.py                 # Tanimoto GP-BO, RF-AL, PosOnly, MolLoop counterfactual ablations
│   ├── external_baselines.py        # Controlled P0 baselines: ADKF-IFT, MHNfs, ActFound, AssayFormer-Mol
│   ├── diagnose_nmi.py              # Double-disjoint scaling, Activity Cliffs, 0-pos falsification, closed-loop BDB/HTS/MUV
│   ├── benchmark_retrieval.py       # 1.09M two-stage ZCA-whitened MIPS + aligned Stage B retrieval
│   ├── benchmark_nmi_realworld.py   # Strict Temporal 2021-2026, Lead-Opt DMTA, Zero-Shot MPO, PQ-32x8 scaling
│   ├── benchmark_vs_libraries.py    # Un-downsampled LIT-PCBA (15 tgts, real 3D DrugCLIP) & DUD-E (101 tgts)
│   ├── closed_loop_generation.py    # Manifold-projected closed-loop de novo generation via PureOuroborosGenerator
│   └── audit.py                     # Automated zero-leakage auditor (sequences, 4-mer homology clusters, assays)
├── scripts/                         # Ready-to-run v8 training, evaluation, and inference demo scripts
├── tests/
│   └── test_molloop.py              # 13 unit & mechanistic invariant tests (100% passing)
├── pyproject.toml
└── LICENSE                          # MIT License
```

---

## Citation & License

Released under the [MIT License](LICENSE). If you find **MolLoop** useful in your research, please cite:

```bibtex
@misc{molloop2026,
  title   = {MolLoop: A Minimalist Closed-Loop In-Context Foundation Model for Feedback-Driven Molecular Discovery},
  author  = {Wu, Yifan and MolLoop Contributors},
  year    = {2026},
  url     = {https://github.com/wudejian789/MolLoop}
}
```
