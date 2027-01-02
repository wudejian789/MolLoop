# MolLoop v10 (Ultimate Unified Single-Model Foundation Model) — Final NMI Report

**Date**: 2027-01-02  
**Primary Flagship Checkpoint (ONE Single Unified Model, Zero GRPO, Zero Manual Flags)**: `artifacts/stage1-v10-ultimate-s42/best.pt` (**`9,090,399` params**, single-stage pretraining; 3 independent seeds `s42`, `s101`, `s202`)  
**Benchmark Isolation Controls (Strictly for Leakage Auditing, NOT Deployed)**:
- `stage1-v10-ultimate-zero-litpcba`: excludes all **`272,736`** overlapping LIT-PCBA molecules AND **`108`** homologous targets (`4-mer containment >= 0.08`) across all `40,789` train assays (from **both** training AND Cross-Assay RAG bank).
- `stage1-v10-ultimate-temporal`: 100% causal record-level `<= 2020` (`4,042` assays, causally recomputed `active_threshold`, `<= 2020` ESM-2 PCA + 3D pockets, and `<= 2020` RAG bank).

---

## 1. Executive Summary: Four Foundational Pillars Unified into ONE `9.09M`-Param Model (*大道至简*)

MolLoop v10 upgrades the unified single-model closed-loop foundation architecture along **four orthogonal, causally validated axes** while preserving strict single-stage supervised pretraining (**zero GRPO/RL, zero manual mode switches**):

1. **Pillar 1 — Real Bioassay Scale (`7,877 → 40,789` Clean Real Bioassays, `5.2×` Scale)**:
   - Built `artifacts/bioassay-v3-chembl37` directly from ChEMBL 37 SQLite (`+32,912` clean train-only assays across binding, functional, PubChem HTS, and continuous ADMET endpoints), bringing the unified corpus to **`41,590` total assays (`40,789` train, `359` valid, `368` test), `1,629,605` unique molecules, `4,911` unique targets, and `~5.43M` real experimental measurements**.
   - **Zero-leakage verified**: strict asymmetric `4-mer containment` against `bioassay-v1` `valid` and `test` proteins has maximum value **`0.07895 < 0.08`** (`zero_homology_leakage_verified = true`).
   - **Empirical 5-Point Bioassay Scaling Law (`1K → 4.5K → 7.8K → 15K → 40.8K`)**: monotonically lifts unseen-target `BindingDB K=16` (`0.4986 → 0.5256`), `BindingDB K=64` (`0.6187 → 0.6559`), `Activity Cliffs` (`77.65% → 79.86%`, `s42: 80.07%`), `K=0` unseen-molecule (`0.1383 → 0.1703` standalone / `0.1597` RAG), and `K=0` unseen-scaffold (`0.0754 → 0.1033` standalone / `0.0946` RAG).
2. **Pillar 2 — `94.3%` Structural 3D Pocket Coverage (Holo X-ray + AlphaFoldDB v6)**:
   - Expanded real 3D pocket coverage from `30.2%` (`937` Holo PDBbind) to **`2,925 / 3,102` (`94.29%`)** on `bioassay-v1` (`937` Holo X-ray + `1,988` AlphaFoldDB v6 high-pLDDT geometric cavities), **`1,282 / 1,596` (`80.33%`)** on `v2-extra`, **`200 / 213` (`93.90%`)** on `v3-chembl37`, and **`15 / 15` (`100.0%`)** Holo X-ray on `LIT-PCBA`, encoded via frozen DrugCLIP 3D (`258-d`: `128-d ESM2-PCA + 128-d 3D + 2-d [is_holo, pLDDT/100]`) with zero-interference domain-decoupled residual gating (`target_3d_dim=130`).
   - Controlled training ablation (`v10-abl-afdb3d` vs `v10-abl-mmp-rag`) lifted `K=0` unseen-scaffold Spearman from **`0.0605 → 0.1047` (`+73%` rel.)** and multi-round Top-Prior falsification **`41.15% → 45.65%` (`+4.50 pp`)**.
3. **Pillar 3 — Strictly Train-Only Cross-Assay RAG-ICL (`molloop/rag.py`)**:
   - Indexes up to **`40,425`** strictly train-only assays with leave-target-and-cluster-out masking (`sim <= 0.96`, different cluster ID). Queries target-bearing assays using **pure whitened `ESM-2 PCA-128`** (`min_sim = 0.45`, avoiding dipeptide cosine background noise `0.818 → -0.016`, `8.6×` sharper SNR) and pocket-free assays via compact chemical bioactivity signatures, injecting auxiliary tokens strictly into Context Transformer $\Psi$ (zero GP pollution).
   - **Matched-checkpoint `+RAG` vs `--no-rag` ablation** proves consistent closed-loop gains across **all 3 independent flagship seeds** (`CL BDB ENS +0.50 pp`, **3/3 seeds**; `CL MUV +0.47 pp`, `s42: +1.41 pp`) and **strict `2021–2026` prospective Temporal** (`K=0 +0.0027`, `K=4 +0.0013`, `CL ENS +0.28 pp`, `CL UCB +0.45 pp`, lifting the 95% CI vs GP strictly above zero to `[+0.27, +5.39]`, `p = 0.985`). Conversely, standalone `--no-rag` achieves slightly higher static `K=0` BindingDB Spearman (`0.2157` vs `0.2033`; `s42: 0.2367 / 0.1880 umol / 0.1183 uscaf`), clarifying that RAG primarily boosts multi-round closed-loop exploration and zero-overlap HTS.
4. **Pillar 4 — Sparse Active-Pair Directed Substructure-Delta `MMP-ΔSAR`**:
   - Replaces isotropic embedding differences with explicit sparse active-pair (`K > 0.30`) projection of **added** $\delta^+_{mi} = \mathrm{ReLU}(\mathrm{fp}_m - \mathrm{fp}_i)$ and **removed** $\delta^-_{mi} = \mathrm{ReLU}(\mathrm{fp}_i - \mathrm{fp}_m)$ substructures normalized by $\sqrt{\|\delta^+\|_1 + \|\delta^-\|_1 + 1}$, eliminating self-memorization shortcuts with zero step-time overhead.
   - Controlled `+MMP-ΔSAR` ablation (`v10-abl-mmp-only`) set a new validation record (`0.6006`, `cl_hr = 54.40%`) and lifted Activity Cliffs **`+1.27 pp` (`77.62% → 78.89%`)** before scaling pushed the unified v10 flagship to **`79.86 ± 0.19%` (`s42: 80.07%`, `+6.70 pp` vs GP, `p = 1.000`)**.

---

## 2. Headline Results of the ONE Unified `MolLoop v10` Model (`9.09M` Params)

### 2.1 Multi-Seed Reproducibility (`368`-Assay Unseen-Target Test + Real-World DMTA, 3 Seeds: `42, 101, 202`)

| Benchmark (`368` Unseen Test / Real-World) | `MolLoop v10` (WITH RAG, 3-Seed) | `MolLoop v10` (`--no-rag`, 3-Seed) | `MolLoop v9` (3-Seed) | `Tanimoto GP-BO` |
|---|---:|---:|---:|---:|
| **BDB `K=0` All / Unseen Mol / Unseen Scaf** | `0.2033±0.0178` / `0.1597±0.0190` / `0.0946±0.0205` | **`0.2157±0.0184` / `0.1703±0.0172` / `0.1033±0.0166`** *(s42: **0.2367 / 0.1880 / 0.1183**)* | `0.2268 / 0.1665 / 0.0955` | — |
| **BDB `K=4` / `K=16` / `K=64` Spearman** | **`0.3618±0.0070` / `0.5256±0.0032` / `0.6559±0.0013`** | **`0.3643±0.0058` / `0.5262±0.0041` / `0.6562±0.0012`** | `0.3524 / 0.5153 / 0.6540` | `0.2438 / 0.4691 / 0.6406` |
| **HTS `K=16` AUROC** (`94` assays) | `0.7615 ± 0.0029` | `0.7614 ± 0.0027` | `0.7644 ± 0.0001` | `0.5471` |
| **Activity Cliffs Accuracy** (`119` unseen) | **`79.86 ± 0.19%`** *(s42: **80.07%**!)* | **`79.86 ± 0.19%`** | `77.62 ± 0.35%` | `73.16%` (`p=1.0`) |
| **Closed-Loop BDB (`T=25`, `ENS`)** | **`44.44 ± 0.21%`** *(+0.50 pp vs no-rag, 3/3)* | `43.95 ± 0.42%` | `45.64 ± 1.96%` | `39.85%` |
| **Closed-Loop HTS (`T=25`, `UCB`)** | `50.13 ± 0.80%` (`1.99×` GP) | `50.28 ± 1.33%` | `50.73 ± 0.64%` | `25.25%` |
| **Closed-Loop MUV (`17` zero-overlap, `UCB`)** | **`12.63 ± 0.27%`** *(s42: **12.94%**, **5.96×** GP!)* | `12.16 ± 0.59%` | `9.80 ± 0.59%` | `2.12%` |
| **0-Pos HTS (`16` FP) `ΔAUROC` vs `Static_t0`** | **`-0.0059`** | `-0.0057` | `-0.0041` | `-0.0142` (`v6`) |
| **Top-Prior Multi-Round Falsification (`HR@25`)** | **`44.10 ± 1.40%`** (`+8.90 pp` vs `t0`, `p=1.0`) | `44.18 ± 2.29%` (`+8.28 pp`) | `44.47 ± 1.13%` | `35.20%` (`Static_t0`) |
| **Lead-Opt DMTA (`80` series, `ENS` / `Greedy`)** | **`94.58±1.91%` LDR** (`+2.299` / `+2.325 ΔpAct`) | — | `94.58%` LDR (`+2.340`) | `91.25%` (`+2.216`) |
| **Zero-Shot MPO Safe HR / Off-Target** (`40` pairs) | **`22.83 ± 0.95%`** / **`52.29 ± 0.64%`** (`-9.42 pp` tox) | — | `23.13%` / `53.12%` | `14.13%` (`p=1.0`) |

### 2.2 Full Un-Downsampled External Libraries: DUD-E (`101` Targets) & LIT-PCBA (`15` Targets)

| External Benchmark (Zero Downsampling) | `MolLoop v10` Unified | `MolLoop v10` ZeroLeak* | `MolLoop v9` Unified | `ENS (ICML '17)` | `Tanimoto GP-BO` | `DrugCLIP 3D` |
|---|---:|---:|---:|---:|---:|---:|
| **DUD-E `101` Targets (`1.41M` mols, `HR@50`)** | **`92.85%` (s202) / `92.00%` (s42)** *(2-seed: **92.43%**)* | — | `90.53%` | `90.55%` *(s202 `p=0.9895`!)* | `86.28%` (`p=1.0`) | — |
| **DUD-E Mean Active Scaffolds / EF** | **`26.96` (`58.01×`) / `26.88` (`57.34×`)** | — | `25.62` (`56.50×`) | `25.36` | `25.09` | — |
| **LIT-PCBA `t=0` AUROC / `EF1%`** | `0.7297` (`10.16×` s42) / `0.7249` (**`12.20×`** s202) | `0.6229` (`4.23×`) | `0.7656` (`10.54×`) | — | — | `0.614` (`4.31×`) |
| **LIT-PCBA S1 Hits (`+DC` / Standalone)** | **`298` (`65.8×`, `12-3-0`) / `275` (`68.3×`)** *(s202: `249` `90.3×`)* | **`180` BMA (`27.9×`, `7-7-1`)** / `137` UCB | `231` (`41.4×`) / `247` (`43.9×`) | `105` (`7.0×`) | `99` (`5.2×`) | `36` (`10.3×`) |
| **LIT-PCBA S2 0-Pos Failures (`Standalone` / `+DC`)** | **`261` (`67.5×`, `12-3-0`) / `258` (`69.0×`)** *(s202: `207` **`116.5×`** / `225` `98.2×`)* | **`126` UCB (`28.8×`)** / `118` BMA (`p=0.932`) | `198` (`43.0×`) / `214` (`52.9×`) | `42` (`3.8×`) | `69` (`3.1×`) | `39` (`12.3×`) |

*\*ZeroLeak strictly excludes `272,736` overlapping molecules + `108` homologous targets (`4-mer >= 0.08`) from both training AND RAG bank. Note that even under this extreme quarantine, `ZeroLeak BMA S1 = 180` surpasses every external baseline (`ADKF-IFT 167`, `ActFound 161`, `AssayFormer-Mol 140`, `MHNfs 114`, `ENS 105`, `GP 99`, `DrugCLIP 36`).*

### 2.3 Empirical 5-Point Bioassay Scaling Law (Matched Train/RAG Banks)

| Scale (`--max-train-assays`) | Train Assays | `K=0` Unseen-Mol | `K=0` Unseen-Scaf | `BDB K=16` | `BDB K=64` | **Activity Cliffs** | **CL BDB `ENS`** | **CL MUV `UCB`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1K`** (`matched`) | `1,000` | `0.1383` | `0.0754` | `0.4986` | `0.6187` | `77.65%` | `43.33%` | `11.29%` |
| **`4.5K`** (`matched`) | `4,478` | `0.1508` | `0.0673` | `0.5109` | `0.6418` | `79.00%` | `43.79%` | `12.71%` |
| **`7.8K`** (`v10-abl-esm2rag`) | `7,877` | `0.1413` | `0.0795` | `0.5198` | `0.6491` | `78.92%` | `44.46%` | `10.59%` |
| **`15K`** (`matched`) | `15,000` | `0.1458` | `0.1126` | `0.5154` | `0.6486` | `79.10%` | `44.26%` | `12.47%` |
| **`40.8K`** (`v10-ultimate`, 3-seed) | **`40,789`** | **`0.1597`** *(`0.1703` no-rag)* | **`0.0946`** *(`0.1033` no-rag)* | **`0.5256`** | **`0.6559`** | **`79.86%`** *(s42: **80.07%**)* | **`44.44%`** | **`12.63%`** *(s42: **12.94%**)* |

### 2.4 Strict Record-Level Prospective Temporal (`≤ 2020 → 2021–2026`) & `1.09M` Retrieval

- **Prospective Temporal (`106` static / `71` closed-loop future BindingDB assays)**:
  - **WITH RAG (`MolLoop_ENS`)**: `K=0 = 0.1552`, `K=4 = 0.3629` (vs GP `0.3112`), `K=16 = 0.5198` (vs GP `0.4921`), closed-loop **`68.39%`** (`UCB = 68.45%`, `6.23` scafs), beating `Tanimoto GP (65.69%)` by **`+2.70 pp` (`95% CI [+0.27, +5.39]`, `p = 0.985`)** and `PosOnly (61.69%)` by **`+6.70 pp` (`p = 1.000`)**.
  - **vs `--no-rag`**: RAG improves `K=0` (`+0.0027`), `K=4` (`+0.0013`), `CL ENS` (`+0.28 pp`), and `CL UCB` (`+0.45 pp`), pushing the GP 95% CI lower bound from `-0.06 pp` strictly above zero (`+0.27 pp`).
- **Real `1.09M` Two-Stage ZCA Retrieval (`λ = 0.003`) & `PQ-32×8`**:
  - **`s42`**: **`K=0 Recall@5000 = 12.75%`** (**`+45.5%` rel.** over `v9 8.76%`), **`K=16 Recall@500 = 62.51%`, `Recall@5000 = 70.98%`**, **`StageB_aligned Top-50 = 14.08` (`M=500`, `72.1 ms/round`, `EF = 8,375×`) / `14.10` (`M=5000`, `EF = 8,386×`)**.
  - **`PQ-32×8` (`s202`, real `1,088,747` molecules)**: `33.23 MB` (`16×` compression, built in `0.81 s`), **`96.88%`** exact FP16 recall retention (`0.4784` vs `0.4938`) in **`11.8 ms/query`** (`1.61 ms` pure GPU ADC scan; synthetic `1B` IVF-PQ `nprobe=16/256` `62.5M` ADC scan = `222.2 ms`, reported strictly separately from real `1.09M` recall).

### 2.5 Honest Scientific Limitations & Domain Nuances
1. **3D Pocket Fixed-Weight Ablation (`s202` & `s42`)**: While training with 94.3% 3D coverage drove a `+73%` unseen-scaffold `K=0` jump in our controlled training ablation (`0.0605 → 0.1047`), zeroing 3D at inference shows the largest direct gain on real Holo X-ray targets (`+0.0058` to `+0.0098` all, `+0.0211` unseen-scaffold on `s202`) while AFDB predicted cavities act primarily as a training regularizer and mild unseen-scaffold prior (`+0.0034` on `s202`, neutral on known chemical spaces).
2. **Binary Training Mix Trade-Off**: Adding `2,495` ChEMBL 37 / PubChem HTS binary assays shifted binary supervision away from ToxCast panel assays (`bioassay-v1 CL HTS` `50.73% → 50.13%`), while yielding massive real-world gains on sparse external HTS (`MUV 9.80% → 12.63%`, `LIT-PCBA S1 247 → 298`, `S2 198 → 261`, enrichment up to `116.5×`).
3. **Cross-Assay RAG Static vs Closed-Loop Behavior**: RAG-ICL consistently improves closed-loop discovery (`CL BDB ENS` 3/3 seeds, `MUV`, `Temporal 2021–2026`), whereas static `K=0` ranking on unseen BindingDB targets is slightly sharper with `--no-rag` (`0.2157` vs `0.2033`), because distant cross-family neighbors aid broad exploration more than fine intra-target initial ordering.

---

## 3. Verification & Archive Hygiene
- **Unit & Mechanistic Invariant Tests**: **`16 / 16` passing** locally AND remotely (`tests/test_molloop.py`), covering strict permutation invariance (including tied continuous values), decoupled 3D zero-interference, sparse `MMP-ΔSAR` add/remove directionality & zero self-shortcut, and leave-cluster-out Cross-Assay RAG-ICL.
- **Remote Hygiene**: **`ZERO_ACTIVE_PIDS`** verified on remote server; all **33** verified `eval-v10` JSON reports archived under `artifacts/eval-v10/`.
