# MolLoop v9: Unified Single-Model Closed-Loop Foundation Model — Final NMI Report

**Date**: 2026-12-31  
**Primary Flagship Checkpoint (ONE Single Unified Model, Zero GRPO, Zero Manual Flags)**: `artifacts/stage1-v9-unified-s42/best.pt` (**`8,739,295` params** — **+0 added parameters** over `v8` — `step 2700`, **all-time project record validation score `0.5996`**; multi-seed replicates `s101`, `s202`)  
**Benchmark Isolation Controls (Strictly for Leakage Auditing, NOT Deployed)**: `stage1-v9-zero-litpcba` (strict `4-mer containment >= 0.08` excluding `107` homologous targets + `182,114` LIT-PCBA molecules, `val_score = 0.5747`), `stage1-v8-temporal` (100% causal record-level `<= 2020` train/valid/thresholds + `<= 2020` ESM2 PCA)

---

## 1. Executive Summary: Unifying `Full` and `No3D` into ONE Single All-Round Flagship (*大道至简*)

Previously, `v8` exhibited two clean architectural imperfections:
1. **3D-vs-HTS Domain Interference**: Coupling 3D crystal pocket gradients directly into the shared sequence encoder (`TargetEncoder`) caused `v8-Full` to trail `v8-No3D` on noisy sparse HTS (LIT-PCBA `210/179` vs `280/243`) and DUD-E (`87.27%` vs `88.55%`), forcing users to maintain two checkpoints (`Full` vs `No3D`) or manually toggle `--zero-3d-pocket`.
2. **In-Sample `Q_t` Leakage in Schwarz BIC-BMA**: Evaluating the BIC Bayes Factor on context-adapted `prior_mean` ($Q_t$) rather than the strictly out-of-sample pre-experiment $t=0$ prior ($Q_0$) inflated $w_{\text{BMA}}$ on target-free DUD-E assays, costing `~2–3 pp` in HitRate@50.

**`MolLoop v9` resolves BOTH issues with ZERO added parameters (`8,739,295` params):**
- **Zero-Interference Domain-Decoupled 3D Residual Branch (`--use-decoupled-3d`)**: Automatically gates 3D crystal pockets strictly to continuous holo-structure assays (`has_3d = has_3d * assay_is_cont`), detaches `c_seq` inside the 3D residual fusion `fused = out_norm_3d(c_seq.detach() + g_3d * c_3d)`, and routes all binary HTS and sequence-only targets through the exact identity `c_seq`.
- **Strictly Out-of-Sample Pre-Experiment $t=0$ Prior in BIC-BMA**: Computes Schwarz BIC log-likelihood strictly using `prior_t0_mean` (before observing $\mathcal{H}_t$), eliminating in-sample $Q_t$ overfitting with zero added parameters.

### Headline Results of ONE Single Unified Checkpoint (`MolLoop v9`)
- **All-Time Record Validation Score**: **`0.5996`** (`cont_rho = 0.5083`, `bin_auroc = 0.7908`, `cl_hit_rate = 53.00%`), surpassing `v6 (0.5941)`, `v7 (0.5946)`, `v8-Full (0.5964)`, and `v8-No3D (0.5925)`.
- **All-Time Record Full 101-Target Un-Downsampled DUD-E (`1.41M` mols)**: **`90.53%` HitRate@50 / `56.50×` EF / `25.62` scaffolds** — **beating dedicated `ENS (ICML 2017)` (`90.36% / 56.34× / 25.08`) on ALL THREE metrics** and beating `Tanimoto GP-BO (84.65%)` by **`+5.88 pp` (`CI [+3.60, +8.48]`, `p = 1.0000`)**.
- **All-Time Record LIT-PCBA Zero-Shot AUROC (`0.7656`, `EF1% = 10.54×`) & Undefeated S2 (`11-4-0`, `p = 1.0000`) — Zero Manual Flags**: S1 **`247` standalone hits** (`12/15`, `+37` over `v8-Full`, `6.86×` DrugCLIP, `2.49×` GP-BO, `p = 1.0000`); S2 pure 0-positive failure start **`214` hits (+DC) / `198` standalone** (`+35` over `v8-Full`, `5.49×` DrugCLIP, `3.10×` GP-BO, `5.10×` ENS, `p = 1.0000`).
- **All-Time Record Congeneric Lead-Opt DMTA (`80` real BindingDB series, 3-seed)**: **`MolLoop_ENS = +2.3395 ± 0.0005 ΔpActivity`** (`p = 0.989` vs `GP-BO +2.2161`), **`MolLoop_UCB = +2.3351 ± 0.0102` (`94.58% ± 1.44%` nM lead rate; `s42: 96.25%`)**.
- **All-Time Record Zero-Shot MPO Selectivity & Safety (`40` pairs, 3-seed)**: **`23.13% ± 0.63%`** selective safe hits (beating both `SingleObj 22.46%` and `GP-BO MPO 14.13%`, `p = 1.000`) while cutting off-target/toxicity liabilities by **`-9.05 pp` (`62.17% → 53.12%`)**.
- **1.09M Real Compound Retrieval & `PQ-32×8`**: **`StageB_aligned = 14.564`** Top-50 hits (`EF = 8,482.1×`, `R@5k = 69.20%`); real `1.09M` `PQ-32×8` achieves **`95.31%`** FP16 recall retention (`33.2 MB`, `18.17 ms/query`).
- **98 Real-3D BindingDB Targets**: All 3 unified seeds (`0.2141 / 0.2226 / 0.2377`, mean **`0.2248`**) outperform trained `No3D (0.1920)` (`+0.0328`) and zero-3D inference (`0.2025`), confirming decoupled 3D preserves crystal-pocket transfer on continuous affinity without hurting sparse HTS.

---

## 2. Multi-Seed Reproducibility (3 Independent Seeds: `42, 101, 202`)

| Benchmark (`368`-Assay Unseen Test / Real-World) | `MolLoop v9` Unified (3-Seed `mean ± std`) | Per-Seed (`42 / 101 / 202`) | Strong Baseline (`Tanimoto GP`) |
|---|---:|---|---:|
| **BDB `K=0` All / Unseen Mol / Unseen Scaf** | `0.2268±0.0087` / `0.1665±0.0096` / `0.0955±0.0027` | `all: 0.2170 / 0.2302 / 0.2333` | `v8-No3D uscaf: 0.0729` |
| **BDB `K=4` / `K=16` / `K=64` Spearman** | **`0.3524±0.0010`** / `0.5153±0.0014` / `0.6540±0.0013` | `K=4: 0.3530 / 0.3513 / 0.3530` | `0.2438 / 0.4691 / 0.6406` |
| **HTS `K=16` / `K=64` AUROC** (`94` assays) | **`0.7644±0.0001`** / `0.7714±0.0009` | `K=16: 0.7644 / 0.7645 / 0.7643` | `0.5471 / 0.6034` |
| **Closed-Loop BDB (`T=25`, val-locked `ENS`)** | `45.64% ± 1.96%` (`s42: 47.90%`) | `47.90% / 44.31% / 44.72%` | `39.85%` |
| **Closed-Loop HTS (`T=25`, val-locked `UCB`)** | **`50.73% ± 0.64%`** (`2.01×` GP) | `51.20% / 51.00% / 50.00%` | `25.25%` |
| **Closed-Loop MUV (`17` zero-overlap, `UCB`)** | **`9.80% ± 0.59%`** (`4.62×` GP) | `9.88% / 10.35% / 9.18%` | `2.12%` |
| **Activity Cliffs Accuracy** | `77.62% ± 0.35%` (`+4.46 pp` vs GP) | `77.43% / 77.41% / 78.03%` | `73.16%` |
| **0-Pos HTS (`16` FP) `ΔAUROC` vs `Static_t0`** | **`-0.0041 ± 0.0008`** (`3.5×` tighter than `v6`) | `-0.0047 / -0.0031 / -0.0044` | `-0.0142` (`v6`) |
| **Top-Prior Multi-Round Falsification (`HR@25`)** | **`44.47% ± 1.13%`** (`+8.50±0.93 pp` vs `t0`, all `p=1.0`) | `44.05% / 43.60% / 45.75%` | `35.97%` (`Static_t0`) |
| **Lead-Opt DMTA `ΔpActivity` (`ENS` / `UCB`)** | **`+2.3395±0.0005`** / **`+2.3351±0.0102`** | `ENS: 2.3391 / 2.3394 / 2.3400` | `+2.2161` (`p=0.989`) |
| **Lead-Opt nM Discovery Rate (`UCB`)** | **`94.58% ± 1.44%`** | **`96.25%`** / `93.75%` / `93.75%` | `91.25%` |
| **Zero-Shot MPO Safe Hit Rate / Off-Target** | **`23.13%±0.63%`** / **`53.12%±1.19%`** | `Safe: 22.50 / 23.75 / 23.13%` | `14.13%` (`GP`, `p=1.0`) / SingleObj `62.17%` tox |

---

## 3. Verification & Artifact Archive

- **Unit Tests**: **`14 / 14` passing** locally AND remotely (`tests/test_molloop.py`), including `test_v9_decoupled_3d_domain_isolation_and_oos_bic_bma` (verifying 0.0 3D effect on binary HTS, 0.0 3D→sequence gradient leakage, and out-of-sample `prior_t0` BIC-BMA).
- **Remote Hygiene**: **`ZERO_ACTIVE_PIDS`** verified on remote server; all 18 JSON reports synced to `artifacts/eval-v9/`.
