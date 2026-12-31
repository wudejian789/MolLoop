# MolLoop Architecture and NMI Roadmap (2026-12-28)

## Scientific Motivation

Previous small-molecule language models (including earlier MolMetaLM iterations) trained on PubChem SMILES and deterministic RDKit descriptors failed to achieve ESM-like emergence because isolated synthetic molecules lack evolutionary selection and RDKit descriptors add zero physical or biological information entropy. Meanwhile, static open-loop dual-encoder screening models such as DrugCLIP (*Science*, 2026) achieve ultra-fast $t=0$ virtual screening via a frozen pocket query $q_0$, but cannot absorb wet-lab positive or negative feedback in subsequent DMTA rounds and cannot operate on pocket-free phenotypic or ADMET assays.

**Core paradigm (Assay-as-MSA / Closed-Loop Dynamic DrugCLIP)**:
Real experimental assays $\mathcal{A} = \{(m_1, y_1), \dots, (m_N, y_N)\}$ serve as the small-molecule analogue of evolutionary multiple sequence alignments. MolLoop learns a single permutation-invariant amortized Bayesian inference engine $\Psi(c_0, \mathcal{H}_t)$ that dynamically updates a multi-prototype positive/negative query representation $Q_t$ from both target priors ($t=0$) and arbitrary positive/negative experimental feedback ($t \ge 1$).

## Minimalist Architecture

1. **MoleculeEncoder**: Maps any standardized molecule $m$ to a normalized vector $z_m \in \mathbb{R}^d$. Supports multi-scale chirality-aware count Morgan fingerprints + MACCS + physicochemical profile (`ecfp`) as well as pluggable external 3D encoders (`external`, e.g., Uni-Mol / DrugCLIP ligand embeddings).
2. **TargetEncoder**: Maps protein sequence / 3D pocket features to $c_0 \in \mathbb{R}^d$, or emits a learned `[NULL_TARGET]` token when dropped during training or absent at inference (phenotypic / ADMET tasks).
3. **FiLM-Gated FeedbackEncoder**: Encodes binary (`[BIN_POS]`, `[BIN_NEG]`) and scale-invariant continuous (`within-context rank/quantile` + `standardized residual` + optionally dropped `pActivity anchor`) feedback into additive and multiplicative FiLM modulations of $z_{m_i}$.
4. **Permutation-Invariant ContextTransformer ($\Psi$)**: Pre-norm RMSNorm + SwiGLU Transformer operating on `[c_0, x_1..x_t, P_1..P_{E*P}]` with zero positional encoding across observed pairs.
5. **Dual-Prototype LogSumExp Ensemble Readout**: Each ensemble member $e \in \{1..E\}$ emits $P$ positive attractors $q_{t,e}^{+(p)}$ and $P$ negative/activity-cliff repellers $q_{t,e}^{-(p)}$:
   $$s_{t,e}(m) = \frac{1}{\gamma}\log\sum_{p=1}^P \exp(\gamma \langle q_{t,e}^{+(p)}, z_m\rangle) - \frac{1}{\gamma}\log\sum_{p=1}^P \exp(\gamma \langle q_{t,e}^{-(p)}, z_m\rangle) + b_{t,e}$$
   - Predicted score: $\mu_t(m) = \text{Mean}_e[s_{t,e}(m)]$
   - Epistemic uncertainty: $\sigma_t(m) = \text{Std}_e[s_{t,e}(m)]$
   - Preserves multi-scaffold non-linearity, sharp activity-cliff hole carving, and millisecond ANN retrieval.

## Two-Stage Training

- **Stage 1 (Unified In-Context Pretraining)**: Mixed episodes across $t=0$ (target-only open-loop), uniform $t \in [1, 128]$, Top-K extrapolation (hiding top actives from context), hard-negative activity-cliff contrast (injecting Tanimoto-close inactive/weak analogs into context), and pocket-dropped (`[NULL]`) episodes. Unified loss over $s_t(m)$: hard-negative-weighted InfoNCE + calibrated BCE for binary assays; scale-invariant pairwise ranking + GaussianNLL (supervising both $\mu$ and $\sigma$) for continuous assays.
- **Stage 2 (Multi-Round Closed-Loop Meta-RL via GRPO)**: Zero added parameters. Rolls out $T$-round real experimental discovery trajectories on held-in large assays, appends true positive/negative outcomes to $\mathcal{H}_t$, and optimizes episode-level discovery reward (Hit Count + early-discovery AUC) via group-normalized GRPO with KL regularization.

## NMI Verification Milestones

1. **Leak-free Real Assay Pilot (Local RTX 3090)**: Build homology-clustered BindingDB (quantitative + censored negatives) + PCBA (128 real HTS `0/1` assays) + MUV (17 unbiased HTS assays) corpus; train Stage 1 & Stage 2; verify static in-context scaling ($K=0..128$), closed-loop hit curves vs. Static $t=0$ prior / Tanimoto GP-BO / RF-AL / Pos-Only, and counterfactual negative-feedback ablation (`Full` vs `Pos-Only` vs `Shuffled-Neg`).
2. **Full Scale & DrugCLIP / GeminiMol / Ouroboros Alignment (4090 Server)**:
   - **Controlled Dual-Backbone Benchmarking**: Evaluate against (a) **DrugCLIP** (*Science* 2026, static $t=0$ pocket-ligand dual encoder), (b) **GeminiMol / Ouroboros / SuperOuroboros** (conformational-space / pharmacophore-aligned static representations and directed latent evolution), (c) **ActFound** (*NMI* 2024) & **TabPFN**, and (d) **Claude / Gemini** multi-round agents on LIT-PCBA, DUD-E, MUV, and `<30% seq id` ChEMBL/BindingDB assays.
   - **Pluggable Latent Space Synergy**: Plug pretrained **DrugCLIP 3D pocket/ligand embeddings** and **Ouroboros / SuperOuroboros conformational-space embeddings** directly into `MolLoop` (`mol_in_dim` / `target_in_dim`), isolating the pure gain of closed-loop positive/negative feedback ($\Psi$) on identical molecular representations.
3. **Zero-Bloat De Novo Generation via Ouroboros Latent Decoding & Prospective Validation**: Perform gradient ascent / latent evolution on `MolLoop`'s differentiable dual-prototype energy $s_t(z) = \text{LSE}(\langle q_t^+, z\rangle) - \text{LSE}(\langle q_t^-, z\rangle)$ directly inside **Ouroboros / SuperOuroboros**'s decodable encoding space, enabling feedback-driven out-of-catalog molecule generation without bolting a heavy SMILES decoder onto the core model, followed by post-cutoff *J. Med. Chem.* / MD-FEP / wet-lab validation.
