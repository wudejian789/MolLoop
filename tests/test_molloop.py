from __future__ import annotations

import numpy as np
import torch

from molloop.baselines import TanimotoGPBO
from molloop.chemistry import (
    MOL_FEAT_DIM,
    PROT_FEAT_DIM,
    cluster_proteins_by_homology,
    featurize_molecule,
    featurize_protein,
    standardize_smiles,
)
from molloop.data import encode_feedback_array
from molloop.losses import unified_stage1_loss
from molloop.model import MolLoop, MolLoopConfig


def test_standardization_preserves_stereochemistry() -> None:
    r_iso = standardize_smiles("C[C@H](O)c1ccccc1")
    s_iso = standardize_smiles("C[C@@H](O)c1ccccc1")
    assert r_iso is not None and s_iso is not None
    assert r_iso != s_iso
    f_r = featurize_molecule(r_iso)
    f_s = featurize_molecule(s_iso)
    assert f_r is not None and f_s is not None
    assert f_r.shape == (MOL_FEAT_DIM,)
    assert not np.allclose(f_r, f_s)


def test_protein_homology_clustering_merges_homologs() -> None:
    base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"
    # Mutate 10% residues -> should merge into same cluster
    homolog = list(base)
    for idx in range(0, len(homolog), 12):
        homolog[idx] = "A" if homolog[idx] != "A" else "G"
    homolog_str = "".join(homolog)
    unrelated = "WCPYFDNQHSMVLTGRKEAWCPYFDNQHSMVLTGRKEAWCPYFDNQHSMVLTGRKEAWCPYFDNQHSMVLTGRKEA"
    clusters = cluster_proteins_by_homology([base, homolog_str, unrelated])
    assert clusters[0] == clusters[1]
    assert clusters[0] != clusters[2]
    assert featurize_protein(base).shape == (PROT_FEAT_DIM,)


def test_molloop_permutation_invariance_and_t0_reduction() -> None:
    torch.manual_seed(0)
    cfg = MolLoopConfig(mol_in_dim=64, target_in_dim=32, d_model=32, n_layers=2, n_heads=4, n_ensemble=3, n_prototypes=4, dropout=0.0)
    model = MolLoop(cfg).eval()

    cand = torch.randn(2, 10, 64)
    ctx = torch.randn(2, 6, 64)
    fb = torch.tensor(encode_feedback_array(np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0]), is_continuous=False)).unsqueeze(0).expand(2, -1, -1)
    mask = torch.ones(2, 6, dtype=torch.bool)
    target = torch.randn(2, 32)
    has_t = torch.tensor([True, False])
    is_c = torch.tensor([False, False])

    # 1. Exact permutation invariance over historical feedback order
    perm = torch.tensor([4, 1, 5, 0, 3, 2])
    out1 = model(cand, ctx, fb, mask, target, has_t, is_c)
    out2 = model(cand, ctx[:, perm], fb[:, perm], mask[:, perm], target, has_t, is_c)
    assert torch.allclose(out1["mean"], out2["mean"], atol=1e-5)
    assert torch.allclose(out1["std"], out2["std"], atol=1e-5)

    # 2. Clean t=0 target-only execution (DrugCLIP special case) AND pocket-free (None, None) prior
    out_t0 = model(cand, None, None, None, target, torch.tensor([True, True]), is_c)
    assert out_t0["mean"].shape == (2, 10)
    assert torch.isfinite(out_t0["mean"]).all()

    out_null = model(cand, None, None, None, None, torch.tensor([False, False]), is_c)
    assert out_null["mean"].shape == (2, 10)
    assert torch.isfinite(out_null["mean"]).all()


def test_stage1_unified_loss_and_gradient_flow() -> None:
    torch.manual_seed(1)
    cfg = MolLoopConfig(mol_in_dim=64, target_in_dim=32, d_model=32, n_layers=2, n_heads=4, n_ensemble=3, n_prototypes=4)
    model = MolLoop(cfg).train()

    cand = torch.randn(4, 12, 64)
    ctx = torch.randn(4, 5, 64)
    fb_bin = encode_feedback_array(np.array([0.0, 0.0, 1.0, 0.0, 0.0]), is_continuous=False)
    fb_cont = encode_feedback_array(np.array([5.1, 6.2, 7.8, 5.4, 8.2]), is_continuous=True)
    fb = torch.from_numpy(np.stack([fb_bin, fb_bin, fb_cont, fb_cont], axis=0))
    ctx_mask = torch.ones(4, 5, dtype=torch.bool)
    target = torch.randn(4, 32)
    has_t = torch.tensor([True, False, True, False])
    is_c = torch.tensor([False, False, True, True])

    labels = torch.tensor([
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 6.2, 5.8, 7.2],
        [4.5, 5.1, 5.8, 6.9, 7.3, 8.1, 8.4, 9.2, 5.0, 6.0, 7.0, 8.0],
    ], dtype=torch.float32)
    cand_mask = torch.ones(4, 12, dtype=torch.bool)

    out = model(cand, ctx, fb, ctx_mask, target, has_t, is_c)
    losses = unified_stage1_loss(out["scores_ens"], labels, cand_mask, is_c)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    # Verify gradients reach molecule encoder, target encoder, feedback encoder, and context blocks
    for name, mod in [
        ("mol_encoder", model.mol_encoder),
        ("target_encoder", model.target_encoder),
        ("feedback_encoder", model.feedback_encoder),
        ("blocks", model.blocks),
    ]:
        has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters())
        assert has_grad, f"Missing gradient in {name}"


def test_tanimoto_gp_bo_baseline_prefers_positive_neighbor() -> None:
    rng = np.random.default_rng(0)
    pool = np.zeros((10, MOL_FEAT_DIM), dtype=np.float32)
    pool[0, :50] = 1.0  # positive
    pool[1, 50:100] = 1.0  # negative
    pool[2, :45] = 1.0  # close to positive!
    pool[3, 50:95] = 1.0  # close to negative!
    for i in range(4, 10):
        pool[i, 100 + i * 20:120 + i * 20] = 1.0

    gp = TanimotoGPBO(ucb_beta=0.0)
    scores = gp.score_pool(pool, [0, 1], np.array([1.0, 0.0], dtype=np.float32), False, None, False, rng, {})
    assert scores[2] > scores[3]


def test_stage2_trajectory_reward_and_budget_policy_head() -> None:
    from molloop.model import build_acquisition_features, torch_tanimoto_sim
    from molloop.train_stage2_rl import compute_trajectory_reward

    r_early = compute_trajectory_reward(
        np.array([1.0, 1.0, 0.0, 0.0]), np.array([True, True, False, False]), False, np.array([0.0, 1.0])
    )
    r_late = compute_trajectory_reward(
        np.array([0.0, 0.0, 1.0, 1.0]), np.array([False, False, True, True]), False, np.array([0.0, 1.0])
    )
    assert r_early > r_late  # Earlier discovery must earn strictly higher reward

    torch.manual_seed(7)
    cfg = MolLoopConfig(mol_in_dim=32, target_in_dim=16, d_model=16, n_layers=1, n_heads=2, n_ensemble=2, n_prototypes=3)
    model = MolLoop(cfg)

    # Verify GP uncertainty shrinks near observed molecules vs distant molecules
    pool_feats = torch.zeros(6, 32)
    pool_feats[0, :16] = 1.0  # observed failure
    pool_feats[1, :15] = 1.0  # very close neighbor to observed molecule
    pool_feats[2, 16:] = 1.0  # completely orthogonal unexplored molecule
    pool_feats[3:] = torch.rand(3, 32)

    fb = torch.from_numpy(encode_feedback_array(np.array([0.0]), is_continuous=False)).unsqueeze(0)
    out = model(
        cand_feats=pool_feats.unsqueeze(0),
        ctx_feats=pool_feats[0:1].unsqueeze(0),
        ctx_fb=fb,
        ctx_mask=torch.ones(1, 1, dtype=torch.bool),
        target_feats=torch.randn(1, 16),
        has_target=torch.tensor([True]),
        assay_is_cont=torch.tensor([False]),
    )
    assert out["gp_std"][0, 1] < out["gp_std"][0, 2]  # Observed neighborhood has strictly lower GP epistemic std!
    assert torch.isfinite(model.prototype_diversity_loss(out["state"]))

    # Verify high-prior failure falsification NEVER sign-flips (both binary AND continuous all-weak failures!)
    with torch.no_grad():
        model.to_bias.bias.fill_(3.0)  # force high prior s_0 >> 0 on all molecules
        out_fp = model(
            cand_feats=pool_feats.unsqueeze(0),
            ctx_feats=pool_feats[0:1].unsqueeze(0),
            ctx_fb=fb,  # molecule 0 FAILED (y=0)!
            ctx_mask=torch.ones(1, 1, dtype=torch.bool),
            target_feats=torch.randn(1, 16),
            has_target=torch.tensor([True]),
            assay_is_cont=torch.tensor([False]),
        )
        # Close neighbor to failed molecule 0 (idx 1) must be pushed strictly lower than orthogonal molecule (idx 2)!
        assert (out_fp["mean"][0, 1] - out_fp["prior_mean"][0, 1]) < (out_fp["mean"][0, 2] - out_fp["prior_mean"][0, 2])

        # Continuous ALL-WEAK failure falsification: even the 'least weak' failure (pAct=5.5) MUST stay negative!
        cont_ctx = torch.zeros(1, 4, 32)
        cont_ctx[0, 0, :16] = 1.0  # pAct = 4.3
        cont_ctx[0, 1, :15] = 1.0  # pAct = 4.7
        cont_ctx[0, 2, :14] = 1.0  # pAct = 5.1
        cont_ctx[0, 3, :16] = 1.0  # pAct = 5.5 (highest of the 4, STILL an inactive failure < 6.5!)
        fb_weak = torch.from_numpy(encode_feedback_array(np.array([4.3, 4.7, 5.1, 5.5], dtype=np.float32), is_continuous=True)).unsqueeze(0)
        out_weak = model(
            cand_feats=pool_feats.unsqueeze(0),
            ctx_feats=cont_ctx,
            ctx_fb=fb_weak,
            ctx_mask=torch.ones(1, 4, dtype=torch.bool),
            target_feats=torch.randn(1, 16),
            has_target=torch.tensor([True]),
            assay_is_cont=torch.tensor([True]),
        )
        # Neighbor to all-weak cluster (idx 1) MUST be strictly pushed down relative to orthogonal unexplored molecule (idx 2)!
        assert out_weak["mean"][0, 1] < out_weak["mean"][0, 2]
        model.to_bias.bias.zero_()

    # Verify exact single-vector MIPS identity when n_prototypes == 1
    cfg_mips = MolLoopConfig(mol_in_dim=32, target_in_dim=16, d_model=16, n_layers=1, n_heads=2, n_ensemble=2, n_prototypes=1, dropout=0.0)
    model_mips = MolLoop(cfg_mips).eval()
    with torch.no_grad():
        out_m = model_mips(pool_feats.unsqueeze(0), target_feats=torch.randn(1, 16), has_target=torch.tensor([True]), assay_is_cont=torch.tensor([False]))
        q_mips, b_mips = model_mips.get_mips_query(out_m["state"])
        mips_scores = torch.einsum("bnd,bd->bn", out_m["cand_z"].float(), q_mips) + b_mips.unsqueeze(-1)
        assert torch.allclose(mips_scores, out_m["prior_mean"].float(), atol=1e-5)

    # Verify BudgetAwareAcquisitionPolicy receives clean gradients
    sim_to_obs = torch_tanimoto_sim(pool_feats.unsqueeze(0), pool_feats[0:1].unsqueeze(0), cfg.chem_fp_dim)
    pfeats = build_acquisition_features(
        mu=out["mean"].detach(),
        gp_std=out["gp_std"].detach(),
        ens_std=out["ens_std"].detach(),
        prior_mean=out["prior_mean"].detach(),
        sim_to_obs=sim_to_obs.detach(),
        obs_is_pos=torch.tensor([[False]]),
        num_obs=1,
        rem_budget=10,
        total_budget=20,
        is_cont=False,
    )
    logits = model.policy_head(pfeats)
    assert logits.shape == (1, 6)
    loss = -torch.nn.functional.log_softmax(logits, dim=-1)[0, 2]
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.policy_head.parameters())


def test_external_p0_baselines_forward_backward_and_ens() -> None:
    from molloop.external_baselines import NonmyopicActiveSearchPolicy, build_external_baseline

    torch.manual_seed(3)
    cand = torch.randn(2, 10, 64)
    ctx = torch.randn(2, 6, 64)
    fb = torch.from_numpy(encode_feedback_array(np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0]), is_continuous=False)).unsqueeze(0).expand(2, -1, -1)
    mask = torch.tensor([[True, True, True, True, True, True], [False, False, False, False, False, False]])
    target = torch.randn(2, 32)
    has_t = torch.tensor([True, True])
    is_c = torch.tensor([False, False])
    labels = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    cand_mask = torch.ones(2, 10, dtype=torch.bool)

    for arch in ("mhnfs", "adkf_ift", "actfound", "assayformer"):
        m = build_external_baseline(arch, 64, 32)
        out = m(cand, ctx, fb, mask, target, has_t, is_c)
        assert out["mean"].shape == (2, 10)
        assert torch.isfinite(out["mean"]).all()
        assert torch.isfinite(out["std"]).all()
        losses = unified_stage1_loss(out["scores_ens"], labels, cand_mask, is_c)
        assert torch.isfinite(losses["loss"])
        losses["loss"].backward()

    # Test Nonmyopic Active Search (ENS)
    rng = np.random.default_rng(0)
    pool = np.zeros((16, MOL_FEAT_DIM), dtype=np.float32)
    pool[0, :50] = 1.0
    pool[1, 50:100] = 1.0
    pool[2, :45] = 1.0
    pool[3, 50:95] = 1.0
    for i in range(4, 16):
        pool[i, 100 + i * 20:120 + i * 20] = 1.0
    ens = NonmyopicActiveSearchPolicy()
    scores = ens.score_pool(pool, [0, 1], np.array([1.0, 0.0], dtype=np.float32), False, None, False, rng, {}, rem_budget=10, total_budget=25)
    assert np.isfinite(scores).all()
    assert scores[2] > scores[3]


def test_molloop_v4_delta_sar_asym_neg_context_delta_and_whitening() -> None:
    from molloop.benchmark_retrieval import fit_zca_shrinkage_whitening

    torch.manual_seed(11)
    cfg = MolLoopConfig(
        mol_in_dim=64,
        target_in_dim=32,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_ensemble=2,
        n_prototypes=1,
        dropout=0.0,
        use_delta_sar_attn=True,
        use_asym_neg_kernel=True,
    )
    model = MolLoop(cfg).eval()
    # Perturb zero-init readout weights slightly to verify permutation invariance of DeltaSARCrossAttention!
    with torch.no_grad():
        model.delta_sar_head.to_grad.weight.fill_(0.05)

    cand = torch.randn(2, 10, 64)
    ctx = torch.randn(2, 6, 64)
    # Include genuine local chemical analogs (K_po > 0.30) alongside distant unrelated molecules!
    cand[:, :3] = ctx[:, :3] + 0.15 * torch.randn(2, 3, 64)
    fb = torch.from_numpy(encode_feedback_array(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), is_continuous=False)).unsqueeze(0).expand(2, -1, -1)
    mask = torch.tensor([[True, True, True, True, True, True], [False, False, False, False, False, False]])
    target = torch.randn(2, 32)
    has_t = torch.tensor([True, True])
    is_c = torch.tensor([False, False])

    # 1. Exact permutation invariance with Delta-SAR Cross-Attention + Asymmetric Negative Kernel active!
    perm = torch.tensor([3, 5, 0, 4, 1, 2])
    out1 = model(cand, ctx, fb, mask, target, has_t, is_c)
    out2 = model(cand, ctx[:, perm], fb[:, perm], mask[:, perm], target, has_t, is_c)
    assert torch.isfinite(out1["mean"]).all()
    assert torch.allclose(out1["mean"], out2["mean"], atol=1e-5)

    # 2. Exact t=0 MIPS reduction when K=0 (delta_sar strictly zero!)
    out_t0 = model(cand, None, None, None, target, has_t, is_c)
    q_m, b_m = model.get_mips_query(out_t0["state"])
    mips = torch.einsum("bnd,bd->bn", out_t0["cand_z"].float(), q_m) + b_m.unsqueeze(-1)
    assert torch.allclose(mips, out_t0["mean"].float(), atol=1e-5)

    # 3. Clean gradients through Delta-SAR, Asymmetric Negative Sharpness, AND Context-Delta Margin Loss!
    model.train()
    labels = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    cand_mask = torch.ones(2, 10, dtype=torch.bool)
    out_tr = model(cand, ctx, fb, mask, target, has_t, is_c)
    st_t0 = model.infer_query_state(None, None, None, target, has_t, is_c, batch_size=2)
    t0_scores = model.score_embeddings(st_t0, out_tr["cand_z"].detach())["scores_ens"]
    losses = unified_stage1_loss(
        out_tr["scores_ens"],
        labels,
        cand_mask,
        is_c,
        prior_ens=out_tr["prior_ens"],
        t0_scores_ens=t0_scores,
        ctx_has_no_pos=torch.tensor([True, False]),
        context_delta_weight=0.5,
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert model.raw_neg_sharp.grad is not None
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.delta_sar_head.parameters())

    # 4. Exact ZCA Shrinkage Whitening dual inner-product identity: (W (z - mu)) · (W_dual q) == (z - mu) · q
    rng_w = np.random.default_rng(0)
    Z = rng_w.normal(size=(200, 16)).astype(np.float32) + np.arange(16, dtype=np.float32) * 0.2
    mu, W, W_dual = fit_zca_shrinkage_whitening(Z, reg_lambda=0.05)
    q = rng_w.normal(size=(16,)).astype(np.float32)
    lhs = ((Z - mu) @ W) @ (W_dual @ q)
    rhs = (Z - mu) @ q
    assert np.allclose(lhs, rhs, atol=1e-4)


def test_molloop_v5_multiview_four_kernel_losses_and_eig() -> None:
    from molloop.model import build_acquisition_features, compute_frontier_eig

    torch.manual_seed(23)
    cfg = MolLoopConfig(
        mol_in_dim=96,
        target_in_dim=40,
        chem_fp_dim=48,
        aux_mol_dim=32,
        aux_kernel_gamma=3.0,
        modality_dropout=0.15,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_ensemble=2,
        n_prototypes=1,
        dropout=0.0,
        use_delta_sar_attn=True,
        use_asym_neg_kernel=True,
        use_v5_policy_feats=True,
    )
    model = MolLoop(cfg).eval()
    with torch.no_grad():
        model.delta_sar_head.to_grad.weight.fill_(0.05)

    # Batch of 4 distinct targets so Cross-Target InfoNCE activates!
    cand = torch.randn(4, 12, 96)
    ctx = torch.randn(4, 6, 96)
    cand[:, :3] = ctx[:, :3] + 0.12 * torch.randn(4, 3, 96)
    bg = torch.randn(4, 8, 96)
    fb = torch.from_numpy(encode_feedback_array(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), is_continuous=False)).unsqueeze(0).expand(4, -1, -1)
    mask = torch.ones((4, 6), dtype=torch.bool)
    target = torch.randn(4, 40)
    has_t = torch.ones(4, dtype=torch.bool)
    is_c = torch.zeros(4, dtype=torch.bool)

    # 1. Exact permutation invariance under MultiView + 4-View PSD Kernel + Compact-Support DeltaSAR!
    perm = torch.tensor([4, 1, 5, 0, 3, 2])
    out1 = model(cand, ctx, fb, mask, target, has_t, is_c)
    out2 = model(cand, ctx[:, perm], fb[:, perm], mask[:, perm], target, has_t, is_c)
    assert torch.isfinite(out1["mean"]).all()
    assert torch.allclose(out1["mean"], out2["mean"], atol=1e-5)

    # 2. 1-step GP Expected Information Gain + 15-d BudgetAwareAcquisitionPolicy
    eig = compute_frontier_eig(out1["cand_z"], out1["mean"], out1["gp_std"], frontier_k=6)
    assert eig.shape == (4, 12) and torch.isfinite(eig).all()
    pfeats = build_acquisition_features(
        mu=out1["mean"],
        gp_std=out1["gp_std"],
        ens_std=out1["ens_std"],
        prior_mean=out1["prior_mean"],
        sim_to_obs=None,
        obs_is_pos=None,
        num_obs=6,
        rem_budget=10,
        total_budget=25,
        is_cont=False,
        eig=eig,
        delta_sar=out1["delta_sar_mean"],
        include_v5_feats=True,
    )
    assert pfeats.shape == (4, 12, 15)
    pol_sc = model.policy_head(pfeats)
    assert pol_sc.shape == (4, 12) and torch.isfinite(pol_sc).all()

    # 2b. Zero-parameter MolLoop-ENS exact non-myopic lookahead over learned 4-view PSD GP posterior
    state0 = model.infer_query_state(
        out1["cand_z"][:1, :6], fb[:1], mask[:1], target[:1], has_t[:1], is_c[:1], ctx_feats=cand[:1, :6], batch_size=1
    )
    sc0 = model.score_embeddings(state0, out1["cand_z"][:1], cand_feats=cand[:1])
    ens_sc = model.score_nonmyopic_ens(
        state0, out1["cand_z"][0], cand[0], sc0["mean"][0], sc0["gp_std"][0], obs_indices=[0, 1, 2, 3, 4, 5], rem_budget=10
    )
    assert ens_sc.shape == (12,) and torch.isfinite(ens_sc).all()

    # 3. Clean gradients through ALL v5 losses: Background Decoy + Isotropy + Cross-Target InfoNCE + Context-Delta!
    model.train()
    labels = torch.zeros(4, 12)
    labels[:, :3] = 1.0
    cand_mask = torch.ones(4, 12, dtype=torch.bool)
    out_tr = model(cand, ctx, fb, mask, target, has_t, is_c)
    bg_z = model.encode_molecules(bg)
    bg_out = model.score_embeddings(out_tr["state"], bg_z, cand_feats=bg)
    st_t0 = model.infer_query_state(None, None, None, target, has_t, is_c, batch_size=4)
    q_t0, _ = model.get_mips_query(st_t0)
    t0_scores = model.score_embeddings(st_t0, out_tr["cand_z"])["scores_ens"]
    losses = unified_stage1_loss(
        out_tr["scores_ens"],
        labels,
        cand_mask,
        is_c,
        prior_ens=out_tr["prior_ens"],
        t0_scores_ens=t0_scores,
        ctx_has_no_pos=torch.ones(4, dtype=torch.bool),
        context_delta_weight=0.3,
        bg_scores_ens=bg_out["scores_ens"],
        bg_prior_ens=bg_out["prior_ens"],
        bg_decoy_weight=0.25,
        cand_z=out_tr["cand_z"],
        iso_z=torch.cat([out_tr["cand_z"], bg_z], dim=1),
        iso_weight=0.05,
        q_t0=q_t0,
        has_target=has_t,
        target_ids=torch.tensor([10, 20, 30, 40]),
        cross_target_weight=0.08,
        t0_intra_weight=0.25,
    )
    assert torch.isfinite(losses["loss"])
    assert losses["loss_bg"].item() > 0.0 and losses["loss_xt"].item() > 0.0 and losses["loss_t0_intra"].item() > 0.0
    losses["loss"].backward()
    assert model.kernel_mix_logits.shape == (2, 4) and model.kernel_mix_logits.grad is not None
    assert model.mol_encoder.gate.weight.grad is not None


def test_molloop_v6_surprise_gate_decoupled_xt_3d_pocket_and_domain_kernel() -> None:
    torch.manual_seed(23)
    cfg = MolLoopConfig(
        mol_in_dim=96,
        target_in_dim=56,
        target_3d_dim=16,
        target_3d_dropout=0.25,
        chem_fp_dim=48,
        aux_mol_dim=32,
        aux_kernel_gamma=3.0,
        modality_dropout=0.15,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_ensemble=2,
        n_prototypes=1,
        dropout=0.0,
        use_delta_sar_attn=True,
        use_asym_neg_kernel=True,
        use_v5_policy_feats=True,
        use_surprise_gate=True,
        use_decoupled_xt_head=True,
        use_domain_kernel=True,
    )
    model = MolLoop(cfg).eval()
    with torch.no_grad():
        model.target_encoder.gate_3d.weight.fill_(0.2)
        model.delta_sar_head.to_grad.weight.fill_(0.05)

    cand = torch.randn(4, 12, 96)
    ctx = torch.randn(4, 6, 96)
    cand[:, :3] = ctx[:, :3] + 0.1 * torch.randn(4, 3, 96)
    fb = torch.from_numpy(encode_feedback_array(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), is_continuous=False)).unsqueeze(0).expand(4, -1, -1)
    mask = torch.ones((4, 6), dtype=torch.bool)
    target = torch.randn(4, 56)
    # Half targets have real 3D pockets, half have missing 3D pockets (exact zeros!)
    target[2:, -16:] = 0.0
    has_t = torch.ones(4, dtype=torch.bool)
    is_c = torch.tensor([False, True, False, True])

    # 1. Exact permutation invariance under all v6 components
    perm = torch.tensor([2, 5, 0, 4, 1, 3])
    o1 = model(cand, ctx, fb, mask, target, has_t, is_c)
    o2 = model(cand, ctx[:, perm], fb[:, perm], mask[:, perm], target, has_t, is_c)
    assert torch.isfinite(o1["mean"]).all()
    assert torch.allclose(o1["mean"], o2["mean"], atol=1e-5)

    # 2. Missing 3D pocket (zeros) strictly ignores net_3d weights
    c0_a = model.target_encoder(target, has_t, 4, cand.device)
    with torch.no_grad():
        model.target_encoder.net_3d[0].weight.mul_(5.0)
    c0_b = model.target_encoder(target, has_t, 4, cand.device)
    assert torch.allclose(c0_a[2:], c0_b[2:], atol=1e-5)
    assert not torch.allclose(c0_a[:2], c0_b[:2], atol=1e-4)

    # 3. Clean gradient flow through raw_fp_tau, xt_proj, kernel_mix_logits_bin, net_3d, gate_3d!
    model.train()
    labels = torch.tensor([
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [8.5, 8.0, 7.2, 6.5, 5.5, 5.0, 4.8, 4.5, 4.3, 4.2, 4.1, 4.0],
        [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [8.2, 7.6, 7.0, 6.2, 5.6, 5.2, 4.9, 4.6, 4.4, 4.3, 4.1, 4.0],
    ], dtype=torch.float32)
    cand_mask = torch.ones(4, 12, dtype=torch.bool)
    out_tr = model(cand, ctx, fb, mask, target, has_t, is_c)
    st_t0 = model.infer_query_state(None, None, None, target, has_t, is_c, batch_size=4)
    q_xt = model.get_xt_query(st_t0)
    t0_scores = model.score_embeddings(st_t0, out_tr["cand_z"])["scores_ens"]
    losses = unified_stage1_loss(
        out_tr["scores_ens"], labels, cand_mask, is_c,
        prior_ens=out_tr["prior_ens"], t0_scores_ens=t0_scores,
        ctx_has_no_pos=torch.ones(4, dtype=torch.bool), context_delta_weight=0.3,
        cand_z=out_tr["cand_z"], q_t0=q_xt, has_target=has_t,
        target_ids=torch.tensor([1, 2, 3, 4]), cross_target_weight=0.10, t0_intra_weight=0.25,
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert model.xt_proj.weight.grad is not None and model.xt_proj.weight.grad.abs().sum() > 0
    assert model.kernel_mix_logits_bin.grad is not None
    assert model.raw_fp_tau.grad is not None
    assert model.target_encoder.gate_3d.weight.grad is not None


def test_molloop_v7_pre_exp_surprise_containment_and_cluster_bootstrap() -> None:
    """Verify v7 TRUE pre-experiment surprise (zero collateral drift on unrelated scaffolds!),
    asymmetric 4-mer containment homology check, and cluster-level paired bootstrap."""
    from molloop.chemistry import _sequence_kmers, is_homologous_containment
    from molloop.evaluate import paired_bootstrap_ci

    torch.manual_seed(77)
    cfg = MolLoopConfig(
        mol_in_dim=48,
        target_in_dim=32,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_ensemble=2,
        n_prototypes=1,
        chem_fp_dim=32,
        aux_mol_dim=16,
        aux_kernel_gamma=3.0,
        use_asym_neg_kernel=True,
        use_surprise_gate=True,
        use_pre_exp_surprise=True,
        use_decoupled_xt_head=True,
        use_domain_kernel=True,
    )
    model = MolLoop(cfg).eval()
    # Set high initial bias so pre-experiment p_pre > tau_fp (true surprising false positive!)
    with torch.no_grad():
        model.to_bias.bias.fill_(2.0)

    # Candidate 0 is identical to failed context mol 0 (Tanimoto=1.0);
    # Candidate 1 has completely disjoint chemical bits (Tanimoto=0.0, unrelated scaffold!).
    ctx = torch.zeros(1, 2, 48)
    ctx[0, 0, :8] = 1.0
    ctx[0, 1, 8:16] = 1.0
    ctx[..., 32:] = torch.randn(1, 2, 16)
    cand = torch.zeros(1, 2, 48)
    cand[0, 0, :8] = 1.0      # exact analog of failure 0
    cand[0, 1, 16:24] = 1.0   # completely unrelated scaffold (Tanimoto == 0)
    cand[..., 32:] = torch.randn(1, 2, 16)
    fb = torch.zeros(1, 2, 4)  # binary, all-negative (0 positives!)
    mask = torch.ones(1, 2, dtype=torch.bool)
    is_c = torch.tensor([False])
    has_t = torch.tensor([False])

    with torch.no_grad():
        cz = model.encode_molecules(cand)
        kz = model.encode_molecules(ctx)
        st0 = model.infer_query_state(None, None, None, None, has_t, is_c, batch_size=1)
        s0 = model.score_embeddings(st0, cz, cand_feats=cand)["mean"][0]

        st_fail = model.infer_query_state(kz, fb, mask, None, has_t, is_c, ctx_feats=ctx, batch_size=1)
        sf = model.score_embeddings(st_fail, cz, cand_feats=cand)["mean"][0]

    # 1. Exact analog of surprising false positive MUST be pushed strictly DOWN!
    assert float(sf[0]) < float(s0[0]) - 0.1, f"Expected analog repulsion, got s0={s0[0]:.4f}, sf={sf[0]:.4f}"
    # 2. Completely unrelated scaffold (Tanimoto==0) MUST have EXACT ZERO collateral drift!
    assert abs(float(sf[1]) - float(s0[1])) < 1e-5, f"Expected zero collateral drift, got s0={s0[1]:.4f}, sf={sf[1]:.4f}"

    # 3. Asymmetric 4-mer containment catches 591-aa subsequence inside 3,010-aa protein!
    rng = np.random.default_rng(7)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    short_seq = "".join(rng.choice(aa, size=591))
    long_seq = "".join(rng.choice(aa, size=1200)) + short_seq + "".join(rng.choice(aa, size=1219))
    forb = [_sequence_kmers(short_seq, k=4)]
    assert is_homologous_containment(long_seq, forb, k=4, containment_threshold=0.08) is True
    unrelated_seq = "".join(rng.choice(aa, size=600))
    assert is_homologous_containment(unrelated_seq, forb, k=4, containment_threshold=0.08) is False

    # 4. Cluster-level paired bootstrap CI
    ci = paired_bootstrap_ci([0.8, 0.82, 0.7, 0.72, 0.9, 0.91], [0.6, 0.61, 0.5, 0.52, 0.7, 0.71], cluster_ids=[1, 1, 2, 2, 3, 3])
    assert ci["mean_diff"] > 0.15 and ci["ci_low"] > 0.10 and ci["p_gt_zero"] == 1.0


def test_v8_tied_value_permutation_invariance_and_temporal_threshold_causality() -> None:
    """Verify v8 P0/P1 fixes:
    1. Exact average-rank permutation invariance under duplicate/tied continuous experimental values.
    2. Strict temporal active_threshold causality: mutating post-2020 records NEVER changes <=2020 threshold!
    """
    import json
    import tempfile
    from pathlib import Path
    from molloop.data import BioAssayCorpus, encode_feedback_array

    # 1. Exact tied-value permutation invariance (duplicate censored pActivity = 5.0 and 7.2!)
    vals = np.array([5.0, 5.0, 7.2, 5.0, 8.5, 7.2], dtype=np.float32)
    fb1 = encode_feedback_array(vals, True, drop_anchor=False)
    perm = np.array([3, 5, 0, 4, 1, 2], dtype=np.int64)
    fb2 = encode_feedback_array(vals[perm], True, drop_anchor=False)
    assert np.allclose(fb1[perm], fb2, atol=1e-6), f"Tied-value permutation broke invariance: {fb1[perm]} vs {fb2}"
    # Verify tied entries all share identical average rank!
    assert abs(float(fb1[0, 1]) - float(fb1[1, 1])) < 1e-6 and abs(float(fb1[0, 1]) - float(fb1[3, 1])) < 1e-6

    # Also verify full MolLoop forward output is strictly invariant under tied-value permutation!
    torch.manual_seed(81)
    cfg = MolLoopConfig(
        mol_in_dim=48, target_in_dim=32, d_model=32, n_layers=2, n_heads=4, n_ensemble=2, n_prototypes=1,
        chem_fp_dim=32, aux_mol_dim=16, aux_kernel_gamma=3.0, use_delta_sar_attn=True,
        use_asym_neg_kernel=True, use_surprise_gate=True, use_pre_exp_surprise=True,
        use_gated_fail_query=True, use_adaptive_delta_sar=True, use_domain_kernel=True,
    )
    model = MolLoop(cfg).eval()
    ctx = torch.rand(1, 6, 48)
    cand = torch.rand(1, 8, 48)
    mask = torch.ones(1, 6, dtype=torch.bool)
    is_c = torch.tensor([True])
    has_t = torch.tensor([False])
    with torch.no_grad():
        o1 = model(cand, ctx, torch.from_numpy(fb1).unsqueeze(0), mask, None, has_t, is_c)
        o2 = model(cand, ctx[:, perm], torch.from_numpy(fb2).unsqueeze(0), mask, None, has_t, is_c)
    assert torch.allclose(o1["mean"], o2["mean"], atol=1e-5), f"Model tied-perm diff: {(o1['mean']-o2['mean']).abs().max()}"

    # 2. Strict temporal active_threshold causality on minimal corpus fixture
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        np.save(d / "mol_features.npy", np.zeros((10, 48), dtype=np.float16))
        np.save(d / "target_features.npy", np.zeros((1, 32), dtype=np.float32))
        (d / "mol_smiles.txt").write_text("\n".join([f"C{'C'*i}" for i in range(10)]), encoding="utf-8")
        (d / "mol_scaffolds.txt").write_text("\n".join(["C"] * 10), encoding="utf-8")
        (d / "targets.json").write_text(json.dumps([{"target_idx": 0, "sequence": "M" * 40, "cluster": 0}]), encoding="utf-8")
        # 6 pre-2020 records (values 5.0..6.8) + 4 post-2020 super-potent records (values 9.5..9.9)
        np.savez(
            d / "assays.npz",
            offsets=np.array([0, 10], dtype=np.int64),
            mol_ids=np.arange(10, dtype=np.int32),
            values=np.array([5.0, 5.2, 5.5, 5.8, 6.2, 6.8, 9.5, 9.6, 9.8, 9.9], dtype=np.float32),
            censored=np.zeros(10, dtype=np.bool_),
        )
        np.savez(
            d / "record_years.npz",
            rec_min_year=np.array([2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024], dtype=np.int16),
            rec_max_year=np.array([2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024], dtype=np.int16),
            rec_has_undated=np.zeros(10, dtype=np.bool_),
        )
        # All-year threshold stored in meta was inflated to 8.0 by post-2020 rows!
        (d / "manifest.json").write_text(json.dumps({"num_mols": 10, "num_targets": 1, "num_assays": 1}), encoding="utf-8")
        (d / "assay_meta.json").write_text(json.dumps([{
            "assay_id": "bdb_test0", "source": "bindingdb", "metric": "IC50", "is_continuous": True,
            "target_idx": 0, "active_threshold": 8.0, "median_year": 2019, "split": "train", "num_mols": 10,
        }]), encoding="utf-8")
        corpus = BioAssayCorpus(d)
        a_pre = corpus.get_assay(0, max_record_year=2020, drop_undated=True)
        # Strictly recomputed from [5.0, 5.2, 5.5, 5.8, 6.2, 6.8] only -> q85 = 6.35 (NOT inflated 8.0!)
        assert abs(a_pre["active_threshold"] - float(np.quantile(a_pre["values"], 0.85))) < 1e-5
        assert a_pre["active_threshold"] < 6.6
        del corpus
        import gc
        gc.collect()


def test_v8_unified_kernel_ens_consistency_gated_query_and_adaptive_deltasar() -> None:
    """Verify v8 P0 ENS kernel consistency (0.0 GP variance diff on 0-pos binary!),
    gated residual Q_t behavior, density-adaptive DeltaSAR, and clean gradient flow."""
    torch.manual_seed(82)
    for use_v8 in (False, True):
        cfg = MolLoopConfig(
            mol_in_dim=48, target_in_dim=32, d_model=32, n_layers=2, n_heads=4, n_ensemble=2, n_prototypes=1,
            chem_fp_dim=32, aux_mol_dim=16, aux_kernel_gamma=3.0, use_delta_sar_attn=True,
            use_asym_neg_kernel=True, use_surprise_gate=True, use_pre_exp_surprise=True,
            use_gated_fail_query=use_v8, use_adaptive_delta_sar=use_v8, use_domain_kernel=True,
        )
        model = MolLoop(cfg).eval()
        pool = torch.rand(12, 48)
        obs = [0, 1, 2]
        obs_vals = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # 0-positive binary!
        with torch.no_grad():
            pz = model.encode_molecules(pool)
            fb = torch.from_numpy(encode_feedback_array(obs_vals, False)).unsqueeze(0)
            st = model.infer_query_state(
                pz[obs].unsqueeze(0), fb, torch.ones(1, 3, dtype=torch.bool),
                None, torch.tensor([False]), torch.tensor([False]), ctx_feats=pool[obs].unsqueeze(0), batch_size=1,
            )
            out = model.score_embeddings(st, pz.unsqueeze(0), cand_feats=pool.unsqueeze(0))
            # Check exact GP variance consistency between score_embeddings and unified _compute_effective_kernel (ENS path)
            from molloop.model import torch_aux_cos_sim, torch_tanimoto_sim
            ch = torch_tanimoto_sim(pool.unsqueeze(0), pool[obs].unsqueeze(0), cfg.chem_fp_dim)
            ax = torch_aux_cos_sim(pool.unsqueeze(0), pool[obs].unsqueeze(0), cfg.aux_mol_dim, gamma=cfg.aux_kernel_gamma)
            K_ens = model._compute_effective_kernel(
                pz.unsqueeze(0), st["ctx_z"], chem_sim=ch, aux_sim=ax, is_cont_batch=st["is_cont"],
                is_all_neg=st["is_all_neg"], is_all_neg_bin=st["is_all_neg_bin"], col_mask=st["ctx_mask"],
            )
            v = torch.linalg.solve_triangular(st["gp_chol"], K_ens.transpose(-1, -2), upper=False)
            var_ens = (1.0 - (v * v).sum(dim=2)).clamp(min=1e-4).mean(dim=1).sqrt()[0]
            assert torch.allclose(out["gp_std"][0], var_ens, atol=1e-6), f"ENS GP std mismatch (use_v8={use_v8})"
            # Verify ENS lookahead itself executes cleanly with finite outputs!
            ens_sc = model.score_nonmyopic_ens(
                st, pz, pool, out["mean"][0], out["gp_std"][0], obs, rem_budget=5,
                prior_mean=out["prior_mean"][0], obs_values=obs_vals,
            )
            assert ens_sc.shape == (12,) and torch.isfinite(ens_sc).all()

    # Verify gradient flows through fail_q_slope, fail_q_bias, and raw_density_decay!
    cfg8 = MolLoopConfig(
        mol_in_dim=48, target_in_dim=32, d_model=32, n_layers=2, n_heads=4, n_ensemble=2, n_prototypes=1,
        chem_fp_dim=32, aux_mol_dim=16, aux_kernel_gamma=3.0, use_delta_sar_attn=True,
        use_asym_neg_kernel=True, use_surprise_gate=True, use_pre_exp_surprise=True,
        use_gated_fail_query=True, use_adaptive_delta_sar=True, use_domain_kernel=True,
    )
    m8 = MolLoop(cfg8).train()
    cand = torch.rand(2, 8, 48)
    ctx = torch.rand(2, 4, 48)
    fb = torch.zeros(2, 4, 4)
    fb[1, :, 0] = 1.0  # ep 0 = 0-pos binary; ep 1 = continuous!
    fb[1, :, 1] = torch.linspace(0.0, 1.0, 4)
    fb[1, :, 2] = torch.tensor([-1.2, -0.4, 0.4, 1.2])
    fb[1, :, 3] = torch.tensor([0.2, 0.4, 0.6, 0.8])
    out8 = m8(cand, ctx, fb, torch.ones(2, 4, dtype=torch.bool), None, torch.tensor([False, False]), torch.tensor([False, True]))
    # Make sure to_grad has non-zero norm so raw_density_decay receives gradient on step > 0
    with torch.no_grad():
        m8.delta_sar_head.to_grad.weight.normal_(0.0, 0.1)
    out8 = m8(cand, ctx, fb, torch.ones(2, 4, dtype=torch.bool), None, torch.tensor([False, False]), torch.tensor([False, True]))
    loss = out8["scores_ens"].pow(2).mean()
    loss.backward()
    assert m8.fail_q_slope.grad is not None and m8.fail_q_bias.grad is not None
    assert m8.delta_sar_head.raw_density_decay.grad is not None


def test_v9_decoupled_3d_domain_isolation_and_oos_bic_bma() -> None:
    """Verify unified single-model zero-interference decoupled 3D pocket gating and out-of-sample BIC-BMA."""
    torch.manual_seed(91)
    cfg = MolLoopConfig(
        mol_in_dim=48, target_in_dim=40, d_model=32, n_layers=2, n_heads=4, n_ensemble=2, n_prototypes=1,
        chem_fp_dim=32, aux_mol_dim=16, aux_kernel_gamma=3.0, target_3d_dim=8, target_3d_dropout=0.4,
        use_decoupled_3d=True, use_delta_sar_attn=True, use_adaptive_delta_sar=True,
        use_asym_neg_kernel=True, use_surprise_gate=True, use_pre_exp_surprise=True,
        use_gated_fail_query=True, use_domain_kernel=True,
    )
    model = MolLoop(cfg).eval()
    t_seq = torch.randn(1, 32)
    t_3d_a = torch.randn(1, 8)
    t_3d_b = torch.zeros(1, 8)
    t_a = torch.cat([t_seq, t_3d_a], dim=-1)
    t_b = torch.cat([t_seq, t_3d_b], dim=-1)
    has_t = torch.tensor([True])

    with torch.no_grad():
        # 1. On binary HTS (is_cont=False), 3D pocket MUST be strictly masked out (bit-identical to zero-3D!)
        c_bin_a = model.target_encoder(t_a, has_t, 1, t_a.device, assay_is_cont=torch.tensor([False]))
        c_bin_b = model.target_encoder(t_b, has_t, 1, t_b.device, assay_is_cont=torch.tensor([False]))
        assert torch.equal(c_bin_a, c_bin_b), "Decoupled 3D must have 0.0 effect on binary HTS!"

        # 2. On continuous affinity (is_cont=True), 3D pocket cleanly modulates c0
        c_cont_a = model.target_encoder(t_a, has_t, 1, t_a.device, assay_is_cont=torch.tensor([True]))
        c_cont_b = model.target_encoder(t_b, has_t, 1, t_b.device, assay_is_cont=torch.tensor([True]))
        assert not torch.allclose(c_cont_a, c_cont_b, atol=1e-5), "Decoupled 3D must modulate continuous affinity!"
        assert torch.equal(c_cont_b, c_bin_b), "Zero-3D continuous must match clean sequence identity!"

        # 3. Out-of-sample prior_t0_mean is returned and used cleanly by BIC-BMA ENS!
        pool = torch.rand(12, 48)
        pz = model.encode_molecules(pool)
        obs = [0, 1, 2, 3]
        obs_vals = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        fb = torch.from_numpy(encode_feedback_array(obs_vals, False)).unsqueeze(0)
        st = model.infer_query_state(
            pz[obs].unsqueeze(0), fb, torch.ones(1, 4, dtype=torch.bool),
            t_a, has_t, torch.tensor([False]), ctx_feats=pool[obs].unsqueeze(0), batch_size=1,
        )
        assert st.get("q_pos_t0") is not None
        out = model.score_embeddings(st, pz.unsqueeze(0), cand_feats=pool.unsqueeze(0))
        assert "prior_t0_mean" in out and torch.isfinite(out["prior_t0_mean"]).all()
        ens_sc = model.score_nonmyopic_ens(
            st, pz, pool, out["mean"][0], out["gp_std"][0], obs, rem_budget=5,
            prior_mean=out["prior_mean"][0], obs_values=obs_vals,
        )
        assert ens_sc.shape == (12,) and torch.isfinite(ens_sc).all()

    # 4. Zero gradient leakage from 3D branch back into sequence encoder when has_3d == 1!
    model.train()
    model.target_encoder.target_3d_dropout = 0.0
    model.zero_grad()
    c_only_3d = model.target_encoder(t_a, has_t, 1, t_a.device, assay_is_cont=torch.tensor([True]))
    c_only_3d.pow(2).sum().backward()
    seq_grad_norm = sum(p.grad.abs().sum().item() for p in model.target_encoder.net.parameters() if p.grad is not None)
    d3_grad_norm = sum(p.grad.abs().sum().item() for p in model.target_encoder.net_3d.parameters() if p.grad is not None)
    assert seq_grad_norm == 0.0, f"Expected zero 3D->seq gradient interference, got {seq_grad_norm}"
    assert d3_grad_norm > 0.0, "Expected non-zero gradient in 3D residual branch!"


def test_v10_mmp_substructure_deltasar_zero_shortcut_directionality_and_perm_invariance() -> None:
    """Verify v10 Directed Substructure-Delta MMP-DeltaSAR:
    1) Zero self-memorization shortcut (identical molecule -> exact 0.0 MMP delta),
    2) Strict add-vs-remove R-group directionality,
    3) Exact permutation invariance over context ordering,
    4) Chunked large-pool inference exactness & clean gradient flow."""
    torch.manual_seed(101)
    cfg = MolLoopConfig(
        mol_in_dim=64, target_in_dim=32, d_model=32, n_layers=2, n_heads=4, n_ensemble=2, n_prototypes=1,
        chem_fp_dim=48, aux_mol_dim=16, aux_kernel_gamma=3.0, use_delta_sar_attn=True,
        use_adaptive_delta_sar=True, use_mmp_delta_sar=True, use_asym_neg_kernel=True,
        use_surprise_gate=True, use_pre_exp_surprise=True, use_gated_fail_query=True, use_domain_kernel=True,
    )
    model = MolLoop(cfg).eval()
    with torch.no_grad():
        model.delta_sar_head.to_grad.weight.normal_(0.0, 0.25)
        model.delta_sar_head.to_mmp_grad.weight.normal_(0.0, 0.25)

    # Construct an observed molecule m0 and two single-bit R-group analogs: m_add (adds bits) and m_rem (removes bits)
    base_fp = torch.zeros(64)
    base_fp[:24] = 1.0
    base_fp[48:] = torch.randn(16)
    m_add = base_fp.clone()
    m_add[24:28] = 1.0  # added functional group!
    m_rem = base_fp.clone()
    m_rem[20:24] = 0.0  # removed functional group!

    ctx_f = torch.stack([base_fp, m_add, m_rem, torch.rand(64)], dim=0).unsqueeze(0)  # [1, 4, 64]
    cand_f = torch.stack([base_fp, m_add, m_rem], dim=0).unsqueeze(0)  # [1, 3, 64]
    vals = np.array([7.0, 8.5, 5.5, 6.2], dtype=np.float32)
    fb = torch.from_numpy(encode_feedback_array(vals, True)).unsqueeze(0)
    mask = torch.ones(1, 4, dtype=torch.bool)

    with torch.no_grad():
        # 1. Zero shortcut check on isolated single-context self-match (m0 vs m0)
        z0 = model.encode_molecules(base_fp.view(1, 1, -1))
        st0 = model.infer_query_state(z0, fb[:, :1], mask[:, :1], None, torch.tensor([False]), torch.tensor([True]), ctx_feats=base_fp.view(1, 1, -1), batch_size=1)
        out_self = model.score_embeddings(st0, z0, cand_feats=base_fp.view(1, 1, -1))
        assert abs(float(out_self["delta_sar_mean"][0, 0].item())) < 1e-6, "MMP-DeltaSAR must be 0 on identical molecule!"

        # 2. Asymmetric add vs remove directionality around m0!
        z_add = model.encode_molecules(m_add.view(1, 1, -1))
        z_rem = model.encode_molecules(m_rem.view(1, 1, -1))
        d_add = float(model.score_embeddings(st0, z_add, cand_feats=m_add.view(1, 1, -1))["delta_sar_mean"][0, 0].item())
        d_rem = float(model.score_embeddings(st0, z_rem, cand_feats=m_rem.view(1, 1, -1))["delta_sar_mean"][0, 0].item())
        assert abs(d_add - d_rem) > 1e-5, f"Expected distinct add vs remove MMP delta, got {d_add} vs {d_rem}"

        # 3. Strict permutation invariance across context ordering
        out1 = model(cand_f, ctx_f, fb, mask, None, torch.tensor([False]), torch.tensor([True]))
        perm = torch.tensor([2, 0, 3, 1])
        out2 = model(cand_f, ctx_f[:, perm], fb[:, perm], mask[:, perm], None, torch.tensor([False]), torch.tensor([True]))
        assert torch.allclose(out1["mean"], out2["mean"], atol=1e-5), "MMP-DeltaSAR broke permutation invariance!"

        # 4. Large-pool chunked inference (>128) runs cleanly with finite outputs
        big_cand = torch.cat([cand_f, torch.rand(1, 200, 64)], dim=1)
        out_big = model(big_cand, ctx_f, fb, mask, None, torch.tensor([False]), torch.tensor([True]))
        assert out_big["mean"].shape == (1, 203) and torch.isfinite(out_big["mean"]).all()
        assert torch.allclose(out_big["mean"][:, :3], out1["mean"], atol=1e-5), "Chunked MMP inference mismatch!"

    # 5. Clean gradient flow through mmp_add_proj, mmp_rem_proj, to_mmp_grad
    model.train()
    model.zero_grad()
    out_tr = model(cand_f, ctx_f, fb, mask, None, torch.tensor([False]), torch.tensor([True]))
    out_tr["scores_ens"].pow(2).mean().backward()
    assert model.delta_sar_head.mmp_add_proj.weight.grad is not None
    assert model.delta_sar_head.mmp_rem_proj.weight.grad is not None
    assert model.delta_sar_head.to_mmp_grad.weight.grad is not None


def test_v10_cross_assay_rag_icl_and_258d_decoupled_3d() -> None:
    """Verify v10 Cross-Assay RAG-ICL (GP isolation, standalone mode, permutation invariance, gradients)
    and 258-d quality-flag-safe decoupled 3D target encoding."""
    torch.manual_seed(102)
    cfg = MolLoopConfig(
        mol_in_dim=64, target_in_dim=42, d_model=32, n_layers=2, n_heads=4, n_ensemble=2, n_prototypes=1,
        chem_fp_dim=48, aux_mol_dim=16, aux_kernel_gamma=3.0, target_3d_dim=10, target_3d_dropout=0.0,
        use_decoupled_3d=True, use_delta_sar_attn=True, use_adaptive_delta_sar=True, use_mmp_delta_sar=True,
        use_cross_assay_rag=True, use_asym_neg_kernel=True, use_surprise_gate=True,
        use_pre_exp_surprise=True, use_gated_fail_query=True, use_domain_kernel=True,
    )
    model = MolLoop(cfg).eval()
    with torch.no_grad():
        model.feedback_encoder.aux_sim_to_film.weight.normal_(0.0, 0.2)

    cand = torch.rand(2, 10, 64)
    ctx = torch.rand(2, 5, 64)
    ctx_fb = torch.zeros(2, 5, 4)
    ctx_fb[1, :, 0] = 1.0
    ctx_fb[1, :, 1] = torch.linspace(0.0, 1.0, 5)
    ctx_mask = torch.ones(2, 5, dtype=torch.bool)
    aux = torch.rand(2, 6, 64)
    aux_fb = torch.zeros(2, 6, 5)
    aux_fb[:, :3, 1] = 1.0
    aux_fb[:, :, 4] = 0.75  # retrieval similarity weight
    aux_mask = torch.ones(2, 6, dtype=torch.bool)
    t_feats = torch.randn(2, 42)
    has_t = torch.tensor([True, True])
    is_c = torch.tensor([False, True])

    with torch.no_grad():
        # 1. GP Cholesky stays strictly on in-assay K=5 (ZERO auxiliary token pollution!)
        out_rag = model(cand, ctx, ctx_fb, ctx_mask, t_feats, has_t, is_c, aux_feats=aux, aux_fb=aux_fb, aux_mask=aux_mask)
        assert out_rag["state"]["gp_chol"].shape == (2, 2, 5, 5)
        assert torch.isfinite(out_rag["mean"]).all()

        # 2. Standalone (aux=None) works cleanly AND differs from RAG-augmented prior!
        out_solo = model(cand, ctx, ctx_fb, ctx_mask, t_feats, has_t, is_c)
        assert torch.isfinite(out_solo["mean"]).all()
        assert not torch.allclose(out_rag["prior_mean"], out_solo["prior_mean"], atol=1e-5)

        # 3. Auxiliary permutation invariance!
        aperm = torch.tensor([4, 1, 5, 0, 3, 2])
        out_rag_p = model(cand, ctx, ctx_fb, ctx_mask, t_feats, has_t, is_c, aux_feats=aux[:, aperm], aux_fb=aux_fb[:, aperm], aux_mask=aux_mask[:, aperm])
        assert torch.allclose(out_rag["mean"], out_rag_p["mean"], atol=1e-5), "Cross-Assay RAG broke permutation invariance!"

        # 4. t=0 zero-shot with RAG works cleanly!
        out_t0_rag = model(cand, None, None, None, t_feats, has_t, is_c, aux_feats=aux, aux_fb=aux_fb, aux_mask=aux_mask)
        assert torch.isfinite(out_t0_rag["mean"]).all()

    # 5. Gradient flows cleanly through RAG parameters!
    model.train()
    model.zero_grad()
    out_tr = model(cand, ctx, ctx_fb, ctx_mask, t_feats, has_t, is_c, aux_feats=aux, aux_fb=aux_fb, aux_mask=aux_mask)
    out_tr["scores_ens"].pow(2).mean().backward()
    assert model.feedback_encoder.aux_role_emb.grad is not None
    assert model.feedback_encoder.aux_sim_to_film.weight.grad is not None


if __name__ == "__main__":
    for _name, _fn in sorted(list(globals().items())):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"PASS {_name}", flush=True)
    print("ALL TESTS PASSED", flush=True)


