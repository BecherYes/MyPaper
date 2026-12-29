"""Unit tests for E1 DeBoil-EDL model, Yager fusion, Null-Sink, aux stripping, and metrics."""

from __future__ import annotations

import itertools
import numpy as np
import pytest

from src.evaluation.metrics import (
    average_precision_score_np,
    binary_f1_and_gmean,
    compute_all_metrics,
    cost_sensitive_saving_pct,
    expected_calibration_error,
    ndcg_at_k,
    precision_at_k,
    recall_at_top_pct,
    roc_auc_score_np,
)
from src.models.baselines import LogisticBaseline
from src.models.data_loader import load_shared_bundle, verify_data_contract

try:
    import torch
    from src.models.deboil_edl import (
        ABLATION_CHOICES,
        DeBoilEDL,
        DeBoilEDLConfig,
        DeBoilEDLLoss,
        dempster_fuse,
        symmetric_yager_fuse,
    )
    _HAS_TORCH = True
except ImportError:
    ABLATION_CHOICES = ()
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Pure-NumPy Evaluation Metrics & Baseline Tests (run with or without PyTorch)
# ---------------------------------------------------------------------------

def test_metrics_perfect_ranking() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    p = np.array([0.95, 0.90, 0.85, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10], dtype=np.float64)
    assert np.isclose(average_precision_score_np(y, p), 1.0)
    assert np.isclose(roc_auc_score_np(y, p), 1.0)
    assert np.isclose(recall_at_top_pct(y, p, 0.30), 1.0)
    assert np.isclose(ndcg_at_k(y, p, 3), 1.0)
    assert np.isclose(precision_at_k(y, p, 3), 1.0)
    f1, g_mean, rec, spec = binary_f1_and_gmean(y, p, threshold=0.5)
    assert np.isclose(f1, 1.0)
    assert np.isclose(g_mean, 1.0)
    assert np.isclose(rec, 1.0)
    assert np.isclose(spec, 1.0)
    assert cost_sensitive_saving_pct(y, p, budget_pct=0.30, fn_fp_ratio=10.0) > 0.0


def test_metrics_ece_bounds_and_bundle_suite() -> None:
    rng = np.random.RandomState(0)
    y = (rng.rand(200) < 0.15).astype(np.float64)
    p = np.clip(rng.rand(200), 0.0, 1.0)
    ece = expected_calibration_error(y, p, n_bins=10)
    assert 0.0 <= ece <= 1.0
    m = compute_all_metrics(y, p, threshold=0.5)
    for key in (
        "pr_auc",
        "auroc",
        "recall_at_5pct",
        "recall_at_10pct",
        "recall_at_20pct",
        "precision_at_100",
        "ndcg_at_100",
        "f1",
        "g_mean",
        "ece",
        "cost_saving_5_1",
        "cost_saving_10_1",
        "cost_saving_20_1",
    ):
        assert key in m
        assert np.isfinite(m[key])


def test_logistic_baseline_scipy_fallback() -> None:
    rng = np.random.RandomState(42)
    x = rng.randn(300, 10)
    w_true = np.array([1.5, -1.2, 0.8] + [0.0] * 7)
    y = (1.0 / (1.0 + np.exp(-(x @ w_true))) > 0.6).astype(np.float32)
    clf = LogisticBaseline(seed=42).fit(x, y)
    probs = clf.predict_proba(x)
    assert probs.shape == (300,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert roc_auc_score_np(y, probs) > 0.90


def test_platt_calibration_improves_ece_and_preserves_ranking() -> None:
    from src.models.train_e1 import apply_platt_calibration, fit_platt_calibration

    rng = np.random.RandomState(7)
    logits = rng.randn(1000) * 1.5
    # Generate imbalanced labels (~8% positive) with overconfident uncalibrated logits
    true_p = 1.0 / (1.0 + np.exp(-(logits - 2.5)))
    y = (rng.rand(1000) < true_p).astype(np.float64)
    raw_p = 1.0 / (1.0 + np.exp(-logits))

    scale, bias = fit_platt_calibration(logits, y)
    assert scale > 0.0
    cal_p = apply_platt_calibration(logits, scale, bias)
    assert np.isclose(roc_auc_score_np(y, raw_p), roc_auc_score_np(y, cal_p), atol=1e-6)
    assert expected_calibration_error(y, cal_p) < expected_calibration_error(y, raw_p)


# ---------------------------------------------------------------------------
# PyTorch DeBoil-EDL Tests
# ---------------------------------------------------------------------------

def _make_dummy_batch(bsz: int = 8, lk_zero_indices: tuple[int, ...] = (0, 3)):
    torch.manual_seed(7)
    e_mda = torch.randn(bsz, 32, 1024) * 0.05
    mda_mask = torch.ones(bsz, 32, dtype=torch.bool)
    mda_mask[:, 24:] = False

    e_kam = torch.randn(bsz, 6, 1024) * 0.05
    kam_mask = torch.ones(bsz, 6, dtype=torch.bool)
    kam_mask[:, 3:] = False
    for idx in lk_zero_indices:
        kam_mask[idx, :] = False
        e_kam[idx, :, :] = 0.0

    rho_self = torch.rand(bsz) * 0.7
    rho_peer = torch.rand(bsz) * 0.25
    for idx in lk_zero_indices:
        rho_self[idx] = 0.0
        rho_peer[idx] = 0.0

    x_fin = torch.randn(bsz, 28)
    x_gov = torch.randn(bsz, 10)
    y = torch.randint(0, 2, (bsz,)).float()
    y_inq = torch.randint(0, 2, (bsz, 6)).float()
    inq_mask = torch.ones(bsz, dtype=torch.bool)
    return e_mda, mda_mask, e_kam, kam_mask, rho_self, rho_peer, x_fin, x_gov, y, y_inq, inq_mask


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_symmetric_yager_permutation_invariance_and_mass_conservation() -> None:
    torch.manual_seed(123)
    # Construct 3 random valid opinions with b0 + b1 + u == 1
    def rand_op(n: int = 16):
        alpha = torch.rand(n, 3) + 0.05
        alpha = alpha / alpha.sum(dim=-1, keepdim=True)
        return alpha[:, 0], alpha[:, 1], alpha[:, 2]

    ops = [rand_op() for _ in range(3)]
    ref_b0, ref_b1, ref_u, ref_k = symmetric_yager_fuse(
        [o[0] for o in ops], [o[1] for o in ops], [o[2] for o in ops]
    )
    # Mass conservation: b0 + b1 + u == 1 strictly
    assert torch.allclose(ref_b0 + ref_b1 + ref_u, torch.ones_like(ref_u), atol=1e-6)
    assert (ref_k >= 0.0).all() and (ref_k <= 1.0).all()

    # Exact permutation invariance over all 6 permutations of 3 views
    for perm in itertools.permutations(range(3)):
        b0, b1, u, k = symmetric_yager_fuse(
            [ops[i][0] for i in perm],
            [ops[i][1] for i in perm],
            [ops[i][2] for i in perm],
        )
        assert torch.allclose(b0, ref_b0, atol=1e-6)
        assert torch.allclose(b1, ref_b1, atol=1e-6)
        assert torch.allclose(u, ref_u, atol=1e-6)
        assert torch.allclose(k, ref_k, atol=1e-6)

    # Zadeh paradox immunity: extreme conflict must preserve uncertainty instead of collapsing
    b0_c = [torch.tensor([0.99]), torch.tensor([0.0]), torch.tensor([0.0])]
    b1_c = [torch.tensor([0.0]), torch.tensor([0.99]), torch.tensor([0.0])]
    u_c = [torch.tensor([0.01]), torch.tensor([0.01]), torch.tensor([1.0])]
    _, _, u_yager, k_yager = symmetric_yager_fuse(b0_c, b1_c, u_c)
    _, _, u_demp, _ = dempster_fuse(b0_c, b1_c, u_c)
    assert float(k_yager.item()) > 0.95
    assert float(u_yager.item()) > 0.95
    assert float(u_yager.item()) > float(u_demp.item())


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_null_sink_lk_zero_boundary_and_backward() -> None:
    model = DeBoilEDL(DeBoilEDLConfig(ablation="full"))
    model.train()
    batch = _make_dummy_batch(bsz=6, lk_zero_indices=(0, 3))
    e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p, x_fin, x_gov, y, y_inq, inq_mask = batch

    out = model(
        e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p, x_fin, x_gov,
        return_aux=True, return_details=True,
    )
    a_null = out["a_null_per_seg"]
    a_null_mean = out["a_null_mean"]
    assert a_null is not None and a_null_mean is not None
    # On L_k == 0 rows, escape weight must be identically 1.0
    assert torch.allclose(a_null[0], torch.ones_like(a_null[0]), atol=1e-6)
    assert torch.allclose(a_null[3], torch.ones_like(a_null[3]), atol=1e-6)
    assert torch.isclose(a_null_mean[0], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(a_null_mean[3], torch.tensor(1.0), atol=1e-6)

    # Mass conservation in full model output
    assert torch.allclose(
        out["b0_fused"] + out["b1_fused"] + out["u_fused"],
        torch.ones_like(out["u_fused"]),
        atol=1e-5,
    )
    # Non-negative directional conflict weights
    assert (out["conflict_weights"] >= 0.0).all()

    # Single-batch backward pass produces finite non-zero gradients
    crit = DeBoilEDLLoss(pos_weight=5.0, kl_lambda=0.05, aux_gamma=0.2)
    losses = crit(out, y_true=y, epoch=1, y_inq_aux=y_inq, inq_aux_mask=inq_mask)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    has_nonzero_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in model.parameters()
    )
    assert has_nonzero_grad


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_aux_head_physical_removal() -> None:
    model = DeBoilEDL(DeBoilEDLConfig(ablation="full"))
    assert model.has_aux_head
    model.strip_aux_head()
    assert not model.has_aux_head
    assert not any("aux_head" in name for name, _ in model.named_parameters())

    model.eval()
    batch = _make_dummy_batch(bsz=4, lk_zero_indices=(1,))
    e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p, x_fin, x_gov, *_ = batch
    out = model(e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p, x_fin, x_gov, return_aux=True)
    assert out["aux_logits"] is None
    assert torch.isfinite(out["prob"]).all()


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
@pytest.mark.parametrize("ablation", ABLATION_CHOICES)
def test_all_ablation_switches_forward(ablation: str) -> None:
    model = DeBoilEDL(DeBoilEDLConfig(ablation=ablation))
    batch = _make_dummy_batch(bsz=4, lk_zero_indices=(0,))
    e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p, x_fin, x_gov, *_ = batch
    out = model(e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p, x_fin, x_gov, return_aux=False)
    assert out["prob"].shape == (4,)
    assert torch.isfinite(out["prob"]).all()
    assert ((out["prob"] >= 0.0) & (out["prob"] <= 1.0)).all()
    assert torch.allclose(
        out["b0_fused"] + out["b1_fused"] + out["u_fused"],
        torch.ones_like(out["u_fused"]),
        atol=1e-5,
    )
