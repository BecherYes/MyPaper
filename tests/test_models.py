"""Unit tests for E1 DeBoil-EDL model, Yager fusion, Null-Sink, aux stripping, and metrics."""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
import numpy as np
import pytest

from src.evaluation.export_paper_tables import (
    MAIN_MODELS_ORDER,
    _rank_best_and_second,
    build_table2,
)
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
from src.evaluation.stress_and_stats import (
    SIG_BASELINE_ORDER,
    _format_sig_outputs,
    _format_table4_outputs,
    delong_roc_test,
    load_extra_baseline_preds,
    paired_bootstrap_pr_auc_test,
)
from src.models.baselines import (
    LogisticBaseline,
    XGBoostBaseline,
    XGBoostPlatt,
    dempster_fuse_np,
    pool_text_features_np,
)
from src.models.data_loader import load_shared_bundle, verify_data_contract

try:
    import xgboost  # noqa: F401
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import torch
    from src.models.baselines import (
        ConcatMLP,
        CrossAttnMM,
        EvidentialViewLoss,
        UMARStyleDempster,
        dempster_fuse_exact,
        pool_text_features_torch,
    )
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

    # Single-batch backward pass produces finite non-zero gradients (including dirty NaN padding!)
    e_mda_dirty = e_mda.clone()
    e_kam_dirty = e_kam.clone()
    e_mda_dirty[:, 24:, :] = float("nan")
    e_kam_dirty[0, :, :] = float("nan")
    out_dirty = model(
        e_mda_dirty, mda_mask, e_kam_dirty, kam_mask, rho_s, rho_p, x_fin, x_gov,
        return_aux=True, return_details=True,
    )
    assert torch.isfinite(out_dirty["prob"]).all() and torch.isfinite(out_dirty["u_fused"]).all()
    assert out_dirty["logit_ev"] is not None and out_dirty["logit_corrob"] is not None
    assert out_dirty["alpha_ev"] is not None
    assert ((out_dirty["alpha_ev"] >= 0.25) & (out_dirty["alpha_ev"] <= 0.65)).all()

    crit = DeBoilEDLLoss(pos_weight=5.0, kl_lambda=0.05, aux_gamma=0.2)
    losses = crit(out_dirty, y_true=y, epoch=1, y_inq_aux=y_inq, inq_aux_mask=inq_mask)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    has_nonzero_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in model.parameters()
    )
    assert has_nonzero_grad
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in model.named_parameters()
        if n.startswith("corrob_")
    )
    assert model.raw_gate_b0.grad is not None and torch.isfinite(model.raw_gate_b0.grad).all()
    assert model.raw_gate_b1.grad is not None and torch.isfinite(model.raw_gate_b1.grad).all()

    # CUDA FP16 AMP forward + backward regression check for DeBoil-EDL v4
    if torch.cuda.is_available():
        m_cuda = DeBoilEDL(DeBoilEDLConfig(ablation="full")).cuda()
        m_cuda.train()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            out_c = m_cuda(
                e_mda_dirty.half().cuda(),
                mda_mask.cuda(),
                e_kam_dirty.half().cuda(),
                kam_mask.cuda(),
                rho_s.cuda(),
                rho_p.cuda(),
                x_fin.cuda(),
                x_gov.cuda(),
                return_aux=True,
            )
            loss_c = crit(out_c, y_true=y.cuda(), epoch=1, y_inq_aux=y_inq.cuda(), inq_aux_mask=inq_mask.cuda())["total"]
        assert torch.isfinite(out_c["prob"]).all() and torch.isfinite(loss_c)
        loss_c.backward()
        for p in m_cuda.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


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


# ---------------------------------------------------------------------------
# Extra Fair Baselines & Pipeline Integration Tests
# ---------------------------------------------------------------------------

class _UncalibratedLinearMock:
    """Deterministic uncalibrated score generator (simulates scale_pos_weight shift)."""

    def __init__(self, w: np.ndarray, shift: float = 2.4) -> None:
        self.w = np.asarray(w, dtype=np.float64)
        self.shift = float(shift)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, **kwargs) -> "_UncalibratedLinearMock":
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = np.asarray(x, dtype=np.float64) @ self.w + self.shift
        return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def test_xgboost_platt_monotonic_ranking_and_ece_improvement() -> None:
    rng = np.random.RandomState(101)
    d = 38
    w_true = np.zeros(d, dtype=np.float64)
    w_true[:5] = [1.4, -1.1, 0.9, -0.7, 0.6]

    def _gen(n: int):
        x = rng.randn(n, d).astype(np.float32)
        p_true = 1.0 / (1.0 + np.exp(-(x @ w_true - 2.4)))  # ~8-12% positive rate
        y = (rng.rand(n) < p_true).astype(np.float32)
        return x, y

    x_tr, y_tr = _gen(800)
    x_va, y_va = _gen(600)
    x_te, y_te = _gen(800)

    # Leakage guard: must refuse fitting without Val split
    with pytest.raises(ValueError):
        XGBoostPlatt(seed=42, base_model=_UncalibratedLinearMock(w_true)).fit(x_tr, y_tr)

    model = XGBoostPlatt(seed=42, base_model=_UncalibratedLinearMock(w_true, shift=0.8))
    model.fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
    assert model.cal_scale > 0.0

    raw_p = model.predict_raw_proba(x_te)
    cal_p = model.predict_proba(x_te)
    assert np.isfinite(cal_p).all()
    assert np.all((cal_p > 0.0) & (cal_p < 1.0))

    # Strict rank preservation on both AUROC and PR-AUC
    assert np.isclose(roc_auc_score_np(y_te, raw_p), roc_auc_score_np(y_te, cal_p), atol=1e-12)
    assert np.isclose(
        average_precision_score_np(y_te, raw_p),
        average_precision_score_np(y_te, cal_p),
        atol=1e-12,
    )
    # Dramatic ECE improvement on overconfident scores
    assert expected_calibration_error(y_te, cal_p) < expected_calibration_error(y_te, raw_p) * 0.35

    # Also verify 2D sklearn-style `(N, 2)` predict_proba base estimator handling
    class _TwoColMock:
        def fit(self, x_tr_, y_tr_):
            return self

        def predict_proba(self, x_):
            p1 = _UncalibratedLinearMock(w_true, shift=0.8).predict_proba(x_)
            return np.column_stack([1.0 - p1, p1])

    model_2d = XGBoostPlatt(seed=42, base_model=_TwoColMock()).fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
    cal_p_2d = model_2d.predict_proba(x_te)
    assert cal_p_2d.shape == (len(y_te),)
    assert np.allclose(cal_p_2d, cal_p, atol=1e-12)


@pytest.mark.skipif(not _HAS_XGB, reason="xgboost not installed")
def test_xgboost_platt_real_xgboost() -> None:
    rng = np.random.RandomState(42)
    x = rng.randn(600, 12).astype(np.float32)
    logits = x[:, 0] * 1.4 - x[:, 1] * 1.1 - 2.3
    y = (rng.rand(600) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    x_tr, y_tr = x[:300], y[:300]
    x_va, y_va = x[300:450], y[300:450]
    x_te, y_te = x[450:], y[450:]

    raw_xgb = XGBoostBaseline(seed=42, n_estimators=30).fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
    platt_xgb = XGBoostPlatt(seed=42, n_estimators=30).fit(x_tr, y_tr, x_val=x_va, y_val=y_va)

    p_raw = raw_xgb.predict_proba(x_te)
    p_cal = platt_xgb.predict_proba(x_te)
    assert np.isclose(roc_auc_score_np(y_te, p_raw), roc_auc_score_np(y_te, p_cal), atol=1e-10)
    assert np.isclose(
        average_precision_score_np(y_te, p_raw),
        average_precision_score_np(y_te, p_cal),
        atol=1e-10,
    )
    assert expected_calibration_error(y_te, p_cal) <= expected_calibration_error(y_te, p_raw)


def test_dempster_fuse_np_numerical_stability_and_conflict_collapse() -> None:
    rng = np.random.RandomState(99)
    # 1. Mass conservation across random 3-view opinions
    ops = []
    for _ in range(3):
        a = rng.rand(32, 3) + 0.05
        a /= a.sum(axis=-1, keepdims=True)
        ops.append((a[:, 0], a[:, 1], a[:, 2]))
    b0, b1, u, k = dempster_fuse_np([o[0] for o in ops], [o[1] for o in ops], [o[2] for o in ops])
    assert np.isfinite(b0).all() and np.isfinite(b1).all() and np.isfinite(u).all()
    assert np.allclose(b0 + b1 + u, np.ones_like(u), atol=1e-6)
    assert np.all((b0 >= 0.0) & (b1 >= 0.0) & (u >= 0.0) & (k >= 0.0) & (k <= 1.0))

    # 1b. Exact 3-view permutation invariance of (b0, b1, u, k) and exact match to analytical K_123
    prod_b0u = np.prod([o[0] + o[2] for o in ops], axis=0)
    prod_b1u = np.prod([o[1] + o[2] for o in ops], axis=0)
    prod_u = np.prod([o[2] for o in ops], axis=0)
    k_analytical = 1.0 - (prod_b0u + prod_b1u - prod_u)
    assert np.allclose(k, k_analytical, atol=1e-12)
    for perm in itertools.permutations(range(3)):
        pb0, pb1, pu, pk = dempster_fuse_np(
            [ops[i][0] for i in perm],
            [ops[i][1] for i in perm],
            [ops[i][2] for i in perm],
        )
        assert np.allclose(pb0, b0, atol=1e-12)
        assert np.allclose(pb1, b1, atol=1e-12)
        assert np.allclose(pu, u, atol=1e-12)
        assert np.allclose(pk, k, atol=1e-12)

    # 2. High-conflict Zadeh paradox: Dempster collapses uncertainty `u_demp` near 0
    b0_z = [np.array([0.99]), np.array([0.0]), np.array([0.0])]
    b1_z = [np.array([0.0]), np.array([0.99]), np.array([0.0])]
    u_z = [np.array([0.01]), np.array([0.01]), np.array([1.0])]
    _, _, u_demp_z, k_z = dempster_fuse_np(b0_z, b1_z, u_z)
    assert float(k_z[0]) > 0.95
    assert float(u_demp_z[0]) < 0.02

    # 3. Extreme K == 1.0 boundary (division by 1 - K = 0 guarded by eps): zero NaN/Inf
    b0_e = [np.array([1.0]), np.array([0.0]), np.array([0.0])]
    b1_e = [np.array([0.0]), np.array([1.0]), np.array([0.0])]
    u_e = [np.array([0.0]), np.array([0.0]), np.array([1.0])]
    b0_out, b1_out, u_out, k_out = dempster_fuse_np(b0_e, b1_e, u_e)
    assert np.isfinite(b0_out).all() and np.isfinite(b1_out).all() and np.isfinite(u_out).all()
    assert np.allclose(b0_out + b1_out + u_out, np.ones_like(u_out), atol=1e-6)
    assert np.isclose(float(k_out[0]), 1.0, atol=1e-6)


def test_pool_text_features_np_handles_lk_zero_and_lm_zero() -> None:
    rng = np.random.RandomState(5)
    e_mda = rng.randn(4, 32, 16).astype(np.float16)
    mda_mask = np.ones((4, 32), dtype=bool)
    mda_mask[2, :] = False  # L_m == 0 boundary
    e_mda[2, :, :] = np.nan  # NaN inside masked-out padding must NOT leak!
    mda_mask[1, 20:] = False
    e_mda[1, 20:, :] = np.nan
    e_kam = rng.randn(4, 6, 16).astype(np.float16)
    kam_mask = np.ones((4, 6), dtype=bool)
    kam_mask[0, :] = False  # L_k == 0 boundary
    kam_mask[3, :] = False
    e_kam[0, :, :] = np.nan  # NaN inside masked-out L_k == 0 slots
    e_kam[3, :, :] = np.inf
    rho_s = np.array([0.0, 0.5, 0.3, 0.0], dtype=np.float32)
    rho_p = np.array([0.0, 0.2, 0.1, 0.0], dtype=np.float32)

    pooled = pool_text_features_np(e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p, chunk_size=2)
    assert pooled.shape == (4, 34)
    assert np.isfinite(pooled).all()
    assert np.allclose(pooled[0, 16:32], 0.0)
    assert np.allclose(pooled[3, 16:32], 0.0)
    assert np.allclose(pooled[2, :16], 0.0)


def test_export_paper_tables_9_model_merge_preserves_original_values(tmp_path: Path) -> None:
    seeds = (42, 43, 44, 45, 46)
    orig_models = ("Logistic", "XGBoost", "LightGBM", "TextOnlyMLP", "DeBoil-EDL")
    extra_models = ("XGBoostPlatt", "ConcatMLP", "CrossAttnMM", "UMARStyleDempster")
    metric_cols = [
        "pr_auc",
        "auroc",
        "recall_at_5pct",
        "recall_at_10pct",
        "precision_at_100",
        "ndcg_at_100",
        "f1",
        "ece",
        "cost_saving_10_1",
    ]
    fieldnames = ["model", "ablation", "seed", "split"] + metric_cols

    def _make_row(model: str, seed: int, offset: float) -> dict:
        d = {"model": model, "ablation": "test", "seed": seed, "split": "test"}
        for j, c in enumerate(metric_cols):
            val = offset + 0.001 * (seed - 42) + 0.01 * j
            if c == "ece":
                val = max(0.005, 0.05 - offset * 0.05 + 0.0005 * (seed - 42))
            elif c == "cost_saving_10_1":
                val = 10.0 + offset * 20.0 + 0.1 * (seed - 42)
            d[c] = val
        return d

    base_offsets = {
        "Logistic": 0.18,
        "XGBoost": 0.21,
        "LightGBM": 0.17,
        "TextOnlyMLP": 0.11,
        "DeBoil-EDL": 0.23,
        "XGBoostPlatt": 0.21,
        "ConcatMLP": 0.19,
        "CrossAttnMM": 0.20,
        "UMARStyleDempster": 0.205,
    }

    # Write original e1_full_seed*.csv only first to capture reference metrics
    for s in seeds:
        with open(tmp_path / f"e1_full_seed{s}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for m in orig_models:
                w.writerow(_make_row(m, s, base_offsets[m]))

    ref_rows, _, _ = build_table2(tmp_path, seeds=seeds)
    ref_map = {r["model"]: r for r in ref_rows}
    assert len(ref_rows) == 5

    # Now write incremental e1_extra_baselines_seed*.csv (including an adversarial
    # altered DeBoil-EDL row to verify archived models are strictly locked)
    for s in seeds:
        with open(tmp_path / f"e1_extra_baselines_seed{s}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for m in extra_models:
                w.writerow(_make_row(m, s, base_offsets[m]))
            # Adversarial row that MUST be ignored
            w.writerow(_make_row("DeBoil-EDL", s, 0.99))

    merged_rows, md_text, tex_text = build_table2(tmp_path, seeds=seeds)
    assert [r["model"] for r in merged_rows] == list(MAIN_MODELS_ORDER)
    assert len(merged_rows) == 9

    # Original 5 models must match reference bit-for-bit
    merged_map = {r["model"]: r for r in merged_rows}
    for m in orig_models:
        for c in metric_cols:
            assert np.isclose(merged_map[m][f"{c}_mean"], ref_map[m][f"{c}_mean"], atol=1e-12)
            assert np.isclose(merged_map[m][f"{c}_std"], ref_map[m][f"{c}_std"], atol=1e-12)
            assert merged_map[m][c] == ref_map[m][c]

    # Verify LaTeX & Markdown integrity
    assert "XGBoost + Val Platt" in tex_text
    assert "Multimodal Concat-MLP" in tex_text
    assert "Cross-Attn Multimodal" in tex_text
    assert "UMAR-Style 3-View Dempster" in tex_text
    assert r"\textbf{DeBoil-EDL (Ours)}" in tex_text
    assert "XGBoost + Val Platt" in md_text

    # Verify 3-dir merge (tables_v4 DeBoil-EDL + tables_v3 archived baselines + tables_v3 extra baselines)
    v4_dir = tmp_path / "tables_v4"
    v4_dir.mkdir()
    for s in seeds:
        with open(v4_dir / f"e1_full_seed{s}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerow(_make_row("DeBoil-EDL", s, 0.25))  # distinct v4 value
    v4_rows, _, _ = build_table2(
        v4_dir, seeds=seeds, extra_tables_dir=tmp_path, baseline_tables_dir=tmp_path
    )
    assert [r["model"] for r in v4_rows] == list(MAIN_MODELS_ORDER)
    v4_map = {r["model"]: r for r in v4_rows}
    assert v4_map["DeBoil-EDL"]["pr_auc_mean"] > ref_map["DeBoil-EDL"]["pr_auc_mean"]
    for m in ("Logistic", "XGBoost", "LightGBM", "TextOnlyMLP"):
        assert np.isclose(v4_map[m]["pr_auc_mean"], ref_map[m]["pr_auc_mean"], atol=1e-12)

    # Verify table2_main_5seed.csv fallback & NaN-safe ranking
    fallback_dir = tmp_path / "fallback_only"
    fallback_dir.mkdir()
    real_t2 = Path("results/tables/table2_main_5seed.csv")
    if real_t2.exists():
        (fallback_dir / "table2_main_5seed.csv").write_text(
            real_t2.read_text(encoding="utf-8"), encoding="utf-8"
        )
        fb_rows, _, _ = build_table2(fallback_dir, seeds=seeds, extra_tables_dir=tmp_path)
        assert [r["model"] for r in fb_rows] == list(MAIN_MODELS_ORDER)
    best_nan, second_nan = _rank_best_and_second([0.22, float("nan"), 0.19], True, decimals=4)
    assert best_nan == 0.22 and second_nan == 0.19


def test_run_extra_baselines_skip_completed_and_subset_merge(tmp_path: Path) -> None:
    from src.models.run_extra_baselines import (
        EXTRA_BASELINE_MODELS,
        _merge_existing_seed_outputs,
        _seed_is_complete,
    )

    csv_p = tmp_path / "e1_extra_baselines_seed42.csv"
    npz_p = tmp_path / "extra_baselines_preds_seed42.npz"

    # Partial seed (only 1 of 4 models present) must NOT be treated as complete for all 4
    csv_p.write_text("model,split,pr_auc\nXGBoostPlatt,test,0.21\n", encoding="utf-8")
    np.savez(
        npz_p,
        test_row_idx=np.array([0, 1], dtype=np.int64),
        test_prob_XGBoostPlatt=np.array([0.1, 0.2], dtype=np.float32),
    )
    assert _seed_is_complete(csv_p, npz_p, ["XGBoostPlatt"])
    assert not _seed_is_complete(csv_p, npz_p, EXTRA_BASELINE_MODELS)

    # Subset merge preserves prior completed models while adding new model
    new_rows = [{"model": "ConcatMLP", "split": "test", "pr_auc": 0.20}]
    new_payload = {
        "test_row_idx": np.array([0, 1], dtype=np.int64),
        "test_prob_ConcatMLP": np.array([0.15, 0.25], dtype=np.float32),
    }
    merged_rows, merged_payload = _merge_existing_seed_outputs(csv_p, npz_p, new_rows, new_payload)
    assert {r["model"] for r in merged_rows} == {"XGBoostPlatt", "ConcatMLP"}
    assert "test_prob_XGBoostPlatt" in merged_payload
    assert "test_prob_ConcatMLP" in merged_payload


def test_stress_and_stats_caption_bugfix_and_extra_cache_merge(tmp_path: Path) -> None:
    rng = np.random.RandomState(2026)
    n_te = 200
    te_idx = np.arange(1000, 1000 + n_te, dtype=np.int64)
    y_te = (rng.rand(n_te) < 0.12).astype(np.float64)
    seeds = [42, 43]

    # Write synthetic extra_baselines_preds_seed*.npz
    for s in seeds:
        rs = np.random.RandomState(s)
        payload = {
            "seed": np.int64(s),
            "test_row_idx": te_idx,
            "y_test": y_te.astype(np.float32),
            "test_prob_XGBoostPlatt": np.clip(0.1 + 0.3 * y_te + rs.rand(n_te) * 0.2, 0.01, 0.99).astype(np.float32),
            "test_prob_ConcatMLP": np.clip(0.1 + 0.2 * y_te + rs.rand(n_te) * 0.25, 0.01, 0.99).astype(np.float32),
            "test_prob_CrossAttnMM": np.clip(0.1 + 0.25 * y_te + rs.rand(n_te) * 0.2, 0.01, 0.99).astype(np.float32),
            "test_prob_UMARStyleDempster": np.clip(0.1 + 0.22 * y_te + rs.rand(n_te) * 0.22, 0.01, 0.99).astype(np.float32),
            "threshold_XGBoostPlatt": np.float64(0.25),
            "threshold_ConcatMLP": np.float64(0.25),
            "threshold_CrossAttnMM": np.float64(0.25),
            "threshold_UMARStyleDempster": np.float64(0.25),
            "test_u_demp": rs.uniform(0.05, 0.35, size=n_te).astype(np.float32),
            "test_k_demp": rs.uniform(0.0, 0.5, size=n_te).astype(np.float32),
        }
        np.savez_compressed(tmp_path / f"extra_baselines_preds_seed{s}.npz", **payload)

    loaded = load_extra_baseline_preds(
        tmp_path, seeds=seeds, expected_test_len=n_te, expected_test_row_idx=te_idx
    )
    assert set(loaded.keys()) == {"XGBoostPlatt", "ConcatMLP", "CrossAttnMM", "UMARStyleDempster"}
    assert loaded["UMARStyleDempster"]["u_demp_seeds"].shape == (2, n_te)

    # Row-index mismatch must raise ValueError
    with pytest.raises(ValueError):
        load_extra_baseline_preds(
            tmp_path, seeds=seeds, expected_test_len=n_te, expected_test_row_idx=te_idx + 1
        )

    # Verify Table 4 Panel A LaTeX caption has NO hardcoded "Table 4 (Panel A):" prefix
    stress_rows = []
    for m in ("DeBoil-EDL", "XGBoostPlatt", "CrossAttnMM", "UMARStyleDempster"):
        stress_rows.append(
            {
                "subgroup": "all_test",
                "subgroup_label": "All Test (2023-2024)",
                "model": m,
                "n_samples": n_te,
                "n_positives": int(y_te.sum()),
                "pos_rate": float(y_te.mean()),
                "pr_auc_mean": 0.22,
                "pr_auc_std": 0.01,
                "pr_auc": "0.2200 ± 0.0100",
                "auroc_mean": 0.72,
                "auroc_std": 0.01,
                "auroc": "0.7200 ± 0.0100",
                "recall_at_5pct_mean": 0.18,
                "recall_at_5pct_std": 0.01,
                "recall_at_5pct": "0.1800 ± 0.0100",
                "recall_at_10pct_mean": 0.28,
                "recall_at_10pct_std": 0.01,
                "recall_at_10pct": "0.2800 ± 0.0100",
                "precision_at_100_mean": 0.45,
                "precision_at_100_std": 0.02,
                "precision_at_100": "0.4500 ± 0.0200",
                "ndcg_at_100_mean": 0.50,
                "ndcg_at_100_std": 0.02,
                "ndcg_at_100": "0.5000 ± 0.0200",
                "ece_mean": 0.01,
                "ece_std": 0.001,
                "ece": "0.0100 ± 0.0010",
                "cost_saving_10_1_mean": 20.0,
                "cost_saving_10_1_std": 1.0,
                "cost_saving_10_1": "20.00 ± 1.00",
            }
        )
    _format_table4_outputs(stress_rows, tmp_path)
    t4_tex = (tmp_path / "table4_panelA_stress.tex").read_text(encoding="utf-8")
    assert r"\caption{High-Stakes Subgroup Stress Tests" in t4_tex
    assert r"\caption{Table 4" not in t4_tex
    assert "XGBoost + Platt" in t4_tex
    assert "Cross-Attn MM" in t4_tex
    assert "UMAR-Dempster" in t4_tex

    # Verify Paired Bootstrap & DeLong + significance table formatting
    assert "XGBoostPlatt" in SIG_BASELINE_ORDER
    p_deboil = np.clip(0.08 + 0.4 * y_te + rng.rand(n_te) * 0.15, 0.01, 0.99)
    sig_rows = []
    for bname in ("XGBoostPlatt", "ConcatMLP", "CrossAttnMM", "UMARStyleDempster"):
        p_b = loaded[bname]["probs_seeds"].mean(axis=0)
        boot = paired_bootstrap_pr_auc_test(y_te, p_deboil, p_b, n_boot=100, seed=42)
        dl = delong_roc_test(y_te, p_deboil, p_b)
        assert 0.0 <= boot["p_value"] <= 1.0
        assert 0.0 <= dl["p_value"] <= 1.0
        sig_rows.append(
            {
                "eval_mode": "5-Seed Ensemble",
                "baseline": bname,
                "deboil_pr_auc": boot["pr_auc_a"],
                "baseline_pr_auc": boot["pr_auc_b"],
                "delta_pr_auc": boot["delta_pr_auc"],
                "pr_auc_ci_low": boot["ci_low"],
                "pr_auc_ci_high": boot["ci_high"],
                "pr_auc_p_value": boot["p_value"],
                "pr_auc_sig": "*" if boot["p_value"] < 0.05 else "n.s.",
                "deboil_auroc": dl["auc_a"],
                "baseline_auroc": dl["auc_b"],
                "delta_auroc": dl["delta_auc"],
                "delong_z": dl["z_stat"],
                "delong_p_value": dl["p_value"],
                "delong_sig": "*" if dl["p_value"] < 0.05 else "n.s.",
            }
        )
    _format_sig_outputs(sig_rows, tmp_path)
    sig_tex = (tmp_path / "table2_significance.tex").read_text(encoding="utf-8")
    assert "XGBoost + Platt" in sig_tex
    assert "Concat-MLP" in sig_tex
    assert "Cross-Attn MM" in sig_tex
    assert "UMAR-Dempster" in sig_tex
    assert "nonlinearity of the Platt sigmoid" in sig_tex

    # Corrupted NaN probability cache must be rejected cleanly
    bad_dir = tmp_path / "bad_cache"
    bad_dir.mkdir()
    np.savez(
        bad_dir / "extra_baselines_preds_seed42.npz",
        test_row_idx=te_idx,
        test_prob_XGBoostPlatt=np.full(n_te, np.nan, dtype=np.float32),
    )
    with pytest.raises(ValueError):
        load_extra_baseline_preds(
            bad_dir, seeds=[42], expected_test_len=n_te, expected_test_row_idx=te_idx
        )


def test_plot_figure2_with_extra_baselines(tmp_path: Path) -> None:
    from src.evaluation.plot_figures import plot_figure2, select_figure2_models

    rng = np.random.RandomState(11)
    n = 400
    y = (rng.rand(n) < 0.09).astype(np.float64)
    raw_score = 1.2 * y + rng.randn(n) * 0.8
    cache = {
        "deboil_prob_ens": 1.0 / (1.0 + np.exp(-(raw_score - 2.3))),
        "prob_XGBoost_ens": 1.0 / (1.0 + np.exp(-(raw_score * 0.95))),
        "prob_XGBoostPlatt_ens": 1.0 / (1.0 + np.exp(-(raw_score * 0.95 - 2.3))),
        "prob_CrossAttnMM_ens": 1.0 / (1.0 + np.exp(-(raw_score * 0.85 - 2.3))),
        "prob_UMARStyleDempster_ens": 1.0 / (1.0 + np.exp(-(raw_score * 0.80 - 2.3))),
        "prob_ConcatMLP_ens": 1.0 / (1.0 + np.exp(-(raw_score * 0.70 - 2.3))),
        "prob_Logistic_ens": 1.0 / (1.0 + np.exp(-(raw_score * 0.75))),
    }
    selected = select_figure2_models(cache, y)
    assert "DeBoil-EDL" in selected
    assert "XGBoost + Platt" in selected
    assert "Cross-Attn MM" in selected
    assert "UMAR-Dempster" in selected
    plot_figure2(y, selected, out_dir=tmp_path)
    assert (tmp_path / "fig2_lift_pr_calibration.pdf").stat().st_size > 1000
    assert (tmp_path / "fig2_lift_pr_calibration.png").stat().st_size > 1000


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_concat_mlp_forward_backward_and_lk_zero() -> None:
    model = ConcatMLP(tab_dim=38, txt_dim=2050, hidden_dim=128, num_res_blocks=2)
    model.train()
    batch = _make_dummy_batch(bsz=6, lk_zero_indices=(0, 3))
    e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p, x_fin, x_gov, y, *_ = batch
    # Also test L_m == 0 row and fp16 text embeddings
    mda_mask[2, :] = False
    logits = model.forward_from_raw(
        e_mda.half(), mda_mask, e_kam.half(), kam_mask, rho_s, rho_p, x_fin, x_gov
    )
    assert logits.shape == (6,)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in model.parameters()
    )

    # Single-sample batch (B == 1) edge case
    model.eval()
    with torch.no_grad():
        x_tab_1 = torch.cat([x_fin[:1], x_gov[:1]], dim=-1)
        x_txt_1 = pool_text_features_torch(
            e_mda[:1], mda_mask[:1], e_kam[:1], kam_mask[:1], rho_s[:1], rho_p[:1]
        )
        out_1 = model(x_tab_1, x_txt_1)
        assert out_1.shape == (1,) and torch.isfinite(out_1).all()


    # CUDA FP16 AMP forward + backward regression check (when GPU is available, e.g. Colab)
    if torch.cuda.is_available():
        m_cuda = ConcatMLP(tab_dim=38, txt_dim=2050, hidden_dim=128, num_res_blocks=2).cuda()
        m_cuda.train()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            out_c = m_cuda.forward_from_raw(
                e_mda.half().cuda(),
                mda_mask.cuda(),
                e_kam.half().cuda(),
                kam_mask.cuda(),
                rho_s.cuda(),
                rho_p.cuda(),
                x_fin.cuda(),
                x_gov.cuda(),
            )
            loss_c = torch.nn.functional.binary_cross_entropy_with_logits(out_c.float(), y.cuda())
        assert torch.isfinite(out_c).all() and torch.isfinite(loss_c)
        loss_c.backward()


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_cross_attn_mm_softmax_row_sum_and_lk_zero_fallback() -> None:
    model = CrossAttnMM(emb_dim=1024, hidden_dim=128, num_heads=4, fin_dim=28, gov_dim=10)
    model.train()
    batch = _make_dummy_batch(bsz=6, lk_zero_indices=(0, 3))
    e_mda, mda_mask, e_kam, kam_mask, _, _, x_fin, x_gov, y, *_ = batch
    mda_mask[5, :] = False  # also stress L_m == 0
    # Inject NaN into masked-out padding slots to confirm zero leakage from dirty padding
    e_mda = e_mda.clone()
    e_kam = e_kam.clone()
    e_mda[5, :, :] = float("nan")
    e_kam[0, :, :] = float("nan")

    logits, details = model(
        e_mda.half(), mda_mask, e_kam.half(), kam_mask, x_fin, x_gov, return_details=True
    )
    assert logits.shape == (6,)
    assert torch.isfinite(logits).all()

    attn = details["attn_weights"]  # [B, H, L_m, L_k]
    ctx = details["ctx"]  # [B, L_m, D]
    # Standard Softmax row-sum == 1.0 on rows with valid KAMs (L_k > 0)
    for idx in (1, 2, 4, 5):
        row_sums = attn[idx].sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
        # Masked KAM columns (indices 3..5) strictly 0.0
        assert torch.allclose(attn[idx, :, :, 3:], torch.zeros_like(attn[idx, :, :, 3:]), atol=1e-6)

    # L_k == 0 rows must safely fall back to zero attention and zero context vector
    for idx in (0, 3):
        assert torch.allclose(attn[idx], torch.zeros_like(attn[idx]), atol=1e-6)
        assert torch.allclose(ctx[idx], torch.zeros_like(ctx[idx]), atol=1e-6)

    # Backward pass with L_k == 0 and L_m == 0 rows produces strictly finite gradients
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    # Literal empty L_k == 0 and L_m == 0 tensor dimensions edge cases + CPU bf16 autocast
    model.eval()
    with torch.no_grad():
        empty_kam = torch.zeros(2, 0, 1024)
        empty_kam_mask = torch.zeros(2, 0, dtype=torch.bool)
        logits_empty, det_empty = model(
            e_mda[:2], mda_mask[:2], empty_kam, empty_kam_mask, x_fin[:2], x_gov[:2], return_details=True
        )
        assert logits_empty.shape == (2,) and torch.isfinite(logits_empty).all()
        assert torch.allclose(det_empty["ctx"], torch.zeros_like(det_empty["ctx"]), atol=1e-6)

        empty_mda = torch.zeros(2, 0, 1024)
        empty_mda_mask = torch.zeros(2, 0, dtype=torch.bool)
        logits_empty_m = model(empty_mda, empty_mda_mask, empty_kam, empty_kam_mask, x_fin[:2], x_gov[:2])
        assert logits_empty_m.shape == (2,) and torch.isfinite(logits_empty_m).all()

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            logits_bf16 = model(
                e_mda[:2].half(), mda_mask[:2], e_kam[:2].half(), kam_mask[:2], x_fin[:2], x_gov[:2]
            )
            assert logits_bf16.shape == (2,) and torch.isfinite(logits_bf16).all()

    # CUDA FP16 AMP forward + backward regression check (specifically catches FP16 masked_fill overflow)
    if torch.cuda.is_available():
        m_cuda = CrossAttnMM(emb_dim=1024, hidden_dim=128, num_heads=4, fin_dim=28, gov_dim=10).cuda()
        m_cuda.train()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            logits_c, det_c = m_cuda(
                e_mda.half().cuda(),
                mda_mask.cuda(),
                e_kam.half().cuda(),
                kam_mask.cuda(),
                x_fin.cuda(),
                x_gov.cuda(),
                return_details=True,
            )
            loss_c = torch.nn.functional.binary_cross_entropy_with_logits(logits_c.float(), y.cuda())
        assert torch.isfinite(logits_c).all() and torch.isfinite(loss_c)
        assert torch.allclose(det_c["ctx"][0], torch.zeros_like(det_c["ctx"][0]), atol=1e-5)
        loss_c.backward()
        for p in m_cuda.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_umar_style_dempster_independent_views_and_stability() -> None:
    model = UMARStyleDempster(txt_dim=2050, fin_dim=28, gov_dim=10)
    crit = EvidentialViewLoss(pos_weight=1.5, kl_lambda=0.05)

    batch = _make_dummy_batch(bsz=6, lk_zero_indices=(0, 3))
    e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p, x_fin, x_gov, y, *_ = batch
    x_txt = pool_text_features_torch(e_mda, mda_mask, e_kam, kam_mask, rho_s, rho_p)

    # 1. Strictly independent training of each view updates ONLY that view's gradients
    for view_name, x_in in (("text", x_txt), ("fin", x_fin), ("gov", x_gov)):
        model.zero_grad(set_to_none=True)
        op = model.get_view_module(view_name)(x_in)
        loss = crit(op["alpha"], y, epoch=2)
        assert torch.isfinite(loss)
        loss.backward()
        for other in ("text", "fin", "gov"):
            grads = [p.grad for p in model.get_view_module(other).parameters()]
            if other == view_name:
                assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
            else:
                assert all(g is None for g in grads)

    # 2. Static inference-time classical Dempster fusion (mass conservation & zero NaN)
    model.eval()
    with torch.no_grad():
        out = model.forward_from_raw(
            e_mda.half(), mda_mask, e_kam.half(), kam_mask, rho_s, rho_p, x_fin, x_gov
        )
    for key in ("prob", "logit", "b0_demp", "b1_demp", "u_demp", "k_demp"):
        assert out[key].shape == (6,)
        assert torch.isfinite(out[key]).all()
    assert torch.allclose(
        out["b0_demp"] + out["b1_demp"] + out["u_demp"],
        torch.ones_like(out["u_demp"]),
        atol=1e-5,
    )
    assert ((out["prob"] > 0.0) & (out["prob"] < 1.0)).all()
    assert ((out["u_demp"] >= 0.0) & (out["u_demp"] <= 1.0)).all()

    # 3. High-conflict Zadeh paradox collapse vs Symmetric Yager & exact 3-view permutation invariance
    b0_c = [torch.tensor([0.99]), torch.tensor([0.0]), torch.tensor([0.0])]
    b1_c = [torch.tensor([0.0]), torch.tensor([0.99]), torch.tensor([0.0])]
    u_c = [torch.tensor([0.01]), torch.tensor([0.01]), torch.tensor([1.0])]
    _, _, u_demp, k_demp = dempster_fuse_exact(b0_c, b1_c, u_c)
    _, _, u_yager, k_yager = symmetric_yager_fuse(b0_c, b1_c, u_c)
    assert torch.isclose(k_demp, k_yager, atol=1e-6)
    assert float(k_demp.item()) > 0.95
    assert float(u_demp.item()) < 0.02
    assert float(u_demp.item()) < float(u_yager.item())

    # Exact permutation invariance across all 6 permutations of 3 asymmetric views (including k_demp!)
    b0_p = [torch.tensor([0.8]), torch.tensor([0.0]), torch.tensor([0.1])]
    b1_p = [torch.tensor([0.0]), torch.tensor([0.6]), torch.tensor([0.7])]
    u_p = [torch.tensor([0.2]), torch.tensor([0.4]), torch.tensor([0.2])]
    ref_b0, ref_b1, ref_u, ref_k = dempster_fuse_exact(b0_p, b1_p, u_p)
    _, _, _, yager_k_p = symmetric_yager_fuse(b0_p, b1_p, u_p)
    assert torch.allclose(ref_k, yager_k_p, atol=1e-6)
    for perm in itertools.permutations(range(3)):
        pb0, pb1, pu, pk = dempster_fuse_exact(
            [b0_p[i] for i in perm], [b1_p[i] for i in perm], [u_p[i] for i in perm]
        )
        assert torch.allclose(pb0, ref_b0, atol=1e-6)
        assert torch.allclose(pb1, ref_b1, atol=1e-6)
        assert torch.allclose(pu, ref_u, atol=1e-6)
        assert torch.allclose(pk, ref_k, atol=1e-6)

    # 4. Extreme K == 1.0 boundary in dempster_fuse_exact produces zero NaNs
    b0_k1 = [torch.tensor([1.0]), torch.tensor([0.0]), torch.tensor([0.0])]
    b1_k1 = [torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([0.0])]
    u_k1 = [torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([1.0])]
    b0_f, b1_f, u_f, k_f = dempster_fuse_exact(b0_k1, b1_k1, u_k1)
    assert torch.isfinite(b0_f).all() and torch.isfinite(b1_f).all() and torch.isfinite(u_f).all()
    assert torch.allclose(b0_f + b1_f + u_f, torch.ones_like(u_f), atol=1e-6)
    assert torch.isclose(k_f, torch.tensor([1.0]), atol=1e-6)

    # 5. CUDA FP16 AMP forward + independent view backward regression check (when GPU is available)
    if torch.cuda.is_available():
        m_cuda = UMARStyleDempster(txt_dim=2050, fin_dim=28, gov_dim=10).cuda()
        m_cuda.train()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            op_f = m_cuda.fin_view(x_fin.cuda())
            loss_f = crit(op_f["alpha"], y.cuda(), epoch=1)
        assert torch.isfinite(loss_f)
        loss_f.backward()
        m_cuda.eval()
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            out_c = m_cuda.forward_from_raw(
                e_mda.half().cuda(),
                mda_mask.cuda(),
                e_kam.half().cuda(),
                kam_mask.cuda(),
                rho_s.cuda(),
                rho_p.cuda(),
                x_fin.cuda(),
                x_gov.cuda(),
            )
        assert torch.isfinite(out_c["prob"]).all() and torch.isfinite(out_c["u_demp"]).all()
