"""Table 4 Panel A High-Stakes Subgroup Stress Tests & Statistical Significance Tests.

Features:
- Zero-retrain inference from `checkpoints_v3/ckpt_e1_full_seed42..46.pt` on the
  2023-2024 A-Share test set (with `strip_aux_head()` + saved Val Platt calibration).
- Zero-retrain loading of incremental extra-baseline prediction caches
  (`extra_baselines_preds_seed{seed}.npz`: `XGBoostPlatt`, `ConcatMLP`, `CrossAttnMM`,
  `UMARStyleDempster`, plus `u_demp` / `k_demp`).
- Subgroup stress tests:
    1. All Test (2023-2024)
    2. Standard Unqualified Opinion (`clean_opinion == 1`) hidden restatement blind test
    3. First-Time Offenders (`is_first_time_offender == 1`)
    4. Year 2023 & Year 2024 cohort breakdown
- Statistical significance tests (DeBoil-EDL vs. Tabular & Multimodal Baselines):
    - Paired Bootstrap test for PR-AUC (two-sided p-value + 95% CI)
    - Exact Fast DeLong test (Sun & Xu, 2014) for AUROC (z-stat + two-sided p-value)
- Exports:
    - `table4_panelA_stress.{csv,md,tex}`
    - `table2_significance.{csv,md,tex}`
    - `e1_test_predictions_v3.npz` (reused by `plot_figures.py` for instant plotting)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.metrics import (
    average_precision_score_np,
    compute_all_metrics,
    find_best_f1_threshold,
    roc_auc_score_np,
)
from src.models.baselines import (
    LightGBMBaseline,
    LogisticBaseline,
    XGBoostBaseline,
    XGBoostPlatt,
)
from src.models.data_loader import (
    E1Dataset,
    get_partition_indices,
    get_target_array,
    load_shared_bundle,
    verify_data_contract,
)
from src.models.train_e1 import apply_platt_calibration, set_seed

try:
    import torch
    from torch.utils.data import DataLoader
    from src.models.deboil_edl import DeBoilEDL, DeBoilEDLConfig
    from src.models.train_e1 import _get_autocast_context, resolve_device
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    DeBoilEDL = None  # type: ignore[assignment]
    DeBoilEDLConfig = None  # type: ignore[assignment]
    _get_autocast_context = None  # type: ignore[assignment]
    resolve_device = None  # type: ignore[assignment]
    _HAS_TORCH = False


EXTRA_BASELINE_MODELS: Tuple[str, ...] = (
    "XGBoostPlatt",
    "ConcatMLP",
    "CrossAttnMM",
    "UMARStyleDempster",
)

STRESS_MODEL_ORDER: Tuple[str, ...] = (
    "DeBoil-EDL",
    "XGBoost",
    "XGBoostPlatt",
    "CrossAttnMM",
    "UMARStyleDempster",
    "ConcatMLP",
    "Logistic",
    "LightGBM",
)

SIG_BASELINE_ORDER: Tuple[str, ...] = (
    "XGBoost",
    "XGBoostPlatt",
    "Logistic",
    "LightGBM",
    "ConcatMLP",
    "CrossAttnMM",
    "UMARStyleDempster",
)

MODEL_DISPLAY_PLAIN: Dict[str, str] = {
    "DeBoil-EDL": "DeBoil-EDL",
    "XGBoost": "XGBoost",
    "XGBoostPlatt": "XGBoost + Platt",
    "ConcatMLP": "Concat-MLP",
    "CrossAttnMM": "Cross-Attn MM",
    "UMARStyleDempster": "UMAR-Dempster",
    "Logistic": "Logistic",
    "LightGBM": "LightGBM",
}

MODEL_DISPLAY_TEX: Dict[str, str] = {
    "DeBoil-EDL": r"\textbf{DeBoil-EDL}",
    "XGBoost": "XGBoost",
    "XGBoostPlatt": "XGBoost + Platt",
    "ConcatMLP": "Concat-MLP",
    "CrossAttnMM": "Cross-Attn MM",
    "UMARStyleDempster": "UMAR-Dempster",
    "Logistic": "Logistic",
    "LightGBM": "LightGBM",
}


def _no_grad_if_torch(fn):
    return torch.no_grad()(fn) if _HAS_TORCH else fn


# ---------------------------------------------------------------------------
# Statistical Significance Tests: Exact Fast DeLong (AUROC) & Paired Bootstrap (PR-AUC)
# ---------------------------------------------------------------------------

def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute midranks for tie-aware fast DeLong (Sun & Xu, 2014)."""
    idx = np.argsort(x)
    z = x[idx]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[idx] = t
    return out


def _fast_delong_cov(
    preds_sorted_transposed: np.ndarray, label_1_count: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) O(N log N) DeLong AUROC & covariance estimator.

    Args:
        preds_sorted_transposed: shape `[K, N]` where the first `label_1_count` columns
            are positive samples (`y == 1`) and the remaining columns are negatives (`y == 0`).
        label_1_count: number of positive samples `m`.
    Returns:
        aucs: shape `[K]`
        delong_cov: shape `[K, K]`
    """
    m = int(label_1_count)
    n = preds_sorted_transposed.shape[1] - m
    pos = preds_sorted_transposed[:, :m]
    neg = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])

    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1.0) / 2.0) / float(m * n)
    v01 = (tz[:, :m] - tx) / float(n)
    v10 = 1.0 - (tz[:, m:] - ty) / float(m)

    sx = np.cov(v01)
    sy = np.cov(v10)
    delong_cov = sx / float(m) + sy / float(n)
    return aucs, delong_cov


def delong_roc_test(
    y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray
) -> Dict[str, float]:
    """Two-sided paired DeLong test comparing AUROC(prob_a) vs. AUROC(prob_b)."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pa = np.asarray(prob_a, dtype=np.float64).reshape(-1)
    pb = np.asarray(prob_b, dtype=np.float64).reshape(-1)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return {
            "auc_a": roc_auc_score_np(y, pa),
            "auc_b": roc_auc_score_np(y, pb),
            "delta_auc": roc_auc_score_np(y, pa) - roc_auc_score_np(y, pb),
            "z_stat": 0.0,
            "p_value": 1.0,
        }

    order = np.concatenate([pos_idx, neg_idx])
    stacked = np.vstack([pa[order], pb[order]])
    aucs, cov = _fast_delong_cov(stacked, len(pos_idx))
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-18:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = diff / math.sqrt(var)
        p_val = float(2.0 * norm.sf(abs(z_stat)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "delta_auc": diff,
        "z_stat": float(z_stat),
        "p_value": p_val,
    }


def paired_bootstrap_pr_auc_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired bootstrap test comparing PR-AUC(prob_a) vs. PR-AUC(prob_b)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pa = np.asarray(prob_a, dtype=np.float64).reshape(-1)
    pb = np.asarray(prob_b, dtype=np.float64).reshape(-1)

    ap_a = average_precision_score_np(y, pa)
    ap_b = average_precision_score_np(y, pb)
    obs_diff = ap_a - ap_b

    rng = np.random.RandomState(seed)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yb = y[idx]
        if yb.sum() <= 0.0:
            diffs[b] = 0.0
        else:
            diffs[b] = average_precision_score_np(yb, pa[idx]) - average_precision_score_np(
                yb, pb[idx]
            )

    # Two-sided bootstrap p-value with +1 smoothing
    p_le = (float(np.sum(diffs <= 0.0)) + 1.0) / float(n_boot + 1)
    p_ge = (float(np.sum(diffs >= 0.0)) + 1.0) / float(n_boot + 1)
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "pr_auc_a": float(ap_a),
        "pr_auc_b": float(ap_b),
        "delta_pr_auc": float(obs_diff),
        "ci_low": float(ci_lo),
        "ci_high": float(ci_hi),
        "p_value": p_val,
    }


def _p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "†"
    return "n.s."


# ---------------------------------------------------------------------------
# Zero-Retrain Checkpoint Inference
# ---------------------------------------------------------------------------

@_no_grad_if_torch
def infer_deboil_checkpoint(
    ckpt_path: Path,
    loader: "DataLoader",
    device: "torch.device",
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Load a saved DeBoil-EDL v3 checkpoint and run zero-retrain detailed inference."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = DeBoilEDLConfig(**ckpt["config"])
    model = DeBoilEDL(cfg)
    # Checkpoints were saved after strip_aux_head()
    model.strip_aux_head()
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()

    cal_scale = float(ckpt.get("cal_scale", 1.0))
    cal_bias = float(ckpt.get("cal_bias", 0.0))
    threshold = float(ckpt.get("threshold", 0.5))

    logits_list, probs_raw_list, u_list, k_list, c_list = [], [], [], [], []
    a_null_seg_list, a_null_mean_list = [], []
    view_b1: Dict[str, List[np.ndarray]] = {"mis": [], "fin": [], "gov": []}
    view_u: Dict[str, List[np.ndarray]] = {"mis": [], "fin": [], "gov": []}

    for batch in loader:
        e_mda = batch["e_mda"].to(device, non_blocking=True)
        mda_mask = batch["mda_mask"].to(device, non_blocking=True)
        e_kam_spec = batch["e_kam_spec"].to(device, non_blocking=True)
        kam_mask = batch["kam_mask"].to(device, non_blocking=True)
        rho_self_mean = batch["rho_self_mean"].to(device, non_blocking=True)
        rho_peer_mean = batch["rho_peer_mean"].to(device, non_blocking=True)
        x_fin = batch["x_fin"].to(device, non_blocking=True)
        x_gov = batch["x_gov"].to(device, non_blocking=True)

        with _get_autocast_context(device, use_amp):
            keep_fp16 = bool(use_amp and device.type in ("cuda", "mps"))
            out = model(
                e_mda=e_mda if keep_fp16 else e_mda.float(),
                mda_mask=mda_mask,
                e_kam_spec=e_kam_spec if keep_fp16 else e_kam_spec.float(),
                kam_mask=kam_mask,
                rho_self_mean=rho_self_mean,
                rho_peer_mean=rho_peer_mean,
                x_fin=x_fin,
                x_gov=x_gov,
                return_aux=False,
                return_details=True,
            )

        logits_list.append(out["logit"].detach().cpu().numpy())
        probs_raw_list.append(out["prob"].detach().cpu().numpy())
        u_list.append(out["u_fused"].detach().cpu().numpy())
        k_list.append(out["k_total"].detach().cpu().numpy())
        c_list.append(out["conflict_vec"].detach().cpu().numpy())
        if out.get("a_null_per_seg") is not None:
            a_null_seg_list.append(out["a_null_per_seg"].detach().cpu().numpy())
        if out.get("a_null_mean") is not None:
            a_null_mean_list.append(out["a_null_mean"].detach().cpu().numpy())
        v_ops = out.get("view_opinions", {})
        for v in ("mis", "fin", "gov"):
            if v in v_ops:
                view_b1[v].append(v_ops[v]["b1"].detach().cpu().numpy())
                view_u[v].append(v_ops[v]["u"].detach().cpu().numpy())

    logits = np.concatenate(logits_list, axis=0)
    prob_cal = apply_platt_calibration(logits, cal_scale, cal_bias)

    return {
        "prob": prob_cal,
        "prob_raw": np.concatenate(probs_raw_list, axis=0),
        "logit": logits,
        "u_fused": np.concatenate(u_list, axis=0),
        "k_total": np.concatenate(k_list, axis=0),
        "conflict_vec": np.concatenate(c_list, axis=0),
        "a_null_per_seg": np.concatenate(a_null_seg_list, axis=0) if a_null_seg_list else None,
        "a_null_mean": np.concatenate(a_null_mean_list, axis=0) if a_null_mean_list else None,
        "view_b1": {v: np.concatenate(lst, axis=0) for v, lst in view_b1.items() if lst},
        "view_u": {v: np.concatenate(lst, axis=0) for v, lst in view_u.items() if lst},
        "threshold": threshold,
        "cal_scale": cal_scale,
        "cal_bias": cal_bias,
    }


def fit_tabular_baseline_probs(
    bundle: Dict[str, Any],
    part_idx: Dict[str, np.ndarray],
    seeds: Sequence[int],
) -> Dict[str, Dict[str, Any]]:
    """Train fast tabular baselines (Logistic, XGBoost, LightGBM) across seeds for paired tests."""
    x_all = np.concatenate(
        [
            np.asarray(bundle["x_fin"], dtype=np.float32),
            np.asarray(bundle["x_gov"], dtype=np.float32),
        ],
        axis=1,
    )
    y_tr = get_target_array(bundle, "train")[part_idx["train"]]
    y_va = get_target_array(bundle, "val")[part_idx["val"]]
    x_tr = x_all[part_idx["train"]]
    x_va = x_all[part_idx["val"]]
    x_te = x_all[part_idx["test"]]

    out: Dict[str, Dict[str, Any]] = {}
    for name, cls in (
        ("Logistic", LogisticBaseline),
        ("XGBoost", XGBoostBaseline),
        ("LightGBM", LightGBMBaseline),
    ):
        probs_seeds: List[np.ndarray] = []
        ths: List[float] = []
        platt_probs: List[np.ndarray] = []
        platt_ths: List[float] = []
        try:
            for s in seeds:
                set_seed(s)
                clf = cls(seed=s)
                if name == "Logistic":
                    clf.fit(x_tr, y_tr)
                else:
                    clf.fit(x_tr, y_tr, x_val=x_va, y_val=y_va)
                p_va = clf.predict_proba(x_va)
                p_te = clf.predict_proba(x_te)
                ths.append(find_best_f1_threshold(y_va, p_va))
                probs_seeds.append(p_te)
                if name == "XGBoost":
                    xp = XGBoostPlatt(seed=s, base_model=clf).calibrate(x_va, y_va)
                    pv_cal = xp.predict_proba(x_va)
                    pt_cal = xp.predict_proba(x_te)
                    platt_ths.append(find_best_f1_threshold(y_va, pv_cal))
                    platt_probs.append(pt_cal)
            out[name] = {
                "probs_seeds": np.stack(probs_seeds, axis=0),
                "thresholds": ths,
            }
            print(f"[INFO] Fitted baseline {name} across {len(seeds)} seeds.")
            if name == "XGBoost" and platt_probs:
                out["XGBoostPlatt"] = {
                    "probs_seeds": np.stack(platt_probs, axis=0),
                    "thresholds": platt_ths,
                }
                print(f"[INFO] Calibrated fallback XGBoostPlatt across {len(seeds)} seeds.")
        except ImportError as exc:
            print(f"[WARN] Skipping baseline {name}: {exc}")
    return out


def load_extra_baseline_preds(
    extra_pred_dir: Path,
    seeds: Sequence[int],
    expected_test_len: Optional[int] = None,
    expected_test_row_idx: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load zero-retrain `extra_baselines_preds_seed{seed}.npz` caches across seeds."""
    seed_caches: Dict[int, Dict[str, np.ndarray]] = {}
    for s in seeds:
        p = extra_pred_dir / f"extra_baselines_preds_seed{s}.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as data:
            cache = {k: data[k] for k in data.files}
        if expected_test_row_idx is not None and "test_row_idx" in cache:
            if not np.array_equal(
                np.asarray(cache["test_row_idx"], dtype=np.int64),
                np.asarray(expected_test_row_idx, dtype=np.int64),
            ):
                raise ValueError(
                    f"Test row index misalignment in {p}; refusing to mix mismatched test rows."
                )
        seed_caches[s] = cache

    if not seed_caches:
        return {}

    out: Dict[str, Dict[str, Any]] = {}
    for mname in EXTRA_BASELINE_MODELS:
        prob_key = f"test_prob_{mname}"
        th_key = f"threshold_{mname}"
        if not all((s in seed_caches and prob_key in seed_caches[s]) for s in seeds):
            present_seeds = [s for s in seeds if s in seed_caches and prob_key in seed_caches[s]]
            if present_seeds:
                print(
                    f"[WARN] Extra baseline {mname} only present for seeds {present_seeds} "
                    f"(expected {list(seeds)}); skipping incomplete model."
                )
            continue

        probs_list: List[np.ndarray] = []
        ths: List[float] = []
        for s in seeds:
            p_te = np.asarray(seed_caches[s][prob_key], dtype=np.float64).reshape(-1)
            if not np.isfinite(p_te).all():
                raise ValueError(f"Non-finite cached probabilities for {mname} seed {s} in {extra_pred_dir}")
            if expected_test_len is not None and len(p_te) != expected_test_len:
                raise ValueError(
                    f"Length mismatch for {mname} seed {s}: got {len(p_te)}, expected {expected_test_len}"
                )
            probs_list.append(p_te)
            ths.append(float(seed_caches[s][th_key]) if th_key in seed_caches[s] else 0.5)

        entry: Dict[str, Any] = {
            "probs_seeds": np.stack(probs_list, axis=0),
            "thresholds": ths,
        }
        if mname == "UMARStyleDempster":
            for extra_k, out_k in (
                ("test_u_demp", "u_demp_seeds"),
                ("test_k_demp", "k_demp_seeds"),
                ("test_b0_demp", "b0_demp_seeds"),
                ("test_b1_demp", "b1_demp_seeds"),
            ):
                if all(extra_k in seed_caches[s] for s in seeds):
                    entry[out_k] = np.stack(
                        [np.asarray(seed_caches[s][extra_k], dtype=np.float64).reshape(-1) for s in seeds],
                        axis=0,
                    )
        out[mname] = entry
        print(f"[INFO] Loaded cached extra baseline {mname} ({len(seeds)} seeds) from {extra_pred_dir}")

    return out


# ---------------------------------------------------------------------------
# Export Helpers
# ---------------------------------------------------------------------------

def _write_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _format_table4_outputs(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    _write_csv(rows, out_dir / "table4_panelA_stress.csv")

    # Markdown
    md_lines = [
        "### Table 4 (Panel A): High-Stakes Subgroup Stress Tests on A-Share Test Set (5-Seed Mean ± SD)",
        "",
        "| Subgroup | Model | N (Pos, Rate) | PR-AUC | AUROC | R@5% | R@10% | P@100 | NDCG@100 | ECE | CS@10:1 (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        disp = MODEL_DISPLAY_PLAIN.get(r["model"], r["model"])
        model_disp = f"**{disp}**" if r["model"] == "DeBoil-EDL" else disp
        n_str = f"{int(r['n_samples'])} ({int(r['n_positives'])}, {r['pos_rate']*100:.2f}%)"
        md_lines.append(
            f"| {r['subgroup_label']} | {model_disp} | {n_str} | "
            f"{r['pr_auc']} | {r['auroc']} | {r['recall_at_5pct']} | {r['recall_at_10pct']} | "
            f"{r['precision_at_100']} | {r['ndcg_at_100']} | {r['ece']} | {r['cost_saving_10_1']} |"
        )
    (out_dir / "table4_panelA_stress.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX (clean descriptive caption without hardcoded `Table 4 (Panel A):` prefix)
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{High-Stakes Subgroup Stress Tests on the A-Share Test Set (2023--2024; 5-Seed Mean $\pm$ SD, Zero-Retrain Inference).}",
        r"\label{tab:stress_panelA}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Subgroup ($N$ / Pos) & Model & PR-AUC $\uparrow$ & AUROC $\uparrow$ & R@5\% $\uparrow$ & R@10\% $\uparrow$ & P@100 $\uparrow$ & NDCG@100 $\uparrow$ & ECE $\downarrow$ & CS@10:1 (\%) $\uparrow$ \\",
        r"\midrule",
    ]
    prev_sg = None
    for r in rows:
        sg = r["subgroup_label"]
        if prev_sg is not None and sg != prev_sg:
            tex_lines.append(r"\midrule")
        sg_cell = f"{sg} ({int(r['n_samples'])}/{int(r['n_positives'])})" if sg != prev_sg else ""
        prev_sg = sg
        m_cell = MODEL_DISPLAY_TEX.get(r["model"], r["model"])

        def _pm(key: str, dec: int = 4) -> str:
            s = f"{r[key + '_mean']:.{dec}f} \\pm {r[key + '_std']:.{dec}f}"
            return rf"$\mathbf{{{s}}}$" if r["model"] == "DeBoil-EDL" else rf"${s}$"

        tex_lines.append(
            f"{sg_cell} & {m_cell} & "
            f"{_pm('pr_auc')} & {_pm('auroc')} & {_pm('recall_at_5pct')} & {_pm('recall_at_10pct')} & "
            f"{_pm('precision_at_100')} & {_pm('ndcg_at_100')} & {_pm('ece')} & {_pm('cost_saving_10_1', 2)} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (out_dir / "table4_panelA_stress.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def _sig_tex_escape(sig: str) -> str:
    return r"$\dagger$" if sig == "†" else sig


def _format_sig_outputs(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    _write_csv(rows, out_dir / "table2_significance.csv")

    md_lines = [
        "### Paired Statistical Significance Tests (DeBoil-EDL v3 vs. Baselines on 2023–2024 Test Set)",
        "",
        "| Eval Mode | Baseline | Δ PR-AUC (95% CI) | Bootstrap p-value | Δ AUROC | DeLong z-stat | DeLong p-value |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        b_disp = MODEL_DISPLAY_PLAIN.get(r["baseline"], r["baseline"])
        md_lines.append(
            f"| {r['eval_mode']} | {b_disp} | "
            f"{r['delta_pr_auc']:+.4f} [{r['pr_auc_ci_low']:+.4f}, {r['pr_auc_ci_high']:+.4f}] | "
            f"{r['pr_auc_p_value']:.4f} ({r['pr_auc_sig']}) | "
            f"{r['delta_auroc']:+.4f} | {r['delong_z']:+.3f} | "
            f"{r['delong_p_value']:.4f} ({r['delong_sig']}) |"
        )
    md_lines.extend(
        [
            "",
            "_Note: Per-seed, `XGBoost + Platt` (`XGBoostPlatt`) applies a strictly monotonic 2-parameter Val-only Platt transform to `XGBoost` scores and therefore yields identical single-seed rank tests (e.g., Seed 42); under 5-seed probability averaging, minor differences arise from the nonlinearity of the Platt sigmoid._",
        ]
    )
    (out_dir / "table2_significance.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Two-Sided Statistical Significance Tests of \texttt{DeBoil-EDL} against Tabular and Multimodal Baselines on the 2023--2024 Test Set (Paired Bootstrap for PR-AUC; Exact DeLong Test for AUROC).}",
        r"\label{tab:significance}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Mode & Baseline & $\Delta$PR-AUC & Boot. $p$ & $\Delta$AUROC & DeLong $p$ \\",
        r"\midrule",
    ]
    for r in rows:
        b_tex = MODEL_DISPLAY_TEX.get(r["baseline"], r["baseline"])
        tex_lines.append(
            f"{r['eval_mode']} & {b_tex} & "
            rf"${r['delta_pr_auc']:+.4f}$ & ${r['pr_auc_p_value']:.4f}$ ({_sig_tex_escape(r['pr_auc_sig'])}) & "
            rf"${r['delta_auroc']:+.4f}$ & ${r['delong_p_value']:.4f}$ ({_sig_tex_escape(r['delong_sig'])}) \\"
        )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{minipage}{\columnwidth}",
            r"\vspace{3pt}",
            r"\footnotesize\textit{Notes:} Per-seed, \texttt{XGBoost + Platt} applies a strictly monotonic Val-only Platt transform to \texttt{XGBoost} scores and thus yields identical single-seed rank tests; under 5-seed probability averaging, minor differences arise from the nonlinearity of the Platt sigmoid. Significance: $^{***}p<0.001$, $^{**}p<0.01$, $^{*}p<0.05$, $^{\dagger}p<0.10$.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    (out_dir / "table2_significance.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Table 4A stress tests & paired significance tests.")
    p.add_argument("--data-path", type=str, default="data/embeddings/shared_bge_m3_2017_2024.pt")
    p.add_argument("--ckpt-dir", type=str, default="data/results/checkpoints_v3")
    p.add_argument(
        "--extra-pred-dir",
        type=str,
        default="",
        help="Directory containing `extra_baselines_preds_seed{seed}.npz` (auto-probed if omitted).",
    )
    p.add_argument("--out-dir", type=str, default="results/tables")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--amp", action="store_true")
    return p.parse_args(argv)


def _resolve_extra_pred_dir(args: argparse.Namespace) -> Optional[Path]:
    if args.extra_pred_dir:
        return Path(args.extra_pred_dir)
    candidates = [
        Path(args.ckpt_dir).parent / "tables_v3",
        Path(args.out_dir),
        Path("data/results/tables_v3"),
    ]
    for cand in candidates:
        if cand.exists() and any(cand.glob("extra_baselines_preds_seed*.npz")):
            return cand
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to run zero-retrain DeBoil-EDL checkpoint inference.")
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)

    print(f"[INFO] Loading bundle: {args.data_path}")
    bundle = load_shared_bundle(args.data_path)
    verify_data_contract(bundle)
    part_idx = get_partition_indices(bundle)
    te_idx = part_idx["test"]

    y_te_all = get_target_array(bundle, "test")
    y_te = y_te_all[te_idx]
    year_te = np.asarray(bundle["year"])[te_idx].astype(np.int64)
    clean_op_te = np.asarray(bundle["clean_opinion"])[te_idx].astype(np.int64)
    first_off_te = np.asarray(bundle["is_first_time_offender"])[te_idx].astype(np.int64)
    stkcd_te = np.asarray([str(s) for s in bundle["stkcd"]])[te_idx]

    device = resolve_device(args.device)
    ds_test = E1Dataset(bundle, te_idx, y_te_all, include_aux=False)
    dl_test = DataLoader(
        ds_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # 1) Zero-retrain inference for DeBoil-EDL checkpoints (seeds 42..46)
    deboil_seed_res: List[Dict[str, Any]] = []
    valid_seeds: List[int] = []
    for s in args.seeds:
        ckpt_path = ckpt_dir / f"ckpt_e1_full_seed{s}.pt"
        if not ckpt_path.exists():
            print(f"[WARN] Checkpoint not found, skipping seed {s}: {ckpt_path}")
            continue
        print(f"[INFO] Running zero-retrain inference on {ckpt_path.name} ({device})...")
        res = infer_deboil_checkpoint(ckpt_path, dl_test, device=device, use_amp=args.amp)
        deboil_seed_res.append(res)
        valid_seeds.append(s)

    if not deboil_seed_res:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir} for seeds {args.seeds}")

    deboil_probs_seeds = np.stack([r["prob"] for r in deboil_seed_res], axis=0)  # [S, N_te]
    deboil_ths = [r["threshold"] for r in deboil_seed_res]

    # Ensemble averages across seeds for plotting & paired significance
    deboil_prob_ens = deboil_probs_seeds.mean(axis=0)
    deboil_u_ens = np.mean([r["u_fused"] for r in deboil_seed_res], axis=0)
    deboil_k_ens = np.mean([r["k_total"] for r in deboil_seed_res], axis=0)
    deboil_c_ens = np.mean([r["conflict_vec"] for r in deboil_seed_res], axis=0)
    deboil_a_null_seg_ens = (
        np.mean([r["a_null_per_seg"] for r in deboil_seed_res], axis=0)
        if deboil_seed_res[0]["a_null_per_seg"] is not None
        else None
    )
    deboil_a_null_mean_ens = (
        np.mean([r["a_null_mean"] for r in deboil_seed_res], axis=0)
        if deboil_seed_res[0]["a_null_mean"] is not None
        else None
    )

    # 2) Fit fast tabular baselines & load zero-retrain extra-baseline prediction caches
    baselines = fit_tabular_baseline_probs(bundle, part_idx, seeds=valid_seeds)

    extra_pred_dir = _resolve_extra_pred_dir(args)
    extra_baselines: Dict[str, Dict[str, Any]] = {}
    if extra_pred_dir is not None and extra_pred_dir.exists():
        extra_baselines = load_extra_baseline_preds(
            extra_pred_dir,
            seeds=valid_seeds,
            expected_test_len=len(y_te),
            expected_test_row_idx=te_idx,
        )
    else:
        print("[INFO] No `extra_baselines_preds_seed*.npz` cache found; proceeding with tabular baselines.")

    # Cached extra baselines take precedence (e.g., cached XGBoostPlatt matches run_extra_baselines.py)
    merged_baselines: Dict[str, Dict[str, Any]] = {**baselines, **extra_baselines}

    all_models: Dict[str, Dict[str, Any]] = {
        "DeBoil-EDL": {"probs_seeds": deboil_probs_seeds, "thresholds": deboil_ths}
    }
    for mname in STRESS_MODEL_ORDER:
        if mname != "DeBoil-EDL" and mname in merged_baselines:
            all_models[mname] = merged_baselines[mname]

    # 3) Define Table 4 Panel A High-Stakes Subgroups
    ft_raw = first_off_te == 1
    if (y_te[ft_raw] == 1).sum() > 0 and (y_te[ft_raw] == 0).sum() > 0:
        ft_mask = ft_raw
        ft_label = "First-Time Offender Cohort"
    else:
        # Fallback if `is_first_time_offender` only marks positive first-time restaters
        ft_mask = (y_te == 0) | ft_raw
        ft_label = "First-Time Offender (excl. Repeat)"
        print(
            "[INFO] `is_first_time_offender == 1` only flags positive restaters; "
            "evaluating `(y == 0) | (is_first_time_offender == 1)` to exclude repeat offenders."
        )

    subgroups: List[Tuple[str, str, np.ndarray]] = [
        ("all_test", "All Test (2023-2024)", np.ones(len(y_te), dtype=bool)),
        ("clean_opinion", "Clean Opinion (MAO=0)", clean_op_te == 1),
        ("first_time_offender", ft_label, ft_mask),
        ("year_2023", "Test Cohort 2023", year_te == 2023),
        ("year_2024", "Test Cohort 2024", year_te == 2024),
    ]

    stress_rows: List[Dict[str, Any]] = []
    metric_keys = [
        ("pr_auc", 4),
        ("auroc", 4),
        ("recall_at_5pct", 4),
        ("recall_at_10pct", 4),
        ("precision_at_100", 4),
        ("ndcg_at_100", 4),
        ("ece", 4),
        ("cost_saving_10_1", 2),
    ]

    for sg_key, sg_label, mask in subgroups:
        y_sub = y_te[mask]
        if len(y_sub) == 0 or y_sub.sum() == 0:
            print(f"[WARN] Subgroup {sg_key} has no positives; skipping.")
            continue
        for mname, mdata in all_models.items():
            per_seed_m = [
                compute_all_metrics(y_sub, mdata["probs_seeds"][i][mask], threshold=mdata["thresholds"][i])
                for i in range(len(valid_seeds))
            ]
            row: Dict[str, Any] = {
                "subgroup": sg_key,
                "subgroup_label": sg_label,
                "model": mname,
                "n_samples": int(len(y_sub)),
                "n_positives": int(y_sub.sum()),
                "pos_rate": float(y_sub.mean()),
            }
            for mk, dec in metric_keys:
                vals = np.array([d[mk] for d in per_seed_m], dtype=np.float64)
                mu = float(vals.mean())
                sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                row[f"{mk}_mean"] = mu
                row[f"{mk}_std"] = sd
                row[mk] = f"{mu:.{dec}f} ± {sd:.{dec}f}"
            stress_rows.append(row)

    _format_table4_outputs(stress_rows, out_dir)
    print(f"[OK] Exported Table 4 Panel A -> {out_dir / 'table4_panelA_stress.{csv,md,tex}'}")

    # 4) Paired Statistical Significance Tests (PR-AUC Bootstrap & AUROC DeLong)
    sig_rows: List[Dict[str, Any]] = []
    first_seed_label = f"Seed {valid_seeds[0]}"
    for eval_mode, idx_sel in (("5-Seed Ensemble", None), (first_seed_label, 0)):
        p_deboil = deboil_prob_ens if idx_sel is None else deboil_probs_seeds[idx_sel]
        for bname in SIG_BASELINE_ORDER:
            if bname not in merged_baselines:
                continue
            p_base = (
                merged_baselines[bname]["probs_seeds"].mean(axis=0)
                if idx_sel is None
                else merged_baselines[bname]["probs_seeds"][idx_sel]
            )
            boot = paired_bootstrap_pr_auc_test(
                y_te, p_deboil, p_base, n_boot=args.n_boot, seed=42
            )
            dl = delong_roc_test(y_te, p_deboil, p_base)
            sig_rows.append(
                {
                    "eval_mode": eval_mode,
                    "baseline": bname,
                    "deboil_pr_auc": boot["pr_auc_a"],
                    "baseline_pr_auc": boot["pr_auc_b"],
                    "delta_pr_auc": boot["delta_pr_auc"],
                    "pr_auc_ci_low": boot["ci_low"],
                    "pr_auc_ci_high": boot["ci_high"],
                    "pr_auc_p_value": boot["p_value"],
                    "pr_auc_sig": _p_stars(boot["p_value"]),
                    "deboil_auroc": dl["auc_a"],
                    "baseline_auroc": dl["auc_b"],
                    "delta_auroc": dl["delta_auc"],
                    "delong_z": dl["z_stat"],
                    "delong_p_value": dl["p_value"],
                    "delong_sig": _p_stars(dl["p_value"]),
                }
            )

    _format_sig_outputs(sig_rows, out_dir)
    print(f"[OK] Exported Significance Tests -> {out_dir / 'table2_significance.{csv,md,tex}'}")

    # 5) Save compact inference cache `.npz` for instant Figure 2-4 generation
    cache_payload: Dict[str, Any] = {
        "seeds": np.asarray(valid_seeds, dtype=np.int64),
        "test_row_idx": te_idx.astype(np.int64),
        "stkcd_test": stkcd_te,
        "year_test": year_te,
        "y_test": y_te.astype(np.float32),
        "clean_opinion_test": clean_op_te,
        "is_first_time_offender_test": first_off_te,
        "deboil_prob_seeds": deboil_probs_seeds.astype(np.float32),
        "deboil_prob_ens": deboil_prob_ens.astype(np.float32),
        "deboil_u_fused_ens": deboil_u_ens.astype(np.float32),
        "deboil_k_total_ens": deboil_k_ens.astype(np.float32),
        "deboil_conflict_vec_ens": deboil_c_ens.astype(np.float32),
    }
    if deboil_a_null_seg_ens is not None:
        cache_payload["deboil_a_null_per_seg_ens"] = deboil_a_null_seg_ens.astype(np.float32)
    if deboil_a_null_mean_ens is not None:
        cache_payload["deboil_a_null_mean_ens"] = deboil_a_null_mean_ens.astype(np.float32)
    for v in ("mis", "fin", "gov"):
        if v in deboil_seed_res[0]["view_b1"]:
            cache_payload[f"deboil_view_b1_{v}"] = np.mean(
                [r["view_b1"][v] for r in deboil_seed_res], axis=0
            ).astype(np.float32)
            cache_payload[f"deboil_view_u_{v}"] = np.mean(
                [r["view_u"][v] for r in deboil_seed_res], axis=0
            ).astype(np.float32)
    for bname, bdata in merged_baselines.items():
        cache_payload[f"prob_{bname}_seeds"] = bdata["probs_seeds"].astype(np.float32)
        cache_payload[f"prob_{bname}_ens"] = bdata["probs_seeds"].mean(axis=0).astype(np.float32)
        if bname == "UMARStyleDempster":
            if "u_demp_seeds" in bdata:
                cache_payload["umar_u_demp_seeds"] = bdata["u_demp_seeds"].astype(np.float32)
                cache_payload["umar_u_demp_ens"] = bdata["u_demp_seeds"].mean(axis=0).astype(np.float32)
            if "k_demp_seeds" in bdata:
                cache_payload["umar_k_demp_seeds"] = bdata["k_demp_seeds"].astype(np.float32)
                cache_payload["umar_k_demp_ens"] = bdata["k_demp_seeds"].mean(axis=0).astype(np.float32)

    cache_path = out_dir / "e1_test_predictions_v3.npz"
    np.savez_compressed(cache_path, **cache_payload)
    print(f"[OK] Saved inference cache -> {cache_path}")

    # 6) Export high-conflict uncertainty collapse contrast (DeBoil-EDL vs UMAR-Dempster)
    if "umar_u_demp_ens" in cache_payload and "umar_k_demp_ens" in cache_payload:
        k_d = cache_payload["umar_k_demp_ens"].astype(np.float64)
        u_d = cache_payload["umar_u_demp_ens"].astype(np.float64)
        k_y = deboil_k_ens.astype(np.float64)
        u_y = deboil_u_ens.astype(np.float64)
        q90_d, q10_d = float(np.quantile(k_d, 0.90)), float(np.quantile(k_d, 0.10))
        q90_y, q10_y = float(np.quantile(k_y, 0.90)), float(np.quantile(k_y, 0.10))
        hi_d, lo_d = k_d >= q90_d, k_d <= q10_d
        hi_y, lo_y = k_y >= q90_y, k_y <= q10_y
        collapse_stats = {
            "deboil_edl": {
                "all_mean_u": float(u_y.mean()),
                "all_std_u": float(u_y.std()),
                "all_mean_k": float(k_y.mean()),
                "bottom10_k_thr": q10_y,
                "bottom10_mean_u": float(u_y[lo_y].mean()),
                "bottom10_pos_rate": float(y_te[lo_y].mean()),
                "top10_k_thr": q90_y,
                "top10_mean_u": float(u_y[hi_y].mean()),
                "top10_pos_rate": float(y_te[hi_y].mean()),
                "corr_k_u": float(np.corrcoef(k_y, u_y)[0, 1]) if u_y.std() > 1e-12 else 0.0,
            },
            "umar_dempster": {
                "all_mean_u": float(u_d.mean()),
                "all_std_u": float(u_d.std()),
                "all_mean_k": float(k_d.mean()),
                "bottom10_k_thr": q10_d,
                "bottom10_mean_u": float(u_d[lo_d].mean()),
                "bottom10_pos_rate": float(y_te[lo_d].mean()),
                "top10_k_thr": q90_d,
                "top10_mean_u": float(u_d[hi_d].mean()),
                "top10_pos_rate": float(y_te[hi_d].mean()),
                "corr_k_u": float(np.corrcoef(k_d, u_d)[0, 1]) if u_d.std() > 1e-12 else 0.0,
            },
            "top10_u_ratio_deboil_over_umar": float(
                u_y[hi_y].mean() / max(float(u_d[hi_d].mean()), 1e-12)
            ),
        }
        (out_dir / "conflict_collapse_summary.json").write_text(
            json.dumps(collapse_stats, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[INFO] High-conflict Top-10% mean u: DeBoil-EDL={collapse_stats['deboil_edl']['top10_mean_u']:.4f} "
            f"(pos_rate={collapse_stats['deboil_edl']['top10_pos_rate']*100:.2f}%) vs "
            f"UMAR-Dempster={collapse_stats['umar_dempster']['top10_mean_u']:.4f} "
            f"({collapse_stats['top10_u_ratio_deboil_over_umar']:.1f}x dynamic epistemic range)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
