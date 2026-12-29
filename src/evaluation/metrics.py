"""Audit-oriented evaluation metrics for imbalanced panel restatement prediction.

Implemented purely in NumPy (zero mandatory dependency on scikit-learn) so it runs
identically across Mac, Linux/Colab, and Windows RTX 3050 environments.

Required metrics per AGENTS.md & `docs/research/02_final_topic_decision.md`:
- PR-AUC (Average Precision) & AUROC
- Top-k audit-budget ranking metrics: Recall@5%/10%/20%, Precision@100, NDCG@100
- Imbalanced classification metrics: F1, G-Mean (with val-tuned or default threshold)
- Calibration: Expected Calibration Error (ECE)
- Cost-Sensitive Audit Utility: Expected Cost Saving (%) at FN:FP = 5:1, 10:1, 20:1
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _validate_binary_inputs(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if y.shape != p.shape:
        raise ValueError(f"Shape mismatch: y_true={y.shape}, y_prob={p.shape}")
    if len(y) == 0:
        raise ValueError("Empty arrays passed to metric computation.")
    p = np.clip(np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return y, p


def average_precision_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact scikit-learn compatible Average Precision (PR-AUC)."""
    y, p = _validate_binary_inputs(y_true, y_prob)
    n_pos = float(y.sum())
    if n_pos <= 0.0:
        return 0.0
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    prec = tp / ranks
    return float((prec * y_sorted).sum() / n_pos)


def roc_auc_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tie-aware Mann-Whitney U ROC-AUC."""
    y, p = _validate_binary_inputs(y_true, y_prob)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]

    # Assign average ranks for tied scores
    ranks = np.empty(len(p_sorted), dtype=np.float64)
    i = 0
    while i < len(p_sorted):
        j = i + 1
        while j < len(p_sorted) and p_sorted[j] == p_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-indexed
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(ranks[y_sorted == 1.0].sum())
    u_stat = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def recall_at_top_pct(y_true: np.ndarray, y_prob: np.ndarray, pct: float) -> float:
    """Recall captured by auditing the top `pct` fraction of firms (e.g. 0.05, 0.10, 0.20)."""
    y, p = _validate_binary_inputs(y_true, y_prob)
    n_pos = float(y.sum())
    if n_pos <= 0.0:
        return 0.0
    k = max(1, int(math.ceil(len(y) * pct)))
    top_idx = np.argsort(-p, kind="mergesort")[:k]
    return float(y[top_idx].sum() / n_pos)


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int = 100) -> float:
    y, p = _validate_binary_inputs(y_true, y_prob)
    k_eff = max(1, min(int(k), len(y)))
    top_idx = np.argsort(-p, kind="mergesort")[:k_eff]
    return float(y[top_idx].sum() / float(k_eff))


def ndcg_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int = 100) -> float:
    y, p = _validate_binary_inputs(y_true, y_prob)
    k_eff = max(1, min(int(k), len(y)))
    order = np.argsort(-p, kind="mergesort")[:k_eff]
    rel = y[order]
    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2, dtype=np.float64))
    dcg = float(np.sum(rel * discounts))

    ideal_rel = np.sort(y)[::-1][:k_eff]
    idcg = float(np.sum(ideal_rel * discounts))
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Equal-width Expected Calibration Error (ECE)."""
    y, p = _validate_binary_inputs(y_true, y_prob)
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    n = float(len(y))
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(y[mask].mean())
        conf = float(p[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def binary_f1_and_gmean(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[float, float, float, float]:
    """Return `(f1, g_mean, sensitivity, specificity)` at a given threshold."""
    y, p = _validate_binary_inputs(y_true, y_prob)
    pred = (p >= threshold).astype(np.float64)
    tp = float(((pred == 1.0) & (y == 1.0)).sum())
    fp = float(((pred == 1.0) & (y == 0.0)).sum())
    fn = float(((pred == 0.0) & (y == 1.0)).sum())
    tn = float(((pred == 0.0) & (y == 0.0)).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0.0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    g_mean = math.sqrt(max(0.0, rec * spec))
    return float(f1), float(g_mean), float(rec), float(spec)


def find_best_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid_size: int = 99,
) -> float:
    """Tune binary decision threshold strictly on validation set probabilities."""
    y, p = _validate_binary_inputs(y_true, y_prob)
    candidates = np.quantile(p, np.linspace(0.05, 0.99, grid_size))
    best_th = 0.5
    best_f1 = -1.0
    for th in np.unique(candidates):
        f1, _, _, _ = binary_f1_and_gmean(y, p, threshold=float(th))
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


def cost_sensitive_saving_pct(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    budget_pct: float = 0.10,
    fn_fp_ratio: float = 10.0,
) -> float:
    """Expected Audit Cost Saving (%) vs. random top-`budget_pct` audit selection.

    Given cost `C_FN = fn_fp_ratio`, `C_FP = 1.0`, auditing the top-k firms produces:
        Loss_model = C_FN * FN + C_FP * FP
    compared against the expected loss of auditing `k` firms uniformly at random:
        Loss_rand  = C_FN * (1 - budget_pct) * P + C_FP * budget_pct * N
    Returns `(Loss_rand - Loss_model) / Loss_rand * 100`.
    """
    y, p = _validate_binary_inputs(y_true, y_prob)
    n = len(y)
    n_pos = float(y.sum())
    n_neg = float(n) - n_pos
    k = max(1, int(math.ceil(n * budget_pct)))
    top_idx = np.argsort(-p, kind="mergesort")[:k]
    tp = float(y[top_idx].sum())
    fp = float(k) - tp
    fn = n_pos - tp

    loss_model = fn_fp_ratio * fn + 1.0 * fp
    frac = float(k) / float(n)
    loss_rand = fn_fp_ratio * (1.0 - frac) * n_pos + 1.0 * frac * n_neg
    if loss_rand <= 0.0:
        return 0.0
    return float((loss_rand - loss_model) / loss_rand * 100.0)


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: Optional[float] = None,
    budget_pct: float = 0.10,
) -> Dict[str, float]:
    """Compute the full suite of E1 audit-oriented metrics."""
    y, p = _validate_binary_inputs(y_true, y_prob)
    th = 0.5 if threshold is None else float(threshold)
    f1, g_mean, sensitivity, specificity = binary_f1_and_gmean(y, p, threshold=th)

    return {
        "n_samples": float(len(y)),
        "n_positives": float(y.sum()),
        "pos_rate": float(y.mean()),
        "pr_auc": average_precision_score_np(y, p),
        "auroc": roc_auc_score_np(y, p),
        "recall_at_5pct": recall_at_top_pct(y, p, 0.05),
        "recall_at_10pct": recall_at_top_pct(y, p, 0.10),
        "recall_at_20pct": recall_at_top_pct(y, p, 0.20),
        "precision_at_100": precision_at_k(y, p, 100),
        "ndcg_at_100": ndcg_at_k(y, p, 100),
        "f1": f1,
        "g_mean": g_mean,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "threshold": th,
        "ece": expected_calibration_error(y, p, n_bins=15),
        "cost_saving_5_1": cost_sensitive_saving_pct(y, p, budget_pct=budget_pct, fn_fp_ratio=5.0),
        "cost_saving_10_1": cost_sensitive_saving_pct(y, p, budget_pct=budget_pct, fn_fp_ratio=10.0),
        "cost_saving_20_1": cost_sensitive_saving_pct(y, p, budget_pct=budget_pct, fn_fp_ratio=20.0),
    }


def triage_quadrant_summary(
    y_true: np.ndarray,
    u_fused: np.ndarray,
    conflict_norm: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Stratify firms into 4 Human-in-the-Loop quadrants by `(u_fused, ||c||_1)` medians."""
    y = np.asarray(y_true, dtype=np.float64)
    u = np.asarray(u_fused, dtype=np.float64)
    c = np.asarray(conflict_norm, dtype=np.float64)
    u_med = float(np.median(u))
    c_med = float(np.median(c))

    quads = {
        "low_u_low_c": (u <= u_med) & (c <= c_med),
        "low_u_high_c": (u <= u_med) & (c > c_med),
        "high_u_low_c": (u > u_med) & (c <= c_med),
        "high_u_high_c": (u > u_med) & (c > c_med),
    }
    summary: Dict[str, Dict[str, float]] = {}
    for name, mask in quads.items():
        cnt = int(mask.sum())
        summary[name] = {
            "count": float(cnt),
            "positives": float(y[mask].sum()) if cnt > 0 else 0.0,
            "restatement_rate": float(y[mask].mean()) if cnt > 0 else 0.0,
            "mean_u": float(u[mask].mean()) if cnt > 0 else 0.0,
            "mean_c": float(c[mask].mean()) if cnt > 0 else 0.0,
        }
    return summary


def export_results_table(
    rows: Sequence[Dict[str, Any]],
    out_csv: str | Path,
    out_json: Optional[str | Path] = None,
    out_md: Optional[str | Path] = None,
) -> None:
    """Save experiment results to CSV (and optionally JSON & Markdown)."""
    if not rows:
        return
    csv_path = Path(out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)

    if out_json is not None:
        json_path = Path(out_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(list(rows), f, indent=2, ensure_ascii=False)

    if out_md is not None:
        md_path = Path(out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        lines: List[str] = []
        lines.append("| " + " | ".join(fieldnames) + " |")
        lines.append("| " + " | ".join(["---"] * len(fieldnames)) + " |")
        for r in rows:
            vals = []
            for k in fieldnames:
                v = r.get(k, "")
                vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            lines.append("| " + " | ".join(vals) + " |")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
