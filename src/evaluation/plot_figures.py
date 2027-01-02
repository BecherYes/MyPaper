"""Publication-grade Figure 2–4 & CPA Evidence Card generator for E1 DeBoil-EDL v3.

Generates 300 DPI PNG + vector PDF figures aligned with ESWA / DSS layout standards:
- Figure 2 (`fig2_lift_pr_calibration.{pdf,png}`):
    (a) Top-k% Audit Budget Lift Curve
    (b) Precision-Recall Curve
    (c) Calibration Reliability Diagram
- Figure 3 (`fig3_triage_and_attribution.{pdf,png}`):
    (a) Four-Quadrant Epistemic Human-in-the-Loop Triage (Restatement Rate & N)
    (b) Exact 4-Cluster Group Shapley Attribution (or View-Level Evidential Attribution)
  + Bonus `fig3b_boilerplate_conflict_heatmap.{pdf,png}`:
    2D `(rho_peer, ||c||_1)` empirical restatement rate risk contour/heatmap.
- Figure 4 (`fig4_cpa_evidence_cards.{json,md}` + `fig4_case_study_visual.{pdf,png}`):
    Top-3 real "Clean Opinion + Subsequent Restatement" CPA workpaper red-flag cards.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from src.evaluation.metrics import (
    average_precision_score_np,
    expected_calibration_error,
    recall_at_top_pct,
    triage_quadrant_summary,
)
from src.explainability.evidence_card import (
    export_evidence_cards,
    select_clean_opinion_restatement_cases,
)
from src.models.data_loader import get_partition_indices, load_shared_bundle

try:
    import torch
    from src.models.deboil_edl import DeBoilEDL, DeBoilEDLConfig
    from src.models.train_e1 import _get_autocast_context, resolve_device
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# Publication palette (Colorblind-safe Okabe-Ito / Nature-inspired)
PALETTE = {
    "DeBoil-EDL": "#C0392B",       # Deep Crimson (Ours)
    "XGBoost": "#1F77B4",          # Steel Blue
    "XGBoost + Platt": "#008B8B",  # Dark Teal
    "Cross-Attn MM": "#8E44AD",    # Royal Purple
    "UMAR-Dempster": "#D35400",    # Burnt Orange
    "Concat-MLP": "#27AE60",       # Crisp Emerald Green
    "Logistic": "#2CA02C",         # Forest Green
    "LightGBM": "#E67E22",         # Warm Orange
    "Random": "#7F8C8D",           # Slate Gray
}

LINESTYLES = {
    "DeBoil-EDL": "-",
    "XGBoost": "--",
    "XGBoost + Platt": "-.",
    "Cross-Attn MM": "--",
    "UMAR-Dempster": "-.",
    "Concat-MLP": (0, (3, 1, 1, 1)),
    "Logistic": ":",
    "LightGBM": (0, (5, 2)),
}

MARKERS = {
    "DeBoil-EDL": "o",
    "XGBoost": "s",
    "XGBoost + Platt": "^",
    "Cross-Attn MM": "D",
    "UMAR-Dempster": "v",
    "Concat-MLP": "P",
    "Logistic": "x",
    "LightGBM": "h",
}


def _no_grad_if_torch(fn):
    return torch.no_grad()(fn) if _HAS_TORCH else fn


def select_figure2_models(
    cache: Any,
    y_true: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Curate Figure 2 curves from `e1_test_predictions_v3.npz` without legend overcrowding.

    Always includes `DeBoil-EDL`, `XGBoost`, `XGBoost + Platt` (if present), and the
    strongest multimodal baselines (`Cross-Attn MM`, `UMAR-Dempster`, plus `Concat-MLP`
    whenever it outperforms either or fewer multimodal models are cached).
    """
    keys = set(cache.files) if hasattr(cache, "files") else set(cache.keys())
    model_probs: Dict[str, np.ndarray] = {
        "DeBoil-EDL": np.asarray(cache["deboil_prob_ens"], dtype=np.float64)
    }

    for raw_k, disp in (("XGBoost", "XGBoost"), ("XGBoostPlatt", "XGBoost + Platt")):
        ckey = f"prob_{raw_k}_ens"
        if ckey in keys:
            model_probs[disp] = np.asarray(cache[ckey], dtype=np.float64)

    mm_candidates = [
        ("CrossAttnMM", "Cross-Attn MM"),
        ("UMARStyleDempster", "UMAR-Dempster"),
        ("ConcatMLP", "Concat-MLP"),
    ]
    mm_present: Dict[str, Tuple[np.ndarray, float]] = {}
    for raw_k, disp in mm_candidates:
        ckey = f"prob_{raw_k}_ens"
        if ckey in keys:
            arr = np.asarray(cache[ckey], dtype=np.float64)
            mm_present[disp] = (arr, average_precision_score_np(y_true, arr))

    for disp in ("Cross-Attn MM", "UMAR-Dempster"):
        if disp in mm_present:
            model_probs[disp] = mm_present[disp][0]

    if "Concat-MLP" in mm_present:
        concat_ap = mm_present["Concat-MLP"][1]
        other_aps = [mm_present[d][1] for d in ("Cross-Attn MM", "UMAR-Dempster") if d in mm_present]
        if len(other_aps) < 2 or concat_ap >= min(other_aps):
            model_probs["Concat-MLP"] = mm_present["Concat-MLP"][0]

    # Add Logistic / LightGBM when budget allows (preserves backward compatibility on legacy caches)
    if "prob_Logistic_ens" in keys and len(model_probs) < 6:
        model_probs["Logistic"] = np.asarray(cache["prob_Logistic_ens"], dtype=np.float64)
    if "prob_LightGBM_ens" in keys and len(model_probs) < 6:
        model_probs["LightGBM"] = np.asarray(cache["prob_LightGBM_ens"], dtype=np.float64)

    return model_probs


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figure -> {out_base.with_suffix('.pdf')} & .png")


# ---------------------------------------------------------------------------
# Figure 2: Top-k% Audit Budget Lift + PR Curve + Calibration Reliability
# ---------------------------------------------------------------------------

def plot_figure2(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
    n = len(y_true)
    n_pos = float(y_true.sum())
    base_rate = float(y_true.mean())
    leg_kwargs = dict(
        frameon=True,
        framealpha=0.93,
        fontsize=8.0,
        labelspacing=0.35,
        handlelength=2.1,
        borderpad=0.4,
    )

    # --- Panel (a): Top-k% Audit Budget Lift Curve ---
    ax = axes[0]
    pcts = np.linspace(0.0, 0.50, 101)
    max_recall_pct = 0.0
    for name, probs in model_probs.items():
        order = np.argsort(-probs, kind="mergesort")
        y_sorted = y_true[order]
        cum_pos = np.cumsum(y_sorted)
        recalls = [
            0.0 if p <= 0.0 else cum_pos[max(0, int(math.ceil(n * p)) - 1)] / max(n_pos, 1.0)
            for p in pcts
        ]
        recalls_pct = np.asarray(recalls, dtype=np.float64) * 100.0
        max_recall_pct = max(max_recall_pct, float(recalls_pct.max()))
        lw = 2.4 if name == "DeBoil-EDL" else 1.55
        ls = LINESTYLES.get(name, "--")
        zorder = 6 if name == "DeBoil-EDL" else (4 if name == "XGBoost + Platt" else 3)
        r10 = recall_at_top_pct(y_true, probs, 0.10)
        ax.plot(
            pcts * 100.0,
            recalls_pct,
            label=f"{name} (R@10%={r10*100:.1f}%)",
            color=PALETTE.get(name, "#34495E"),
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
    ax.plot(pcts * 100.0, pcts * 100.0, color=PALETTE["Random"], linestyle=":", lw=1.3, label="Random Audit")
    for b_pct in (5, 10, 20):
        ax.axvline(b_pct, color="#BDC3C7", linestyle=":", lw=1.0, zorder=1)
    ax.set_title("(a) Top-k% Audit Budget Capture Curve")
    ax.set_xlabel("Inspection Budget (% of Listed Firms Audited)")
    ax.set_ylabel("Cumulative Restatement Recall (%)")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, max(78.0, min(100.0, max_recall_pct * 1.06)))
    ax.legend(loc="lower right", **leg_kwargs)

    # --- Panel (b): Precision-Recall Curve ---
    ax = axes[1]
    for name, probs in model_probs.items():
        order = np.argsort(-probs, kind="mergesort")
        y_sorted = y_true[order]
        tp = np.cumsum(y_sorted)
        ranks = np.arange(1, n + 1, dtype=np.float64)
        prec = tp / ranks
        rec = tp / max(n_pos, 1.0)
        # Subsample cleanly for crisp vector PDFs
        step = max(1, n // 400)
        idx = np.unique(np.concatenate([np.arange(0, n, step), [n - 1]]))
        ap = average_precision_score_np(y_true, probs)
        lw = 2.4 if name == "DeBoil-EDL" else 1.55
        ls = LINESTYLES.get(name, "--")
        zorder = 6 if name == "DeBoil-EDL" else (4 if name == "XGBoost + Platt" else 3)
        ax.plot(
            rec[idx],
            prec[idx],
            label=f"{name} (AP={ap:.4f})",
            color=PALETTE.get(name, "#34495E"),
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
    ax.axhline(
        base_rate,
        color=PALETTE["Random"],
        linestyle=":",
        lw=1.3,
        label=f"Base Rate ({base_rate*100:.2f}%)",
    )
    ax.set_title("(b) Precision–Recall Curve (Imbalanced Test)")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.78)
    ax.legend(loc="upper right", **leg_kwargs)

    # --- Panel (c): Calibration Reliability Diagram ---
    ax = axes[2]
    n_bins = 10
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ax.plot([0, 1], [0, 1], color=PALETTE["Random"], linestyle=":", lw=1.4, label="Perfect Calibration")
    for name, probs in model_probs.items():
        bin_confs, bin_accs = [], []
        for i in range(n_bins):
            lo, hi = bins[i], bins[i + 1]
            mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
            if mask.sum() >= 10:
                bin_confs.append(float(probs[mask].mean()))
                bin_accs.append(float(y_true[mask].mean()))
        ece = expected_calibration_error(y_true, probs, n_bins=15)
        lw = 2.4 if name == "DeBoil-EDL" else 1.5
        ls = LINESTYLES.get(name, "-")
        marker = MARKERS.get(name, "s")
        ms = 5.4 if name == "DeBoil-EDL" else 4.0
        zorder = 6 if name == "DeBoil-EDL" else (4 if name == "XGBoost + Platt" else 3)
        ax.plot(
            bin_confs,
            bin_accs,
            marker=marker,
            markersize=ms,
            linewidth=lw,
            linestyle=ls,
            color=PALETTE.get(name, "#34495E"),
            label=f"{name} (ECE={ece:.4f})",
            zorder=zorder,
        )
    ax.set_title("(c) Probability Calibration Reliability")
    ax.set_xlabel("Mean Predicted Restatement Probability")
    ax.set_ylabel("Observed Restatement Frequency")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.85)
    ax.legend(loc="upper left", **leg_kwargs)

    fig.tight_layout(w_pad=2.4)
    _save_fig(fig, out_dir / "fig2_lift_pr_calibration")


# ---------------------------------------------------------------------------
# Figure 3: Triage Quadrants + Exact 4-Cluster Group Shapley Attribution
# ---------------------------------------------------------------------------

GROUP_SHAPLEY_TEXT_LABEL = "MD&A–KAM Narrative\n(Null-Sink & Corrob.)"


@_no_grad_if_torch
def compute_exact_group_shapley(
    bundle: Dict[str, Any],
    te_idx: np.ndarray,
    ckpt_path: Path,
    device: "torch.device",
    use_amp: bool = True,
    max_samples: int = 1024,
) -> Dict[str, float]:
    """Exact 4-player Group Shapley attribution (2^4 = 16 coalitions) on DeBoil-EDL v5.

    Evidence clusters (aligned with Section 1.6 & Lin & Gao, 2022):
      G0: MD&A–KAM Narrative Embeddings (`e_mda`, `e_kam_spec`; drives both Path A
          Null-Sink attention and Path B Cross-Modal Corroboration)
      G1: KAM Boilerplate Rates (`rho_self_mean`, `rho_peer_mean`)
      G2: As-First-Reported Financial Ratios (`x_fin`, 28-d)
      G3: Audit Governance & Lagged Inquiries (`x_gov`, 10-d)
    Measures each cluster's exact Shapley marginal contribution to Test PR-AUC.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = DeBoilEDLConfig(**ckpt["config"])
    model = DeBoilEDL(cfg)
    model.strip_aux_head()
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()

    rng = np.random.RandomState(42)
    if len(te_idx) > max_samples:
        sub_idx = np.sort(rng.choice(te_idx, size=max_samples, replace=False))
    else:
        sub_idx = te_idx

    y_sub = np.asarray(bundle["y_test"], dtype=np.float64)[sub_idx]
    e_mda = torch.from_numpy(np.asarray(bundle["e_mda"][sub_idx])).to(device)
    mda_mask = torch.from_numpy(np.asarray(bundle["mda_mask"][sub_idx]).astype(bool)).to(device)
    e_kam = torch.from_numpy(np.asarray(bundle["e_kam_spec"][sub_idx])).to(device)
    kam_mask = torch.from_numpy(np.asarray(bundle["kam_mask"][sub_idx]).astype(bool)).to(device)
    rho_s = torch.from_numpy(np.asarray(bundle["rho_self_mean"][sub_idx], dtype=np.float32)).to(device)
    rho_p = torch.from_numpy(np.asarray(bundle["rho_peer_mean"][sub_idx], dtype=np.float32)).to(device)
    x_fin = torch.from_numpy(np.asarray(bundle["x_fin"][sub_idx], dtype=np.float32)).to(device)
    x_gov = torch.from_numpy(np.asarray(bundle["x_gov"][sub_idx], dtype=np.float32)).to(device)

    # Neutral baseline values (mean / zeroed embeddings)
    e_mda_0 = torch.zeros_like(e_mda)
    e_kam_0 = torch.zeros_like(e_kam)
    rho_s_0 = torch.full_like(rho_s, float(rho_s.mean().item()))
    rho_p_0 = torch.full_like(rho_p, float(rho_p.mean().item()))
    x_fin_0 = torch.zeros_like(x_fin)  # standardized z-scores -> 0 is train mean
    x_gov_0 = torch.zeros_like(x_gov)

    def eval_coalition(active: Tuple[int, ...]) -> float:
        s_set = set(active)
        m_in = e_mda if 0 in s_set else e_mda_0
        k_in = e_kam if 0 in s_set else e_kam_0
        rs_in = rho_s if 1 in s_set else rho_s_0
        rp_in = rho_p if 1 in s_set else rho_p_0
        f_in = x_fin if 2 in s_set else x_fin_0
        g_in = x_gov if 3 in s_set else x_gov_0

        probs_all = []
        bsz = 256
        for start in range(0, len(sub_idx), bsz):
            end = min(start + bsz, len(sub_idx))
            with _get_autocast_context(device, use_amp):
                keep_fp16 = bool(use_amp and device.type in ("cuda", "mps"))
                out = model(
                    e_mda=m_in[start:end] if keep_fp16 else m_in[start:end].float(),
                    mda_mask=mda_mask[start:end],
                    e_kam_spec=k_in[start:end] if keep_fp16 else k_in[start:end].float(),
                    kam_mask=kam_mask[start:end],
                    rho_self_mean=rs_in[start:end],
                    rho_peer_mean=rp_in[start:end],
                    x_fin=f_in[start:end],
                    x_gov=g_in[start:end],
                    return_aux=False,
                )
            probs_all.append(out["prob"].detach().cpu().numpy())
        p = np.concatenate(probs_all, axis=0)
        return average_precision_score_np(y_sub, p)

    # Evaluate all 2^4 = 16 coalitions
    players = (0, 1, 2, 3)
    v_cache: Dict[Tuple[int, ...], float] = {}
    for r in range(len(players) + 1):
        for comb in itertools.combinations(players, r):
            v_cache[comb] = eval_coalition(comb)

    n_p = len(players)
    shap = np.zeros(n_p, dtype=np.float64)
    for i in players:
        others = [p for p in players if p != i]
        for r in range(len(others) + 1):
            w = math.factorial(r) * math.factorial(n_p - r - 1) / float(math.factorial(n_p))
            for comb in itertools.combinations(others, r):
                s_wo = tuple(sorted(comb))
                s_wi = tuple(sorted(comb + (i,)))
                shap[i] += w * (v_cache[s_wi] - v_cache[s_wo])

    labels = [
        "As-First-Reported\nFinancial Ratios (28-d)",
        "Audit Governance &\nLagged Inquiries (10-d)",
        GROUP_SHAPLEY_TEXT_LABEL,
        "KAM Boilerplate\nRates (ρ_self, ρ_peer)",
    ]
    # Re-map indices: 2->fin, 3->gov, 0->text_omission, 1->boilerplate
    return {
        labels[0]: float(shap[2]),
        labels[1]: float(shap[3]),
        labels[2]: float(shap[0]),
        labels[3]: float(shap[1]),
    }


def plot_figure3(
    y_true: np.ndarray,
    u_fused: np.ndarray,
    conflict_vec: np.ndarray,
    rho_peer_mean: np.ndarray,
    group_shap: Dict[str, float],
    out_dir: Path,
) -> None:
    c_l1 = np.abs(conflict_vec).sum(axis=1)
    triage = triage_quadrant_summary(y_true, u_fused, c_l1)
    base_rate = float(y_true.mean()) * 100.0

    # --- Main Figure 3 (2-panel): Triage Quadrants + Group SHAP Attribution ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Panel (a): Four-Quadrant Human-in-the-Loop Triage
    ax = axes[0]
    quad_keys = ["low_u_low_c", "low_u_high_c", "high_u_low_c", "high_u_high_c"]
    quad_labels = [
        "Q1: Low u, Low c\n(Auto-Approve)",
        "Q2: Low u, High c\n(Targeted Check)",
        "Q3: High u, Low c\n(Evidence Gap)",
        "Q4: High u, High c\n(CPA Escalation)",
    ]
    rates = [triage[k]["restatement_rate"] * 100.0 for k in quad_keys]
    counts = [int(triage[k]["count"]) for k in quad_keys]
    colors = ["#2ECC71", "#3498DB", "#E67E22", "#C0392B"]

    bars = ax.bar(quad_labels, rates, color=colors, width=0.58, edgecolor="#2C3E50", linewidth=0.8)
    ax.axhline(base_rate, color="#34495E", linestyle="--", lw=1.3, label=f"Test Base Rate ({base_rate:.2f}%)")
    for bar, rate, cnt in zip(bars, rates, counts):
        mult = rate / max(base_rate, 1e-6)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.5,
            f"{rate:.2f}%\n({mult:.2f}×)\nN={cnt:,}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )
    ax.set_title("(a) Epistemic Uncertainty & Conflict Triage Quadrants")
    ax.set_ylabel("Empirical Restatement Rate (%)")
    ax.set_ylim(0, max(rates) * 1.28)
    ax.legend(loc="upper left", frameon=True)

    # Panel (b): Group SHAP Attribution
    ax = axes[1]
    items = sorted(group_shap.items(), key=lambda kv: kv[1])
    g_names = [kv[0] for kv in items]
    g_vals = [kv[1] for kv in items]
    bar_colors = ["#C0392B" if v >= 0 else "#7F8C8D" for v in g_vals]
    y_pos = np.arange(len(g_names))
    bars2 = ax.barh(y_pos, g_vals, color=bar_colors, height=0.55, edgecolor="#2C3E50", linewidth=0.8)
    ax.axvline(0.0, color="#2C3E50", lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(g_names)
    for bar, v in zip(bars2, g_vals):
        offset = max(abs(max(g_vals, default=0.01)), 0.005) * 0.03
        ax.text(
            v + (offset if v >= 0 else -offset),
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.4f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=9.2,
            fontweight="bold",
        )
    ax.set_title("(b) Exact 4-Cluster Group Shapley Attribution (ΔPR-AUC)")
    ax.set_xlabel("Shapley Marginal Contribution to Test PR-AUC")
    xmin = min(0.0, min(g_vals) * 1.3)
    xmax = max(g_vals) * 1.28 if max(g_vals) > 0 else 0.05
    ax.set_xlim(xmin, xmax)

    fig.tight_layout(w_pad=2.5)
    _save_fig(fig, out_dir / "fig3_triage_and_attribution")

    # --- Bonus Figure 3b: 2D (rho_peer, ||c||_1) Empirical Restatement Risk Heatmap ---
    fig2, ax2 = plt.subplots(figsize=(6.4, 5.2))
    q_edges_x = np.unique(np.quantile(rho_peer_mean, np.linspace(0.0, 1.0, 6)))
    q_edges_y = np.unique(np.quantile(c_l1, np.linspace(0.0, 1.0, 6)))
    nx, ny = max(1, len(q_edges_x) - 1), max(1, len(q_edges_y) - 1)
    grid = np.full((ny, nx), np.nan, dtype=np.float64)
    grid_n = np.zeros((ny, nx), dtype=np.int64)
    for iy in range(ny):
        for ix in range(nx):
            mx = (rho_peer_mean >= q_edges_x[ix]) & (
                rho_peer_mean <= q_edges_x[ix + 1] if ix == nx - 1 else rho_peer_mean < q_edges_x[ix + 1]
            )
            my = (c_l1 >= q_edges_y[iy]) & (
                c_l1 <= q_edges_y[iy + 1] if iy == ny - 1 else c_l1 < q_edges_y[iy + 1]
            )
            m = mx & my
            grid_n[iy, ix] = int(m.sum())
            if m.sum() >= 5:
                grid[iy, ix] = float(y_true[m].mean() * 100.0)

    im = ax2.imshow(grid, origin="lower", cmap="YlOrRd", aspect="auto")
    cbar = fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Empirical Restatement Rate (%)")
    for iy in range(ny):
        for ix in range(nx):
            val = grid[iy, ix]
            if np.isfinite(val):
                ax2.text(
                    ix,
                    iy,
                    f"{val:.1f}%\n(n={grid_n[iy, ix]})",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color="white" if val > np.nanmean(grid) * 1.25 else "#1B2631",
                    fontweight="bold",
                )
    ax2.set_xticks(range(nx))
    ax2.set_xticklabels([f"Q{i+1}" for i in range(nx)])
    ax2.set_yticks(range(ny))
    ax2.set_yticklabels([f"Q{i+1}" for i in range(ny)])
    ax2.set_xlabel(r"Peer KAM Boilerplate Quintile ($\bar{\rho}^{\mathrm{peer}}$)")
    ax2.set_ylabel(r"Directional Audit Conflict Quintile ($\|\mathbf{c}\|_1$)")
    ax2.set_title("Restatement Risk Heatmap: Boilerplate × Audit Conflict")
    ax2.grid(False)
    fig2.tight_layout()
    _save_fig(fig2, out_dir / "fig3b_boilerplate_conflict_heatmap")


# ---------------------------------------------------------------------------
# Figure 4 Visual: Top-3 Clean-Opinion Hidden Restatement Evidence Cards
# ---------------------------------------------------------------------------

def plot_figure4_cards(cards: Sequence[Dict[str, Any]], out_dir: Path) -> None:
    if not cards:
        print("[WARN] No eligible clean-opinion restatement cases found for Figure 4.")
        return
    n_c = len(cards)
    fig, axes = plt.subplots(1, n_c, figsize=(5.2 * n_c, 4.6))
    if n_c == 1:
        axes = [axes]

    for ax, card in zip(axes, cards):
        kams = card["kam_boilerplate_breakdown"]
        if kams:
            x = np.arange(len(kams))
            rs = [k["rho_self"] for k in kams]
            rp = [k["rho_peer"] for k in kams]
            se = [k["spec_energy"] for k in kams]
            ax.bar(x, rs, label=r"Self Rollover ($\rho_{\mathrm{self}}$)", color="#E67E22", width=0.55)
            ax.bar(x, rp, bottom=rs, label=r"Peer Template ($\rho_{\mathrm{peer}}$)", color="#C0392B", width=0.55)
            ax.bar(
                x,
                se,
                bottom=np.array(rs) + np.array(rp),
                label=r"Idiosyncratic ($\|\mathbf{e}^{\mathrm{spec}}\|^2$)",
                color="#2E86C1",
                width=0.55,
            )
            ax.set_xticks(x)
            ax.set_xticklabels([f"KAM {k['kam_idx']+1}" for k in kams])
        else:
            ax.text(0.5, 0.5, "L_k = 0\n(Null-Sink Active)", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("KAM Energy Decomposition")
        ax.set_title(
            f"Case #{card['rank']}: {card['stkcd']} ({card['year']})\n"
            f"p̂={card['p_hat']:.3f} | u={card['u_fused']:.3f} | ā_∅={card['a_null_mean']:.3f}",
            fontsize=10.2,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=3,
            frameon=True,
            fontsize=9.2,
        )

    fig.suptitle(
        "Figure 4: Top-3 Hidden Restatement Cases (Clean Unqualified Opinion → Subsequent Restatement)",
        fontsize=12.0,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    _save_fig(fig, out_dir / "fig4_case_study_visual")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Figure 2-4 & CPA Evidence Cards.")
    p.add_argument("--data-path", type=str, default="data/embeddings/shared_bge_m3_2017_2024.pt")
    p.add_argument("--pred-cache", type=str, default="results/tables/e1_test_predictions_v3.npz")
    p.add_argument("--ckpt-path", type=str, default="data/results/checkpoints_v3/ckpt_e1_full_seed42.pt")
    p.add_argument("--mda-parquet", type=str, default="data/processed/04_mda_segments.parquet")
    p.add_argument("--kam-parquet", type=str, default="data/processed/04_kam_items.parquet")
    p.add_argument("--fig-dir", type=str, default="results/figures")
    p.add_argument("--table-dir", type=str, default="results/tables")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--amp", action="store_true")
    p.add_argument("--shap-samples", type=int, default=1024)
    p.add_argument("--top-cases", type=int, default=3)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    _configure_matplotlib()

    fig_dir = Path(args.fig_dir)
    table_dir = Path(args.table_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    cache_path = Path(args.pred_cache)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Prediction cache not found: {cache_path}. Run `src/evaluation/stress_and_stats.py` first."
        )
    cache = np.load(cache_path, allow_pickle=True)
    y_te = cache["y_test"].astype(np.float64)
    te_idx = cache["test_row_idx"].astype(np.int64)

    # 1) Figure 2: Lift + PR + Calibration (with XGBoost + Platt & strongest multimodal baselines)
    model_probs = select_figure2_models(cache, y_te)
    plot_figure2(y_te, model_probs, out_dir=fig_dir)

    # Load bundle for Group SHAP & Evidence Cards
    bundle = load_shared_bundle(args.data_path)
    rho_peer_mean_te = np.asarray(bundle["rho_peer_mean"], dtype=np.float32)[te_idx]

    # 2) Figure 3: Triage Quadrants + Group Shapley Attribution
    ckpt_path = Path(args.ckpt_path)
    if _HAS_TORCH and ckpt_path.exists():
        device = resolve_device(args.device)
        print(f"[INFO] Computing exact 4-cluster Group Shapley on {args.shap_samples} test rows ({device})...")
        group_shap = compute_exact_group_shapley(
            bundle, te_idx, ckpt_path=ckpt_path, device=device, use_amp=args.amp, max_samples=args.shap_samples
        )
    else:
        print("[WARN] Falling back to view-level mean evidential belief b1 attribution.")
        group_shap = {
            "Financial View (b1_fin)": float(cache["deboil_view_b1_fin"].mean()) if "deboil_view_b1_fin" in cache else 0.0,
            "Governance View (b1_gov)": float(cache["deboil_view_b1_gov"].mean()) if "deboil_view_b1_gov" in cache else 0.0,
            "Text Misalignment (b1_mis)": float(cache["deboil_view_b1_mis"].mean()) if "deboil_view_b1_mis" in cache else 0.0,
        }

    plot_figure3(
        y_true=y_te,
        u_fused=cache["deboil_u_fused_ens"].astype(np.float64),
        conflict_vec=cache["deboil_conflict_vec_ens"].astype(np.float64),
        rho_peer_mean=rho_peer_mean_te,
        group_shap=group_shap,
        out_dir=fig_dir,
    )

    # 3) Figure 4: Top-3 Clean-Opinion Hidden Restatement CPA Evidence Cards
    a_null_seg = cache["deboil_a_null_per_seg_ens"] if "deboil_a_null_per_seg_ens" in cache else np.ones((len(y_te), 32), dtype=np.float32)
    view_b1 = {
        v: cache[f"deboil_view_b1_{v}"] for v in ("mis", "fin", "gov") if f"deboil_view_b1_{v}" in cache
    }
    view_u = {
        v: cache[f"deboil_view_u_{v}"] for v in ("mis", "fin", "gov") if f"deboil_view_u_{v}" in cache
    }
    cards = select_clean_opinion_restatement_cases(
        stkcd=[str(s) for s in cache["stkcd_test"]],
        year=cache["year_test"],
        y_true=y_te,
        clean_opinion=cache["clean_opinion_test"],
        prob=cache["deboil_prob_ens"],
        u_fused=cache["deboil_u_fused_ens"],
        conflict_vec=cache["deboil_conflict_vec_ens"],
        a_null_per_seg=a_null_seg,
        mda_mask=np.asarray(bundle["mda_mask"])[te_idx],
        rho_self=np.asarray(bundle["rho_self"])[te_idx],
        rho_peer=np.asarray(bundle["rho_peer"])[te_idx],
        kam_mask=np.asarray(bundle["kam_mask"])[te_idx],
        view_b1=view_b1 or None,
        view_u=view_u or None,
        top_n=args.top_cases,
        mda_parquet=Path(args.mda_parquet) if args.mda_parquet else None,
        kam_parquet=Path(args.kam_parquet) if args.kam_parquet else None,
    )
    export_evidence_cards(
        cards,
        out_json=table_dir / "fig4_cpa_evidence_cards.json",
        out_md=table_dir / "fig4_cpa_evidence_cards.md",
    )
    print(f"[OK] Exported Top-{len(cards)} CPA Evidence Cards -> {table_dir / 'fig4_cpa_evidence_cards.{json,md}'}")
    plot_figure4_cards(cards, out_dir=fig_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
