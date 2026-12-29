"""Table 4 Panel A High-Stakes Subgroup Stress Tests & Statistical Significance Tests.

Features:
- Zero-retrain inference from `checkpoints_v3/ckpt_e1_full_seed42..46.pt` on the
  2023-2024 A-Share test set (with `strip_aux_head()` + saved Val Platt calibration).
- Subgroup stress tests:
    1. All Test (2023-2024)
    2. Standard Unqualified Opinion (`clean_opinion == 1`) hidden restatement blind test
    3. First-Time Offenders (`is_first_time_offender == 1`)
    4. Year 2023 & Year 2024 cohort breakdown
- Statistical significance tests (DeBoil-EDL vs. XGBoost / Logistic / LightGBM):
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

import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import (
    average_precision_score_np,
    compute_all_metrics,
    find_best_f1_threshold,
    roc_auc_score_np,
)
from src.models.baselines import LightGBMBaseline, LogisticBaseline, XGBoostBaseline
from src.models.data_loader import (
    E1Dataset,
    get_partition_indices,
    get_target_array,
    load_shared_bundle,
    verify_data_contract,
)
from src.models.deboil_edl import DeBoilEDL, DeBoilEDLConfig
from src.models.train_e1 import (
    _get_autocast_context,
    apply_platt_calibration,
    resolve_device,
    set_seed,
)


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

@torch.no_grad()
def infer_deboil_checkpoint(
    ckpt_path: Path,
    loader: DataLoader,
    device: torch.device,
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
            out = model(
                e_mda=e_mda.float() if not use_amp else e_mda,
                mda_mask=mda_mask,
                e_kam_spec=e_kam_spec.float() if not use_amp else e_kam_spec,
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
            out[name] = {
                "probs_seeds": np.stack(probs_seeds, axis=0),
                "thresholds": ths,
            }
            print(f"[INFO] Fitted baseline {name} across {len(seeds)} seeds.")
        except ImportError as exc:
            print(f"[WARN] Skipping baseline {name}: {exc}")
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
        model_disp = f"**{r['model']}**" if r["model"] == "DeBoil-EDL" else r["model"]
        n_str = f"{int(r['n_samples'])} ({int(r['n_positives'])}, {r['pos_rate']*100:.2f}%)"
        md_lines.append(
            f"| {r['subgroup_label']} | {model_disp} | {n_str} | "
            f"{r['pr_auc']} | {r['auroc']} | {r['recall_at_5pct']} | {r['recall_at_10pct']} | "
            f"{r['precision_at_100']} | {r['ndcg_at_100']} | {r['ece']} | {r['cost_saving_10_1']} |"
        )
    (out_dir / "table4_panelA_stress.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Table 4 (Panel A): High-Stakes Subgroup Stress Tests on the A-Share Test Set (2023--2024; 5-Seed Mean $\pm$ SD, Zero-Retrain Inference).}",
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
        m_cell = r"\textbf{DeBoil-EDL}" if r["model"] == "DeBoil-EDL" else r["model"]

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


def _format_sig_outputs(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    _write_csv(rows, out_dir / "table2_significance.csv")

    md_lines = [
        "### Paired Statistical Significance Tests (DeBoil-EDL v3 vs. Baselines on 2023–2024 Test Set)",
        "",
        "| Eval Mode | Baseline | Δ PR-AUC (95% CI) | Bootstrap p-value | Δ AUROC | DeLong z-stat | DeLong p-value |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['eval_mode']} | {r['baseline']} | "
            f"{r['delta_pr_auc']:+.4f} [{r['pr_auc_ci_low']:+.4f}, {r['pr_auc_ci_high']:+.4f}] | "
            f"{r['pr_auc_p_value']:.4f} ({r['pr_auc_sig']}) | "
            f"{r['delta_auroc']:+.4f} | {r['delong_z']:+.3f} | "
            f"{r['delong_p_value']:.4f} ({r['delong_sig']}) |"
        )
    (out_dir / "table2_significance.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Two-Sided Statistical Significance Tests of \texttt{DeBoil-EDL} against Tabular Baselines on the 2023--2024 Test Set (Paired Bootstrap for PR-AUC; Exact DeLong Test for AUROC).}",
        r"\label{tab:significance}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Mode & Baseline & $\Delta$PR-AUC & Boot. $p$ & $\Delta$AUROC & DeLong $p$ \\",
        r"\midrule",
    ]
    for r in rows:
        tex_lines.append(
            f"{r['eval_mode']} & {r['baseline']} & "
            rf"${r['delta_pr_auc']:+.4f}$ & ${r['pr_auc_p_value']:.4f}$ ({r['pr_auc_sig']}) & "
            rf"${r['delta_auroc']:+.4f}$ & ${r['delong_p_value']:.4f}$ ({r['delong_sig']}) \\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (out_dir / "table2_significance.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Table 4A stress tests & paired significance tests.")
    p.add_argument("--data-path", type=str, default="data/embeddings/shared_bge_m3_2017_2024.pt")
    p.add_argument("--ckpt-dir", type=str, default="data/results/checkpoints_v3")
    p.add_argument("--out-dir", type=str, default="results/tables")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--amp", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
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

    # 2) Fit fast tabular baselines for subgroup comparison & paired significance
    baselines = fit_tabular_baseline_probs(bundle, part_idx, seeds=valid_seeds)

    all_models: Dict[str, Dict[str, Any]] = {
        "DeBoil-EDL": {"probs_seeds": deboil_probs_seeds, "thresholds": deboil_ths}
    }
    for bname in ("XGBoost", "Logistic", "LightGBM"):
        if bname in baselines:
            all_models[bname] = baselines[bname]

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
    for eval_mode, idx_sel in (("5-Seed Ensemble", None), ("Seed 42", 0)):
        p_deboil = deboil_prob_ens if idx_sel is None else deboil_probs_seeds[idx_sel]
        for bname in ("XGBoost", "Logistic", "LightGBM"):
            if bname not in baselines:
                continue
            p_base = (
                baselines[bname]["probs_seeds"].mean(axis=0)
                if idx_sel is None
                else baselines[bname]["probs_seeds"][idx_sel]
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
    for bname, bdata in baselines.items():
        cache_payload[f"prob_{bname}_seeds"] = bdata["probs_seeds"].astype(np.float32)
        cache_payload[f"prob_{bname}_ens"] = bdata["probs_seeds"].mean(axis=0).astype(np.float32)

    cache_path = out_dir / "e1_test_predictions_v3.npz"
    np.savez_compressed(cache_path, **cache_payload)
    print(f"[OK] Saved inference cache -> {cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
