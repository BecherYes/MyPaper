"""Export publication-ready Table 2 (5-seed Main) & Table 3 (Component Ablation) in CSV/MD/LaTeX.

Pure Python standard-library implementation so it runs identically on local Mac,
Windows, and Google Colab without extra dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


MAIN_MODELS_ORDER = [
    "Logistic",
    "XGBoost",
    "LightGBM",
    "TextOnlyMLP",
    "DeBoil-EDL",
]

MAIN_MODEL_DISPLAY = {
    "Logistic": "Logistic Regression (Tabular 38-d)",
    "XGBoost": "XGBoost (Bao et al., 2020 style)",
    "LightGBM": "LightGBM (Tabular 38-d)",
    "TextOnlyMLP": "Text-Only MLP (Pooled BGE-M3)",
    "DeBoil-EDL": r"\textbf{DeBoil-EDL (Ours)}",
}

MAIN_MODEL_DISPLAY_PLAIN = {
    "Logistic": "Logistic Regression (Tabular 38-d)",
    "XGBoost": "XGBoost (Bao et al., 2020 style)",
    "LightGBM": "LightGBM (Tabular 38-d)",
    "TextOnlyMLP": "Text-Only MLP (Pooled BGE-M3)",
    "DeBoil-EDL": "DeBoil-EDL (Ours)",
}

ABLATION_ORDER = [
    "full",
    "wo_null_sink",
    "wo_symmetric_yager",
    "wo_directional_conflict_gate",
    "wo_crid_aux_head",
    "text_only",
    "tabular_only",
    "wo_self_decouple",
    "wo_peer_decouple",
    "wo_eb_shrinkage",
    "wo_mean_centering",
]

ABLATION_DISPLAY = {
    "full": r"\textbf{DeBoil-EDL (Full)}",
    "wo_null_sink": r"\quad w/o Null-Sink Attention",
    "wo_symmetric_yager": r"\quad w/o Symmetric Yager (Dempster)",
    "wo_directional_conflict_gate": r"\quad w/o Directional Conflict Gate",
    "wo_crid_aux_head": r"\quad w/o CRID Aux Head",
    "text_only": r"\quad Text-Only View",
    "tabular_only": r"\quad Tabular-Only Views",
    "wo_self_decouple": r"\quad w/o Self-Boilerplate Decouple",
    "wo_peer_decouple": r"\quad w/o Peer-Boilerplate Decouple",
    "wo_eb_shrinkage": r"\quad w/o EB Shrinkage$^{\dagger}$",
    "wo_mean_centering": r"\quad w/o Mean-Centering$^{\dagger}$",
}

ABLATION_DISPLAY_PLAIN = {
    "full": "DeBoil-EDL (Full)",
    "wo_null_sink": "w/o Null-Sink Attention",
    "wo_symmetric_yager": "w/o Symmetric Yager (Dempster)",
    "wo_directional_conflict_gate": "w/o Directional Conflict Gate",
    "wo_crid_aux_head": "w/o CRID Aux Head",
    "text_only": "Text-Only View",
    "tabular_only": "Tabular-Only Views",
    "wo_self_decouple": "w/o Self-Boilerplate Decouple",
    "wo_peer_decouple": "w/o Peer-Boilerplate Decouple",
    "wo_eb_shrinkage": "w/o EB Shrinkage*",
    "wo_mean_centering": "w/o Mean-Centering*",
}

# (key, header_latex, header_md, higher_is_better, decimals, is_pct)
TABLE2_METRICS: List[Tuple[str, str, str, bool, int, bool]] = [
    ("pr_auc", r"PR-AUC $\uparrow$", "PR-AUC", True, 4, False),
    ("auroc", r"AUROC $\uparrow$", "AUROC", True, 4, False),
    ("recall_at_5pct", r"R@5\% $\uparrow$", "R@5%", True, 4, False),
    ("recall_at_10pct", r"R@10\% $\uparrow$", "R@10%", True, 4, False),
    ("precision_at_100", r"P@100 $\uparrow$", "P@100", True, 4, False),
    ("ndcg_at_100", r"NDCG@100 $\uparrow$", "NDCG@100", True, 4, False),
    ("f1", r"F1 $\uparrow$", "F1", True, 4, False),
    ("ece", r"ECE $\downarrow$", "ECE", False, 4, False),
    ("cost_saving_10_1", r"CS@10:1 (\%) $\uparrow$", "CS@10:1 (%)", True, 2, True),
]

TABLE3_METRICS: List[Tuple[str, str, str, bool, int, bool]] = [
    ("pr_auc", r"PR-AUC $\uparrow$", "PR-AUC", True, 4, False),
    ("auroc", r"AUROC $\uparrow$", "AUROC", True, 4, False),
    ("recall_at_5pct", r"R@5\% $\uparrow$", "R@5%", True, 4, False),
    ("recall_at_10pct", r"R@10\% $\uparrow$", "R@10%", True, 4, False),
    ("precision_at_100", r"P@100 $\uparrow$", "P@100", True, 4, False),
    ("ndcg_at_100", r"NDCG@100 $\uparrow$", "NDCG@100", True, 4, False),
    ("f1", r"F1 $\uparrow$", "F1", True, 4, False),
    ("ece", r"ECE $\downarrow$", "ECE", False, 4, False),
    ("cost_saving_10_1", r"CS@10:1 (\%) $\uparrow$", "CS@10:1 (%)", True, 2, True),
]


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan")
    mean = sum(vals) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return mean, math.sqrt(var)


def _rank_best_and_second(
    values: Sequence[float], higher_is_better: bool
) -> Tuple[float, float]:
    uniq = sorted(set(round(v, 8) for v in values), reverse=higher_is_better)
    best = uniq[0] if uniq else float("nan")
    second = uniq[1] if len(uniq) > 1 else float("nan")
    return best, second


def build_table2(
    tables_dir: Path,
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> Tuple[List[Dict[str, Any]], str, str]:
    """Aggregate 5-seed test metrics into Table 2 (CSV rows, Markdown, LaTeX)."""
    per_model: Dict[str, List[Dict[str, float]]] = {m: [] for m in MAIN_MODELS_ORDER}

    loaded_individual = False
    for s in seeds:
        p = tables_dir / f"e1_full_seed{s}.csv"
        if not p.exists():
            continue
        loaded_individual = True
        for r in _read_csv_rows(p):
            if r.get("split") != "test":
                continue
            m = r.get("model", "")
            if m not in per_model:
                per_model[m] = []
            parsed = {}
            for k, v in r.items():
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    pass
            per_model[m].append(parsed)

    summary_rows: List[Dict[str, Any]] = []
    if loaded_individual:
        models_present = [m for m in MAIN_MODELS_ORDER if per_model.get(m)]
        for m in per_model:
            if m not in models_present and per_model[m]:
                models_present.append(m)
        for m in models_present:
            recs = per_model[m]
            row: Dict[str, Any] = {
                "model": m,
                "display_name": MAIN_MODEL_DISPLAY_PLAIN.get(m, m),
                "n_seeds": len(recs),
            }
            for key, _, _, _, dec, _ in TABLE2_METRICS:
                vals = [rec[key] for rec in recs if key in rec]
                mu, sd = _mean_std(vals)
                row[f"{key}_mean"] = mu
                row[f"{key}_std"] = sd
                row[key] = f"{mu:.{dec}f} ± {sd:.{dec}f}"
            summary_rows.append(row)
    else:
        sum_path = tables_dir / "e1_main_5seed_summary.csv"
        if not sum_path.exists():
            raise FileNotFoundError(f"Neither individual seed CSVs nor {sum_path} found.")
        for r in _read_csv_rows(sum_path):
            m = r["model"]
            row = {
                "model": m,
                "display_name": MAIN_MODEL_DISPLAY_PLAIN.get(m, m),
                "n_seeds": int(float(r.get("n_seeds", 5))),
            }
            for key, _, _, _, dec, _ in TABLE2_METRICS:
                mu = float(r[f"{key}_mean"])
                sd = float(r[f"{key}_std"])
                row[f"{key}_mean"] = mu
                row[f"{key}_std"] = sd
                row[key] = f"{mu:.{dec}f} ± {sd:.{dec}f}"
            summary_rows.append(row)

    # Best & second-best per metric
    ranks: Dict[str, Tuple[float, float]] = {}
    for key, _, _, hib, _, _ in TABLE2_METRICS:
        vals = [float(r[f"{key}_mean"]) for r in summary_rows]
        ranks[key] = _rank_best_and_second(vals, hib)

    # Markdown
    md_headers = ["Model", "Seeds"] + [h_md for _, _, h_md, _, _, _ in TABLE2_METRICS]
    md_lines = [
        "### Table 2: Out-of-Time Restatement Prediction Performance (A-Share Test Set, 2023–2024, 5-Seed Mean ± SD)",
        "",
        "| " + " | ".join(md_headers) + " |",
        "| :--- | :---: | " + " | ".join([":---:"] * len(TABLE2_METRICS)) + " |",
    ]
    for r in summary_rows:
        cells = [
            f"**{r['display_name']}**" if r["model"] == "DeBoil-EDL" else r["display_name"],
            str(r["n_seeds"]),
        ]
        for key, _, _, _, dec, _ in TABLE2_METRICS:
            mu = float(r[f"{key}_mean"])
            sd = float(r[f"{key}_std"])
            best, _ = ranks[key]
            txt = f"{mu:.{dec}f} ± {sd:.{dec}f}"
            if round(mu, 8) == best:
                txt = f"**{txt}**"
            cells.append(txt)
        md_lines.append("| " + " | ".join(cells) + " |")
    md_lines.append("")
    md_lines.append(
        "_Notes: Strict Out-of-Time split (2018–2021 Train / 2022 Val / 2023–2024 Test, N=10,421, 851 positives, pos rate 8.17%). "
        "Best value per column in **bold**. Higher is better except ECE (lower is better)._"
    )
    md_text = "\n".join(md_lines) + "\n"

    # LaTeX (Elsevier booktabs, directly \input-able)
    col_spec = "l" + "c" * len(TABLE2_METRICS)
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Out-of-Time Financial Restatement Prediction Performance on the A-Share Test Set (2023--2024; $N=10{,}421$, 851 Restatements). Results report Mean $\pm$ SD across 5 random seeds (42--46). Best results are in \textbf{bold} and second-best are \underline{underlined}.}",
        r"\label{tab:main_results}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        "Model & " + " & ".join(h_tex for _, h_tex, _, _, _, _ in TABLE2_METRICS) + r" \\",
        r"\midrule",
    ]
    for idx, r in enumerate(summary_rows):
        if r["model"] == "DeBoil-EDL" and idx > 0:
            tex_lines.append(r"\midrule")
        name_tex = MAIN_MODEL_DISPLAY.get(r["model"], r["model"])
        cells = [name_tex]
        for key, _, _, _, dec, _ in TABLE2_METRICS:
            mu = float(r[f"{key}_mean"])
            sd = float(r[f"{key}_std"])
            best, second = ranks[key]
            cell_core = f"{mu:.{dec}f} \\pm {sd:.{dec}f}"
            if round(mu, 8) == best:
                cells.append(rf"$\mathbf{{{cell_core}}}$")
            elif round(mu, 8) == second:
                cells.append(rf"\underline{{${cell_core}$}}")
            else:
                cells.append(rf"${cell_core}$")
        tex_lines.append(" & ".join(cells) + r" \\")
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{minipage}{\textwidth}",
            r"\vspace{4pt}",
            r"\footnotesize\textit{Notes:} All models are trained strictly on 2018--2021 as-first-reported data, tuned/calibrated on 2022 Val, and evaluated out-of-time on 2023--2024 Test. CS@10:1 (\%) denotes Expected Audit Cost Saving at a 10\% inspection budget under $C_{\text{FN}}:C_{\text{FP}}=10:1$.",
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )
    tex_text = "\n".join(tex_lines) + "\n"
    return summary_rows, md_text, tex_text


def build_table3(tables_dir: Path) -> Tuple[List[Dict[str, Any]], str, str]:
    """Build Table 3 (10-Group Component Ablation Study, seed=42, Test split)."""
    ab_path = tables_dir / "e1_ablation_summary.csv"
    raw_rows: List[Dict[str, Any]] = []
    if ab_path.exists():
        for r in _read_csv_rows(ab_path):
            parsed: Dict[str, Any] = {"ablation": r["ablation"]}
            for k, v in r.items():
                if k == "ablation":
                    continue
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    parsed[k] = v
            raw_rows.append(parsed)
    else:
        for ab in ABLATION_ORDER:
            p = tables_dir / f"e1_{ab}_seed42.csv"
            if not p.exists():
                continue
            for r in _read_csv_rows(p):
                if r.get("model") == "DeBoil-EDL" and r.get("split") == "test":
                    parsed = {"ablation": ab}
                    for k, v in r.items():
                        if k == "ablation":
                            continue
                        try:
                            parsed[k] = float(v)
                        except (TypeError, ValueError):
                            parsed[k] = v
                    raw_rows.append(parsed)

    if not raw_rows:
        raise FileNotFoundError(f"No ablation summary or per-ablation CSVs found in {tables_dir}")

    # Sort in canonical order
    order_map = {ab: i for i, ab in enumerate(ABLATION_ORDER)}
    raw_rows.sort(key=lambda r: order_map.get(r["ablation"], 999))

    full_row = next((r for r in raw_rows if r["ablation"] == "full"), raw_rows[0])
    full_pr = float(full_row["pr_auc"])

    out_rows: List[Dict[str, Any]] = []
    for r in raw_rows:
        ab = r["ablation"]
        row: Dict[str, Any] = {
            "ablation": ab,
            "variant": ABLATION_DISPLAY_PLAIN.get(ab, ab),
            "delta_pr_auc": float(r["pr_auc"]) - full_pr,
        }
        for key, _, _, _, _, _ in TABLE3_METRICS:
            row[key] = float(r[key])
        if "elapsed_s" in r:
            row["elapsed_s"] = float(r["elapsed_s"])
        out_rows.append(row)

    ranks: Dict[str, Tuple[float, float]] = {}
    for key, _, _, hib, _, _ in TABLE3_METRICS:
        vals = [float(r[key]) for r in out_rows]
        ranks[key] = _rank_best_and_second(vals, hib)

    # Markdown
    md_headers = ["Variant"] + [h_md for _, _, h_md, _, _, _ in TABLE3_METRICS] + ["Δ PR-AUC"]
    md_lines = [
        "### Table 3: Component Ablation Study (Seed=42, A-Share Test Set 2023–2024)",
        "",
        "| " + " | ".join(md_headers) + " |",
        "| :--- | " + " | ".join([":---:"] * (len(TABLE3_METRICS) + 1)) + " |",
    ]
    for r in out_rows:
        name = f"**{r['variant']}**" if r["ablation"] == "full" else r["variant"]
        cells = [name]
        for key, _, _, _, dec, _ in TABLE3_METRICS:
            v = float(r[key])
            best, _ = ranks[key]
            txt = f"{v:.{dec}f}"
            if round(v, 8) == best:
                txt = f"**{txt}**"
            cells.append(txt)
        delta = float(r["delta_pr_auc"])
        cells.append("—" if r["ablation"] == "full" else f"{delta:+.4f}")
        md_lines.append("| " + " | ".join(cells) + " |")
    md_lines.append("")
    md_lines.append(
        "_Notes: `*` denotes offline preprocessing ablations (`wo_eb_shrinkage`, `wo_mean_centering`) "
        "evaluated on the shared pre-decoupled bundle; dedicated unshrunk/uncentered embedding bundles "
        "are required to isolate preprocessing-stage deltas._"
    )
    md_text = "\n".join(md_lines) + "\n"

    # LaTeX
    col_spec = "l" + "c" * (len(TABLE3_METRICS) + 1)
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Component Ablation Study of \texttt{DeBoil-EDL} on the A-Share Test Set (2023--2024, Seed 42). Best values per column are in \textbf{bold} and second-best are \underline{underlined}.}",
        r"\label{tab:ablation}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        "Variant & "
        + " & ".join(h_tex for _, h_tex, _, _, _, _ in TABLE3_METRICS)
        + r" & $\Delta$PR-AUC \\",
        r"\midrule",
    ]
    for r in out_rows:
        ab = r["ablation"]
        cells = [ABLATION_DISPLAY.get(ab, ab)]
        for key, _, _, _, dec, _ in TABLE3_METRICS:
            v = float(r[key])
            best, second = ranks[key]
            s = f"{v:.{dec}f}"
            if round(v, 8) == best:
                cells.append(rf"\textbf{{{s}}}")
            elif round(v, 8) == second:
                cells.append(rf"\underline{{{s}}}")
            else:
                cells.append(s)
        delta = float(r["delta_pr_auc"])
        cells.append("--" if ab == "full" else rf"${delta:+.4f}$")
        tex_lines.append(" & ".join(cells) + r" \\")
        if ab == "full":
            tex_lines.append(r"\midrule")
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{minipage}{\textwidth}",
            r"\vspace{4pt}",
            r"\footnotesize\textit{Notes:} $^{\dagger}$Offline preprocessing ablations evaluated on the shared precomputed embedding bundle; see Appendix for dedicated uncentered/unshrunk bundle diagnostics.",
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )
    tex_text = "\n".join(tex_lines) + "\n"
    return out_rows, md_text, tex_text


def build_table5_triage(
    tables_dir: Path,
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> Tuple[List[Dict[str, Any]], str, str]:
    """Aggregate 5-seed Epistemic Human-in-the-Loop Triage Quadrants (Table 5 Panel B)."""
    quad_order = [
        ("low_u_low_c", "Q1: Low Uncertainty, Low Conflict (Auto-Approve)"),
        ("low_u_high_c", "Q2: Low Uncertainty, High Conflict (Targeted Check)"),
        ("high_u_low_c", "Q3: High Uncertainty, Low Conflict (Evidence Gap Review)"),
        ("high_u_high_c", "Q4: High Uncertainty, High Conflict (Senior CPA Escalation)"),
    ]
    loaded: List[Dict[str, Dict[str, float]]] = []
    for s in seeds:
        p = tables_dir / f"e1_full_seed{s}_triage.json"
        if p.exists():
            loaded.append(json.loads(p.read_text(encoding="utf-8")))
    if not loaded:
        return [], "", ""

    rows: List[Dict[str, Any]] = []
    for key, label in quad_order:
        cnts = [d[key]["count"] for d in loaded if key in d]
        poss = [d[key]["positives"] for d in loaded if key in d]
        rates = [d[key]["restatement_rate"] * 100.0 for d in loaded if key in d]
        us = [d[key]["mean_u"] for d in loaded if key in d]
        cs = [d[key]["mean_c"] for d in loaded if key in d]
        c_mu, c_sd = _mean_std(cnts)
        p_mu, p_sd = _mean_std(poss)
        r_mu, r_sd = _mean_std(rates)
        u_mu, u_sd = _mean_std(us)
        k_mu, k_sd = _mean_std(cs)
        rows.append(
            {
                "quadrant": key,
                "label": label,
                "count_mean": c_mu,
                "count_std": c_sd,
                "positives_mean": p_mu,
                "positives_std": p_sd,
                "restatement_rate_pct_mean": r_mu,
                "restatement_rate_pct_std": r_sd,
                "mean_u_mean": u_mu,
                "mean_u_std": u_sd,
                "mean_c_mean": k_mu,
                "mean_c_std": k_sd,
            }
        )

    md_lines = [
        "### Table 5 (Panel B): Epistemic Uncertainty & Conflict Human-in-the-Loop Triage (5-Seed Mean ± SD)",
        "",
        "| Quadrant | Firms (N) | Restatements | Restatement Rate (%) | Mean $u^{\\text{fused}}$ | Mean $\\|c\\|_1$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['label']} | {r['count_mean']:.1f} ± {r['count_std']:.1f} | "
            f"{r['positives_mean']:.1f} ± {r['positives_std']:.1f} | "
            f"{r['restatement_rate_pct_mean']:.2f}% ± {r['restatement_rate_pct_std']:.2f}% | "
            f"{r['mean_u_mean']:.4f} ± {r['mean_u_std']:.4f} | "
            f"{r['mean_c_mean']:.4f} ± {r['mean_c_std']:.4f} |"
        )
    md_text = "\n".join(md_lines) + "\n"

    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Epistemic Uncertainty and Cross-View Conflict Human-in-the-Loop Triage Stratification on the A-Share Test Set (2023--2024; 5-Seed Mean $\pm$ SD).}",
        r"\label{tab:triage}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Triage Quadrant & Firms ($N$) & Restatements & Restatement Rate (\%) & Mean $u^{\text{fused}}$ & Mean $\|\mathbf{c}\|_1$ \\",
        r"\midrule",
    ]
    for r in rows:
        tex_lines.append(
            f"{r['label']} & "
            rf"${r['count_mean']:.1f} \pm {r['count_std']:.1f}$ & "
            rf"${r['positives_mean']:.1f} \pm {r['positives_std']:.1f}$ & "
            rf"${r['restatement_rate_pct_mean']:.2f} \pm {r['restatement_rate_pct_std']:.2f}$ & "
            rf"${r['mean_u_mean']:.4f} \pm {r['mean_u_std']:.4f}$ & "
            rf"${r['mean_c_mean']:.4f} \pm {r['mean_c_std']:.4f}$ \\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    tex_text = "\n".join(tex_lines) + "\n"
    return rows, md_text, tex_text


def _write_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export paper-ready Table 2, Table 3, and Table 5B.")
    p.add_argument("--tables-dir", type=str, default="data/results/tables_v3")
    p.add_argument("--out-dir", type=str, default="results/tables")
    args = p.parse_args(argv)

    tables_dir = Path(args.tables_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t2_rows, t2_md, t2_tex = build_table2(tables_dir)
    _write_csv(t2_rows, out_dir / "table2_main_5seed.csv")
    (out_dir / "table2_main_5seed.md").write_text(t2_md, encoding="utf-8")
    (out_dir / "table2_main_5seed.tex").write_text(t2_tex, encoding="utf-8")
    print(f"[OK] Exported Table 2 -> {out_dir / 'table2_main_5seed.{csv,md,tex}'}")

    t3_rows, t3_md, t3_tex = build_table3(tables_dir)
    _write_csv(t3_rows, out_dir / "table3_ablation.csv")
    (out_dir / "table3_ablation.md").write_text(t3_md, encoding="utf-8")
    (out_dir / "table3_ablation.tex").write_text(t3_tex, encoding="utf-8")
    print(f"[OK] Exported Table 3 -> {out_dir / 'table3_ablation.{csv,md,tex}'}")

    t5_rows, t5_md, t5_tex = build_table5_triage(tables_dir)
    if t5_rows:
        _write_csv(t5_rows, out_dir / "table5_panelB_triage_5seed.csv")
        (out_dir / "table5_panelB_triage_5seed.md").write_text(t5_md, encoding="utf-8")
        (out_dir / "table5_panelB_triage_5seed.tex").write_text(t5_tex, encoding="utf-8")
        print(f"[OK] Exported Table 5B -> {out_dir / 'table5_panelB_triage_5seed.{csv,md,tex}'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
