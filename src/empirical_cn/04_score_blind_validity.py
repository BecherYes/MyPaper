"""Step 04: Score completed 300-report blind construct validity ratings & export Table 2 Panel A.

Usage (after two independent raters fill in `results/tables_cn/c1_blind_validity_300.xlsx` or `.csv`):
    .venv/bin/python src/empirical_cn/04_score_blind_validity.py

Computes:
1. Inter-rater reliability: unweighted Cohen's kappa, quadratic-weighted Cohen's kappa,
   Pearson & Spearman agreement between Rater 1 and Rater 2.
2. Convergent validity: Pearson & Spearman correlations of mean human score with
   `Div_MK` (v2.0), `Div_MK_Direct`, `Rho_Peer_Only`, `TFIDF_Sim`, and `KAM_Len`, plus
   Steiger's (1980) Z-test comparing |r(Human, Div_MK)| vs |r(Human, TFIDF_Sim)|.
3. Exports 《审计研究》 three-line table `results/tables_cn/table2a_human_validity.{csv,md,tex,rtf}`.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from econ_utils import export_academic_table, stars

OUT_DIR = Path("results/tables_cn")
BLIND_XLSX = OUT_DIR / "c1_blind_validity_300.xlsx"
BLIND_CSV = OUT_DIR / "c1_blind_validity_300.csv"
KEY_CSV = OUT_DIR / "c1_blind_validity_300_key.csv"


def _read_sheet2_xlsx(path: Path) -> pd.DataFrame:
    """Dependency-free reader for Sheet 2 (`xl/worksheets/sheet2.xml`) of c1_blind_validity_300.xlsx."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        ss: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall("s:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        sheet_xml = "xl/worksheets/sheet2.xml" if "xl/worksheets/sheet2.xml" in z.namelist() else "xl/worksheets/sheet1.xml"
        root = ET.fromstring(z.read(sheet_xml))
        rows: List[Dict[str, str]] = []
        for r in root.findall(".//s:row", ns):
            vals: Dict[str, str] = {}
            for c in r.findall("s:c", ns):
                ref = re.sub(r"[0-9]", "", c.attrib["r"])
                t = c.attrib.get("t")
                if t == "inlineStr":
                    vals[ref] = "".join(el.text or "" for el in c.findall(".//s:t", ns))
                else:
                    v = c.find("s:v", ns)
                    if v is not None and v.text is not None:
                        vals[ref] = ss[int(v.text)] if (t == "s" and ss) else v.text
            if vals:
                rows.append(vals)
    if len(rows) < 2:
        raise ValueError(f"Empty sheet in {path}")
    header_map = rows[0]
    cols = [header_map[k] for k in sorted(header_map.keys(), key=lambda x: (len(x), x))]
    col_keys = sorted(header_map.keys(), key=lambda x: (len(x), x))
    data = [[r.get(k, "") for k in col_keys] for r in rows[1:]]
    return pd.DataFrame(data, columns=cols)


def steiger_z_dependent_corr(r12: float, r13: float, r23: float, n: int) -> Tuple[float, float]:
    """Steiger (1980) Z-test for comparing two dependent correlations r12 vs r13 sharing variable 1."""
    z12 = np.arctanh(np.clip(r12, -0.999, 0.999))
    z13 = np.arctanh(np.clip(r13, -0.999, 0.999))
    r_bar2 = 0.5 * (r12 ** 2 + r13 ** 2)
    f = min((1.0 - r23) / max(2.0 * (1.0 - r_bar2), 1e-8), 1.0 / max(1.0 - r_bar2, 1e-8))
    h = (1.0 - f * r_bar2) / max(1.0 - r_bar2, 1e-8)
    z_stat = (z12 - z13) * np.sqrt(max(n - 3, 1) / max(2.0 * (1.0 - r23) * h, 1e-12))
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return float(z_stat), p_val


def main() -> None:
    if BLIND_XLSX.exists():
        ratings = _read_sheet2_xlsx(BLIND_XLSX)
    elif BLIND_CSV.exists():
        ratings = pd.read_csv(BLIND_CSV)
    else:
        raise FileNotFoundError("Blind rating workbook not found; run 03_case_b_and_blind_validity.py first.")

    key = pd.read_csv(KEY_CSV)
    df = ratings.merge(key, on="Blind_ID", how="inner")
    df["r1"] = pd.to_numeric(df["Rater1_言审背离度(1-5)"], errors="coerce")
    df["r2"] = pd.to_numeric(df["Rater2_言审背离度(1-5)"], errors="coerce")
    valid = df.dropna(subset=["r1", "r2"]).copy()
    if len(valid) < 20:
        raise ValueError(
            f"Only {len(valid)} completed dual-rated rows found in {BLIND_XLSX.name}. "
            "Please fill in Rater1_言审背离度(1-5) and Rater2_言审背离度(1-5) before running this script."
        )

    r1_int = valid["r1"].round().astype(int).to_numpy()
    r2_int = valid["r2"].round().astype(int).to_numpy()
    valid["human_mean"] = 0.5 * (valid["r1"] + valid["r2"])

    kappa_raw = float(cohen_kappa_score(r1_int, r2_int))
    kappa_qw = float(cohen_kappa_score(r1_int, r2_int, weights="quadratic"))
    r_rr, p_rr = stats.pearsonr(valid["r1"], valid["r2"])

    rows = [
        {"检验指标": "评分者间一致性: Cohen's κ (未加权)", "统计量": f"{kappa_raw:.4f}", "p值 / 显著性": "—", "样本量 N": f"{len(valid):,}"},
        {"检验指标": "评分者间一致性: 二次加权 Cohen's κ_w", "统计量": f"{kappa_qw:.4f}", "p值 / 显著性": "—", "样本量 N": f"{len(valid):,}"},
        {"检验指标": "评分者间相关系数 (Pearson r)", "统计量": f"{r_rr:.4f}{stars(p_rr)}", "p值 / 显著性": f"{p_rr:.4f}", "样本量 N": f"{len(valid):,}"},
    ]

    corrs = {}
    for col, lbl in [
        ("Div_MK", "人工盲评均值 vs Div_MK (本文去模板指标)"),
        ("Div_MK_Direct", "人工盲评均值 vs Div_MK_Direct (未去模板对照)"),
        ("Rho_Peer_Only", "人工盲评均值 vs Rho_Peer_Only (同群模板率)"),
        ("TFIDF_Sim", "人工盲评均值 vs -TFIDF_Sim (传统词频背离)"),
        ("KAM_Len", "人工盲评均值 vs -KAM_Len (KAM篇幅缩水)"),
    ]:
        x = -valid[col] if col in ("TFIDF_Sim", "KAM_Len") else valid[col]
        rp, pp = stats.pearsonr(valid["human_mean"], x)
        rs, ps = stats.spearmanr(valid["human_mean"], x)
        corrs[col] = rp
        rows.append({
            "检验指标": f"{lbl} (Pearson / Spearman)",
            "统计量": f"{rp:.4f}{stars(pp)} / {rs:.4f}{stars(ps)}",
            "p值 / 显著性": f"{pp:.4f} / {ps:.4f}",
            "样本量 N": f"{len(valid):,}",
        })

    # Steiger Z test comparing Div_MK vs -TFIDF_Sim
    r23, _ = stats.pearsonr(valid["Div_MK"], -valid["TFIDF_Sim"])
    z_st, p_st = steiger_z_dependent_corr(corrs["Div_MK"], corrs["TFIDF_Sim"], r23, len(valid))
    rows.append({
        "检验指标": "Steiger Z 检验: r(人工, Div_MK) > r(人工, -TFIDF_Sim)",
        "统计量": f"Z = {z_st:.2f}{stars(p_st)}",
        "p值 / 显著性": f"{p_st:.4f}",
        "样本量 N": f"{len(valid):,}",
    })

    df_out = pd.DataFrame(rows)
    export_academic_table(
        df_out, OUT_DIR, "table2a_human_validity",
        "表2 Panel A：“言审背离度（Div_MK）”人工双盲评估收敛效度检验",
        note="注：从清洁意见样本按 Div_MK 五分位分层随机抽取 300 份年报，由 2 名审计专业研究者独立双盲按 1–5 分量表评估言审背离程度；Steiger Z 检验比较本文去模板语义背离度与传统词频背离度（-TFIDF_Sim）同人工评分相关系数的统计差异。",
    )
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
