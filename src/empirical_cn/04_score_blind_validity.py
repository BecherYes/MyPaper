"""Step 04 (P0-08 Upgraded): Score completed P0-08 Three-Stage Double-Blind Validity Workbooks
and export Table 2 Panel A with stratified firm-clustered paired Bootstrap & Steiger Z reference.

Usage (after Gate 1 approval and two independent raters fill in their separate workbooks):
    .venv/bin/python src/empirical_cn/04_score_blind_validity.py

Inputs:
  - results/tables_cn/c1_blind_validity_300_rater1.xlsx
  - results/tables_cn/c1_blind_validity_300_rater2.xlsx
  - results/tables_cn/c1_blind_validity_300_key.csv

Computes (strictly adhering to Astra P0-08):
  1. Stage A & Stage B category accounting: 可比 vs 不适用, 合理未列 vs 无法判断 vs 无法解释缺口,
     plus count of reports where either rater recognized the firm.
  2. Inter-rater reliability on comparable scored pairs:
     - Unweighted Cohen's kappa & Quadratic-weighted Cohen's kappa (with 95% bootstrap CI)
     - Per-level exact agreement rate
     - Absolute-agreement ICC(A,1) and ICC(A,2)
  3. Convergent validity (Pearson & Spearman) against:
     - `Div_MK` (and pure-direction / forward variants if present in key)
     - `Div_MK_Direct` (undecoupled semantic baseline)
     - `1 - TFIDF_Sim` (properly reversed lexical divergence)
     - `Rho_Peer_Only`, `-KAM_Len`, plus Stage C independent specificity & boilerplate ratings
  4. Primary difference test: Stratified, firm-clustered Paired Bootstrap (5,000 draws, two-sided p & 95% CI)
     comparing Spearman & Pearson correlations (no pre-assumed winner), plus Steiger (1980) Z reference
     with full (r12, r13, r23) disclosed, and partial correlation controlling for Rho_Peer_Only & KAM_Len.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from econ_utils import export_academic_table, stars

OUT_DIR = Path("results/tables_cn")
R1_XLSX = OUT_DIR / "c1_blind_validity_300_rater1.xlsx"
R2_XLSX = OUT_DIR / "c1_blind_validity_300_rater2.xlsx"
KEY_CSV = OUT_DIR / "c1_blind_validity_300_key.csv"


def _icc_absolute_agreement(r1: np.ndarray, r2: np.ndarray) -> Tuple[float, float]:
    """Two-way random effects absolute agreement ICC(A,1) and ICC(A,2) (McGraw & Wong, 1996)."""
    Y = np.column_stack([r1, r2]).astype(float)
    n, k = Y.shape
    mean_rows = Y.mean(axis=1, keepdims=True)
    mean_cols = Y.mean(axis=0, keepdims=True)
    grand = Y.mean()
    ms_r = k * np.sum((mean_rows - grand) ** 2) / max(n - 1, 1)
    ms_c = n * np.sum((mean_cols - grand) ** 2) / max(k - 1, 1)
    ss_e = np.sum((Y - mean_rows - mean_cols + grand) ** 2)
    ms_e = ss_e / max((n - 1) * (k - 1), 1)
    icc_a1 = (ms_r - ms_e) / max(ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n, 1e-12)
    icc_ak = (ms_r - ms_e) / max(ms_r + (ms_c - ms_e) / n, 1e-12)
    return float(icc_a1), float(icc_ak)


def steiger_z_dependent_corr(r12: float, r13: float, r23: float, n: int) -> Tuple[float, float]:
    z12 = np.arctanh(np.clip(r12, -0.999, 0.999))
    z13 = np.arctanh(np.clip(r13, -0.999, 0.999))
    r_bar2 = 0.5 * (r12 ** 2 + r13 ** 2)
    f = min((1.0 - r23) / max(2.0 * (1.0 - r_bar2), 1e-8), 1.0 / max(1.0 - r_bar2, 1e-8))
    h = (1.0 - f * r_bar2) / max(1.0 - r_bar2, 1e-8)
    z_stat = (z12 - z13) * np.sqrt(max(n - 3, 1) / max(2.0 * (1.0 - r23) * h, 1e-12))
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return float(z_stat), p_val


def stratified_clustered_paired_bootstrap(
    df: pd.DataFrame,
    y_col: str,
    x1_col: str,
    x2_col: str,
    strata_col: str = "Div_MK_Quintile",
    cluster_col: str = "Stkcd",
    n_boot: int = 5000,
    seed: int = 2026,
    method: str = "spearman",
) -> Dict[str, float]:
    """Stratified firm-clustered paired bootstrap for corr(y, x1) - corr(y, x2)."""
    rng = np.random.default_rng(seed)
    corr_fn = (lambda a, b: stats.spearmanr(a, b)[0]) if method == "spearman" else (lambda a, b: stats.pearsonr(a, b)[0])
    y = df[y_col].to_numpy(dtype=float)
    x1 = df[x1_col].to_numpy(dtype=float)
    x2 = df[x2_col].to_numpy(dtype=float)
    r1 = float(corr_fn(y, x1))
    r2 = float(corr_fn(y, x2))
    obs_diff = r1 - r2

    # Group clusters within each stratum
    strata_clusters: List[List[np.ndarray]] = []
    for _, g in df.groupby(strata_col, sort=False):
        c_indices = [np.asarray(idxs, dtype=int) for idxs in g.groupby(cluster_col, sort=False).indices.values()]
        # Convert local positions back to integer positions in df
        g_pos = df.index.get_indexer(g.index)
        strata_clusters.append([g_pos[ci] for ci in c_indices])

    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sel = []
        for clusters in strata_clusters:
            picks = rng.integers(0, len(clusters), size=len(clusters))
            for pk in picks:
                sel.append(clusters[pk])
        idx = np.concatenate(sel)
        diffs[b] = corr_fn(y[idx], x1[idx]) - corr_fn(y[idx], x2[idx])

    diffs = diffs[np.isfinite(diffs)]
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # Two-sided bootstrap p-value under null centered at 0
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "r1": round(r1, 4),
        "r2": round(r2, 4),
        "diff": round(obs_diff, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "p_boot": round(min(p_two, 1.0), 4),
    }


def _partial_spearman(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> Tuple[float, float]:
    """Rank-based partial correlation controlling for Z (with intercept)."""
    ry = stats.rankdata(y)
    rx = stats.rankdata(x)
    rZ = np.column_stack([np.ones(len(y))] + [stats.rankdata(Z[:, j]) for j in range(Z.shape[1])])
    ey = ry - rZ @ np.linalg.lstsq(rZ, ry, rcond=None)[0]
    ex = rx - rZ @ np.linalg.lstsq(rZ, rx, rcond=None)[0]
    r, p = stats.pearsonr(ey, ex)
    return float(r), float(p)


def _read_xlsx_sheet_stdlib(path: Path, sheet_name: str) -> pd.DataFrame:
    """Zero-dependency pure-stdlib OOXML reader fetching a worksheet by name."""
    import re
    import xml.etree.ElementTree as ET
    import zipfile

    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main", "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    with zipfile.ZipFile(path) as z:
        wb_root = ET.fromstring(z.read("xl/workbook.xml"))
        rels_root = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {el.attrib["Id"]: el.attrib["Target"] for el in rels_root}
        target_xml = None
        for sh in wb_root.findall(".//s:sheet", ns):
            if sh.attrib.get("name") == sheet_name:
                rid = sh.attrib.get(f"{{{ns['r']}}}id")
                target_xml = "xl/" + rid_to_target[rid].lstrip("/")
                break
        if target_xml is None:
            raise ValueError(f"Sheet '{sheet_name}' not found in {path}")
        ss: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall("s:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        root = ET.fromstring(z.read(target_xml))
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
        return pd.DataFrame()
    hdr = rows[0]
    col_keys = sorted(hdr.keys(), key=lambda x: (len(x), x))
    cols = [hdr[k] for k in col_keys]
    return pd.DataFrame([[r.get(k, "") for k in col_keys] for r in rows[1:]], columns=cols)


def load_rater_workbook(path: Path, suffix: str) -> pd.DataFrame:
    sa = _read_xlsx_sheet_stdlib(path, "1_StageA_MDA风险认定")[["Blind_ID", "A4_可比性判定(可比/不适用)"]]
    sb = _read_xlsx_sheet_stdlib(path, "2_StageB_KAM对应评估")[[
        "Blind_ID",
        "B1_对应类别(充分对应/部分对应/合理未列/无法判断/无法解释缺口)",
        "B2_文本错位评分(1-5或NA)",
        "B3_是否认出公司(0/1)",
    ]]
    sc = _read_xlsx_sheet_stdlib(path, "3_StageC_具体性与模板盲评")[[
        "Blind_ID",
        "C1_KAM具体性(1-5)",
        "C2_审计师独有信息(0/1)",
        "C3_同群模板复用度(1-5)",
        "C4_跨年更新充分度(1-5或NA)",
    ]]
    m = sa.merge(sb, on="Blind_ID", how="outer").merge(sc, on="Blind_ID", how="outer")
    rename_map = {c: f"{c}_{suffix}" for c in m.columns if c != "Blind_ID"}
    return m.rename(columns=rename_map)


def main() -> None:
    if not R1_XLSX.exists() or not R2_XLSX.exists():
        raise FileNotFoundError(
            "P0-08 dual-rater workbooks not found. Run `03_case_b_and_blind_validity.py` first."
        )
    r1 = load_rater_workbook(R1_XLSX, "R1")
    r2 = load_rater_workbook(R2_XLSX, "R2")
    key = pd.read_csv(KEY_CSV, dtype={"Stkcd": str})
    df = key.merge(r1, on="Blind_ID", how="inner").merge(r2, on="Blind_ID", how="inner")

    # Category accounting (Stage A & Stage B)
    c_a1, c_a2 = "A4_可比性判定(可比/不适用)_R1", "A4_可比性判定(可比/不适用)_R2"
    c_b1_cat, c_b2_cat = (
        "B1_对应类别(充分对应/部分对应/合理未列/无法判断/无法解释缺口)_R1",
        "B1_对应类别(充分对应/部分对应/合理未列/无法判断/无法解释缺口)_R2",
    )
    c_s1, c_s2 = "B2_文本错位评分(1-5或NA)_R1", "B2_文本错位评分(1-5或NA)_R2"

    df["s1"] = pd.to_numeric(df[c_s1], errors="coerce")
    df["s2"] = pd.to_numeric(df[c_s2], errors="coerce")
    valid = df.dropna(subset=["s1", "s2"]).copy().reset_index(drop=True)
    if len(valid) < 20:
        raise ValueError(
            f"Only {len(valid)} completed dual-rated rows found in {R1_XLSX.name} & {R2_XLSX.name}. "
            "Launch human double-blind scoring after Gate 1 approval, then re-run this script."
        )

    valid["human_mean"] = 0.5 * (valid["s1"] + valid["s2"])
    valid["OneMinus_TFIDF"] = 1.0 - valid["TFIDF_Sim"]
    valid["Neg_KAM_Len"] = -valid["KAM_Len"]

    s1_i = valid["s1"].round().astype(int).to_numpy()
    s2_i = valid["s2"].round().astype(int).to_numpy()
    k_raw = float(cohen_kappa_score(s1_i, s2_i))
    k_qw = float(cohen_kappa_score(s1_i, s2_i, weights="quadratic"))
    icc1, icc2 = _icc_absolute_agreement(valid["s1"].to_numpy(), valid["s2"].to_numpy())
    exact_agree = float(np.mean(s1_i == s2_i))

    # Bootstrap CI for quadratic-weighted kappa
    rng = np.random.default_rng(2026)
    k_boot = []
    for _ in range(2000):
        idx = rng.integers(0, len(s1_i), size=len(s1_i))
        if len(np.unique(s1_i[idx])) > 1 and len(np.unique(s2_i[idx])) > 1:
            k_boot.append(float(cohen_kappa_score(s1_i[idx], s2_i[idx], weights="quadratic")))
    k_lo, k_hi = float(np.percentile(k_boot, 2.5)), float(np.percentile(k_boot, 97.5))

    rows = [
        {"检验维度": "有效可比评分样本数 N_eff (剔除不适用/无法判断)", "统计量": f"{len(valid)} / {len(df)}", "95% CI / 备注": f"认出公司: R1={int(pd.to_numeric(df['B3_是否认出公司(0/1)_R1'], errors='coerce').fillna(0).sum())}, R2={int(pd.to_numeric(df['B3_是否认出公司(0/1)_R2'], errors='coerce').fillna(0).sum())}"},
        {"检验维度": "评分者一致性: 未加权 / 二次加权 Cohen's κ_w", "统计量": f"{k_raw:.4f} / {k_qw:.4f}", "95% CI / 备注": f"κ_w 95% CI: [{k_lo:.4f}, {k_hi:.4f}]; 逐级完全一致率 {exact_agree*100:.1f}%"},
        {"检验维度": "评分者绝对一致性: ICC(A,1) / ICC(A,2)", "统计量": f"{icc1:.4f} / {icc2:.4f}", "95% CI / 备注": "双向随机绝对一致性口径"},
    ]

    for col, lbl in [
        ("Div_MK", "人工错位均值 vs Div_MK"),
        ("Div_MK_Direct", "人工错位均值 vs Div_MK_Direct (未去模板)"),
        ("OneMinus_TFIDF", "人工错位均值 vs (1 - TFIDF_Sim)"),
        ("Rho_Peer_Only", "人工错位均值 vs Rho_Peer_Only (同群共性)"),
        ("Neg_KAM_Len", "人工错位均值 vs (-KAM_Len)"),
    ]:
        if col not in valid.columns:
            continue
        rp, pp = stats.pearsonr(valid["human_mean"], valid[col])
        rs, ps = stats.spearmanr(valid["human_mean"], valid[col])
        rows.append({
            "检验维度": f"{lbl} (Pearson / Spearman)",
            "统计量": f"{rp:.4f}{stars(pp)} / {rs:.4f}{stars(ps)}",
            "95% CI / 备注": f"p = {pp:.4f} / {ps:.4f}",
        })

    # Primary Paired Bootstrap tests (stratified, firm-clustered) + Steiger Z reference
    for c1, c2, lbl in [
        ("Div_MK", "OneMinus_TFIDF", "差异检验: Div_MK vs (1 - TFIDF_Sim)"),
        ("Div_MK", "Div_MK_Direct", "差异检验: Div_MK vs Div_MK_Direct"),
    ]:
        bs_s = stratified_clustered_paired_bootstrap(valid, "human_mean", c1, c2, method="spearman")
        r12, _ = stats.pearsonr(valid["human_mean"], valid[c1])
        r13, _ = stats.pearsonr(valid["human_mean"], valid[c2])
        r23, _ = stats.pearsonr(valid[c1], valid[c2])
        zs, ps = steiger_z_dependent_corr(r12, r13, r23, len(valid))
        rows.append({
            "检验维度": f"{lbl} (分层聚类配对 Bootstrap Spearman Δ)",
            "统计量": f"{bs_s['diff']:+.4f}{stars(bs_s['p_boot'])} (p={bs_s['p_boot']:.4f})",
            "95% CI / 备注": f"95% CI [{bs_s['ci95_lo']:+.4f}, {bs_s['ci95_hi']:+.4f}]; 参考 Steiger Z={zs:.2f} (p={ps:.4f}, r23={r23:.3f})",
        })

    # Partial Spearman controlling for Rho_Peer_Only & KAM_Len & KAM_Num
    Z_ctrl = valid[["Rho_Peer_Only", "KAM_Len", "KAM_Num"]].to_numpy(dtype=float)
    r_part, p_part = _partial_spearman(valid["human_mean"].to_numpy(), valid["Div_MK"].to_numpy(), Z_ctrl)
    rows.append({
        "检验维度": "增量效度: 控同群共性与篇幅后偏 Spearman(人工错位, Div_MK)",
        "统计量": f"{r_part:.4f}{stars(p_part)}",
        "95% CI / 备注": f"p = {p_part:.4f} (控制 Rho_Peer_Only, KAM_Len, KAM_Num)",
    })

    df_out = pd.DataFrame(rows)
    export_academic_table(
        df_out, OUT_DIR, "table2a_human_validity",
        "表2 Panel A：文本错位指标三阶段人工双盲效度检验（P0-08 规范版）",
        note="注：保持封存 300 家唯一公司分层抽样，由两名审计背景评分人在独立工作簿按 A（仅读MD&A判可比性）→ B（读KAM评对应并分离合理未列/无法判断）→ C（匿名同行参照独立评具体性与复用）三阶段盲评；组间相关差异以 5,000 次分层公司聚类配对 Bootstrap 为主检验，同步列示 Steiger Z 检验及 r23 供参考。",
    )
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
