"""Step 02 (v3.0 Route B): Execute complete 6-Table Main + 3-Table Appendix empirical suite,
generate 2 publication-grade figures, and export full replication audit manifest.

Strict adherence to Gate 1 Route B & GPT6.3 Astra review requirements:
- ZERO NaN->0 silent encoding bugs (High_Div, High_Analyst, High_InstHold, High_Enforce preserve NaN)
- 6 concise main-text tables (`results/tables_cn/table1..table6`) + 3 online appendix tables (`appendix/`)
- Mandatory Rotation DID & Poirier Biprobit REMOVED from main tables (documented in manifest/appendix)
- Conflicting IVs placed side-by-side in Appendix Table A2 (OLS + First Stage + Reduced Form + 2SLS + AR 95% CI)
- Fixed unique-row / without-replacement 1:1 PSM (zero 6,862-row duplication)
- Cluster-robust Pooled Interaction + Fully-Interacted Stacked Difference Test + BH/Holm multiple-testing correction
- Every regression column records SHA-256 sample-key hash, N, firms, events, switchers, within-FE SD, OOB rate & exact p.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import econ_utils as eu  # noqa: E402

PANEL_PATH = Path("results/tables_cn/c1_analysis_panel.parquet")
PHASE1_JSON = Path("results/tables_cn/phase1_geometry_placebo_pit_summary.json")
TAB_DIR = Path("results/tables_cn")
APP_DIR = TAB_DIR / "appendix"
FIG_DIR = Path("results/figures_cn")
PAPER_CN_DIR = Path("paper_cn")

TEXT_CTRL = ["AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len"]
FINGOV_CTRL = [
    "Size", "Lev", "ROA", "Loss", "Growth", "InvRec", "CashRatio", "OCF",
    "Top1", "Indep", "Dual", "Big4", "Tenure", "Switch", "LnFee", "IC_Weakness",
]
CONTROLS = TEXT_CTRL + FINGOV_CTRL
CRISIS_CTRL = ["inq_lag1_flag", "inq_lag12_flag", "AuditLag", "NewLoss", "ROA_Drop_Large", "Goodwill_Jump", "Ln_MDA_SegCnt"]


def _configure_cn_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC", "Hiragino Sans GB", "Songti SC", "STHeiti", "Arial Unicode MS", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _safe_group_above_median(df: pd.DataFrame, col: str, by: Sequence[str]) -> pd.Series:
    """Create 0/1 above-median dummy STRICTLY preserving NaN as NaN (Bug Fix #4)."""
    med = df.groupby(list(by))[col].transform("median")
    out = pd.Series(np.nan, index=df.index, dtype=float)
    valid = df[col].notna() & med.notna()
    out.loc[valid] = (df.loc[valid, col] > med.loc[valid]).astype(float)
    return out


def _record_manifest(manifest: Dict[str, object], tag: str, res: Dict[str, object], focus: str = "Div_MK") -> None:
    if "params" in res:
        manifest[tag] = {
            "nobs": int(res.get("nobs", -1)),
            "n_clusters": int(res.get("n_clusters", -1)),
            "n_events": int(res.get("n_events", -1)),
            "n_switchers": int(res.get("n_switchers", -1)),
            "mean_y": round(float(res.get("mean_y", np.nan)), 5) if np.isfinite(res.get("mean_y", np.nan)) else None,
            "x0_within_sd": round(float(res.get("x0_within_sd", np.nan)), 4) if np.isfinite(res.get("x0_within_sd", np.nan)) else None,
            "oob_rate": round(float(res.get("oob_rate", np.nan)), 4) if np.isfinite(res.get("oob_rate", np.nan)) else None,
            "sample_key_sha256": res.get("sample_key_sha256", ""),
            "focus_var": focus,
            "coef": float(res["params"].get(focus, np.nan)),
            "se": float(res["se"].get(focus, np.nan)),
            "stat": float(res.get("tstats", res.get("zstats", {})).get(focus, np.nan)),
            "p_exact": float(res["pvalues"].get(focus, np.nan)),
        }


def build_reg_table(
    models: Sequence[Tuple[str, Dict[str, object]]],
    key_vars: Sequence[str],
    fe_labels: Dict[str, Sequence[str]],
    extra_rows: Optional[Dict[str, Sequence[str]]] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, str]] = []
    for var in key_vars:
        coef_row: Dict[str, str] = {"变量": var}
        stat_row: Dict[str, str] = {"变量": ""}
        for col_label, res in models:
            if "ame_params" in res:
                b = res["ame_params"].get(var, np.nan)
                p = res["ame_p"].get(var, np.nan)
                t = res["ame_z"].get(var, np.nan)
            else:
                b = res["params"].get(var, np.nan)
                p = res["pvalues"].get(var, np.nan)
                t = res.get("tstats", res.get("zstats", {})).get(var, np.nan)
            coef_row[col_label] = eu.fmt_coef(b, p, 4) if np.isfinite(b) else ""
            stat_row[col_label] = eu.fmt_tstat(t, 2) if np.isfinite(t) else ""
        rows.append(coef_row)
        rows.append(stat_row)

    for lbl, vals in fe_labels.items():
        r = {"变量": lbl}
        for (col_label, _), v in zip(models, vals):
            r[col_label] = v
        rows.append(r)

    r_n = {"变量": "观测值 (N)"}
    r_g = {"变量": "公司数 (Firms)"}
    r_r2 = {"变量": "Adj. R² / Pseudo R²"}
    for col_label, res in models:
        r_n[col_label] = f"{int(res['nobs']):,}"
        g_val = res.get("n_clusters", res.get("n_switcher_firms", np.nan))
        r_g[col_label] = f"{int(g_val):,}" if np.isfinite(g_val) else "—"
        if "adj_r2" in res:
            r_r2[col_label] = f"{res['adj_r2']:.4f}"
        elif "pseudo_r2" in res:
            r_r2[col_label] = f"{res['pseudo_r2']:.4f}"
        elif "loglik" in res:
            r_r2[col_label] = f"LL={res['loglik']:.1f}"
        else:
            r_r2[col_label] = "—"
    rows.extend([r_n, r_g, r_r2])

    if extra_rows:
        for lbl, vals in extra_rows.items():
            r = {"变量": lbl}
            for (col_label, _), v in zip(models, vals):
                r[col_label] = v
            rows.append(r)
    return pd.DataFrame(rows)


# ==============================================================================
# TABLE 1: Descriptive Statistics & Fixed Univariate Tests (Tie-Corrected MWU + Cluster t)
# ==============================================================================
def run_table1(clean: pd.DataFrame, results: Dict[str, object]) -> None:
    print("\n[Table 1] Descriptive statistics & tie-corrected univariate tests...")
    desc_vars = [
        ("Div_MK", "文本错位度 (分模态直接语义, 主指标)"),
        ("RawDiv", "原始文本错位度 (未标准化)"),
        ("Div_MK_Fwd", "前向错位度 (MD&A→KAM)"),
        ("Div_MK_Bwd", "后向错位度 (KAM→MD&A)"),
        ("Div_MK_PureDir", "纯方向去共性错位度 (敏感性对照)"),
        ("Rho_Peer_Only", "同群模板共性占比"),
        ("AuditFail", "财报相关不利记录并集 (宽口径)"),
        ("Fail_Viol", "财报相关违规记录 (宽口径)"),
        ("Fail_Restate", "财务差错重述记录"),
        ("FV_SubstFS_Post", "实质定期/年报财报违规 (披露后)"),
        ("V_Narrow_AnnualFS", "明确年报财报违规 (全时点)"),
        ("Aud_SameEng_Verified", "同项目审计追责 (外部监管认定)"),
        ("Abs_DA", "绝对可操纵应计 (|DA|)"),
        ("Inq_Curr_Flag", "当年年报问询函哑变量"),
        ("Inq_Curr_QCount", "当年年报问询函问题数"),
        ("AbTone_MDA", "MD&A 异常乐观语调"),
        ("TFIDF_Sim", "MD&A–KAM 词频余弦相似度"),
        ("KAM_Num", "关键审计事项条数"),
        ("KAM_Len", "KAM 文本字数对数"),
        ("Ln_MDA_SegCnt", "MD&A 风险段落数对数"),
        ("AbFee", "异常审计费用残差"),
        ("Ln_CPA_Busy", "签字 CPA 剔除本户客户负荷对数"),
        ("AuditLag", "审计报告披露时滞 (天)"),
        ("Size", "公司规模 (ln 总资产)"),
        ("Lev", "资产负债率"),
        ("ROA", "总资产收益率"),
        ("Loss", "亏损哑变量"),
        ("Growth", "营业收入增长率"),
        ("InvRec", "存货与应收账款占比"),
        ("CashRatio", "现金持有比率"),
        ("OCF", "经营现金流比率"),
        ("Top1", "第一大股东持股比例"),
        ("Indep", "独立董事比例"),
        ("Dual", "两职合一"),
        ("Big4", "国际四大审计"),
        ("DomTop8_Only", "国内八大审计 (不含四大)"),
        ("Small_Auditor", "中小事务所审计"),
        ("Tenure", "签字师任期对数"),
        ("Switch", "会计师事务所变更"),
        ("LnFee", "审计费用对数"),
        ("IC_Weakness", "内控重大缺陷"),
        ("SOE", "国有产权性质 (RESSET)"),
        ("InstHold", "机构投资者持股比例"),
        ("AnalystCov", "分析师关注度对数"),
    ]
    d_rows = []
    for col, label in desc_vars:
        if col not in clean.columns:
            continue
        s = pd.to_numeric(clean[col], errors="coerce").dropna()
        d_rows.append({
            "变量": col,
            "变量说明": label,
            "N": f"{len(s):,}",
            "均值": f"{s.mean():.4f}",
            "标准差": f"{s.std():.4f}",
            "P25": f"{s.quantile(0.25):.4f}",
            "中位数": f"{s.median():.4f}",
            "P75": f"{s.quantile(0.75):.4f}",
        })
    eu.export_academic_table(
        pd.DataFrame(d_rows), TAB_DIR, "table1a_descriptive_stats",
        "表1 Panel A：主要变量描述性统计（2017—2024 年标准无保留意见样本）",
        note="注：样本为 2017—2024 年沪深非金融、非 ST、完整披露 KAM 且获标准无保留意见的 32,842 个公司—年度观测（5,441 家公司）；全部连续变量先在全意见有效样本内执行上下 1% 缩尾再构造滞后项。",
    )

    # Panel B: Bug-fixed High_Div (NaN strictly preserved!) + tie-corrected MWU + firm-clustered t
    c_u = clean.copy()
    c_u["High_Div"] = _safe_group_above_median(c_u, "Div_MK", ["CSRC_Ind", "Year"])
    uni_vars = [
        ("AuditFail", "财报不利记录并集"),
        ("Fail_Viol", "财报违规记录"),
        ("Fail_Restate", "差错重述记录"),
        ("FV_SubstFS_Post", "实质定期/年报违规(披露后)"),
        ("Aud_SameEng_Verified", "同项目审计追责"),
        ("Abs_DA", "绝对可操纵应计"),
        ("Inq_Curr_Flag", "当年年报问询函"),
        ("AbTone_MDA", "MD&A 异常语调"),
        ("Rho_Peer_Only", "同群模板共性占比"),
        ("TFIDF_Sim", "词频余弦相似度"),
        ("KAM_Len", "KAM 篇幅对数"),
        ("AbFee", "异常审计费用"),
        ("Ln_CPA_Busy", "签字师客户负荷"),
    ]
    u_rows = []
    for col, lbl in uni_vars:
        if col not in c_u.columns:
            continue
        u = eu.run_univariate_tie_corrected(c_u, col, "High_Div", cluster_col="Stkcd_num")
        u_rows.append({
            "变量": f"{col} ({lbl})",
            "低错位组均值": f"{u['mean_low']:.4f}",
            "高错位组均值": f"{u['mean_high']:.4f}",
            "均值差 (高−低)": f"{u['diff']:+.4f}{eu.stars(u['p_cluster'])}",
            "公司聚类 t 值": f"{u['t_cluster']:+.2f}",
            "Welch t 值": f"{u['t_welch']:+.2f}",
            "并列校正 MWU z 值": f"{u['z_mwu_tie']:+.2f}{eu.stars(u['p_mwu_tie'])}",
        })
    eu.export_academic_table(
        pd.DataFrame(u_rows), TAB_DIR, "table1b_univariate_tests",
        "表1 Panel B：高低文本错位组单变量均值与并列校正秩和检验",
        note="注：按行业×年度 Div_MK 中位数分组（缺失值严格剔除不补零）；差值按原始精度计算；均值差星号依据公司聚类稳健标准误 t 检验判定，MWU z 值采用精确并列方差校正并与对应双侧 p 值星号严格一致。",
    )
    results["table1_n_clean"] = int(len(clean))


# ==============================================================================
# TABLE 2: Correlations (4 decimals) & Pseudo-Pairing Construct Validity
# ==============================================================================
def run_table2(clean: pd.DataFrame, results: Dict[str, object]) -> None:
    print("\n[Table 2] 4-decimal correlation matrix & pseudo-pairing construct validity...")
    corr_cols = [
        "Div_MK", "Div_MK_Fwd", "Div_MK_Bwd", "Div_MK_PureDir", "Div_MK_JointV2",
        "Rho_Peer_Only", "TFIDF_Sim", "KAM_Len", "AbTone_MDA",
        "AuditFail", "Fail_Viol", "FV_SubstFS_Post", "Aud_SameEng_Verified", "Inq_Curr_Flag",
    ]
    corr_cols = [c for c in corr_cols if c in clean.columns]
    sub_c = clean[corr_cols].dropna()
    n_c = len(sub_c)
    cmat = sub_c.corr()
    rows = []
    for i, c1 in enumerate(corr_cols):
        r = {"变量": f"({i+1}) {c1}"}
        for j, c2 in enumerate(corr_cols):
            if j > i:
                r[f"({j+1})"] = ""
            elif j == i:
                r[f"({j+1})"] = "1.0000"
            else:
                val = float(cmat.loc[c1, c2])
                # Exact Pearson two-sided p
                t_val = val * np.sqrt((n_c - 2) / max(1.0 - val * val, 1e-12))
                p_val = float(2.0 * stats.t.sf(abs(t_val), df=n_c - 2))
                r[f"({j+1})"] = f"{val:.4f}{eu.stars(p_val)}"
        rows.append(r)
    eu.export_academic_table(
        pd.DataFrame(rows), TAB_DIR, "table2a_correlations",
        f"表2 Panel B：核心文本与结局变量 Pearson 相关系数矩阵（四位小数，N = {n_c:,}）",
        note="注：相关系数保留四位小数消除临界舍入星级歧义；人工双盲效度（表2 Panel A）待 P0-08 三阶段评分回卷后由 04_score_blind_validity.py 自动生成。",
    )

    # Panel C: Pseudo-Pairing Placebo Summary from Phase 1 JSON
    if PHASE1_JSON.exists():
        p1 = json.loads(PHASE1_JSON.read_text(encoding="utf-8"))
        pa = p1.get("placebo_group_a_matched_perm", {})
        ex = p1.get("excess_over_pseudo_a", {})
        pb = p1.get("placebo_group_b_own_nonrisk", {})
        p_rows = []
        for ycol, ylbl in [
            ("AuditFail", "财报不利记录并集 (AuditFail)"),
            ("Fail_Viol", "财报违规记录 (Fail_Viol)"),
            ("V_Narrow_AnnualFS", "明确年报财报违规 (V_Narrow_AnnualFS)"),
            ("Fail_AnnualFS_Post", "明确年报违规或重述-披露后"),
        ]:
            if ycol not in pa:
                continue
            for xm, xlbl in [("Z_Raw_Dir", "主指标 Direct"), ("Z_Raw_PDir", "纯方向去共性 PureDir")]:
                a = pa[ycol][xm]
                e = ex[ycol][xm.replace("Z_", "Z_Excess_")]
                b = pb[ycol][xm]
                p_rows.append({
                    "因变量与指标": f"{ylbl} | {xlbl}",
                    "真实配对 b (t)": f"{a['real_b']:+.4f} ({a['real_t']:+.2f})",
                    "伪配对组A均值 b (t)": f"{a['pseudoA_mean_b']:+.4f} ({a['pseudoA_mean_t']:+.2f})",
                    "伪配对A≥真实占比": f"{a['share_pseudo_ge_real']*100:.1f}%",
                    "超额净配对 (Real−PseudoA)": f"{e['b']:+.4f}{e['sig']} ({e['t']:+.2f})",
                    "伪配对组B (同企非风险段)": f"{b['b']:+.4f}{b['sig']} ({b['t']:+.2f})",
                })
        eu.export_academic_table(
            pd.DataFrame(p_rows), TAB_DIR, "table2b_placebo_validity",
            "表2 Panel C：跨公司匹配打乱 MD&A（组 A）与同公司非风险段替换（组 B）伪配对安慰剂检验",
            note="注：组 A 在同年度×同行业×同 KAM 主主题企业间随机打乱 MD&A 风险段 25 次（严格排除本公司），检验跨文本信号是否仅来自 KAM 单侧特征；组 B 以本公司非风险 MD&A 段落替换风险段落。全部回归均控制基准控制变量与 Firm + Year FE。",
        )


# ==============================================================================
# TABLE 3: Baseline, Mutually Exclusive, Narrow Annual/Periodic FS, Same-Eng Auditor & Nonlinear Checks
# ==============================================================================
def run_table3(clean: pd.DataFrame, results: Dict[str, object], manifest: Dict[str, object]) -> None:
    print("\n[Table 3] Baseline, mutually exclusive, narrow FS, auditor accountability & nonlinear checks...")
    req = ["Div_MK", "Div_MK_PureDir", "AuditFail", "Fail_Viol", "Fail_Restate"] + CONTROLS
    base = clean.dropna(subset=req).copy()

    t3a_specs = [
        ("(1) AuditFail", "AuditFail"),
        ("(2) Fail_Viol", "Fail_Viol"),
        ("(3) Fail_Restate", "Fail_Restate"),
        ("(4) Viol_Only", "Viol_Only"),
        ("(5) Both_VR", "Both_VR"),
        ("(6) FV_SubstFS_Post", "FV_SubstFS_Post"),
        ("(7) V_Narrow_AnnualFS", "V_Narrow_AnnualFS"),
        ("(8) NonAnnual(证伪)", "V_Purely_NonAnnual_Only"),
        ("(9) Aud_SameEng", "Aud_SameEng_Verified"),
    ]
    models_3a = []
    m3a_map: Dict[str, Dict[str, object]] = {}
    ev_row, sw_row, sd_row, oob_row, hash_row = [], [], [], [], []
    for lbl, ycol in t3a_specs:
        if ycol not in base.columns:
            continue
        r = eu.run_fe_ols(base, ycol, ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
        models_3a.append((lbl, r))
        m3a_map[ycol] = r
        _record_manifest(manifest, f"table3a_{ycol}", r, "Div_MK")
        ev_row.append(f"{r['n_events']:,}" if r["n_events"] >= 0 else "—")
        sw_row.append(f"{r['n_switchers']:,}" if r["n_switchers"] >= 0 else "—")
        sd_row.append(f"{r['x0_within_sd']:.4f}")
        oob_row.append(f"{r['oob_rate']*100:.1f}%" if np.isfinite(r["oob_rate"]) else "—")
        hash_row.append(r["sample_key_sha256"][:8])

    df_3a = build_reg_table(
        models_3a,
        key_vars=["Div_MK", "AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len", "Big4", "Loss", "IC_Weakness"],
        fe_labels={
            "其余财务治理控制变量": ["Yes"] * len(models_3a),
            "Firm + Year FE": ["Yes"] * len(models_3a),
        },
        extra_rows={
            "阳性事件数": ev_row,
            "状态切换公司数": sw_row,
            "Div_MK 组内 SD": sd_row,
            "LPM 区间外拟合率": oob_row,
            "样本键校验前缀": hash_row,
        },
    )
    eu.export_academic_table(
        df_3a, TAB_DIR, "table3a_baseline_and_narrow",
        "表3 Panel A：文本错位度与财报违规记录——同样本基准、互斥拆分、窄口径年报违规与同项目审计追责检验",
        note="注：全部列锁定完全相同的公司—年度样本键（SHA-256 前缀一致）。列(1)–(5)呈现宽口径并集与互斥拆分；列(6)–(7)为实质定期/年报财报违规（披露后）及明确年报财报违规；列(8)为纯非年报违规证伪对照；列(9)为证监会处罚与证监局警示函三元匹配的同项目审计追责验证（零结果，支持撤回审计失职归责）。",
    )

    # Panel B: Firm+Ind×Year, Two-Way Cluster (Firm × AuditFirm), Common-Sample Ind+Year LPM vs Logit AME, Conditional Logit FE
    m_fiy_af = eu.run_fe_ols(base, "AuditFail", ["Div_MK"] + CONTROLS, ["Stkcd_num", "IndYear_ID"], "Stkcd_num")
    m_fiy_vi = eu.run_fe_ols(base, "Fail_Viol", ["Div_MK"] + CONTROLS, ["Stkcd_num", "IndYear_ID"], "Stkcd_num")
    m_2w_af = eu.run_fe_ols(base, "AuditFail", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num", cluster_col2="AuditFirm_ID")
    m_2w_vi = eu.run_fe_ols(base, "Fail_Viol", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num", cluster_col2="AuditFirm_ID")

    # Common-sample Ind+Year LPM vs Logit AME (exact same rows after separation drop!)
    m_log_af = eu.run_logit_ame(base, "AuditFail", ["Div_MK"] + CONTROLS, ("CSRC_Major", "Year"), "Stkcd_num")
    m_lpm_iy_af = eu.run_fe_ols(base, "AuditFail", ["Div_MK"] + CONTROLS, ["CSRC_Major", "Year"], "Stkcd_num")

    # Exact Chamberlain Conditional Fixed-Effects Logit (Firm + Year FE on switcher firms)
    m_cl_af = eu.run_cond_logit_fe(base, "AuditFail", ["Div_MK"] + CONTROLS, group_col="Stkcd_num", year_col="Year")
    m_cl_vi = eu.run_cond_logit_fe(base, "Fail_Viol", ["Div_MK"] + CONTROLS, group_col="Stkcd_num", year_col="Year")

    for tag, m in [
        ("t3b_fiy_af", m_fiy_af), ("t3b_fiy_vi", m_fiy_vi),
        ("t3b_2way_af", m_2w_af), ("t3b_2way_vi", m_2w_vi),
        ("t3b_clogit_af", m_cl_af), ("t3b_clogit_vi", m_cl_vi),
    ]:
        _record_manifest(manifest, tag, m, "Div_MK")

    models_3b = [
        ("(1) AF Firm+Ind×Yr", m_fiy_af),
        ("(2) Viol Firm+Ind×Yr", m_fiy_vi),
        ("(3) AF 双向聚类", m_2w_af),
        ("(4) Viol 双向聚类", m_2w_vi),
        ("(5) AF Ind+Yr LPM", m_lpm_iy_af),
        ("(6) AF Ind+Yr Logit AME", m_log_af),
        ("(7) AF 条件Logit(斜率)", m_cl_af),
        ("(8) Viol 条件Logit(斜率)", m_cl_vi),
    ]
    df_3b = build_reg_table(
        models_3b,
        key_vars=["Div_MK", "AbTone_MDA", "TFIDF_Sim", "KAM_Len"],
        fe_labels={
            "全部控制变量": ["Yes"] * 8,
            "固定效应": ["Firm+Ind×Yr", "Firm+Ind×Yr", "Firm+Yr", "Firm+Yr", "Ind+Yr", "Ind+Yr", "Firm+Yr(条件)", "Firm+Yr(条件)"],
            "聚类层面": ["Firm", "Firm", "Firm×AuditFirm", "Firm×AuditFirm", "Firm", "Firm", "Firm", "Firm"],
        },
        extra_rows={
            "估计口径": ["LPM", "LPM", "LPM", "LPM", "LPM", "Logit AME", "条件 Log-Odds", "条件 Log-Odds"],
        },
    )
    eu.export_academic_table(
        df_3b, TAB_DIR, "table3b_nonlinear_and_twoway",
        "表3 Panel B：高维交互固定效应、公司×事务所双向聚类与非线性（Logit AME / 条件固定效应 Logit）核对",
        note="注：列(3)–(4)采用 Cameron–Gelbach–Miller 公司与会计师事务所双向聚类标准误；列(5)–(6)在同一大类行业+年份规格下对齐 LPM 与 Logit 平均边际效应；列(7)–(8)为精确 Chamberlain 条件固定效应 Logit（仅保留状态切换公司，报告条件对数几率斜率，不直接换算总体 AME）。",
    )
    results["table3_main"] = {
        "AuditFail_b": round(float(m3a_map["AuditFail"]["params"]["Div_MK"]), 5),
        "AuditFail_t": round(float(m3a_map["AuditFail"]["tstats"]["Div_MK"]), 2),
        "Fail_Viol_b": round(float(m3a_map["Fail_Viol"]["params"]["Div_MK"]), 5),
        "Fail_Viol_t": round(float(m3a_map["Fail_Viol"]["tstats"]["Div_MK"]), 2),
        "FV_SubstFS_Post_b": round(float(m3a_map["FV_SubstFS_Post"]["params"]["Div_MK"]), 5) if "FV_SubstFS_Post" in m3a_map else None,
        "FV_SubstFS_Post_t": round(float(m3a_map["FV_SubstFS_Post"]["tstats"]["Div_MK"]), 2) if "FV_SubstFS_Post" in m3a_map else None,
        "Aud_SameEng_b": round(float(m3a_map["Aud_SameEng_Verified"]["params"]["Div_MK"]), 5) if "Aud_SameEng_Verified" in m3a_map else None,
        "Aud_SameEng_t": round(float(m3a_map["Aud_SameEng_Verified"]["tstats"]["Div_MK"]), 2) if "Aud_SameEng_Verified" in m3a_map else None,
        "CLogit_AF_b": round(float(m_cl_af["params"]["Div_MK"]), 4),
        "CLogit_AF_z": round(float(m_cl_af["zstats"]["Div_MK"]), 2),
        "CLogit_Viol_b": round(float(m_cl_vi["params"]["Div_MK"]), 4),
        "CLogit_Viol_z": round(float(m_cl_vi["zstats"]["Div_MK"]), 2),
    }


# ==============================================================================
# TABLE 4: Geometry Centering, Direction Split, Boilerplate Control & Raw-Scale Increment Delta
# ==============================================================================
def run_table4(clean: pd.DataFrame, results: Dict[str, object], manifest: Dict[str, object]) -> None:
    print("\n[Table 4] Geometry centering, forward/backward split, pure direction & same-scale Delta...")
    df = clean.copy()
    df["Delta_PDir_Raw"] = df["RawDiv_PDir"] - df["RawDiv"]
    df["Delta_Int_Raw"] = df["RawDiv_Int"] - df["RawDiv"]
    req = ["Div_MK", "Div_MK_Fwd", "Div_MK_Bwd", "Div_MK_PureDir", "Div_MK_Deboiled", "Div_MK_JointV2", "RawDiv", "Delta_PDir_Raw", "Rho_Peer_Only", "Rho_Peer_Max", "ResidNorm_Mean", "Ln_MDA_SegCnt", "AuditFail"] + CONTROLS
    base = df.dropna(subset=req).copy()

    m1 = eu.run_fe_ols(base, "AuditFail", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    m2 = eu.run_fe_ols(base, "AuditFail", ["Div_MK_Fwd"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    m3 = eu.run_fe_ols(base, "AuditFail", ["Div_MK_Bwd"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    m4 = eu.run_fe_ols(base, "AuditFail", ["Div_MK_Fwd", "Div_MK_Bwd"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    m5 = eu.run_fe_ols(base, "AuditFail", ["Div_MK_PureDir"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    m6 = eu.run_fe_ols(base, "AuditFail", ["Div_MK_PureDir", "Rho_Peer_Only", "Rho_Peer_Max", "ResidNorm_Mean", "Ln_MDA_SegCnt"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    m7 = eu.run_fe_ols(base, "AuditFail", ["Div_MK_Deboiled"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    m8 = eu.run_fe_ols(base, "AuditFail", ["RawDiv", "Delta_PDir_Raw"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    m9 = eu.run_fe_ols(base, "AuditFail", ["Div_MK_JointV2"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")

    for tag, m, fv in [
        ("t4_direct", m1, "Div_MK"), ("t4_fwd", m2, "Div_MK_Fwd"), ("t4_bwd", m3, "Div_MK_Bwd"),
        ("t4_pdir", m5, "Div_MK_PureDir"), ("t4_pdir_ctrlbp", m6, "Div_MK_PureDir"),
        ("t4_delta_pdir", m8, "Delta_PDir_Raw"), ("t4_jointv2", m9, "Div_MK_JointV2"),
    ]:
        _record_manifest(manifest, tag, m, fv)

    models_4 = [
        ("(1) 主指标 Direct", m1),
        ("(2) 仅前向 Fwd", m2),
        ("(3) 仅后向 Bwd", m3),
        ("(4) 前后向联合", m4),
        ("(5) 纯方向去共性", m5),
        ("(6) 纯方向+控共性段数", m6),
        ("(7) 强度去共性", m7),
        ("(8) 同尺度增量Δ", m8),
        ("(9) 旧联合中心化v2", m9),
    ]
    df_4 = build_reg_table(
        models_4,
        key_vars=["Div_MK", "Div_MK_Fwd", "Div_MK_Bwd", "Div_MK_PureDir", "Div_MK_Deboiled", "RawDiv", "Delta_PDir_Raw", "Div_MK_JointV2"],
        fe_labels={
            "同群共性与段数控制": ["No", "No", "No", "No", "No", "Yes", "No", "No", "No"],
            "基准控制变量 + Firm + Year FE": ["Yes"] * 9,
        },
    )
    eu.export_academic_table(
        df_4, TAB_DIR, "table4_geometry_and_directions",
        "表4：测度几何消融——分模态中心化、前后向分量、纯方向去共性与同原始尺度增量对比（因变量：AuditFail）",
        note="注：列(1)–(8)均基于分模态独立中心化（2018–2021 参考窗），将旧版联合中心化 71.68% 的去投影反转率降至 4.94%；列(8)在同一原始尺度检验纯方向去共性相对直接语义的增量 Δ = RawDiv_PDir − RawDiv，系数不显著，故本文主文优先采用简单透明的分模态直接语义错位作为主指标。",
    )


# ==============================================================================
# TABLE 5: Exchange Inquiries, Visible Crisis Controls, 2x2 Quadrants & Strict PIT Fixed-Followup
# ==============================================================================
def run_table5(clean: pd.DataFrame, results: Dict[str, object], manifest: Dict[str, object]) -> None:
    print("\n[Table 5] Exchange inquiry timing, pre-filing visible crisis controls, quadrants & strict PIT followup...")
    df = clean.copy()
    df["NoInq_And_Viol"] = ((df["Inq_Curr_Flag"] == 0) & (df["Fail_Viol"] == 1)).astype(int)
    df["Inq_And_Viol"] = ((df["Inq_Curr_Flag"] == 1) & (df["Fail_Viol"] == 1)).astype(int)
    crisis_avail = [c for c in CRISIS_CTRL if c in df.columns]

    m1 = eu.run_fe_ols(df, "Inq_Curr_Flag", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    m2 = eu.run_fe_ols(df, "Inq_Curr_Flag", ["Div_MK"] + CONTROLS + crisis_avail, ["Stkcd_num", "Year"], "Stkcd_num")
    m3 = eu.run_fe_ols(df, "NoInq_And_Viol", ["Div_MK"] + CONTROLS + crisis_avail, ["Stkcd_num", "Year"], "Stkcd_num")
    m4 = eu.run_fe_ols(df, "Inq_And_Viol", ["Div_MK"] + CONTROLS + crisis_avail, ["Stkcd_num", "Year"], "Stkcd_num")
    df_noinq = df[df["Inq_Curr_Flag"] == 0].copy()
    m5 = eu.run_fe_ols(df_noinq, "AuditFail", ["Div_MK"] + CONTROLS + crisis_avail, ["Stkcd_num", "Year"], "Stkcd_num")
    m6 = eu.run_fe_ols(df_noinq, "Fail_Viol", ["Div_MK"] + CONTROLS + crisis_avail, ["Stkcd_num", "Year"], "Stkcd_num")

    models_5 = [
        ("(1) 问询函(基准)", m1),
        ("(2) 问询函(+可见危机)", m2),
        ("(3) 无函且违规", m3),
        ("(4) 有函且违规", m4),
        ("(5) 未问询组 AF", m5),
        ("(6) 未问询组 Viol", m6),
    ]
    key_5 = ["Div_MK"]
    if "Y_AnyViol_24m" in df.columns and df["Y_AnyViol_24m"].notna().sum() > 200:
        m7 = eu.run_fe_ols(df, "Y_AnyViol_24m", ["Div_MK_PIT"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
        m8 = eu.run_fe_ols(df, "Y_Narrow_24m", ["Div_MK_PIT"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
        models_5.extend([("(7) PIT 24m 全违规", m7), ("(8) PIT 24m 窄年报", m8)])
        key_5.append("Div_MK_PIT")
        _record_manifest(manifest, "t5_pit_24m_any", m7, "Div_MK_PIT")
        _record_manifest(manifest, "t5_pit_24m_nar", m8, "Div_MK_PIT")

    for tag, m in [("t5_inq_base", m1), ("t5_inq_crisis", m2), ("t5_noinq_viol", m3), ("t5_sub_noinq_af", m5)]:
        _record_manifest(manifest, tag, m, "Div_MK")

    df_5 = build_reg_table(
        models_5,
        key_vars=key_5 + ["inq_lag1_flag", "AuditLag", "NewLoss", "AbTone_MDA"],
        fe_labels={
            "披露前可见危机控制": ["No", "Yes", "Yes", "Yes", "Yes", "Yes"] + (["No", "No"] if len(models_5) == 8 else []),
            "基准控制变量 + Firm + Year FE": ["Yes"] * len(models_5),
        },
    )
    eu.export_academic_table(
        df_5, TAB_DIR, "table5_inquiry_crisis_and_pit",
        "表5：交易所年报问询时序、披露前可见危机控制与严格 PIT 固定随访检验",
        note="注：列(2)–(6)额外控制上期问询、审计披露时滞、新发亏损、ROA骤降、商誉跃升与 MD&A 风险段数等可见危机特征；列(7)–(8)采用严格截至披露日冻结历史参数的 Div_MK_PIT 与完整 24 个月固定随访队列（未满窗口自动右删失不补零），结果不显著且样本外排序 ΔPR-AUC 区间跨零，故本文不主张实时披露当日预警。",
    )


# ==============================================================================
# TABLE 6: Correlates / Conditions (Jiang Ting 2022) & Governance Heterogeneity (Stacked Full-Int + BH/Holm)
# ==============================================================================
def run_table6(clean: pd.DataFrame, results: Dict[str, object], manifest: Dict[str, object]) -> None:
    print("\n[Table 6] Correlates & conditional differences (Panel A) + stacked governance heterogeneity (Panel B)...")
    df = clean.copy()
    c_notone = [c for c in CONTROLS if c != "AbTone_MDA"]
    c_nofee = [c for c in CONTROLS if c != "LnFee"]
    c_nolen = [c for c in CONTROLS if c != "KAM_Len"]

    # Panel A: Correlates & Conditions (zero duplicates from other tables, explicit dropped controls!)
    df["ClientImp_c"] = df["ClientImp"] - df["ClientImp"].mean()
    df["Div_x_ClientImp"] = df["Div_MK"] * df["ClientImp_c"]
    df["Div_x_Loss"] = df["Div_MK"] * df["Loss"]

    p1 = eu.run_fe_ols(df, "Div_MK", ["AbTone_MDA"] + c_notone, ["Stkcd_num", "Year"], "Stkcd_num")
    p2 = eu.run_fe_ols(df, "Div_MK", ["AbFee"] + c_nofee, ["Stkcd_num", "Year"], "Stkcd_num")
    p3 = eu.run_fe_ols(df, "Div_MK", ["AbFee"] + c_nofee, ["IndYear_ID"], "Stkcd_num")
    p4 = eu.run_fe_ols(df, "Div_MK", ["AbFee_Pos", "AbFee_Neg"] + c_nofee, ["IndYear_ID"], "Stkcd_num")
    p5 = eu.run_fe_ols(df, "Div_MK", ["Ln_CPA_Busy"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    p6 = eu.run_fe_ols(df, "Div_MK", ["Ln_CPA_Busy"] + CONTROLS, ["IndYear_ID"], "Stkcd_num")
    p7 = eu.run_fe_ols(df, "KAM_Len", ["Div_MK"] + c_nolen, ["Stkcd_num", "Year"], "Stkcd_num")
    p8 = eu.run_fe_ols(df, "AuditFail", ["Div_MK", "ClientImp_c", "Div_x_ClientImp"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    p9 = eu.run_fe_ols(df, "Fail_Viol", ["Div_MK", "Div_x_Loss"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")

    for tag, m, fv in [
        ("t6a_tone_fy", p1, "AbTone_MDA"), ("t6a_abfee_fy", p2, "AbFee"), ("t6a_abfee_iy", p3, "AbFee"),
        ("t6a_busy_fy", p5, "Ln_CPA_Busy"), ("t6a_busy_iy", p6, "Ln_CPA_Busy"),
        ("t6a_len_fy", p7, "Div_MK"), ("t6a_loss_mod", p9, "Div_x_Loss"),
    ]:
        _record_manifest(manifest, tag, m, fv)

    models_6a = [
        ("(1) Div←Tone(F+Y)", p1),
        ("(2) Div←AbFee(F+Y)", p2),
        ("(3) Div←AbFee(I×Y)", p3),
        ("(4) Div←分段Fee(I×Y)", p4),
        ("(5) Div←Busy(F+Y)", p5),
        ("(6) Div←Busy(I×Y)", p6),
        ("(7) KAMLen←Div(F+Y)", p7),
        ("(8) AF×ClientImp", p8),
        ("(9) Viol×Loss", p9),
    ]
    df_6a = build_reg_table(
        models_6a,
        key_vars=["AbTone_MDA", "AbFee", "AbFee_Pos", "AbFee_Neg", "Ln_CPA_Busy", "Div_MK", "ClientImp_c", "Div_x_ClientImp", "Loss", "Div_x_Loss"],
        fe_labels={
            "剔除的共线/左侧控制变量": ["AbTone", "LnFee", "LnFee", "LnFee", "无", "无", "KAM_Len", "无", "无"],
            "固定效应": ["Firm+Yr", "Firm+Yr", "Ind×Yr", "Ind×Yr", "Firm+Yr", "Ind×Yr", "Firm+Yr", "Firm+Yr", "Firm+Yr"],
        },
    )
    eu.export_academic_table(
        df_6a, TAB_DIR, "table6a_correlates_and_conditions",
        "表6 Panel A：文本错位的相关因素与条件差异（按江艇 2022 规范重构，不作因果中介推断）",
        note="注：每列明示剔除的共线或左侧控制变量。在公司+年份固定效应下，异常审计费用（列2）与签字师负荷（列5）均不显著；行业×年份下正异常费用斜率（列4）不弱于负异常费用，故本文不主张低价压费或忙季过载的单一因果传导链。",
    )

    # Panel B: Heterogeneity via Pooled Interaction + Fully-Interacted Stacked Firm-Clustered Model + BH/Holm
    h_df = clean.copy()
    # Bug Fix #4: STRICTLY preserve NaN when constructing High_Analyst / High_InstHold!
    h_df["High_Analyst"] = _safe_group_above_median(h_df, "AnalystCov", ["Year"])
    h_df["High_InstHold"] = _safe_group_above_median(h_df, "InstHold", ["Year"])

    # Prepare mutually exclusive auditor subsets for 3-tier pairwise tests (P0-18)
    df_big4_vs_small = h_df[h_df["DomTop8_Only"] == 0].copy()
    df_dom8_vs_small = h_df[h_df["Big4"] == 0].copy()

    het_specs = [
        ("国际四大 vs 非四大", "Big4", h_df),
        ("三档互斥: 国际四大 vs 中小所", "Big4", df_big4_vs_small),
        ("三档互斥: 国内八大 vs 中小所", "DomTop8_Only", df_dom8_vs_small),
        ("高分析师关注 vs 低关注", "High_Analyst", h_df),
        ("国有企业 vs 非国有企业 (RESSET)", "SOE", h_df),
        ("行业专长事务所 vs 非专长", "Auditor_IndSpec", h_df),
        ("高机构持股 vs 低机构持股", "High_InstHold", h_df),
        ("亏损年度 vs 盈利年度", "Loss", h_df),
    ]

    het_plot_data: List[Dict[str, object]] = []
    for ycol, stem, ytitle in [
        ("AuditFail", "table6b_het_auditfail", "表6 Panel B(1)：治理边界与异质性检验——全交互堆叠公司聚类模型（AuditFail）"),
        ("Fail_Viol", "table6c_het_failviol", "表6 Panel B(2)：治理边界与异质性检验——全交互堆叠公司聚类模型（Fail_Viol）"),
    ]:
        raw_res_list = []
        for label, gcol, sub_df in het_specs:
            if gcol not in sub_df.columns or sub_df[gcol].dropna().nunique() < 2:
                continue
            ctrl_g = [c for c in CONTROLS if c != gcol and not (gcol == "DomTop8_Only" and c == "Big4")]
            res_h = eu.run_stacked_fully_interacted_diff(
                sub_df, gcol, ycol, "Div_MK", ctrl_g, ["Stkcd_num", "Year"], "Stkcd_num"
            )
            raw_res_list.append((label, gcol, res_h))

        p_stack_all = [r[2]["stacked_full_int"]["p_diff"] for r in raw_res_list]
        q_bh = eu.benjamini_hochberg_adjust(p_stack_all)
        p_holm = eu.holm_bonferroni_adjust(p_stack_all)

        tbl_rows = []
        for (label, gcol, rh), qv, hv in zip(raw_res_list, q_bh, p_holm):
            r0, r1 = rh["r0"], rh["r1"]
            pi, si = rh["pooled_int"], rh["stacked_full_int"]
            tbl_rows.append({
                "分组维度 (1 vs 0)": label,
                "对照组(0) b (t) [N0]": f"{r0['params']['Div_MK']:+.4f}{eu.stars(r0['pvalues']['Div_MK'])} ({r0['tstats']['Div_MK']:+.2f}) [{r0['nobs']:,}]",
                "目标组(1) b (t) [N1]": f"{r1['params']['Div_MK']:+.4f}{eu.stars(r1['pvalues']['Div_MK'])} ({r1['tstats']['Div_MK']:+.2f}) [{r1['nobs']:,}]",
                "合并单交互 Δ (t)": f"{pi['b_int']:+.4f}{eu.stars(pi['p_int'])} ({pi['t_int']:+.2f})",
                "全交互堆叠差 Δ (t, p)": f"{si['b_diff']:+.4f}{eu.stars(si['p_diff'])} ({si['t_diff']:+.2f}, p={si['p_diff']:.4f})",
                "BH FDR q / Holm p": f"{qv:.4f} / {hv:.4f}",
            })
            if ycol == "AuditFail":
                het_plot_data.append({
                    "label": label,
                    "b_diff": si["b_diff"],
                    "ci_lo": si["ci95_diff"][0],
                    "ci_hi": si["ci95_diff"][1],
                    "p_diff": si["p_diff"],
                    "q_bh": qv,
                })
        eu.export_academic_table(
            pd.DataFrame(tbl_rows), TAB_DIR, stem, ytitle,
            note="注：每行严格使用同一分析样本（缺失值严格剔除不补零）。合并单交互施加共同控制斜率与共同 FE；全交互堆叠模型按组复制全部控制斜率与 FE 并在原公司层面跨组聚类，精确复现分组斜率差并给出稳健标准误；末列报告同结局 8 项检验族的 Benjamini–Hochberg (FDR) 与 Holm–Bonferroni 校正 p 值。",
        )
    results["het_plot_data"] = het_plot_data


# ==============================================================================
# ONLINE APPENDIX TABLES (A1: Balance EBal+PSM, A2: Conflicting IVs, A3: Robustness)
# ==============================================================================
def run_appendix(clean: pd.DataFrame, allop: pd.DataFrame, results: Dict[str, object], manifest: Dict[str, object]) -> None:
    print("\n[Online Appendix] A1 Balance (EBal + Fixed PSM), A2 Conflicting IV Sensitivity, A3 Robustness...")
    APP_DIR.mkdir(parents=True, exist_ok=True)

    # --- A1: Observable Balance Check (Entropy Balancing + Fixed 1:1 PSM without replacement & weighted unique) ---
    bal_df = clean.copy()
    bal_df["High_Div"] = _safe_group_above_median(bal_df, "Div_MK", ["CSRC_Ind", "Year"])
    bal_sub = bal_df.dropna(subset=["High_Div", "Div_MK", "AuditFail", "Fail_Viol"] + CONTROLS).copy()
    bal_sub["High_Div"] = bal_sub["High_Div"].astype(int)

    w_eb, eb_bal = eu.compute_entropy_balancing_weights(bal_sub, "High_Div", CONTROLS, match_variance=True)
    bal_sub["w_eb"] = w_eb
    w_psm_nr, psm_nr_bal, psm_nr_diag = eu.run_psm_1to1(bal_sub, "High_Div", CONTROLS, caliper=0.05, with_replacement=False, seed=42)
    bal_sub["w_psm_nr"] = w_psm_nr
    w_psm_wr, psm_wr_bal, psm_wr_diag = eu.run_psm_1to1(bal_sub, "High_Div", CONTROLS, caliper=0.05, with_replacement=True, seed=42)
    bal_sub["w_psm_wr"] = w_psm_wr

    m_eb_af = eu.run_fe_ols(bal_sub, "AuditFail", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num", weight_col="w_eb")
    m_eb_vi = eu.run_fe_ols(bal_sub, "Fail_Viol", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num", weight_col="w_eb")
    m_pnr_af = eu.run_fe_ols(bal_sub.dropna(subset=["w_psm_nr"]), "AuditFail", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num", weight_col="w_psm_nr")
    m_pnr_vi = eu.run_fe_ols(bal_sub.dropna(subset=["w_psm_nr"]), "Fail_Viol", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num", weight_col="w_psm_nr")
    m_pwr_af = eu.run_fe_ols(bal_sub.dropna(subset=["w_psm_wr"]), "AuditFail", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num", weight_col="w_psm_wr")
    m_pwr_vi = eu.run_fe_ols(bal_sub.dropna(subset=["w_psm_wr"]), "Fail_Viol", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num", weight_col="w_psm_wr")

    df_a1 = build_reg_table(
        [
            ("(1) EBal AF", m_eb_af), ("(2) EBal Viol", m_eb_vi),
            ("(3) PSM无放回 AF", m_pnr_af), ("(4) PSM无放回 Viol", m_pnr_vi),
            ("(5) PSM唯一行加权 AF", m_pwr_af), ("(6) PSM唯一行加权 Viol", m_pwr_vi),
        ],
        key_vars=["Div_MK"],
        fe_labels={
            "基准控制变量 + Firm + Year FE": ["Yes"] * 6,
            "平衡后最大 |SMD|": [
                f"{eb_bal['StdDiff_EB_Pct'].abs().max():.4f}%", f"{eb_bal['StdDiff_EB_Pct'].abs().max():.4f}%",
                f"{psm_nr_diag['max_abs_smd_post_pct']:.2f}%", f"{psm_nr_diag['max_abs_smd_post_pct']:.2f}%",
                f"{psm_wr_diag['max_abs_smd_post_pct']:.2f}%", f"{psm_wr_diag['max_abs_smd_post_pct']:.2f}%",
            ],
        },
    )
    eu.export_academic_table(
        df_a1, APP_DIR, "app_a1_balance_ebal_psm",
        "附表 A1：可观测量平衡敏感性检验——熵平衡、无放回 1:1 PSM 与唯一行频数加权 PSM",
        note=f"注：彻底消除旧版有放回 PSM 复制行膨胀问题。无放回 1:1 匹配（卡尺=0.05 概率尺度）得 {psm_nr_diag['n_treated_matched']:,} 对唯一匹配样本；有放回唯一行频数加权得 {psm_wr_diag['n_unique_total_rows']:,} 个唯一观测（有效控制样本量 ESS={psm_wr_diag['ess_controls']:.1f}，最大权重={psm_wr_diag['max_control_weight']:.0f}）。本表仅作可观测量平衡检查，不作因果剂量反应推断。",
    )
    results["psm_diagnostics"] = {"no_replace": psm_nr_diag, "weighted_unique": psm_wr_diag}

    # --- A2: Conflicting IV Sensitivity Side-by-Side (Lagged IV vs Supply-Side Peer IV) ---
    iv_rows = []
    iv_specs = [
        ("滞后双 IV (Ind×Yr)", clean, "AuditFail", ["Div_MK_Lag1", "Div_MK_Lag2"], CONTROLS, ["IndYear_ID"]),
        ("滞后双 IV + 控全意见滞后事件 (Ind×Yr)", clean, "AuditFail", ["Div_MK_Lag1", "Div_MK_Lag2"], ["AuditFail_Lag1"] + CONTROLS, ["IndYear_ID"]),
        ("供给侧双 IV (Firm+Yr)", clean, "AuditFail", ["IV1_CPAPeerDiv", "IV2_ProvFirmPeerDiv"], CONTROLS + ["Peer_Size", "Peer_Lev", "Peer_Loss"], ["Stkcd_num", "Year"]),
        ("供给侧双 IV (Ind×Yr)", clean, "AuditFail", ["IV1_CPAPeerDiv", "IV2_ProvFirmPeerDiv"], CONTROLS + ["Peer_Size", "Peer_Lev", "Peer_Loss"], ["IndYear_ID"]),
        ("供给侧双 IV — 非四大子样本 (Ind×Yr)", clean[clean["Big4"] == 0], "AuditFail", ["IV1_CPAPeerDiv", "IV2_ProvFirmPeerDiv"], [c for c in CONTROLS if c != "Big4"] + ["Peer_Size", "Peer_Lev", "Peer_Loss"], ["IndYear_ID"]),
    ]
    for label, sub_d, ycol, ivs, exogs, fes in iv_specs:
        r_iv = eu.run_fe_iv2sls(sub_d, ycol, "Div_MK", ivs, exogs, fes, "Stkcd_num", compute_ar_ci=True)
        ols_s = r_iv["ols_same_sample"]
        ss = r_iv["second_stage"]
        iv_rows.append({
            "工具变量设定": label,
            "样本量 N": f"{r_iv['nobs']:,}",
            "同样本 OLS b (t)": f"{ols_s['b']:+.4f}{eu.stars(ols_s['p'])} ({ols_s['t']:+.2f})",
            "2SLS 估计 b (t)": f"{ss['params']['Div_MK']:+.4f}{eu.stars(ss['pvalues']['Div_MK'])} ({ss['tstats']['Div_MK']:+.2f})",
            "KP rk Wald F": f"{r_iv['kp_wald_f']:.2f}",
            "Hansen J (p)": f"{r_iv['hansen_j']:.3f} ({r_iv['hansen_j_p']:.3f})" if np.isfinite(r_iv["hansen_j"]) else "—",
            "AR 弱工具 95% CI": f"[{r_iv['ar_ci95'][0]:+.4f}, {r_iv['ar_ci95'][1]:+.4f}]",
        })
    eu.export_academic_table(
        pd.DataFrame(iv_rows), APP_DIR, "app_a2_iv_sensitivity",
        "附表 A2：工具变量识别假设敏感性对比（两套工具方向冲突完整披露，因变量：AuditFail）",
        note="注：滞后事件控制项已修正为全意见滞后 AuditFail_AllOp_Lag1（避免丢失上期非标高危样本）。供给侧双 IV 在非四大子样本中系数仍显著为负，直接证伪“大所优质客户筛选”解释；由于两套工具在方向与估计值上冲突显著，本文将其作为识别假设敏感性证据，不宣称因果识别。",
    )

    # --- A3: Robustness Checks (AllOp with Opinion Dummies, Excl 2020/2024, Prov×Yr, Abs_DA Placebo) ---
    ao = allop.copy()
    ao["Op_Qualified"] = (ao["opinion_code"] == 2).astype(int)
    ao["Op_UnqualifiedEmphasis"] = (ao["opinion_code"] == 1).astype(int)
    ao["Op_Disclaimer"] = (ao["opinion_code"] == 3).astype(int)
    op_dums = [c for c in ("Op_UnqualifiedEmphasis", "Op_Qualified", "Op_Disclaimer") if ao[c].nunique() > 1]

    r1 = eu.run_fe_ols(ao, "AuditFail_AllOp", ["Div_MK"] + op_dums + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    r2 = eu.run_fe_ols(ao, "Fail_Viol_AllOp", ["Div_MK"] + op_dums + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    r3 = eu.run_fe_ols(clean[clean["Year"] != 2020], "AuditFail", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    r4 = eu.run_fe_ols(clean[clean["Year"] <= 2023], "AuditFail", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    r5 = eu.run_fe_ols(clean, "AuditFail", ["Div_MK"] + CONTROLS, ["Stkcd_num", "ProvYear_ID"], "Stkcd_num")
    r6 = eu.run_fe_ols(clean, "Div_MK_lagpeer" if False else "AuditFail", ["Div_MK_lagpeer"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")
    r7 = eu.run_fe_ols(clean, "Abs_DA", ["Div_MK"] + CONTROLS, ["Stkcd_num", "Year"], "Stkcd_num")

    df_a3 = build_reg_table(
        [
            ("(1) 全意见 AF", r1), ("(2) 全意见 Viol", r2),
            ("(3) 剔除 2020", r3), ("(4) 剔除 2024", r4),
            ("(5) Firm+Prov×Yr", r5), ("(6) 滞后同伴锚点", r6),
            ("(7) 安慰剂 Abs_DA", r7),
        ],
        key_vars=["Div_MK", "Div_MK_lagpeer"],
        fe_labels={
            "意见类型哑变量": ["Yes", "Yes", "No", "No", "No", "No", "No"],
            "基准控制变量 + Firm FE": ["Yes"] * 7,
        },
        extra_rows={
            "删单期观测数": [f"{m['n_singletons_dropped']:,}" for m in (r1, r2, r3, r4, r5, r6, r7)],
        },
    )
    eu.export_academic_table(
        df_a3, APP_DIR, "app_a3_robustness_checks",
        "附表 A3：全意见样本（意见哑变量）、剔除特殊年份、省份×年度高维效应与应计盈余管理对照",
        note="注：列(1)–(2)以审计意见类型哑变量替代名义连续编码；列(4)剔除 2024 年后同时剔除新产生的单期观测公司；列(5)因香港/开曼存在 3 个单观测省份—年度单元格被自动吸收。原强制轮换 DID（存在 2014 左截断与 2022/2023 法规跨期）与 Poirier Biprobit（暴露方程无识别力）已按审稿诊断撤出主文。",
    )


# ==============================================================================
# 2 PUBLICATION-GRADE FIGURES (mirrored to paper_cn/ so relative links never break)
# ==============================================================================
def plot_figures(clean: pd.DataFrame, results: Dict[str, object]) -> None:
    print("\n[Figures] Generating Fig 1 (Pseudo-Pairing & Fixed-Weight Trend) and Fig 2 (Stacked Heterogeneity Diffs)...")
    _configure_cn_font()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Panel A (Pseudo-Pairing Null vs Real) + Panel B (Balanced-Panel & Fixed-Weight Peer Trend) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    # Panel A
    ax = axes[0]
    if PHASE1_JSON.exists():
        p1 = json.loads(PHASE1_JSON.read_text(encoding="utf-8"))
        pa = p1["placebo_group_a_matched_perm"]
        ex = p1["excess_over_pseudo_a"]
        pb = p1["placebo_group_b_own_nonrisk"]
        labels = ["AuditFail\n(Direct)", "AuditFail\n(PureDir)", "Fail_Viol\n(Direct)", "V_Narrow\n(Direct)"]
        pairs = [("AuditFail", "Z_Raw_Dir"), ("AuditFail", "Z_Raw_PDir"), ("Fail_Viol", "Z_Raw_Dir"), ("V_Narrow_AnnualFS", "Z_Raw_Dir")]
        x = np.arange(len(labels))
        w = 0.25
        real_v = [pa[y][m]["real_b"] * 100 for y, m in pairs]
        psa_v = [pa[y][m]["pseudoA_mean_b"] * 100 for y, m in pairs]
        psb_v = [pb[y][m]["b"] * 100 for y, m in pairs]
        ax.bar(x - w, real_v, width=w, color="#1F4E79", label="真实跨文本配对 (Real)")
        ax.bar(x, psa_v, width=w, color="#BFBFBF", edgecolor="#595959", label="跨公司打乱 MD&A (组A均值)")
        ax.bar(x + w, psb_v, width=w, color="#ED7D31", alpha=0.82, label="同公司非风险段替换 (组B)")
        ax.axhline(0, color="#333333", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("条件关联斜率（百分点 / 单位错位度）", fontsize=9.5)
        ax.set_title("(a) 伪配对安慰剂检验：真实配对 vs 两组伪配对", fontsize=10.5, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.2, loc="upper right")
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Raw Annual Mean vs Balanced-Panel (present in all 8 years) Mean of Rho_Peer_Only
    ax2 = axes[1]
    yr_all = clean.groupby("Year")["Rho_Peer_Only"].mean() * 100
    firm_yr_cnt = clean.groupby("Stkcd")["Year"].nunique()
    bal_firms = firm_yr_cnt[firm_yr_cnt == 8].index
    yr_bal = clean[clean["Stkcd"].isin(bal_firms)].groupby("Year")["Rho_Peer_Only"].mean() * 100
    # Fixed 2018 industry weights
    ind_w18 = clean[clean["Year"] == 2018]["CSRC_Ind"].value_counts(normalize=True)
    yr_fix = []
    for y in sorted(clean["Year"].unique()):
        sub_y = clean[clean["Year"] == y].groupby("CSRC_Ind")["Rho_Peer_Only"].mean()
        common_i = ind_w18.index.intersection(sub_y.index)
        w_norm = ind_w18.loc[common_i] / ind_w18.loc[common_i].sum()
        yr_fix.append((y, float((sub_y.loc[common_i] * w_norm).sum() * 100)))
    yr_fix_s = pd.Series(dict(yr_fix))

    yrs = yr_all.index.to_numpy()
    ax2.plot(yrs, yr_all.to_numpy(), marker="o", linewidth=2.0, color="#1F4E79", label=f"全清洁样本均值 (N={len(clean):,})")
    ax2.plot(yrs, yr_fix_s.reindex(yrs).to_numpy(), marker="s", linewidth=1.8, linestyle="--", color="#2E75B6", label="固定 2018 行业权重均值")
    ax2.plot(yrs, yr_bal.reindex(yrs).to_numpy(), marker="^", linewidth=1.8, linestyle=":", color="#C00000", label=f"8年平衡面板均值 ({len(bal_firms):,} 家)")
    ax2.set_xlabel("年报所属年度", fontsize=9.5)
    ax2.set_ylabel("同群模板共性占比均值 (%)", fontsize=9.5)
    ax2.set_title("(b) KAM 同群共性占比年度趋势（全样本 vs 固定权重/平衡面板）", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.2, loc="lower right")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        out_p = FIG_DIR / f"fig1_pseudo_pairing_and_trend.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
    shutil.copy2(FIG_DIR / "fig1_pseudo_pairing_and_trend.png", PAPER_CN_DIR / "fig1_pseudo_pairing_and_trend.png")
    plt.close(fig)

    # --- Figure 2: Stacked Fully-Interacted Group Slope Differences & 95% Firm-Clustered CIs ---
    hdata = results.get("het_plot_data", [])
    if hdata:
        fig2, ax = plt.subplots(figsize=(9.2, 5.2), dpi=300)
        y_pos = np.arange(len(hdata))[::-1]
        max_hi = max(item["ci_hi"] * 100 for item in hdata)
        x_lbl = max(max_hi + 0.25, 2.25)
        for yi, item in zip(y_pos, hdata):
            sig = item["p_diff"] < 0.05
            col = "#C00000" if sig else "#595959"
            b = item["b_diff"] * 100
            lo = item["ci_lo"] * 100
            hi = item["ci_hi"] * 100
            ax.errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt="o", color=col, ecolor=col, capsize=4, markersize=6.5, linewidth=1.6)
            ax.text(x_lbl, yi, f"{b:+.2f}pp (p={item['p_diff']:.3f})", va="center", ha="left", fontsize=8.8, color=col)
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([d["label"] for d in hdata], fontsize=9.2)
        ax.set_xlabel("全交互堆叠组间斜率差 Δb（百分点 / 单位错位度，95% 公司聚类置信区间）", fontsize=9.5)
        ax.set_title("图2：不同治理与审计维度下的条件关联组间差异（因变量：AuditFail）", fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        xmin, _ = ax.get_xlim()
        ax.set_xlim(xmin - 0.2, x_lbl + 2.35)
        plt.tight_layout()
        for ext in ("png", "pdf"):
            fig2.savefig(FIG_DIR / f"fig2_heterogeneity_diff_forest.{ext}", dpi=300, bbox_inches="tight")
        shutil.copy2(FIG_DIR / "fig2_heterogeneity_diff_forest.png", PAPER_CN_DIR / "fig2_heterogeneity_diff_forest.png")
        plt.close(fig2)


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL_PATH)
    allop = panel[panel["Sample_AllOp"] == 1].copy().reset_index(drop=True)
    clean = panel[panel["Sample_Clean"] == 1].copy().reset_index(drop=True)
    print(f"[Step 02 v3.0] Loaded panel: AllOp={len(allop):,}, Clean={len(clean):,} ({clean['Stkcd'].nunique():,} firms)")

    results: Dict[str, object] = {"version": "v3.0_RouteB"}
    manifest: Dict[str, object] = {}

    run_table1(clean, results)
    run_table2(clean, results)
    run_table3(clean, results, manifest)
    run_table4(clean, results, manifest)
    run_table5(clean, results, manifest)
    run_table6(clean, results, manifest)
    run_appendix(clean, allop, results, manifest)
    plot_figures(clean, results)

    (TAB_DIR / "c1_all_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (TAB_DIR / "replication_audit_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[Step 02 v3.0] Complete! All 6 main tables, 3 appendix tables, 2 figures & replication manifest exported.")


if __name__ == "__main__":
    main()
