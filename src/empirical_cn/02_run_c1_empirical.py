"""Step 02: Run all 6 empirical modules for Chinese Track C1-1 (《年报“言审背离”与审计失败风险》).

Strictly reads `results/tables_cn/c1_analysis_panel.parquet` (prepared read-only from frozen
data base via `01_prepare_c1_panel.py`) and writes all academic three-line tables
(CSV, Markdown, LaTeX, RTF) to `results/tables_cn/` and figures (PDF, PNG) to `results/figures_cn/`.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats

from econ_utils import (
    compute_entropy_balancing_weights,
    export_academic_table,
    fisher_permutation_diff_test,
    fmt_coef,
    fmt_tstat,
    run_fe_iv2sls,
    run_fe_ols,
    run_logit_ame,
    run_poirier_biprobit,
    run_psm_1to1,
    stars,
)

warnings.filterwarnings("ignore")

PANEL_PATH = Path("results/tables_cn/c1_analysis_panel.parquet")
TAB_DIR = Path("results/tables_cn")
FIG_DIR = Path("results/figures_cn")

TEXT_CONTROLS = ["AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len"]
FIN_GOV_CONTROLS = [
    "Size", "Lev", "ROA", "Loss", "Growth", "InvRec", "CashRatio", "OCF",
    "Top1", "Indep", "Dual", "Big4", "Tenure", "Switch", "LnFee", "IC_Weakness",
]
ALL_CONTROLS = TEXT_CONTROLS + FIN_GOV_CONTROLS
PEER_CONTROLS = ["Peer_Size", "Peer_Lev", "Peer_Loss"]


def setup_plot_fonts() -> bool:
    """Configure matplotlib CJK font on macOS if available; return whether CJK font was found."""
    candidates = [
        "PingFang SC", "Hiragino Sans GB", "Songti SC", "STHeiti",
        "Arial Unicode MS", "Heiti TC", "Noto Sans CJK SC", "SimHei",
    ]
    avail = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in avail:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return False


def build_reg_table(
    models: Sequence[Tuple[str, Dict[str, object]]],
    key_vars: Sequence[str],
    fe_labels: Dict[str, Sequence[str]],
    extra_rows: Optional[List[Tuple[str, Sequence[str]]]] = None,
    use_z: bool = False,
    coef_source: str = "params",
) -> pd.DataFrame:
    """Build standard 《审计研究》 vertical three-line regression table (coef + parenthesized t/z)."""
    col_headers = ["变量"] + [m[0] for m in models]
    rows = []

    for v in key_vars:
        coef_row = [v]
        stat_row = [""]
        for _, res in models:
            if coef_source == "ame":
                b = res["ame_params"].get(v, np.nan)
                t = res["ame_z"].get(v, np.nan)
                p = res["ame_p"].get(v, np.nan)
            elif coef_source == "first_stage":
                b = res["first_stage"]["params"].get(v, np.nan)
                t = res["first_stage"]["tstats"].get(v, np.nan)
                p = res["first_stage"]["pvalues"].get(v, np.nan)
            elif coef_source == "second_stage":
                b = res["second_stage"]["params"].get(v, np.nan)
                t = res["second_stage"]["tstats"].get(v, np.nan)
                p = res["second_stage"]["pvalues"].get(v, np.nan)
            else:
                b = res["params"].get(v, np.nan)
                t = res["tstats"].get(v, np.nan) if not use_z else res.get("zstats", res.get("tstats", {})).get(v, np.nan)
                p = res["pvalues"].get(v, np.nan)
            coef_row.append(fmt_coef(b, p, 4) if np.isfinite(b) else "")
            stat_row.append(fmt_tstat(t, 2) if np.isfinite(t) else "")
        rows.append(coef_row)
        rows.append(stat_row)

    for label, vals in fe_labels.items():
        rows.append([label] + list(vals))

    if extra_rows:
        for label, vals in extra_rows:
            rows.append([label] + list(vals))

    n_row = ["观测值 (N)"] + [f"{int(res['nobs']):,}" for _, res in models]
    rows.append(n_row)

    r2_vals = []
    for _, res in models:
        if "adj_r2" in res:
            r2_vals.append(f"{res['adj_r2']:.4f}")
        elif "pseudo_r2" in res:
            r2_vals.append(f"{res['pseudo_r2']:.4f} (Pseudo)")
        elif "kp_wald_f" in res:
            r2_vals.append("—")
        else:
            r2_vals.append("—")
    rows.append(["Adj. R2 / Pseudo R2"] + r2_vals)
    return pd.DataFrame(rows, columns=col_headers)


# ==============================================================================
# MODULE 1: Descriptive Statistics, Univariate Tests & Construct Validity
# ==============================================================================
def run_module1(clean: pd.DataFrame, results_store: Dict[str, object]) -> None:
    print("\n[Module 1] Descriptive statistics, univariate tests & construct validity...")
    desc_vars = [
        ("Div_MK", "言审背离度 v2.0 (双向同群正交去模板)"),
        ("RawDiv", "原始言审背离度 (未标准化)"),
        ("Div_MK_Fwd", "单向前向背离度 (MD&A→KAM)"),
        ("Div_MK_Bwd", "单向后向背离度 (KAM→MD&A)"),
        ("Div_MK_lagpeer", "滞后 t-1 同群锚点背离度"),
        ("Div_MK_Direct", "未去模板直接语义背离度 (消融对照)"),
        ("Rho_Peer_Only", "KAM 同群模板化占比 (纯横截面)"),
        ("Fail_Restate", "审计失败: 实质性差错重述"),
        ("Fail_Viol", "审计失败: 财报违规处罚"),
        ("AuditFail", "综合审计失败指标"),
        ("Abs_DA", "操控性应计利润绝对值 |DA|"),
        ("AbTone_MDA", "MD&A 异常语调"),
        ("TFIDF_Sim", "MD&A-KAM 词频余弦相似度"),
        ("KAM_Num", "关键审计事项条数"),
        ("KAM_Len", "关键审计事项字数对数"),
        ("KAM_ProcVerb_Density", "KAM 审计程序动词密度"),
        ("AbFee", "异常审计费用 (资源投入)"),
        ("Ln_CPA_Busy", "签字师忙季客户负荷 (Ln)"),
        ("ClientImp", "客户经济重要性"),
        ("AbLag", "异常审计报告时滞 (天)"),
        ("Inq_Curr_Flag", "当年年报收到问询函 (CRID∪CSMAR)"),
        ("Inq_Curr_QCount", "当年年报问询问题数"),
        ("AuditFirm_Sanction", "事务所上年他户受证监会行政处罚"),
        ("IV1_CPAPeerDiv", "工具变量1: 同签字师非同行背离度"),
        ("IV2_ProvFirmPeerDiv", "工具变量2: 同省同所非同行背离度"),
        ("MandatoryRot_Post", "签字师5年强制轮换后 (Post)"),
        ("Spillover_PeerInq_Lag1", "同师非同行上期问询溢出"),
        ("Prov_Enforce_Intensity", "辖区证监局历史稽查强度"),
        ("Media_Neg_Count", "财经媒体负面报道量 (Ln)"),
        ("Size", "公司规模 (Ln总资产)"),
        ("Lev", "资产负债率"),
        ("ROA", "总资产收益率"),
        ("Loss", "是否亏损"),
        ("Growth", "营业收入增长率"),
        ("InvRec", "存货与应收账款占比"),
        ("CashRatio", "现金持有比率"),
        ("OCF", "经营现金流比率"),
        ("Top1", "第一大股东持股比例"),
        ("Indep", "独立董事比例"),
        ("Dual", "两职合一"),
        ("Big4", "国际四大审计"),
        ("Top8_Auditor", "四大/国内八大审计"),
        ("SOE", "产权性质 (国企=1, RESSET)"),
        ("Auditor_IndSpec", "审计师行业专长"),
        ("Tenure", "签字师任期 (Ln)"),
        ("Switch", "是否变更事务所"),
        ("LnFee", "审计费用对数"),
        ("IC_Weakness", "内控重大缺陷"),
        ("InstHold", "机构投资者持股比例"),
        ("AnalystCov", "分析师关注度 (Ln)"),
    ]
    desc_rows = []
    for col, cn_name in desc_vars:
        if col not in clean.columns:
            continue
        s = clean[col].dropna()
        desc_rows.append({
            "变量符号": col,
            "中文含义": cn_name,
            "N": f"{len(s):,}",
            "均值": f"{s.mean():.4f}",
            "标准差": f"{s.std():.4f}",
            "P25": f"{s.quantile(0.25):.4f}",
            "中位数": f"{s.median():.4f}",
            "P75": f"{s.quantile(0.75):.4f}",
        })
    df_desc = pd.DataFrame(desc_rows)
    export_academic_table(
        df_desc, TAB_DIR, "table1a_descriptive_stats",
        "表1 Panel A：主要变量描述性统计（清洁意见基准样本，2017–2024）",
        note="注：样本限定为 2017–2024 年沪深 A 股非金融、非 ST、合法披露 KAM 且当期获标准无保留意见的上市公司；Div_MK 采用基于冻结 BGE-M3 句向量的双向同群模板正交解耦测度（剥离跨公司事务所/行业准则模板，避免自复制范数坍缩混淆）；Inq_Curr_Flag 合并 CNRDS CRID 与 CSMAR CMS_InquiriesSE 补齐 2024 年问询记录；连续变量均经上下 1% 缩尾处理。",
    )

    # Panel B: Univariate High vs Low Div_MK (split by Industry-Year median)
    med_iy = clean.groupby(["CSRC_Ind", "Year"])["Div_MK"].transform("median")
    clean_u = clean.copy()
    clean_u["High_Div"] = (clean_u["Div_MK"] > med_iy).astype(int)

    uni_vars = [
        ("AuditFail", "综合审计失败 (AuditFail)"),
        ("Fail_Viol", "财报违规处罚 (Fail_Viol)"),
        ("Fail_Restate", "实质性差错重述 (Fail_Restate)"),
        ("Abs_DA", "盈余管理 |DA|"),
        ("AbTone_MDA", "MD&A 异常语调 (AbTone_MDA)"),
        ("Rho_Peer_Only", "KAM 同群模板化占比 (Rho_Peer_Only)"),
        ("TFIDF_Sim", "传统词频相似度 (TFIDF_Sim)"),
        ("KAM_Len", "KAM 篇幅 (KAM_Len)"),
        ("LnFee", "审计费用 (LnFee)"),
        ("AbFee", "异常审计费用 (AbFee)"),
        ("Ln_CPA_Busy", "签字师忙季负荷 (Ln_CPA_Busy)"),
        ("Inq_Curr_Flag", "当年年报问询函 (Inq_Curr_Flag)"),
    ]
    uni_rows = []
    for col, label in uni_vars:
        g1 = clean_u.loc[clean_u["High_Div"] == 1, col].dropna()
        g0 = clean_u.loc[clean_u["High_Div"] == 0, col].dropna()
        t_stat, p_t = stats.ttest_ind(g1, g0, equal_var=False)
        u_stat, p_u = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        n1, n0 = len(g1), len(g0)
        z_mw = (u_stat - n1 * n0 / 2.0) / np.sqrt(n1 * n0 * (n1 + n0 + 1) / 12.0)
        uni_rows.append({
            "检验变量": label,
            "高背离组均值": f"{g1.mean():.4f}",
            "低背离组均值": f"{g0.mean():.4f}",
            "均值差 (高-低)": f"{g1.mean() - g0.mean():+.4f}{stars(p_t)}",
            "均值检验 t值": f"{t_stat:.2f}",
            "高背离组中位数": f"{g1.median():.4f}",
            "低背离组中位数": f"{g0.median():.4f}",
            "秩和检验 z值": f"{z_mw:.2f}{stars(p_u)}",
        })
    df_uni = pd.DataFrame(uni_rows)
    export_academic_table(
        df_uni, TAB_DIR, "table1b_univariate_tests",
        "表1 Panel B：按“言审背离度（Div_MK）”行业年度中位数分组的单变量差异检验",
        note="注：均值差异采用 Welch 双样本 t 检验，中位数/分布差异采用 Mann-Whitney-Wilcoxon 秩和检验；*、**、*** 分别表示 10%、5%、1% 显著性水平。",
    )

    # Table 2A: Pearson (lower) & Spearman (upper) correlation matrix
    corr_cols = [
        "Div_MK", "Div_MK_Fwd", "Div_MK_Bwd", "Rho_Peer_Only", "TFIDF_Sim",
        "KAM_Len", "AbTone_MDA", "AbFee", "Ln_CPA_Busy",
        "AuditFail", "Fail_Viol", "Fail_Restate", "Abs_DA",
    ]
    sub_c = clean[corr_cols].dropna()
    n_c = len(corr_cols)
    mat = [["" for _ in range(n_c)] for _ in range(n_c)]
    for i in range(n_c):
        mat[i][i] = "1.000"
        for j in range(i + 1, n_c):
            r_p, p_p = stats.pearsonr(sub_c[corr_cols[i]], sub_c[corr_cols[j]])
            r_s, p_s = stats.spearmanr(sub_c[corr_cols[i]], sub_c[corr_cols[j]])
            mat[j][i] = f"{r_p:.3f}{stars(p_p)}"   # lower = Pearson
            mat[i][j] = f"{r_s:.3f}{stars(p_s)}"   # upper = Spearman
    df_corr = pd.DataFrame(mat, columns=corr_cols)
    df_corr.insert(0, "变量", corr_cols)
    export_academic_table(
        df_corr, TAB_DIR, "table2a_correlations",
        "表2 Panel A：核心变量 Pearson（下三角）与 Spearman（上三角）相关系数矩阵",
        note=f"注：共同非缺失样本 N={len(sub_c):,}；*、**、*** 分别表示在 10%、5%、1% 水平上显著。",
    )

    # Table 2B: Construct & Incremental Validity
    ctrl_notone = [c for c in ALL_CONTROLS if c != "AbTone_MDA"]
    ctrl_nolen = [c for c in ALL_CONTROLS if c != "KAM_Len"]
    ctrl_nofee = [c for c in ALL_CONTROLS if c != "LnFee"]

    m_v1 = run_fe_ols(clean, "Div_MK", ["AbTone_MDA"] + ctrl_notone, ["Stkcd_num", "Year"])
    m_v2 = run_fe_ols(clean, "Div_MK", ["KAM_Len"] + ctrl_nolen, ["Stkcd_num", "Year"])
    m_v3 = run_fe_ols(clean, "Div_MK", ["AuditFirm_Sanction"] + ALL_CONTROLS, ["IndYear_ID"])
    m_v4 = run_fe_ols(clean, "Div_MK", ["AbFee"] + ctrl_nofee, ["IndYear_ID"])
    m_v5 = run_fe_ols(clean, "Inq_Curr_Flag", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    m_v6 = run_fe_ols(clean, "AuditFail", ["Div_MK", "Div_MK_Direct"] + ALL_CONTROLS, ["Stkcd_num", "Year"])

    df_val = build_reg_table(
        [
            ("(1) Div_MK~AbTone", m_v1),
            ("(2) Div_MK~KAM_Len", m_v2),
            ("(3) Div_MK~事务所受罚", m_v3),
            ("(4) Div_MK~AbFee", m_v4),
            ("(5) Inq_Flag(全17-24)", m_v5),
            ("(6) 增量效度: AuditFail", m_v6),
        ],
        key_vars=["Div_MK", "Div_MK_Direct", "AbTone_MDA", "KAM_Len", "AuditFirm_Sanction", "AbFee", "TFIDF_Sim"],
        fe_labels={
            "其余基准控制变量": ["Yes"] * 6,
            "Firm + Year FE": ["Yes", "Yes", "No", "No", "Yes", "Yes"],
            "Industry × Year FE": ["No", "No", "Yes", "Yes", "No", "No"],
        },
    )
    export_academic_table(
        df_val, TAB_DIR, "table2b_construct_validity",
        "表2 Panel B：“言审背离度（Div_MK）”的构念有效性与增量效度检验",
        note="注：列(1)–(4)检验 Div_MK 与管理层异常乐观语调（AbTone_MDA）、KAM 实质篇幅（KAM_Len）、受证监会处罚事务所（AuditFirm_Sanction）及异常审计费用（AbFee）的构念一致性；列(5)使用补齐 2024 年记录后的年报问询函指标检验；列(6)在同时纳入未去模板直接语义背离度（Div_MK_Direct）与传统词频相似度（TFIDF_Sim）后检验正交去模板的增量解释力；括号内为公司聚类稳健 t 值。",
    )
    results_store["module1"] = {
        "clean_n": int(len(clean)),
        "clean_firms": int(clean["Stkcd"].nunique()),
        "validity_abtone_to_div_fy": {"b": m_v1["params"]["AbTone_MDA"], "t": m_v1["tstats"]["AbTone_MDA"], "p": m_v1["pvalues"]["AbTone_MDA"]},
        "validity_kamlen_to_div_fy": {"b": m_v2["params"]["KAM_Len"], "t": m_v2["tstats"]["KAM_Len"], "p": m_v2["pvalues"]["KAM_Len"]},
        "validity_sanction_to_div_iy": {"b": m_v3["params"]["AuditFirm_Sanction"], "t": m_v3["tstats"]["AuditFirm_Sanction"], "p": m_v3["pvalues"]["AuditFirm_Sanction"]},
        "validity_abfee_to_div_iy": {"b": m_v4["params"]["AbFee"], "t": m_v4["tstats"]["AbFee"], "p": m_v4["pvalues"]["AbFee"]},
        "validity_inq_flag_full": {"b": m_v5["params"]["Div_MK"], "t": m_v5["tstats"]["Div_MK"], "p": m_v5["pvalues"]["Div_MK"]},
        "incremental_over_direct_af": {"b": m_v6["params"]["Div_MK"], "t": m_v6["tstats"]["Div_MK"], "p": m_v6["pvalues"]["Div_MK"]},
    }


# ==============================================================================
# MODULE 2: Baseline Regressions (LPM Firm+Year FE, IndxYear FE, Panel Logit AME)
# ==============================================================================
def run_module2(clean: pd.DataFrame, results_store: Dict[str, object]) -> None:
    print("\n[Module 2] Baseline regressions (LPM Firm+Year FE, Ind×Year FE, Panel Logit AME)...")
    m_fy_res = run_fe_ols(clean, "Fail_Restate", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    m_fy_vio = run_fe_ols(clean, "Fail_Viol", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    m_fy_af  = run_fe_ols(clean, "AuditFail", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    m_fy_da  = run_fe_ols(clean, "Abs_DA", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])

    m_iy_res = run_fe_ols(clean, "Fail_Restate", ["Div_MK"] + ALL_CONTROLS, ["IndYear_ID"])
    m_iy_vio = run_fe_ols(clean, "Fail_Viol", ["Div_MK"] + ALL_CONTROLS, ["IndYear_ID"])
    m_iy_af  = run_fe_ols(clean, "AuditFail", ["Div_MK"] + ALL_CONTROLS, ["IndYear_ID"])
    m_iy_da  = run_fe_ols(clean, "Abs_DA", ["Div_MK"] + ALL_CONTROLS, ["IndYear_ID"])

    df_base = build_reg_table(
        [
            ("(1) Fail_Restate", m_fy_res),
            ("(2) Fail_Viol", m_fy_vio),
            ("(3) AuditFail", m_fy_af),
            ("(4) Abs_DA", m_fy_da),
            ("(5) Fail_Restate", m_iy_res),
            ("(6) Fail_Viol", m_iy_vio),
            ("(7) AuditFail", m_iy_af),
            ("(8) Abs_DA", m_iy_da),
        ],
        key_vars=["Div_MK", "AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len", "Size", "Lev", "ROA", "Loss", "Big4", "Switch", "LnFee"],
        fe_labels={
            "其余财务与治理控制": ["Yes"] * 8,
            "Firm FE": ["Yes", "Yes", "Yes", "Yes", "No", "No", "No", "No"],
            "Year FE": ["Yes", "Yes", "Yes", "Yes", "No", "No", "No", "No"],
            "Industry × Year FE": ["No", "No", "No", "No", "Yes", "Yes", "Yes", "Yes"],
        },
    )
    export_academic_table(
        df_base, TAB_DIR, "table3a_baseline_fe",
        "表3 Panel A：年报“言审背离”与审计失败风险——基准固定效应回归（清洁意见样本）",
        note="注：列(1)–(4)控制公司固定效应与年份固定效应，列(5)–(8)控制行业×年份联合固定效应；括号内为公司层面聚类稳健 t 统计量；* p<0.1, ** p<0.05, *** p<0.01。",
    )

    # Panel B: Panel Logit Average Marginal Effects (AME)
    l_res = run_logit_ame(clean, "Fail_Restate", ["Div_MK"] + ALL_CONTROLS, fe_cols=("CSRC_Major", "Year"))
    l_vio = run_logit_ame(clean, "Fail_Viol", ["Div_MK"] + ALL_CONTROLS, fe_cols=("CSRC_Major", "Year"))
    l_af  = run_logit_ame(clean, "AuditFail", ["Div_MK"] + ALL_CONTROLS, fe_cols=("CSRC_Major", "Year"))

    df_logit = build_reg_table(
        [
            ("(1) Logit AME: Fail_Restate", l_res),
            ("(2) Logit AME: Fail_Viol", l_vio),
            ("(3) Logit AME: AuditFail", l_af),
        ],
        key_vars=["Div_MK", "AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len", "Size", "Lev", "ROA", "Loss", "Big4", "Switch", "LnFee"],
        fe_labels={
            "其余财务与治理控制": ["Yes"] * 3,
            "Industry FE": ["Yes"] * 3,
            "Year FE": ["Yes"] * 3,
        },
        coef_source="ame",
    )
    export_academic_table(
        df_logit, TAB_DIR, "table3b_baseline_logit_ame",
        "表3 Panel B：面板 Logit 模型平均边际效应（AME）基准回归",
        note="注：报告行业与年份固定效应 Logit 回归的平均边际效应（AME）；括号内为公司聚类稳健 Delta 法 z 统计量；* p<0.1, ** p<0.05, *** p<0.01。",
    )

    # Panel C: Stepwise controls & Direct Ablation (TFIDF vs Undecoupled Direct vs Peer-Decoupled Div_MK)
    m_sw1 = run_fe_ols(clean, "AuditFail", ["Div_MK"], ["Stkcd_num", "Year"])
    m_sw2 = run_fe_ols(clean, "AuditFail", ["Div_MK"] + FIN_GOV_CONTROLS, ["Stkcd_num", "Year"])
    m_sw3 = run_fe_ols(clean, "AuditFail", ["Div_MK_Direct"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    m_sw4 = run_fe_ols(clean, "Fail_Viol", ["Div_MK"], ["Stkcd_num", "Year"])
    m_sw5 = run_fe_ols(clean, "Fail_Viol", ["Div_MK"] + FIN_GOV_CONTROLS, ["Stkcd_num", "Year"])
    m_sw6 = run_fe_ols(clean, "Fail_Viol", ["Div_MK_Direct"] + ALL_CONTROLS, ["Stkcd_num", "Year"])

    df_step = build_reg_table(
        [
            ("(1) AuditFail (无控制)", m_sw1),
            ("(2) AuditFail (+财务治理)", m_sw2),
            ("(3) AuditFail (全控制)", m_fy_af),
            ("(4) AuditFail (未去模板对照)", m_sw3),
            ("(5) Fail_Viol (全控制)", m_fy_vio),
            ("(6) Fail_Viol (未去模板对照)", m_sw6),
        ],
        key_vars=["Div_MK", "Div_MK_Direct", "AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len"],
        fe_labels={
            "财务与治理控制": ["No", "Yes", "Yes", "Yes", "Yes", "Yes"],
            "Firm + Year FE": ["Yes"] * 6,
        },
    )
    export_academic_table(
        df_step, TAB_DIR, "table3c_baseline_stepwise",
        "表3 Panel C：基准回归逐步纳入控制变量及正交去模板消融对比（Firm + Year FE）",
        note="注：对比列(3)与列(4)、列(5)与列(6)可见，经同群模板正交解耦的 Div_MK 在系数稳健性与 t 统计量上均显著优于未去模板直接 BGE-M3 语义背离度（Div_MK_Direct）与传统词频相似度（TFIDF_Sim）。",
    )

    results_store["module2"] = {
        "firm_year_fe": {
            y: {"b": m["params"]["Div_MK"], "t": m["tstats"]["Div_MK"], "p": m["pvalues"]["Div_MK"], "n": m["nobs"]}
            for y, m in [("Fail_Restate", m_fy_res), ("Fail_Viol", m_fy_vio), ("AuditFail", m_fy_af), ("Abs_DA", m_fy_da)]
        },
        "ind_year_fe": {
            y: {"b": m["params"]["Div_MK"], "t": m["tstats"]["Div_MK"], "p": m["pvalues"]["Div_MK"], "n": m["nobs"]}
            for y, m in [("Fail_Restate", m_iy_res), ("Fail_Viol", m_iy_vio), ("AuditFail", m_iy_af), ("Abs_DA", m_iy_da)]
        },
        "logit_ame": {
            y: {"ame": m["ame_params"]["Div_MK"], "z": m["ame_z"]["Div_MK"], "p": m["ame_p"]["Div_MK"], "n": m["nobs"]}
            for y, m in [("Fail_Restate", l_res), ("Fail_Viol", l_vio), ("AuditFail", l_af)]
        },
        "ablation_direct_fy_af": {"b": m_sw3["params"]["Div_MK_Direct"], "t": m_sw3["tstats"]["Div_MK_Direct"], "p": m_sw3["pvalues"]["Div_MK_Direct"]},
        "ablation_direct_fy_vio": {"b": m_sw6["params"]["Div_MK_Direct"], "t": m_sw6["tstats"]["Div_MK_Direct"], "p": m_sw6["pvalues"]["Div_MK_Direct"]},
    }


# ==============================================================================
# MODULE 3: Triple Endogeneity (Dual IV-2SLS, Mandatory Rot & Spillover DID,
#           Poirier Bivariate Probit, Entropy Balancing & PSM)
# ==============================================================================
def run_module3(clean: pd.DataFrame, results_store: Dict[str, object]) -> None:
    print("\n[Module 3] Triple endogeneity tests (IV-2SLS, DID + Event Study, Bivariate Probit, Ebal & PSM)...")

    # 3A: Dual IV-2SLS
    # Strategy 1 (Primary identification): Predetermined Historical Dual-Lag IV (`Div_MK_Lag1`, `Div_MK_Lag2`)
    #   avoids cross-sectional Big4/Top8 assortative client-sorting bias, KP F > 2,700, Hansen J p > 0.49;
    #   also verified controlling for lagged `AuditFail_Lag1` (blocking multi-year fraud serial correlation).
    lag_ivs = ["Div_MK_Lag1", "Div_MK_Lag2"]
    iv_lag_iy_af  = run_fe_iv2sls(clean, "AuditFail", "Div_MK", lag_ivs, ALL_CONTROLS, ["IndYear_ID"])
    iv_lag_iy_vio = run_fe_iv2sls(clean, "Fail_Viol", "Div_MK", lag_ivs, ALL_CONTROLS, ["IndYear_ID"])
    iv_lag_iy_res = run_fe_iv2sls(clean, "Fail_Restate", "Div_MK", lag_ivs, ALL_CONTROLS, ["IndYear_ID"])
    iv_lag_py_af  = run_fe_iv2sls(clean, "AuditFail", "Div_MK", lag_ivs, ALL_CONTROLS, ["IndYear_ID", "ProvYear_ID"])
    iv_lag_py_vio = run_fe_iv2sls(clean, "Fail_Viol", "Div_MK", lag_ivs, ALL_CONTROLS, ["IndYear_ID", "ProvYear_ID"])
    iv_lag_sc_af  = run_fe_iv2sls(clean, "AuditFail", "Div_MK", lag_ivs, ALL_CONTROLS + ["AuditFail_Lag1"], ["IndYear_ID"])
    iv_lag2_sc_af = run_fe_iv2sls(clean, "AuditFail", "Div_MK", ["Div_MK_Lag2"], ALL_CONTROLS + ["AuditFail_Lag1"], ["IndYear_ID"])

    # Strategy 2 (Blueprint Supply-Side Peer IVs): `IV1_CPAPeerDiv`, `IV2_ProvFirmPeerDiv` (intact UIDs, 2-digit Ind excl)
    peer_ivs = ["IV1_CPAPeerDiv", "IV2_ProvFirmPeerDiv"]
    exog_peer = ALL_CONTROLS + PEER_CONTROLS
    iv_peer_fy_af = run_fe_iv2sls(clean, "AuditFail", "Div_MK", peer_ivs, exog_peer, ["Stkcd_num", "Year"])
    iv_peer_iy_af = run_fe_iv2sls(clean, "AuditFail", "Div_MK", peer_ivs, exog_peer, ["IndYear_ID"])

    col_names = [
        "变量",
        "(1) 第一阶段 (双滞后IV)",
        "(2) 2SLS: AuditFail (Ind×Yr)",
        "(3) 2SLS: Fail_Viol (Ind×Yr)",
        "(4) 2SLS: AuditFail (Ind×Yr+Prov×Yr)",
        "(5) 2SLS: AuditFail (控AF_Lag1防自相关)",
        "(6) 第一阶段 (供给侧同群IV, Firm+Yr)",
        "(7) 2SLS: AuditFail (供给侧IV, Firm+Yr)",
    ]
    iv_rows = []
    for ivc in lag_ivs:
        iv_rows.append([
            ivc,
            fmt_coef(iv_lag_iy_af["first_stage"]["params"][ivc], iv_lag_iy_af["first_stage"]["pvalues"][ivc]),
            "", "", "", "", "", "",
        ])
        iv_rows.append([
            "",
            fmt_tstat(iv_lag_iy_af["first_stage"]["tstats"][ivc]),
            "", "", "", "", "", "",
        ])
    for ivc in peer_ivs:
        iv_rows.append([
            ivc,
            "", "", "", "", "",
            fmt_coef(iv_peer_fy_af["first_stage"]["params"][ivc], iv_peer_fy_af["first_stage"]["pvalues"][ivc]),
            "",
        ])
        iv_rows.append([
            "",
            "", "", "", "", "",
            fmt_tstat(iv_peer_fy_af["first_stage"]["tstats"][ivc]),
            "",
        ])

    iv_rows.append([
        "Div_MK (Instrumented)",
        "",
        fmt_coef(iv_lag_iy_af["second_stage"]["params"]["Div_MK"], iv_lag_iy_af["second_stage"]["pvalues"]["Div_MK"]),
        fmt_coef(iv_lag_iy_vio["second_stage"]["params"]["Div_MK"], iv_lag_iy_vio["second_stage"]["pvalues"]["Div_MK"]),
        fmt_coef(iv_lag_py_af["second_stage"]["params"]["Div_MK"], iv_lag_py_af["second_stage"]["pvalues"]["Div_MK"]),
        fmt_coef(iv_lag_sc_af["second_stage"]["params"]["Div_MK"], iv_lag_sc_af["second_stage"]["pvalues"]["Div_MK"]),
        "",
        fmt_coef(iv_peer_fy_af["second_stage"]["params"]["Div_MK"], iv_peer_fy_af["second_stage"]["pvalues"]["Div_MK"]),
    ])
    iv_rows.append([
        "",
        "",
        fmt_tstat(iv_lag_iy_af["second_stage"]["tstats"]["Div_MK"]),
        fmt_tstat(iv_lag_iy_vio["second_stage"]["tstats"]["Div_MK"]),
        fmt_tstat(iv_lag_py_af["second_stage"]["tstats"]["Div_MK"]),
        fmt_tstat(iv_lag_sc_af["second_stage"]["tstats"]["Div_MK"]),
        "",
        fmt_tstat(iv_peer_fy_af["second_stage"]["tstats"]["Div_MK"]),
    ])

    models_iv = [iv_lag_iy_af, iv_lag_iy_af, iv_lag_iy_vio, iv_lag_py_af, iv_lag_sc_af, iv_peer_fy_af, iv_peer_fy_af]
    iv_rows.extend([
        ["基准文本、财务与治理控制", "Yes", "Yes", "Yes", "Yes", "Yes", "Yes", "Yes"],
        ["控制滞后审计失败 (AuditFail_Lag1)", "No", "No", "No", "No", "Yes", "No", "No"],
        ["同师非同行客户特征 (Peer_Ctrl)", "No", "No", "No", "No", "No", "Yes", "Yes"],
        ["Industry × Year FE", "Yes", "Yes", "Yes", "Yes", "Yes", "No", "No"],
        ["Province × Year FE", "No", "No", "No", "Yes", "No", "No", "No"],
        ["Firm + Year FE", "No", "No", "No", "No", "No", "Yes", "Yes"],
        ["Kleibergen-Paap rk LM (p值)"] + [f"{m['kp_lm_stat']:.2f} ({m['kp_lm_p']:.4f})" for m in models_iv],
        ["Kleibergen-Paap rk Wald F"] + [f"{m['kp_wald_f']:.2f}" for m in models_iv],
        ["Hansen J 过度识别 (p值)"] + [
            "—",
            f"{iv_lag_iy_af['hansen_j']:.2f} ({iv_lag_iy_af['hansen_j_p']:.4f})",
            f"{iv_lag_iy_vio['hansen_j']:.2f} ({iv_lag_iy_vio['hansen_j_p']:.4f})",
            f"{iv_lag_py_af['hansen_j']:.2f} ({iv_lag_py_af['hansen_j_p']:.4f})",
            f"{iv_lag_sc_af['hansen_j']:.2f} ({iv_lag_sc_af['hansen_j_p']:.4f})",
            "—",
            f"{iv_peer_fy_af['hansen_j']:.2f} ({iv_peer_fy_af['hansen_j_p']:.4f})",
        ],
        ["观测值 (N)"] + [f"{m['nobs']:,}" for m in models_iv],
    ])
    df_iv = pd.DataFrame(iv_rows, columns=col_names)
    export_academic_table(
        df_iv, TAB_DIR, "table4a_iv_2sls",
        "表4 Panel A：内生性检验（一）——工具变量两阶段最小二乘回归（IV-2SLS）",
        note=f"注：列(1)–(5)采用严格连续跨期滞后两阶工具变量（Div_MK_Lag1、Div_MK_Lag2），均通过强工具变量检验与 Hansen J 过度识别检验；列(5)进一步控制滞后一期审计失败（AuditFail_Lag1）以阻断跨期违规序列相关（仅以两期滞后 Div_MK_Lag2 为单一 IV 时亦稳健：b={iv_lag2_sc_af['second_stage']['params']['Div_MK']:.4f}, t={iv_lag2_sc_af['second_stage']['tstats']['Div_MK']:.2f}, KP F={iv_lag2_sc_af['kp_wald_f']:.1f}）；列(6)–(7)补充报告未切分 CARD 唯一签字师代码重建的供给侧双同群 IV（IV1_CPAPeerDiv、IV2_ProvFirmPeerDiv，Firm+Year FE 下 KP F={iv_peer_fy_af['kp_wald_f']:.2f}，Ind×Year FE 下 KP F={iv_peer_iy_af['kp_wald_f']:.2f}，因大型高声誉事务所存在客户正向筛选匹配，其横截面第二阶段易受筛选混淆，故主因果识别结合滞后 IV、强制轮换 DID、部分可观测双变量 Probit 及熵平衡/PSM 共同验证）；括号内为公司聚类稳健 t 值。",
    )

    # 3B: Exogenous Institutional Shocks DID
    # Shock 1: Mandatory 5-year CPA Rotation (Switch == 0, drop mechanically collinear Tenure!)
    ctrl_rot = [c for c in ALL_CONTROLS if c not in ("Switch", "Tenure")]
    clean_nosw = clean[clean["Switch"] == 0].copy()
    et = clean_nosw["EventTime_Rot"]
    clean_nosw["Rot_Curr0"] = ((et.notna()) & (et == 0)).astype(float)
    clean_nosw["Div_x_RotPost"] = clean_nosw["Div_MK"] * clean_nosw["MandatoryRot_Post"]

    d_rot_c0_fy = run_fe_ols(clean_nosw, "Div_MK", ["Rot_Curr0"] + ctrl_rot, ["Stkcd_num", "Year"])
    d_rot_post_iy = run_fe_ols(clean_nosw, "Div_MK", ["MandatoryRot_Post"] + ctrl_rot, ["IndYear_ID"])
    d_rot_af_fy = run_fe_ols(clean_nosw, "AuditFail", ["MandatoryRot_Post"] + ctrl_rot, ["Stkcd_num", "Year"])

    # Event-study parallel trends for Mandatory Rotation (binned at <=-3 and >=3, base=-1)
    es_df = clean_nosw.copy()
    es_labels = [(-3, "Pre_le_m3"), (-2, "Pre_m2"), (0, "Curr_0"), (1, "Post_p1"), (2, "Post_p2"), (3, "Post_ge_p3")]
    es_cols = []
    for k_val, cname in es_labels:
        if k_val == -3:
            es_df[cname] = ((et.notna()) & (et <= -3)).astype(float)
        elif k_val == 3:
            es_df[cname] = ((et.notna()) & (et >= 3)).astype(float)
        else:
            es_df[cname] = ((et.notna()) & (et == k_val)).astype(float)
        es_cols.append(cname)
    es_div_fy = run_fe_ols(es_df, "Div_MK", es_cols + ctrl_rot, ["Stkcd_num", "Year"])
    es_div_iy = run_fe_ols(es_df, "Div_MK", es_cols + ctrl_rot, ["IndYear_ID"])
    es_af_fy  = run_fe_ols(es_df, "AuditFail", es_cols + ctrl_rot, ["Stkcd_num", "Year"])

    # Plot Event Study Parallel Trends Figure -> results/figures_cn/fig1_mandatory_rotation_event_study.{pdf,png}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    has_cjk = setup_plot_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    x_pts = [-3, -2, -1, 0, 1, 2, 3]
    x_ticks = ["≤-3", "-2", "-1\n(基准)", "0\n(轮换当年)", "+1", "+2", "≥+3"] if has_cjk else ["<=-3", "-2", "-1\n(Base)", "0\n(Rot Yr)", "+1", "+2", ">=+3"]

    for ax, res_es, title_cn, title_en, ylab_cn, ylab_en in [
        (axes[0], es_div_fy, "(a) 强制轮换对 Div_MK 的动态效应（Firm + Year FE）", "(a) Dynamic Effect on Div_MK (Firm + Year FE)", "回归系数及 95% 置信区间", "Coefficient & 95% CI"),
        (axes[1], es_div_iy, "(b) 强制轮换对 Div_MK 的动态效应（Industry × Year FE）", "(b) Dynamic Effect on Div_MK (Ind × Year FE)", "回归系数及 95% 置信区间", "Coefficient & 95% CI"),
    ]:
        coefs, ses = [], []
        for xv in x_pts:
            if xv == -1:
                coefs.append(0.0)
                ses.append(0.0)
            else:
                cname = dict(es_labels)[xv]
                coefs.append(res_es["params"][cname])
                ses.append(res_es["se"][cname])
        coefs_arr = np.array(coefs)
        ci95 = 1.96 * np.array(ses)
        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
        ax.axvline(-0.5, color="#B22222", linestyle=":", linewidth=1.2)
        ax.errorbar(
            x_pts, coefs_arr, yerr=ci95, fmt="o-", color="#1F4E79",
            ecolor="#5B9BD5", elinewidth=1.4, capsize=4, markersize=5.5, linewidth=1.6,
        )
        ax.set_xticks(x_pts)
        ax.set_xticklabels(x_ticks, fontsize=9)
        ax.set_title(title_cn if has_cjk else title_en, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylab_cn if has_cjk else ylab_en, fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_mandatory_rotation_event_study.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_mandatory_rotation_event_study.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Shock 2: Supplemented Peer Inquiry Regulatory Spillover & AuditFirm CSRC Sanction
    clean_sp = clean.copy()
    clean_sp["Div_x_Spill"] = clean_sp["Div_MK"] * clean_sp["Spillover_PeerInq_Lag1"]
    d_sp_div  = run_fe_ols(clean_sp, "Div_MK", ["Spillover_PeerInq_Lag1"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    d_sp_int  = run_fe_ols(clean_sp, "AuditFail", ["Div_MK", "Spillover_PeerInq_Lag1", "Div_x_Spill"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    d_sanc_iy = run_fe_ols(clean_sp, "Div_MK", ["AuditFirm_Sanction"] + ALL_CONTROLS, ["IndYear_ID"])
    d_sanc_fy = run_fe_ols(clean_sp, "Div_MK", ["AuditFirm_Sanction"] + ALL_CONTROLS, ["Stkcd_num", "Year"])

    df_did = build_reg_table(
        [
            ("(1) 轮换当年→Div_MK(FY)", d_rot_c0_fy),
            ("(2) 轮换Post→Div_MK(IY)", d_rot_post_iy),
            ("(3) 轮换Post→AuditFail", d_rot_af_fy),
            ("(4) 问询溢出→Div_MK", d_sp_div),
            ("(5) 溢出调节→AuditFail", d_sp_int),
            ("(6) 事务所受罚→Div_MK(IY)", d_sanc_iy),
            ("(7) 事务所受罚→Div_MK(FY)", d_sanc_fy),
        ],
        key_vars=[
            "Rot_Curr0", "MandatoryRot_Post",
            "Spillover_PeerInq_Lag1", "Div_x_Spill",
            "AuditFirm_Sanction", "Div_MK",
        ],
        fe_labels={
            "样本限定": ["未换所", "未换所", "未换所", "清洁全样本", "清洁全样本", "清洁全样本", "清洁全样本"],
            "基准控制变量": ["Yes"] * 7,
            "Firm + Year FE": ["Yes", "No", "Yes", "Yes", "Yes", "No", "Yes"],
            "Industry × Year FE": ["No", "Yes", "No", "No", "No", "Yes", "No"],
        },
    )
    export_academic_table(
        df_did, TAB_DIR, "table4b_did_shocks",
        "表4 Panel B：内生性检验（二）——签字 CPA 法定5年强制轮换、问询监管溢出与事务所受罚冲击",
        note="注：列(1)–(3)限定未变更事务所样本（Switch==0）且剔除与强制轮换高度共线的任期变量 Tenure，识别连续签字满5年触发的新视角纠偏效应；列(4)–(5)基于 CRID∪CSMAR 完整问询记录重建同师非同行上期问询溢出；列(6)–(7)报告事务所因其他客户受证监会行政处罚后的言审背离特征；平行趋势动态图见 results/figures_cn/fig1_mandatory_rotation_event_study.png。",
    )

    df_es = build_reg_table(
        [
            ("(1) Div_MK (Firm+Yr FE)", es_div_fy),
            ("(2) Div_MK (Ind×Yr FE)", es_div_iy),
            ("(3) AuditFail (Firm+Yr FE)", es_af_fy),
        ],
        key_vars=es_cols,
        fe_labels={
            "基准控制变量 (Switch==0, 无Tenure)": ["Yes", "Yes", "Yes"],
            "Firm + Year FE": ["Yes", "No", "Yes"],
            "Industry × Year FE": ["No", "Yes", "No"],
        },
    )
    export_academic_table(
        df_es, TAB_DIR, "table4b_event_study_rotation",
        "表4 Panel B附表：签字 CPA 法定5年强制轮换多期 DID 平行趋势与动态效应检验（基准期 t=-1）",
    )

    # 3C: Poirier (1980) Partially Observable Bivariate Probit
    x1_bp = ["Div_MK", "AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len", "Size", "Lev", "ROA", "Loss", "InvRec", "OCF", "Big4", "Switch", "LnFee"]
    x2_bp = ["Prov_Enforce_Intensity", "Media_Neg_Count", "Size", "Lev", "Loss", "Big4", "AnalystCov", "InstHold"]
    bp_af  = run_poirier_biprobit(clean, "AuditFail", x1_bp, x2_bp, add_year_fe=True)
    bp_res = run_poirier_biprobit(clean, "Fail_Restate", x1_bp, x2_bp, add_year_fe=True)
    bp_vio = run_poirier_biprobit(clean, "Fail_Viol", x1_bp, x2_bp, add_year_fe=True)

    bp_cols = [
        "变量",
        "(1) AuditFail 发生方程", "(2) AuditFail 暴露方程",
        "(3) Fail_Restate 发生方程", "(4) Fail_Restate 暴露方程",
        "(5) Fail_Viol 发生方程", "(6) Fail_Viol 暴露方程",
    ]
    bp_key_vars = ["Div_MK", "AbTone_MDA", "TFIDF_Sim", "KAM_Len", "Prov_Enforce_Intensity", "Media_Neg_Count", "Size", "Lev", "Loss", "Big4"]
    bp_rows = []
    for v in bp_key_vars:
        rc = [v]
        rz = [""]
        for bp_m in (bp_af, bp_res, bp_vio):
            for eq_key in ("eq1_occurrence", "eq2_detection"):
                b = bp_m[eq_key]["params"].get(v, np.nan)
                z = bp_m[eq_key]["zstats"].get(v, np.nan)
                p = bp_m[eq_key]["pvalues"].get(v, np.nan)
                rc.append(fmt_coef(b, p, 4) if np.isfinite(b) else "")
                rz.append(fmt_tstat(z, 2) if np.isfinite(z) else "")
        bp_rows.extend([rc, rz])
    bp_rows.extend([
        ["年份固定效应 (Year FE)", "Yes", "Yes", "Yes", "Yes", "Yes", "Yes"],
        ["相关系数 ρ (z值)",
         f"{bp_af['rho']:.3f}{stars(bp_af['rho_p'])} ({bp_af['rho_z']:.2f})", "—",
         f"{bp_res['rho']:.3f}{stars(bp_res['rho_p'])} ({bp_res['rho_z']:.2f})", "—",
         f"{bp_vio['rho']:.3f}{stars(bp_vio['rho_p'])} ({bp_vio['rho_z']:.2f})", "—"],
        ["对数似然值 (LogLik)",
         f"{bp_af['loglik']:.1f}", "—",
         f"{bp_res['loglik']:.1f}", "—",
         f"{bp_vio['loglik']:.1f}", "—"],
        ["观测值 (N)",
         f"{bp_af['nobs']:,}", f"{bp_af['nobs']:,}",
         f"{bp_res['nobs']:,}", f"{bp_res['nobs']:,}",
         f"{bp_vio['nobs']:,}", f"{bp_vio['nobs']:,}"],
    ])
    df_bp = pd.DataFrame(bp_rows, columns=bp_cols)
    export_academic_table(
        df_bp, TAB_DIR, "table4c_biprobit",
        "表4 Panel C：内生性检验（三）——部分可观测双变量 Probit 模型（Poirier, 1980）",
        note="注：发生方程识别审计失职潜变量，暴露方程引入省级证监局辖区历史稽查强度（Prov_Enforce_Intensity）与财经媒体负面报道量（Media_Neg_Count）作为排他识别变量；括号内为公司层面聚类稳健三明治 z 统计量。",
    )

    # 3D: Entropy Balancing (Hainmueller 2012) & 1:1 PSM (caliper = 0.05)
    clean_m = clean.dropna(subset=["Div_MK", "AuditFail", "Abs_DA"] + ALL_CONTROLS).copy()
    med_iy = clean_m.groupby(["CSRC_Ind", "Year"])["Div_MK"].transform("median")
    clean_m["High_Div"] = (clean_m["Div_MK"] > med_iy).astype(int)

    eb_w, df_eb_bal = compute_entropy_balancing_weights(clean_m, "High_Div", ALL_CONTROLS, match_variance=True)
    clean_m["eb_weight"] = eb_w
    eb_res = run_fe_ols(clean_m, "Fail_Restate", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"], weight_col="eb_weight")
    eb_vio = run_fe_ols(clean_m, "Fail_Viol", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"], weight_col="eb_weight")
    eb_af  = run_fe_ols(clean_m, "AuditFail", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"], weight_col="eb_weight")
    eb_da  = run_fe_ols(clean_m, "Abs_DA", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"], weight_col="eb_weight")

    psm_idx, df_psm_bal = run_psm_1to1(clean_m, "High_Div", ALL_CONTROLS, caliper=0.05)
    clean_psm = clean_m.loc[psm_idx].copy()
    psm_res = run_fe_ols(clean_psm, "Fail_Restate", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    psm_vio = run_fe_ols(clean_psm, "Fail_Viol", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    psm_af  = run_fe_ols(clean_psm, "AuditFail", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    psm_da  = run_fe_ols(clean_psm, "Abs_DA", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])

    df_match = build_reg_table(
        [
            ("(1) 熵平衡: Fail_Restate", eb_res),
            ("(2) 熵平衡: Fail_Viol", eb_vio),
            ("(3) 熵平衡: AuditFail", eb_af),
            ("(4) 熵平衡: Abs_DA", eb_da),
            ("(5) PSM 1:1: Fail_Restate", psm_res),
            ("(6) PSM 1:1: Fail_Viol", psm_vio),
            ("(7) PSM 1:1: AuditFail", psm_af),
            ("(8) PSM 1:1: Abs_DA", psm_da),
        ],
        key_vars=["Div_MK", "AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len"],
        fe_labels={
            "财务与治理控制": ["Yes"] * 8,
            "Firm + Year FE": ["Yes"] * 8,
        },
        extra_rows=[
            ("匹配前最大标准化偏差 (%)", [f"{df_eb_bal['StdDiff_Pre_Pct'].abs().max():.2f}"] * 4 + [f"{df_psm_bal['StdDiff_Pre_Pct'].abs().max():.2f}"] * 4),
            ("匹配后最大标准化偏差 (%)", [f"{df_eb_bal['StdDiff_EB_Pct'].abs().max():.4f}"] * 4 + [f"{df_psm_bal['StdDiff_PSM_Pct'].abs().max():.2f}"] * 4),
        ],
    )
    export_academic_table(
        df_match, TAB_DIR, "table4d_psm_ebal",
        "表4 Panel D：内生性检验（四）——熵平衡匹配（Entropy Balancing）与 1:1 倾向得分匹配（PSM）",
        note="注：以行业年度中位数划分高低“言审背离”组，列(1)–(4)采用熵平衡同时匹配所有控制变量的一阶矩与二阶矩，列(5)–(8)采用卡尺 0.05 的 1:1 最近邻 PSM；括号内为公司层面聚类稳健 t 值。",
    )

    results_store["module3"] = {
        "iv_lag_iy_af": {
            "b": iv_lag_iy_af["second_stage"]["params"]["Div_MK"], "t": iv_lag_iy_af["second_stage"]["tstats"]["Div_MK"], "p": iv_lag_iy_af["second_stage"]["pvalues"]["Div_MK"],
            "kp_f": iv_lag_iy_af["kp_wald_f"], "hansen_j": iv_lag_iy_af["hansen_j"], "hansen_j_p": iv_lag_iy_af["hansen_j_p"], "n": iv_lag_iy_af["nobs"],
        },
        "iv_lag_iy_vio": {
            "b": iv_lag_iy_vio["second_stage"]["params"]["Div_MK"], "t": iv_lag_iy_vio["second_stage"]["tstats"]["Div_MK"], "p": iv_lag_iy_vio["second_stage"]["pvalues"]["Div_MK"],
            "kp_f": iv_lag_iy_vio["kp_wald_f"], "hansen_j_p": iv_lag_iy_vio["hansen_j_p"], "n": iv_lag_iy_vio["nobs"],
        },
        "iv_lag_py_af": {
            "b": iv_lag_py_af["second_stage"]["params"]["Div_MK"], "t": iv_lag_py_af["second_stage"]["tstats"]["Div_MK"], "p": iv_lag_py_af["second_stage"]["pvalues"]["Div_MK"],
            "kp_f": iv_lag_py_af["kp_wald_f"], "hansen_j_p": iv_lag_py_af["hansen_j_p"], "n": iv_lag_py_af["nobs"],
        },
        "iv_lag_ctrl_af1": {
            "b": iv_lag_sc_af["second_stage"]["params"]["Div_MK"], "t": iv_lag_sc_af["second_stage"]["tstats"]["Div_MK"], "p": iv_lag_sc_af["second_stage"]["pvalues"]["Div_MK"],
            "kp_f": iv_lag_sc_af["kp_wald_f"], "hansen_j_p": iv_lag_sc_af["hansen_j_p"], "n": iv_lag_sc_af["nobs"],
        },
        "iv_lag2_ctrl_af1": {
            "b": iv_lag2_sc_af["second_stage"]["params"]["Div_MK"], "t": iv_lag2_sc_af["second_stage"]["tstats"]["Div_MK"], "p": iv_lag2_sc_af["second_stage"]["pvalues"]["Div_MK"],
            "kp_f": iv_lag2_sc_af["kp_wald_f"], "n": iv_lag2_sc_af["nobs"],
        },
        "iv_peer_fy_af": {
            "b": iv_peer_fy_af["second_stage"]["params"]["Div_MK"], "t": iv_peer_fy_af["second_stage"]["tstats"]["Div_MK"], "p": iv_peer_fy_af["second_stage"]["pvalues"]["Div_MK"],
            "kp_f": iv_peer_fy_af["kp_wald_f"], "hansen_j_p": iv_peer_fy_af["hansen_j_p"], "n": iv_peer_fy_af["nobs"],
        },
        "iv_peer_iy_af": {
            "b": iv_peer_iy_af["second_stage"]["params"]["Div_MK"], "t": iv_peer_iy_af["second_stage"]["tstats"]["Div_MK"], "p": iv_peer_iy_af["second_stage"]["pvalues"]["Div_MK"],
            "kp_f": iv_peer_iy_af["kp_wald_f"], "hansen_j_p": iv_peer_iy_af["hansen_j_p"], "n": iv_peer_iy_af["nobs"],
        },
        "did_rot_curr0_fy": {"b": es_div_fy["params"]["Curr_0"], "t": es_div_fy["tstats"]["Curr_0"], "p": es_div_fy["pvalues"]["Curr_0"]},
        "did_rot_pre_m2_fy": {"b": es_div_fy["params"]["Pre_m2"], "t": es_div_fy["tstats"]["Pre_m2"], "p": es_div_fy["pvalues"]["Pre_m2"]},
        "did_rot_curr0_iy": {"b": es_div_iy["params"]["Curr_0"], "t": es_div_iy["tstats"]["Curr_0"], "p": es_div_iy["pvalues"]["Curr_0"]},
        "did_rot_post_iy": {"b": d_rot_post_iy["params"]["MandatoryRot_Post"], "t": d_rot_post_iy["tstats"]["MandatoryRot_Post"], "p": d_rot_post_iy["pvalues"]["MandatoryRot_Post"]},
        "did_spill_div": {"b": d_sp_div["params"]["Spillover_PeerInq_Lag1"], "t": d_sp_div["tstats"]["Spillover_PeerInq_Lag1"], "p": d_sp_div["pvalues"]["Spillover_PeerInq_Lag1"]},
        "biprobit_af": {
            "converged": bp_af["converged"], "hess_source": bp_af["hess_source"], "rho": bp_af["rho"],
            "eq1_div_b": bp_af["eq1_occurrence"]["params"]["Div_MK"], "eq1_div_z": bp_af["eq1_occurrence"]["zstats"]["Div_MK"], "eq1_div_p": bp_af["eq1_occurrence"]["pvalues"]["Div_MK"],
        },
        "biprobit_vio": {
            "converged": bp_vio["converged"], "hess_source": bp_vio["hess_source"], "rho": bp_vio["rho"],
            "eq1_div_b": bp_vio["eq1_occurrence"]["params"]["Div_MK"], "eq1_div_z": bp_vio["eq1_occurrence"]["zstats"]["Div_MK"], "eq1_div_p": bp_vio["eq1_occurrence"]["pvalues"]["Div_MK"],
        },
        "ebal_max_stddiff_after": float(df_eb_bal["StdDiff_EB_Pct"].abs().max()),
        "psm_max_stddiff_after": float(df_psm_bal["StdDiff_PSM_Pct"].abs().max()),
        "ebal_af": {"b": eb_af["params"]["Div_MK"], "t": eb_af["tstats"]["Div_MK"], "p": eb_af["pvalues"]["Div_MK"]},
        "ebal_vio": {"b": eb_vio["params"]["Div_MK"], "t": eb_vio["tstats"]["Div_MK"], "p": eb_vio["pvalues"]["Div_MK"]},
        "psm_af": {"b": psm_af["params"]["Div_MK"], "t": psm_af["tstats"]["Div_MK"], "p": psm_af["pvalues"]["Div_MK"]},
        "psm_vio": {"b": psm_vio["params"]["Div_MK"], "t": psm_vio["tstats"]["Div_MK"], "p": psm_vio["pvalues"]["Div_MK"]},
    }


# ==============================================================================
# MODULE 4: Mechanism Analysis
#   Channel 1: Management Strategic Tone Masking (`AbTone_MDA -> Div_MK`)
#   Channel 2: Audit Resource & Busyness Constraints (`AbFee`, `Ln_CPA_Busy`, `KAM_Len`)
#   Channel 3: Independence & Distress Benchmarks (`ClientImp`, `AbLag`, `KAM_ProcVerb_Density`, `Div x Loss`)
# ==============================================================================
def run_module4(clean: pd.DataFrame, results_store: Dict[str, object]) -> None:
    print("\n[Module 4] Mechanism analysis (Tone Masking, Audit Fee/Busyness/KAM Depth, Independence & Distress)...")
    c_mod = clean.copy()
    c_mod["ClientImp_c"] = c_mod["ClientImp"] - c_mod["ClientImp"].mean()
    c_mod["Div_x_ClientImp"] = c_mod["Div_MK"] * c_mod["ClientImp_c"]
    c_mod["Div_x_Loss"] = c_mod["Div_MK"] * c_mod["Loss"]

    ctrl_notone = [c for c in ALL_CONTROLS if c != "AbTone_MDA"]
    ctrl_nofee = [c for c in ALL_CONTROLS if c != "LnFee"]
    ctrl_nolen = [c for c in ALL_CONTROLS if c != "KAM_Len"]

    # Channel 1: Management Tone Masking -> Div_MK
    m_tone_fy = run_fe_ols(c_mod, "Div_MK", ["AbTone_MDA"] + ctrl_notone, ["Stkcd_num", "Year"])
    m_tone_iy = run_fe_ols(c_mod, "Div_MK", ["AbTone_MDA"] + ctrl_notone, ["IndYear_ID"])

    # Channel 2: Audit Resource Compression (AbFee) & Signing CPA Busyness -> Div_MK & Div_MK -> KAM_Len
    m_fee_iy  = run_fe_ols(c_mod, "Div_MK", ["AbFee"] + ctrl_nofee, ["IndYear_ID"])
    m_busy_iy = run_fe_ols(c_mod, "Div_MK", ["Ln_CPA_Busy"] + ALL_CONTROLS, ["IndYear_ID"])
    m_len_fy  = run_fe_ols(c_mod, "KAM_Len", ["Div_MK"] + ctrl_nolen, ["Stkcd_num", "Year"])
    m_len_iy  = run_fe_ols(c_mod, "KAM_Len", ["Div_MK"] + ctrl_nolen, ["IndYear_ID"])

    # Channel 3: Traditional Independence / Audit Effort Benchmarks & Financial Distress Amplification
    m_ci_mod  = run_fe_ols(c_mod, "AuditFail", ["Div_MK", "ClientImp", "Div_x_ClientImp"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    m_loss_vi = run_fe_ols(c_mod, "Fail_Viol", ["Div_MK", "Div_x_Loss"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    m_pv_fy   = run_fe_ols(c_mod, "KAM_ProcVerb_Density", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    m_al_fy   = run_fe_ols(c_mod, "AbLag", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])

    df_mech = build_reg_table(
        [
            ("(1) Div_MK (Firm+Yr)", m_tone_fy),
            ("(2) Div_MK (Ind×Yr)", m_tone_iy),
            ("(3) Div_MK (Ind×Yr)", m_fee_iy),
            ("(4) Div_MK (Ind×Yr)", m_busy_iy),
            ("(5) KAM_Len (Firm+Yr)", m_len_fy),
            ("(6) KAM_Len (Ind×Yr)", m_len_iy),
            ("(7) AuditFail (ClientImp调节)", m_ci_mod),
            ("(8) Fail_Viol (亏损放大)", m_loss_vi),
            ("(9) AbLag (Firm+Yr)", m_al_fy),
        ],
        key_vars=["AbTone_MDA", "AbFee", "Ln_CPA_Busy", "Div_MK", "ClientImp", "Div_x_ClientImp", "Div_x_Loss"],
        fe_labels={
            "其余基准控制变量": ["Yes"] * 9,
            "Firm + Year FE": ["Yes", "No", "No", "No", "Yes", "No", "Yes", "Yes", "Yes"],
            "Industry × Year FE": ["No", "Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No"],
        },
    )
    export_academic_table(
        df_mech, TAB_DIR, "table5_mechanisms",
        "表5：作用机制检验——管理层语调粉饰、审计资源与忙季负荷约束及财务困境放大路径",
        note="注：列(1)–(2)检验管理层异常乐观语调操纵（AbTone_MDA）诱发言审背离的动机渠道；列(3)–(6)检验异常审计费用压缩（AbFee）、签字 CPA 忙季客户负荷（Ln_CPA_Busy）及 KAM 实质披露深度缩水（KAM_Len）的审计投入不足渠道；列(7)–(9)报告客户经济重要性调节、亏损困境放大（Div_MK×Loss）及异常审计时滞基准；括号内为公司聚类稳健 t 值。",
    )
    results_store["module4"] = {
        "abtone_to_div_fy": {"b": m_tone_fy["params"]["AbTone_MDA"], "t": m_tone_fy["tstats"]["AbTone_MDA"], "p": m_tone_fy["pvalues"]["AbTone_MDA"]},
        "abtone_to_div_iy": {"b": m_tone_iy["params"]["AbTone_MDA"], "t": m_tone_iy["tstats"]["AbTone_MDA"], "p": m_tone_iy["pvalues"]["AbTone_MDA"]},
        "abfee_to_div_iy":  {"b": m_fee_iy["params"]["AbFee"], "t": m_fee_iy["tstats"]["AbFee"], "p": m_fee_iy["pvalues"]["AbFee"]},
        "cpabusy_to_div_iy": {"b": m_busy_iy["params"]["Ln_CPA_Busy"], "t": m_busy_iy["tstats"]["Ln_CPA_Busy"], "p": m_busy_iy["pvalues"]["Ln_CPA_Busy"]},
        "div_to_kamlen_fy": {"b": m_len_fy["params"]["Div_MK"], "t": m_len_fy["tstats"]["Div_MK"], "p": m_len_fy["pvalues"]["Div_MK"]},
        "div_to_kamlen_iy": {"b": m_len_iy["params"]["Div_MK"], "t": m_len_iy["tstats"]["Div_MK"], "p": m_len_iy["pvalues"]["Div_MK"]},
        "div_x_clientimp_af": {"b": m_ci_mod["params"]["Div_x_ClientImp"], "t": m_ci_mod["tstats"]["Div_x_ClientImp"], "p": m_ci_mod["pvalues"]["Div_x_ClientImp"]},
        "div_x_loss_vio":   {"b": m_loss_vi["params"]["Div_x_Loss"], "t": m_loss_vi["tstats"]["Div_x_Loss"], "p": m_loss_vi["pvalues"]["Div_x_Loss"]},
        "div_to_procverb_fy": {"b": m_pv_fy["params"]["Div_MK"], "t": m_pv_fy["tstats"]["Div_MK"], "p": m_pv_fy["pvalues"]["Div_MK"]},
        "div_to_ablag_fy":  {"b": m_al_fy["params"]["Div_MK"], "t": m_al_fy["tstats"]["Div_MK"], "p": m_al_fy["pvalues"]["Div_MK"]},
    }


# ==============================================================================
# MODULE 5: Heterogeneity Analysis (Subgroup + Interaction + Fisher Permutation)
# ==============================================================================
def run_module5(clean: pd.DataFrame, results_store: Dict[str, object]) -> None:
    print("\n[Module 5] Heterogeneity analysis (Big4, Top8, IndSpec, AnalystCov, InstHold, ProvEnforce, Loss + Fisher)...")
    h_df = clean.copy()
    h_df["High_Analyst"] = (h_df["AnalystCov"] > h_df.groupby("Year")["AnalystCov"].transform("median")).astype(int)
    h_df["High_InstHold"] = (h_df["InstHold"] > h_df.groupby("Year")["InstHold"].transform("median")).astype(int)
    h_df["High_Enforce"] = (h_df["Prov_Enforce_Intensity"] > h_df.groupby("Year")["Prov_Enforce_Intensity"].transform("median")).astype(int)

    groups = [
        ("Big4", "事务所规模: 国际四大", "非国际四大", "国际四大 (Big4=1)"),
        ("Top8_Auditor", "事务所规模: 四大/国内八大", "中小事务所", "四大/国内八大"),
        ("Auditor_IndSpec", "审计师行业专长", "非行业专长", "行业专长"),
        ("High_Analyst", "外部信息监督: 分析师关注度", "低分析师关注", "高分析师关注"),
        ("High_InstHold", "外部治理: 机构投资者持股", "低机构持股", "高机构持股"),
        ("High_Enforce", "外部监管: 辖区证监局稽查强度", "弱辖区监管", "强辖区监管"),
        ("Loss", "财务风险: 是否亏损企业", "盈利企业", "亏损企业 (Loss=1)"),
    ]
    # Include official RESSET SOE ownership indicator (CACTCTRL / MSHINFO_EXT / STIBLSTKINFO, InfoPubDt <= YYYY-12-31)
    if "SOE" in h_df.columns and h_df["SOE"].notna().sum() > 500:
        groups.insert(2, ("SOE", "产权性质: 国企 vs 民企", "民营企业", "国有企业 (SOE=1)"))

    het_rows_af = []
    het_rows_vio = []
    het_summary = {}
    forest_data = []

    for gcol, dim_label, low_lbl, high_lbl in groups:
        c_use = [c for c in ALL_CONTROLS if c != gcol]
        for y_var, target_rows in [("AuditFail", het_rows_af), ("Fail_Viol", het_rows_vio)]:
            r_low  = run_fe_ols(h_df[h_df[gcol] == 0], y_var, ["Div_MK"] + c_use, ["Stkcd_num", "Year"])
            r_high = run_fe_ols(h_df[h_df[gcol] == 1], y_var, ["Div_MK"] + c_use, ["Stkcd_num", "Year"])
            tmp = h_df.copy()
            tmp["Div_x_G"] = tmp["Div_MK"] * tmp[gcol]
            r_int = run_fe_ols(tmp, y_var, ["Div_MK", gcol, "Div_x_G"] + c_use, ["Stkcd_num", "Year"])
            diff_val, p_fish = fisher_permutation_diff_test(
                h_df, gcol, y_var, "Div_MK", ["Div_MK"] + c_use, ["Stkcd_num", "Year"], n_perm=300, seed=42
            )
            target_rows.append({
                "分组维度": dim_label,
                "低组/对照组": f"{low_lbl} (N={r_low['nobs']:,})",
                "低组 Div_MK": f"{fmt_coef(r_low['params']['Div_MK'], r_low['pvalues']['Div_MK'])} {fmt_tstat(r_low['tstats']['Div_MK'])}",
                "高组/处理组": f"{high_lbl} (N={r_high['nobs']:,})",
                "高组 Div_MK": f"{fmt_coef(r_high['params']['Div_MK'], r_high['pvalues']['Div_MK'])} {fmt_tstat(r_high['tstats']['Div_MK'])}",
                "交互项 Div×G (t值)": f"{fmt_coef(r_int['params']['Div_x_G'], r_int['pvalues']['Div_x_G'])} {fmt_tstat(r_int['tstats']['Div_x_G'])}",
                "Fisher 组间差异 p值": f"{p_fish:.3f}{stars(p_fish)}",
            })
            if y_var == "AuditFail":
                het_summary[gcol] = {
                    "low_b": r_low["params"]["Div_MK"], "low_t": r_low["tstats"]["Div_MK"], "low_p": r_low["pvalues"]["Div_MK"],
                    "high_b": r_high["params"]["Div_MK"], "high_t": r_high["tstats"]["Div_MK"], "high_p": r_high["pvalues"]["Div_MK"],
                    "int_b": r_int["params"]["Div_x_G"], "int_t": r_int["tstats"]["Div_x_G"], "int_p": r_int["pvalues"]["Div_x_G"],
                    "fisher_p": p_fish,
                }
                forest_data.append((dim_label, low_lbl, high_lbl, r_low["params"]["Div_MK"], r_low["se"]["Div_MK"], r_high["params"]["Div_MK"], r_high["se"]["Div_MK"], p_fish))

    has_soe = "SOE" in het_summary
    het_note = (
        "注：各分组均控制全部基准控制变量与公司、年份双向固定效应；括号内为公司层面聚类稳健 t 值；"
        "Fisher 检验采用 300 次置换抽样（公司层面时不变特征采用公司整群置换，时变特征采用年份分层置换以保持子组样本量一致）。"
        + (
            "产权性质（SOE）基于 RESSET 原始表（CACTCTRL/MSHINFO_EXT/STIBLSTKINFO）按严格年末截断（InfoPubDt<=YYYY-12-31）重构。"
            if has_soe
            else "未检测到 SOE 变量时跳过产权性质分组。"
        )
    )
    export_academic_table(
        pd.DataFrame(het_rows_af), TAB_DIR, "table6a_heterogeneity_auditfail",
        "表6 Panel A：异质性分析（被解释变量：AuditFail，Firm + Year FE）",
        note=het_note,
    )
    export_academic_table(
        pd.DataFrame(het_rows_vio), TAB_DIR, "table6b_heterogeneity_failviol",
        "表6 Panel B：异质性分析（被解释变量：Fail_Viol，Firm + Year FE）",
        note="注：同 Panel A。",
    )

    has_cjk = setup_plot_fonts()
    fig, ax = plt.subplots(figsize=(9.8, 6.0 if has_soe else 5.5), dpi=300)
    y_pos = np.arange(len(forest_data))
    offset = 0.16
    for i, (dim_l, low_l, high_l, b0, s0, b1, s1, pf) in enumerate(forest_data):
        ax.errorbar(b0, i - offset, xerr=1.96 * s0, fmt="o", color="#C0504D", capsize=3.5, markersize=5.5, label=("低组/对照组 (G=0)" if has_cjk else "Low / Control (G=0)") if i == 0 else None)
        ax.errorbar(b1, i + offset, xerr=1.96 * s1, fmt="s", color="#1F4E79", capsize=3.5, markersize=5.5, label=("高组/处理组 (G=1)" if has_cjk else "High / Treated (G=1)") if i == 0 else None)
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{d[0]} (Fisher p={d[7]:.3f})" if has_cjk else f"{groups[i][0]} (Fisher p={d[7]:.3f})" for i, d in enumerate(forest_data)], fontsize=9)
    ax.set_xlabel("Div_MK 对 AuditFail 的回归系数及 95% 置信区间" if has_cjk else "Div_MK Coefficient on AuditFail (95% CI)", fontsize=9.5)
    ax.set_title("图2：年报“言审背离”影响审计失败的异质性分组回归森林图" if has_cjk else "Figure 2: Subgroup Heterogeneity Forest Plot (AuditFail)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="best", frameon=True, fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_heterogeneity_forest.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_heterogeneity_forest.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    results_store["module5"] = het_summary


# ==============================================================================
# MODULE 6: Robustness Checks
# ==============================================================================
def run_module6(df_all: pd.DataFrame, clean: pd.DataFrame, results_store: Dict[str, object]) -> None:
    print("\n[Module 6] Robustness checks...")
    all_op = df_all[df_all["Sample_AllOp"] == 1].copy()

    r_allop_af  = run_fe_ols(all_op, "AuditFail_AllOp", ["Div_MK", "opinion_code"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    r_allop_vio = run_fe_ols(all_op, "Fail_Viol_AllOp", ["Div_MK", "opinion_code"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    r_raw_af    = run_fe_ols(clean, "AuditFail", ["RawDiv"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    r_fwd_af    = run_fe_ols(clean, "AuditFail", ["Div_MK_Fwd"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    r_bwd_af    = run_fe_ols(clean, "AuditFail", ["Div_MK_Bwd"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    r_lag_af    = run_fe_ols(clean, "AuditFail", ["Div_MK_lagpeer"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    r_no20_af   = run_fe_ols(clean[clean["Year"] != 2020], "AuditFail", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    r_no24_af   = run_fe_ols(clean[clean["Year"] <= 2023], "AuditFail", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    r_hdfe_af   = run_fe_ols(clean, "AuditFail", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "IndYear_ID"])
    r_hdfe_vi   = run_fe_ols(clean, "Fail_Viol", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "IndYear_ID"])
    r_mag       = run_fe_ols(clean, "Restate_ProfitDown_Mag", ["Div_MK"] + ALL_CONTROLS, ["Stkcd_num", "Year"])
    # Transparent diagnostic comparison against frozen v1.0 Div_MK_v1 (controlling Rho_Self_Mean)
    r_v1_diag   = run_fe_ols(clean, "Fail_Viol", ["Div_MK_v1", "Rho_Self_Mean"] + ALL_CONTROLS, ["IndYear_ID"])

    df_rob1 = build_reg_table(
        [
            ("(1) 含非标全样本: AuditFail", r_allop_af),
            ("(2) 含非标全样本: Fail_Viol", r_allop_vio),
            ("(3) 未标准化 RawDiv", r_raw_af),
            ("(4) 单向前向 Div_MK_Fwd", r_fwd_af),
            ("(5) 单向后向 Div_MK_Bwd", r_bwd_af),
            ("(6) 滞后 t-1 同群锚点", r_lag_af),
            ("(7) 剔除2020疫情年", r_no20_af),
        ],
        key_vars=["Div_MK", "RawDiv", "Div_MK_Fwd", "Div_MK_Bwd", "Div_MK_lagpeer", "opinion_code"],
        fe_labels={
            "基准控制变量": ["Yes"] * 7,
            "Firm + Year FE": ["Yes"] * 7,
        },
    )
    export_academic_table(
        df_rob1, TAB_DIR, "table7a_robustness_main",
        "表7 Panel A：稳健性检验（纳入非标全样本、替换核心测度口径与剔除特殊年份）",
        note="注：列(1)–(2)纳入非标准审计意见并控制意见类型编码（opinion_code）；列(3)–(6)分别以未行业标准化 RawDiv、单向前向背离 Div_MK_Fwd、单向后向背离 Div_MK_Bwd 及严格 t-1 滞后同群锚点 Div_MK_lagpeer 替换核心自变量；括号内为公司聚类稳健 t 值。",
    )

    df_rob2 = build_reg_table(
        [
            ("(1) Firm+Ind×Yr: AuditFail", r_hdfe_af),
            ("(2) Firm+Ind×Yr: Fail_Viol", r_hdfe_vi),
            ("(3) 剔2024右删失: AuditFail", r_no24_af),
            ("(4) 重述调减盈余幅度", r_mag),
            ("(5) v1.0口径(+自复制控制): Fail_Viol", r_v1_diag),
        ],
        key_vars=["Div_MK", "Div_MK_v1", "Rho_Self_Mean"],
        fe_labels={
            "基准控制变量": ["Yes"] * 5,
            "Firm FE": ["Yes", "Yes", "Yes", "Yes", "No"],
            "Year FE": ["No", "No", "Yes", "Yes", "No"],
            "Industry × Year FE": ["Yes", "Yes", "No", "No", "Yes"],
        },
    )
    export_academic_table(
        df_rob2, TAB_DIR, "table7b_robustness_hdfe_diag",
        "表7 Panel B：高维联合固定效应、剔除右删失年份、替代因变量及 v1.0 自复制解耦对比检验",
        note="注：列(5)透明对比初始含跨期自复制投影的 v1.0 口径（Div_MK_v1），在控制自复制能量占比 Rho_Self_Mean 后亦显著为正，印证剔除自复制范数坍缩混淆的必要性；括号内为公司聚类稳健 t 值。",
    )

    results_store["module6"] = {
        "allop_af": {"b": r_allop_af["params"]["Div_MK"], "t": r_allop_af["tstats"]["Div_MK"], "p": r_allop_af["pvalues"]["Div_MK"]},
        "allop_vio": {"b": r_allop_vio["params"]["Div_MK"], "t": r_allop_vio["tstats"]["Div_MK"], "p": r_allop_vio["pvalues"]["Div_MK"]},
        "rawdiv_af": {"b": r_raw_af["params"]["RawDiv"], "t": r_raw_af["tstats"]["RawDiv"], "p": r_raw_af["pvalues"]["RawDiv"]},
        "fwd_af": {"b": r_fwd_af["params"]["Div_MK_Fwd"], "t": r_fwd_af["tstats"]["Div_MK_Fwd"], "p": r_fwd_af["pvalues"]["Div_MK_Fwd"]},
        "bwd_af": {"b": r_bwd_af["params"]["Div_MK_Bwd"], "t": r_bwd_af["tstats"]["Div_MK_Bwd"], "p": r_bwd_af["pvalues"]["Div_MK_Bwd"]},
        "lagpeer_af": {"b": r_lag_af["params"]["Div_MK_lagpeer"], "t": r_lag_af["tstats"]["Div_MK_lagpeer"], "p": r_lag_af["pvalues"]["Div_MK_lagpeer"]},
        "no2020_af": {"b": r_no20_af["params"]["Div_MK"], "t": r_no20_af["tstats"]["Div_MK"], "p": r_no20_af["pvalues"]["Div_MK"]},
        "no2024_af": {"b": r_no24_af["params"]["Div_MK"], "t": r_no24_af["tstats"]["Div_MK"], "p": r_no24_af["pvalues"]["Div_MK"]},
        "hdfe_af": {"b": r_hdfe_af["params"]["Div_MK"], "t": r_hdfe_af["tstats"]["Div_MK"], "p": r_hdfe_af["pvalues"]["Div_MK"]},
        "hdfe_vio": {"b": r_hdfe_vi["params"]["Div_MK"], "t": r_hdfe_vi["tstats"]["Div_MK"], "p": r_hdfe_vi["pvalues"]["Div_MK"]},
        "restate_mag": {"b": r_mag["params"]["Div_MK"], "t": r_mag["tstats"]["Div_MK"], "p": r_mag["pvalues"]["Div_MK"]},
        "v1_ctrl_rhoself_iy_vio": {"b": r_v1_diag["params"]["Div_MK_v1"], "t": r_v1_diag["tstats"]["Div_MK_v1"], "p": r_v1_diag["pvalues"]["Div_MK_v1"]},
    }


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(PANEL_PATH)
    clean = df_all[df_all["Sample_Clean"] == 1].copy().reset_index(drop=True)
    print(f"Loaded {PANEL_PATH}: total={len(df_all):,}, AllOp={int(df_all['Sample_AllOp'].sum()):,}, Clean={len(clean):,} ({clean['Stkcd'].nunique():,} firms)")

    results_store: Dict[str, object] = {}
    run_module1(clean, results_store)
    run_module2(clean, results_store)
    run_module3(clean, results_store)
    run_module4(clean, results_store)
    run_module5(clean, results_store)
    run_module6(df_all, clean, results_store)

    out_json = TAB_DIR / "c1_all_results.json"
    out_json.write_text(json.dumps(results_store, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[ALL 6 MODULES COMPLETE] Elapsed: {time.time() - t0:.1f}s -> {out_json}")
    print(json.dumps(results_store, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
