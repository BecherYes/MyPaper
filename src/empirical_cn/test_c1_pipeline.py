"""Comprehensive unit + regression-guard + end-to-end tests for Track C1 v3.0 (Route B) pipeline.

Runs 100% self-contained inside the sandbox (zero writes to data/ or results/tables_cn/), verifying:
1. Econometric estimators in `econ_utils.py`: FE OLS vs statsmodels, two-way clustering, IV-2SLS + AR 95% CI,
   exact Chamberlain Conditional FE Logit, tie-corrected MWU + firm-clustered univariate diff,
   Entropy Balancing, Fixed PSM (zero duplicate rows), Fully-Interacted Stacked Group Difference
   (exact match to subgroup b1 - b0), and Benjamini-Hochberg / Holm-Bonferroni corrections.
2. All 6 Phase-2 Bug Fixes:
   - ZERO NaN->0 silent conversion in `_safe_group_above_median`
   - Winsorize-before-lag identity (`Div_MK_Lag1 == lag(Div_MK)` to < 1e-12) & `AuditFail_AllOp_Lag1`
   - Tie-corrected MWU consistency with two-sided p-value
   - PSM unique rows & frequency weights (zero duplicate-row inflation)
   - Stacked fully-interacted firm-clustered diff exact equivalence to subgroup diff
   - Static Stata `run_c1_all.do` parity guard (no global `!missing(Div_MK)`, no `bdiff`, no `biprobit` in main).
3. Official CSMAR .xlsx stdlib parsers (`load_csmar_annual_inquiries`, `build_auditfirm_sanctions`).
4. Full end-to-end execution of v3.0 `01_prepare_c1_panel.main()` + `02_run_c1_empirical.main()` on synthetic data.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import econ_utils  # noqa: E402


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


prep_mod = _load_module("prep_c1", "01_prepare_c1_panel.py")
emp_mod = _load_module("emp_c1", "02_run_c1_empirical.py")


def _write_minimal_csmar_xlsx(path: Path, headers: list[str], rows: list[list[str]]) -> None:
    def _col_letter(idx: int) -> str:
        return chr(ord("A") + idx)

    all_rows = [headers, headers, headers] + rows
    xml_rows = []
    for r_i, r_vals in enumerate(all_rows, start=1):
        cells = []
        for c_i, val in enumerate(r_vals):
            ref = f"{_col_letter(c_i)}{r_i}"
            esc = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{esc}</t></is></c>')
        xml_rows.append(f'<row r="{r_i}">{"".join(cells)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(xml_rows)}</sheetData></worksheet>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def test_econ_utils_fe_twoway_iv_clogit_and_mwu() -> None:
    """Verify FE OLS, two-way clustering, IV-2SLS+AR CI, Conditional FE Logit, and tie-corrected MWU."""
    rng = np.random.default_rng(123)
    n_firms, n_yrs = 70, 6
    firms = np.repeat(np.arange(1, n_firms + 1), n_yrs)
    years = np.tile(np.arange(2018, 2018 + n_yrs), n_firms)
    audit_firms = (firms % 10) + 1
    n = len(firms)

    firm_fe = rng.normal(0, 1.0, n_firms)[firms - 1]
    yr_fe = rng.normal(0, 0.4, n_yrs)[years - 2018]
    u = rng.normal(0, 0.8, n)
    z1 = rng.normal(0, 1.0, n)
    z2 = rng.normal(0, 1.0, n)
    w = rng.normal(0, 1.0, n)
    x = 0.7 * z1 + 0.5 * z2 + 0.3 * w + 0.6 * u + 0.5 * firm_fe + rng.normal(0, 0.5, n)
    y = 1.5 * x - 0.8 * w + firm_fe + yr_fe + u
    p_bin = 1.0 / (1.0 + np.exp(-(0.8 * x - 0.4 * w + 0.7 * firm_fe + yr_fe)))
    y_bin = (rng.uniform(0, 1, n) < p_bin).astype(int)

    df = pd.DataFrame({
        "Stkcd": [f"{f:06d}" for f in firms],
        "Stkcd_num": firms,
        "Year": years,
        "AuditFirm_ID": audit_firms,
        "y": y,
        "y_bin": y_bin,
        "x": x,
        "w": w,
        "z1": z1,
        "z2": z2,
    })

    # 1. Exact check vs statsmodels OLS + cluster SE + manifest metadata
    r_py = econ_utils.run_fe_ols(df, "y", ["x", "w"], ["Stkcd_num", "Year"])
    X_sm = sm.add_constant(pd.concat([
        df[["x", "w"]],
        pd.get_dummies(df["Stkcd_num"], prefix="f", drop_first=True, dtype=float),
        pd.get_dummies(df["Year"], prefix="t", drop_first=True, dtype=float),
    ], axis=1))
    sm_res = sm.OLS(df["y"], X_sm).fit(cov_type="cluster", cov_kwds={"groups": df["Stkcd_num"]})
    assert abs(r_py["params"]["x"] - sm_res.params["x"]) < 1e-6
    assert abs(r_py["se"]["x"] - sm_res.bse["x"]) / sm_res.bse["x"] < 0.02
    assert len(r_py["sample_key_sha256"]) == 16 and np.isfinite(r_py["x0_within_sd"])

    # 2. Two-way clustering + binary LPM diagnostics (oob_rate & n_switchers)
    r_2w = econ_utils.run_fe_ols(df, "y_bin", ["x", "w"], ["Stkcd_num", "Year"], "Stkcd_num", cluster_col2="AuditFirm_ID")
    assert np.isfinite(r_2w["se"]["x"]) and r_2w["se"]["x"] > 0
    assert 0.0 <= r_2w["oob_rate"] <= 1.0 and r_2w["n_switchers"] > 10

    # 3. IV-2SLS recovers true slope + AR 95% CI contains 1.5
    r_iv = econ_utils.run_fe_iv2sls(df, "y", "x", ["z1", "z2"], ["w"], ["Stkcd_num", "Year"], compute_ar_ci=True)
    assert r_iv["kp_wald_f"] > 50.0 and r_iv["hansen_j_p"] > 0.05
    assert abs(r_iv["second_stage"]["params"]["x"] - 1.5) < 0.15
    assert r_iv["ar_ci95"][0] <= 1.5 <= r_iv["ar_ci95"][1], f"AR 95% CI missed true beta=1.5: {r_iv['ar_ci95']}"

    # 4. Exact Chamberlain Conditional FE Logit recovers positive slope on x
    r_cl = econ_utils.run_cond_logit_fe(df, "y_bin", ["x", "w"], group_col="Stkcd_num", year_col="Year")
    assert r_cl["n_switcher_firms"] == r_2w["n_switchers"]
    assert r_cl["params"]["x"] > 0.3 and r_cl["pvalues"]["x"] < 0.05

    # 5. Tie-corrected MWU on binary variable: z_mwu_tie MUST align closely with two-sided p_mwu_tie!
    df["grp"] = (df["x"] > df["x"].median()).astype(int)
    u_res = econ_utils.run_univariate_tie_corrected(df, "y_bin", "grp", cluster_col="Stkcd_num")
    # For a binary variable, exact tie-corrected MWU |z| matches two-sided normal p_mwu_tie closely
    from scipy import stats as sp_stats
    p_from_z = float(2.0 * sp_stats.norm.sf(abs(u_res["z_mwu_tie"])))
    assert abs(p_from_z - u_res["p_mwu_tie"]) < 0.02, f"MWU z/p mismatch: z={u_res['z_mwu_tie']}, p={u_res['p_mwu_tie']}"


def test_bug_fixes_nan_psm_and_stacked_diff() -> None:
    """Explicit regression guards for Bug #3 (PSM duplication), Bug #4 (NaN->0), and Bug #2 (Stacked Diff)."""
    rng = np.random.default_rng(77)
    n_firms, n_yrs = 80, 5
    firms = np.repeat(np.arange(1, n_firms + 1), n_yrs)
    years = np.tile(np.arange(2019, 2019 + n_yrs), n_firms)
    n = len(firms)

    # Bug #4 guard: NaN MUST stay NaN in _safe_group_above_median!
    vals = rng.normal(0, 1, n)
    vals[::10] = np.nan
    df_nan = pd.DataFrame({"Year": years, "AnalystCov": vals})
    hi = emp_mod._safe_group_above_median(df_nan, "AnalystCov", ["Year"])
    assert hi.isna().sum() == int(np.isnan(vals).sum()), "NaN values were silently converted to 0!"

    # Bug #3 guard: Fixed PSM returns UNIQUE row weights with zero duplication!
    w1 = rng.normal(0, 1, n)
    w2 = rng.normal(0, 1, n)
    prob_d = 1.0 / (1.0 + np.exp(-(0.4 * w1 - 0.3 * w2)))
    D = (rng.uniform(0, 1, n) < prob_d).astype(int)
    df_psm = pd.DataFrame({"Stkcd_num": firms, "Year": years, "D": D, "w1": w1, "w2": w2})

    w_nr, _, d_nr = econ_utils.run_psm_1to1(df_psm, "D", ["w1", "w2"], caliper=0.10, with_replacement=False, seed=42)
    assert w_nr.index.is_unique and (w_nr.dropna() == 1.0).all()
    assert d_nr["n_treated_matched"] == d_nr["n_unique_controls"]

    w_wr, _, d_wr = econ_utils.run_psm_1to1(df_psm, "D", ["w1", "w2"], caliper=0.10, with_replacement=True, seed=42)
    assert w_wr.index.is_unique, "Weighted PSM must return unique row weights, never duplicated rows!"
    assert abs(w_wr.loc[df_psm["D"] == 0].sum() - w_wr.loc[df_psm["D"] == 1].sum()) < 1e-8

    # Bug #2 guard: Fully-interacted stacked model MUST match subgroup b1 - b0 identically to < 1e-10!
    g = np.where((firms % 2) == 0, 1.0, 0.0)
    g[::25] = np.nan  # ensure NaNs are cleanly dropped rather than converted to 0!
    x = rng.normal(0, 1, n)
    y = 0.5 * x + 0.8 * np.nan_to_num(g) * x - 0.3 * w1 + rng.normal(0, 0.5, n)
    df_h = pd.DataFrame({"Stkcd_num": firms, "Year": years, "g": g, "x": x, "w1": w1, "y": y})
    res_h = econ_utils.run_stacked_fully_interacted_diff(df_h, "g", "y", "x", ["w1"], ["Stkcd_num", "Year"], "Stkcd_num")
    si = res_h["stacked_full_int"]
    assert abs(si["b_diff"] - si["subgroup_raw_diff_check"]) < 1e-10, (
        f"Stacked diff {si['b_diff']} != subgroup diff {si['subgroup_raw_diff_check']}"
    )
    assert res_h["n_common"] == int(np.isfinite(g).sum())

    # Multiple-testing adjustments monotonicity check
    ps = [0.004, 0.03, 0.25, 0.70]
    qs = econ_utils.benjamini_hochberg_adjust(ps)
    hs = econ_utils.holm_bonferroni_adjust(ps)
    assert all(q >= p for q, p in zip(qs, ps)) and all(h >= q for h, q in zip(hs, qs))


def test_csmar_parsers_and_stata_parity_static() -> None:
    """Verify CSMAR stdlib xlsx parsers and static Python-Stata parity of run_c1_all.do."""
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        inq_xlsx = tdir / "cms_inq.xlsx"
        _write_minimal_csmar_xlsx(
            inq_xlsx,
            ["EventID", "Symbol", "ShortName", "InquiryTitle", "InquiryDate", "No", "InquiryType", "H", "I", "J", "K", "L", "QuestionNum"],
            [
                ["1", "000002", "万科A", "关于对万科2024年年报的问询函", "2025-05-10", "x", "1.0", "", "", "", "", "", "8"],
                ["2", "000005", "星源", "关于对星源2024年半年报的问询函", "2024-09-25", "x", "2.0", "", "", "", "", "", "5"],
                ["3", "000007", "全新好", "关于并购重组事项的问询函", "2024-08-10", "x", "10.0", "", "", "", "", "", "4"],
            ],
        )
        orig_inq = prep_mod.CMS_INQ_XLSX
        try:
            prep_mod.CMS_INQ_XLSX = inq_xlsx
            agg = prep_mod.load_csmar_annual_inquiries()
        finally:
            prep_mod.CMS_INQ_XLSX = orig_inq
        assert len(agg) == 1 and agg.iloc[0]["Stkcd"] == "000002" and int(agg.iloc[0]["Year"]) == 2024

    # Static parity audit of run_c1_all.do (Bug #6 guards!)
    do_txt = (SRC_DIR / "run_c1_all.do").read_text(encoding="utf-8")
    assert "keep if KAM_Num >= 1 & !missing(Div_MK)" not in do_txt, "Stata must NOT globally drop missing Div_MK!"
    assert "bdiff " not in do_txt, "Unclustered bdiff must be replaced by stacked firm-clustered model!"
    assert "biprobit " not in do_txt, "Poirier biprobit must be removed from main script!"
    assert "vce(cluster Stkcd_num AuditFirm_ID)" in do_txt, "Two-way firm×auditfirm clustering missing in Stata!"
    assert "clogit " in do_txt, "Conditional FE Logit missing in Stata!"
    assert "noreplacement" in do_txt, "Without-replacement PSM missing in Stata!"
    assert "SOE" in do_txt and "Inq_Curr_QCount" in do_txt, "Table 1A missing SOE / Inq_Curr_QCount in Stata!"


def test_full_end_to_end_pipeline_v3_synthetic() -> None:
    """End-to-end synthetic run of v3.0 01_prepare_c1_panel.py + 02_run_c1_empirical.py."""
    rng = np.random.default_rng(2026)
    n_firms = 90
    years = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]
    dim = 32
    audit_firms = ["立信", "天健", "大华", "容诚", "毕马威华振", "中审众环"]
    provinces = ["北京市", "上海市", "浙江省", "广东省", "江苏省"]
    inds = ["C39", "C27", "I65", "F51"]
    majors = {"C39": "C", "C27": "C", "I65": "I", "F51": "F"}
    cpa_pool = [f"CARD:师{k}|198{k%9}|201{k%5}|男" for k in range(36)]

    panel_rows, gov_rows, mda_meta, kam_meta, mda_embs, kam_embs = [], [], [], [], [], []
    topic_proto = rng.normal(0, 1.0, (4, dim)).astype(np.float32)
    topic_proto /= np.linalg.norm(topic_proto, axis=1, keepdims=True)

    for i in range(1, n_firms + 1):
        stk = f"{i:06d}"
        ind = inds[i % len(inds)]
        maj = majors[ind]
        prov = provinces[(i // 2) % len(provinces)]
        af = audit_firms[(i // 3) % len(audit_firms)]
        big4 = 1 if af == "毕马威华振" else 0
        top8 = 1 if af in {"毕马威华振", "立信", "天健", "大华", "容诚"} else 0
        for y in years:
            cpa1 = cpa_pool[(i + y) % len(cpa_pool)]
            cpa2 = cpa_pool[(i * 3 + 5) % len(cpa_pool)]
            clean_op = 0 if (i % 17 == 0 and y == 2021) else 1
            op_code = 0 if clean_op == 1 else 2
            # Create 2 risk MD&A segments + 2 KAMs
            for s_i in range(2):
                v = rng.normal(0.5, 1.0, dim).astype(np.float32)
                mda_embs.append(v / np.linalg.norm(v))
                mda_meta.append({"Stkcd": stk, "Year": y, "is_risk_segment": 1, "risk_weight": 0.5})
            for k_i in range(2):
                tid = (i + k_i) % 4
                kv = 0.6 * topic_proto[tid] + 0.8 * rng.normal(-0.2, 1.0, dim).astype(np.float32)
                kam_embs.append(kv / np.linalg.norm(kv))
                kam_meta.append({"Stkcd": stk, "Year": y, "AuditFirmNorm": af, "CSRC_Ind": ind, "topic_id": tid})

            fail_v = int(rng.uniform() < 0.14)
            fail_r = int(rng.uniform() < 0.05)
            af_all = int(fail_v == 1 or fail_r == 1)
            panel_rows.append({
                "Stkcd": stk, "Stkcd_num": i, "Year": y, "CSRC_Ind": ind, "CSRC_Major": maj,
                "Province": prov, "AuditFirmNorm": af, "IsST": 0, "KAM_Num": 2,
                "CleanOpinion": clean_op, "opinion_code": op_code,
                "Fail_Viol_AllOp": fail_v, "Fail_Restate_AllOp": fail_r,
                "Fail_Viol": float(fail_v) if clean_op == 1 else np.nan,
                "Fail_Restate": float(fail_r) if clean_op == 1 else np.nan,
                "AuditFail": float(af_all) if clean_op == 1 else np.nan,
                "Div_MK": float(rng.normal()), "RawDiv": float(rng.uniform(0.5, 0.95)),
                "Div_MK_lagpeer": float(rng.normal()), "Rho_Self_Mean": 0.3, "Rho_Peer_Mean": 0.4, "Spec_Energy_Mean": 0.6,
                "Abs_DA": abs(float(rng.normal(0, 0.05))), "DA_MJones": float(rng.normal(0, 0.05)),
                "AbTone_MDA": float(rng.normal(0, 0.1)), "Tone_MDA": float(rng.normal(0, 0.1)),
                "TFIDF_Sim": float(rng.uniform(0.05, 0.3)), "KAM_Len": float(rng.normal(7.0, 0.4)),
                "KAM_ProcVerb_Density": float(rng.uniform(0.01, 0.05)),
                "Size": float(rng.normal(22.5, 1.2)), "Lev": float(rng.uniform(0.2, 0.7)),
                "ROA": float(rng.normal(0.04, 0.05)), "Loss": int(rng.uniform() < 0.15),
                "Growth": float(rng.normal(0.1, 0.2)), "InvRec": float(rng.uniform(0.05, 0.4)),
                "CashRatio": float(rng.uniform(0.05, 0.3)), "OCF": float(rng.normal(0.05, 0.06)),
                "Top1": float(rng.uniform(0.15, 0.55)), "Indep": float(rng.uniform(0.33, 0.5)),
                "Dual": int(rng.uniform() < 0.3), "Big4": big4, "Top8_Auditor": top8,
                "Auditor_IndSpec": int(rng.uniform() < 0.2), "Tenure": float(np.log1p(rng.integers(1, 6))),
                "Switch": int(rng.uniform() < 0.1), "LnFee": float(rng.normal(14.0, 0.5)),
                "IC_Weakness": int(rng.uniform() < 0.03), "ClientImp": float(rng.uniform(0.01, 0.2)),
                "AuditLag": float(rng.normal(95, 15)), "AbLag": float(rng.normal(0, 10)),
                "InstHold": np.nan if (i % 20 == 0) else float(rng.uniform(0.1, 0.7)),
                "AnalystCov": np.nan if (i % 15 == 0) else float(rng.uniform(0.0, 3.0)),
                "Inq_Curr_Flag": int(rng.uniform() < 0.12), "Inq_Curr_QCount": float(rng.integers(0, 5)),
                "Prov_Enforce_Intensity": float(rng.uniform(0.05, 0.2)), "Media_Neg_Count": float(rng.uniform(1, 5)),
                "IV1_CPAPeerDiv": np.nan, "IV2_ProvFirmPeerDiv": np.nan, "Spillover_PeerInq_Lag1": np.nan,
                "MandatoryRot_Event": 0, "MandatoryRot_Post": 0, "EventTime_Rot": np.nan,
            })
            gov_rows.append({
                "Stkcd": stk, "Year": y, "Signer1_UID": cpa1, "Signer2_UID": cpa2,
                "Inq_Curr_AnnounceDate": f"{y+1}-05-15", "inq_lag1_flag": int(rng.uniform() < 0.12),
                "inq_lag12_flag": int(rng.uniform() < 0.18), "AuditFirmNorm": af, "Province": prov,
                "AuditFee_num": float(np.exp(14.0)), "OpinionRaw": "标准无保留意见" if clean_op == 1 else "保留意见",
            })

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        p_emb = tdir / "panel_c1.parquet"
        p_gov = tdir / "gov.parquet"
        p_mda = tdir / "mda.parquet"
        p_kam = tdir / "kam.parquet"
        p_soe = tdir / "soe.parquet"
        p_me = tdir / "mda.npy"
        p_ke = tdir / "kam.npy"
        p_inq = tdir / "inq.xlsx"
        p_pun = tdir / "pun.xlsx"
        out_tab = tdir / "tables_cn"
        out_fig = tdir / "figures_cn"
        out_pcn = tdir / "paper_cn"
        out_pcn.mkdir()

        pd.DataFrame(panel_rows).to_parquet(p_emb, index=False)
        pd.DataFrame(gov_rows).to_parquet(p_gov, index=False)
        pd.DataFrame(mda_meta).to_parquet(p_mda, index=False)
        pd.DataFrame(kam_meta).to_parquet(p_kam, index=False)
        pd.DataFrame([
            {"Stkcd": f"{i:06d}", "Year": y, "SOE": float(i % 2) if i % 11 != 0 else np.nan, "SOE_Source": "TEST"}
            for i in range(1, n_firms + 1) for y in years
        ]).to_parquet(p_soe, index=False)
        np.save(p_me, np.vstack(mda_embs).astype(np.float16))
        np.save(p_ke, np.vstack(kam_embs).astype(np.float16))
        _write_minimal_csmar_xlsx(p_inq, ["A", "Symbol", "C", "Title", "Date", "F", "Type", "H", "I", "J", "K", "L", "Q"], [])
        _write_minimal_csmar_xlsx(p_pun, ["A", "B", "C", "FullName", "E", "Symbol", "DeclareDate", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "Party"], [])

        # Monkey-patch paths into temp dir
        orig_prep = (
            prep_mod.EMB_PANEL, prep_mod.RAW_MDA_EMB, prep_mod.RAW_KAM_EMB,
            prep_mod.MDA_SEG_PATH, prep_mod.KAM_ITEM_PATH, prep_mod.FIN_PANEL, prep_mod.GOV_PANEL,
            prep_mod.CMS_INQ_XLSX, prep_mod.CMS_PUNISH_XLSX, prep_mod.SOE_PANEL,
            prep_mod.OUT_DIR, prep_mod.PHASE0_FY, prep_mod.PHASE0_EV,
        )
        orig_emp = (emp_mod.PANEL_PATH, emp_mod.PHASE1_JSON, emp_mod.TAB_DIR, emp_mod.APP_DIR, emp_mod.FIG_DIR, emp_mod.PAPER_CN_DIR)
        try:
            prep_mod.EMB_PANEL, prep_mod.RAW_MDA_EMB, prep_mod.RAW_KAM_EMB = p_emb, p_me, p_ke
            prep_mod.MDA_SEG_PATH, prep_mod.KAM_ITEM_PATH = p_mda, p_kam
            prep_mod.FIN_PANEL, prep_mod.GOV_PANEL = tdir / "no_fin.parquet", p_gov
            prep_mod.CMS_INQ_XLSX, prep_mod.CMS_PUNISH_XLSX, prep_mod.SOE_PANEL = p_inq, p_pun, p_soe
            prep_mod.OUT_DIR = out_tab
            prep_mod.PHASE0_FY, prep_mod.PHASE0_EV = tdir / "no_p0_fy.parquet", tdir / "no_p0_ev.parquet"
            prep_mod.main()

            # Verify Bug Fix #5: exact winsorize-before-lag identity & AuditFail_AllOp_Lag1
            out_df = pd.read_parquet(out_tab / "c1_analysis_panel.parquet")
            audit_j = json.loads((out_tab / "00_data_audit_summary.json").read_text(encoding="utf-8"))
            assert audit_j["lag1_max_abs_diff_vs_shift"] < 1e-12, "Post-lag winsorization bug detected!"
            # Verify prior non-clean opinion row does NOT produce NaN in next year's AuditFail_Lag1!
            nonclean_stks = out_df.loc[(out_df["CleanOpinion"] == 0) & (out_df["Year"] == 2021), "Stkcd"].unique()
            next_yr_lags = out_df.loc[(out_df["Stkcd"].isin(nonclean_stks)) & (out_df["Year"] == 2022), "AuditFail_Lag1"]
            assert next_yr_lags.notna().all(), "AuditFail_Lag1 dropped prior non-clean opinion firms!"
            assert (out_tab / "c1_analysis_panel.dta").exists()

            # Run 02_run_c1_empirical end-to-end
            emp_mod.PANEL_PATH = out_tab / "c1_analysis_panel.parquet"
            emp_mod.PHASE1_JSON = tdir / "no_p1.json"
            emp_mod.TAB_DIR = out_tab
            emp_mod.APP_DIR = out_tab / "appendix"
            emp_mod.FIG_DIR = out_fig
            emp_mod.PAPER_CN_DIR = out_pcn
            emp_mod.main()

            for expected in [
                out_tab / "table1a_descriptive_stats.md",
                out_tab / "table1b_univariate_tests.md",
                out_tab / "table2a_correlations.md",
                out_tab / "table3a_baseline_and_narrow.md",
                out_tab / "table3b_nonlinear_and_twoway.md",
                out_tab / "table4_geometry_and_directions.md",
                out_tab / "table5_inquiry_crisis_and_pit.md",
                out_tab / "table6a_correlates_and_conditions.md",
                out_tab / "table6b_het_auditfail.md",
                out_tab / "table6c_het_failviol.md",
                out_tab / "appendix/app_a1_balance_ebal_psm.md",
                out_tab / "appendix/app_a2_iv_sensitivity.md",
                out_tab / "appendix/app_a3_robustness_checks.md",
                out_tab / "replication_audit_manifest.json",
                out_fig / "fig1_pseudo_pairing_and_trend.png",
                out_fig / "fig2_heterogeneity_diff_forest.png",
                out_pcn / "fig2_heterogeneity_diff_forest.png",
            ]:
                assert expected.exists(), f"Missing expected output: {expected}"
        finally:
            (
                prep_mod.EMB_PANEL, prep_mod.RAW_MDA_EMB, prep_mod.RAW_KAM_EMB,
                prep_mod.MDA_SEG_PATH, prep_mod.KAM_ITEM_PATH, prep_mod.FIN_PANEL, prep_mod.GOV_PANEL,
                prep_mod.CMS_INQ_XLSX, prep_mod.CMS_PUNISH_XLSX, prep_mod.SOE_PANEL,
                prep_mod.OUT_DIR, prep_mod.PHASE0_FY, prep_mod.PHASE0_EV,
            ) = orig_prep
            (emp_mod.PANEL_PATH, emp_mod.PHASE1_JSON, emp_mod.TAB_DIR, emp_mod.APP_DIR, emp_mod.FIG_DIR, emp_mod.PAPER_CN_DIR) = orig_emp


if __name__ == "__main__":
    for fn in (
        test_econ_utils_fe_twoway_iv_clogit_and_mwu,
        test_bug_fixes_nan_psm_and_stacked_diff,
        test_csmar_parsers_and_stata_parity_static,
        test_full_end_to_end_pipeline_v3_synthetic,
    ):
        print(f"Running {fn.__name__}...")
        fn()
        print(f"[PASS] {fn.__name__}")
    print("\nALL 4 TEST SUITES PASSED!")
