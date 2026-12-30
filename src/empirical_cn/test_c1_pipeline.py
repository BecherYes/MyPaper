"""Comprehensive unit + end-to-end integration tests for C1-1 empirical pipeline (v2.0).

Runs 100% self-contained inside the sandbox (zero writes to data/ or results/tables_cn/),
verifying:
1. Mathematical properties of v2.0 Peer-Boilerplate-Decoupled Div_MK (exact boilerplate nulling,
   zero self-copy norm collapse, lagged t-1 peer anchor, alignment guard).
2. Official CSMAR .xlsx stdlib parsers (`load_csmar_annual_inquiries`, `build_auditfirm_sanctions`)
   including focal-firm exclusion, inlineStr parsing, and 2024 annual report regex handling.
3. Intact CARD UID IV & spillover reconstruction (no pipe-delimiter pollution, strict non-same-ind
   and disjoint-CPA enforcement, timing cutoff).
4. Econometric estimators in `econ_utils.py` cross-checked against `statsmodels` & synthetic DGPs.
5. Full end-to-end execution of `01_prepare_c1_panel.main()` + `02_run_c1_empirical.main()`
   on a realistic 120-firm × 6-year synthetic panel (verifying Parquet, Stata .dta <=32-char cols,
   all 17 three-line tables in 4 formats, 2 figures in PDF/PNG, and JSON summary).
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
    """Create a valid minimal CSMAR-style .xlsx using inlineStr cells (3 header rows + data)."""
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


def test_econ_utils_vs_statsmodels_and_iv_dgp() -> None:
    """Verify run_fe_ols matches statsmodels OLS+FE+Cluster SE and run_fe_iv2sls recovers true slope."""
    rng = np.random.default_rng(123)
    n_firms, n_yrs = 60, 6
    firms = np.repeat(np.arange(1, n_firms + 1), n_yrs)
    years = np.tile(np.arange(2018, 2018 + n_yrs), n_firms)
    n = len(firms)

    firm_fe = rng.normal(0, 1.0, n_firms)[firms - 1]
    yr_fe = rng.normal(0, 0.5, n_yrs)[years - 2018]
    u = rng.normal(0, 0.8, n)
    z1 = rng.normal(0, 1.0, n)
    z2 = rng.normal(0, 1.0, n)
    w = rng.normal(0, 1.0, n)
    x = 0.7 * z1 + 0.5 * z2 + 0.3 * w + 0.6 * u + 0.5 * firm_fe + rng.normal(0, 0.5, n)
    y = 1.5 * x - 0.8 * w + firm_fe + yr_fe + u

    df = pd.DataFrame({"Stkcd_num": firms, "Year": years, "y": y, "x": x, "w": w, "z1": z1, "z2": z2})

    # 1. Exact check of run_fe_ols vs statsmodels OLS with explicit FE dummies
    r_py = econ_utils.run_fe_ols(df, "y", ["x", "w"], ["Stkcd_num", "Year"])
    X_sm = pd.concat(
        [
            df[["x", "w"]],
            pd.get_dummies(df["Stkcd_num"], prefix="f", drop_first=True, dtype=float),
            pd.get_dummies(df["Year"], prefix="t", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    X_sm = sm.add_constant(X_sm)
    sm_res = sm.OLS(df["y"], X_sm).fit(cov_type="cluster", cov_kwds={"groups": df["Stkcd_num"]})

    assert abs(r_py["params"]["x"] - sm_res.params["x"]) < 1e-6, "FE OLS coef mismatch!"
    assert abs(r_py["params"]["w"] - sm_res.params["w"]) < 1e-6, "FE OLS control coef mismatch!"
    # Small-sample SE factor check (within 1.5% due to exact reghdfe vs statsmodels dof)
    assert abs(r_py["se"]["x"] - sm_res.bse["x"]) / sm_res.bse["x"] < 0.02, "FE OLS cluster SE mismatch!"

    # 2. IV-2SLS recovers true causal slope 1.5 (unlike biased OLS ~1.8+)
    r_iv = econ_utils.run_fe_iv2sls(df, "y", "x", ["z1", "z2"], ["w"], ["Stkcd_num", "Year"])
    assert r_iv["kp_wald_f"] > 50.0, f"Expected strong KP F, got {r_iv['kp_wald_f']}"
    assert r_iv["hansen_j_p"] > 0.05, f"Valid IVs should pass Hansen J, got p={r_iv['hansen_j_p']}"
    assert abs(r_iv["second_stage"]["params"]["x"] - 1.5) < 0.15, (
        f"2SLS failed to recover true beta=1.5: got {r_iv['second_stage']['params']['x']}"
    )
    assert abs(r_iv["second_stage"]["params"]["x"] - 1.5) < abs(r_py["params"]["x"] - 1.5)

    # 3. Entropy balancing matches mean within 1e-4%
    df["D"] = (df["x"] > df["x"].median()).astype(int)
    w_eb, bal = econ_utils.compute_entropy_balancing_weights(df, "D", ["w", "z1"], match_variance=True)
    assert bal["StdDiff_EB_Pct"].abs().max() < 1e-3, f"EB balance failed: {bal}"
    assert np.isfinite(w_eb).all()

    # 4. Fisher permutation on sparse time-varying group (NO firm has mean(g) >= 0.5, yet spans multiple years!)
    # Old modal-firm collapse produced empty m1; new year-stratified permutation preserves exact N1!
    df["sparse_tv"] = ((df["Year"] + df["Stkcd_num"]) % 3 == 0).astype(int)  # 2/6 = 33.3% per firm => modal firm_g is ALL zeros!
    obs_d, p_f = econ_utils.fisher_permutation_diff_test(
        df, "sparse_tv", "y", "x", ["x", "w"], ["Stkcd_num", "Year"], n_perm=50, seed=7
    )
    assert np.isfinite(obs_d) and 0.0 < p_f <= 1.0, f"Sparse time-varying Fisher test failed: {obs_d}, {p_f}"
    print("[PASS] test_econ_utils_vs_statsmodels_and_iv_dgp")


def test_csmar_parsers_and_edge_cases() -> None:
    """Test stdlib CSMAR xlsx parsers for annual inquiries (incl. 2024) and audit-firm sanctions."""
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        inq_xlsx = tdir / "cms_inq.xlsx"
        _write_minimal_csmar_xlsx(
            inq_xlsx,
            ["EventID", "Symbol", "ShortName", "InquiryTitle", "InquiryDate", "No", "InquiryType", "H", "I", "J", "K", "L", "QuestionNum"],
            [
                ["1", "000002", "万科A", "关于对万科2024年年报的问询函", "2025-05-10", "x", "1.0", "", "", "", "", "", "8"],
                ["2", "000002", "万科A", "关于2024年报二次问询函", "2025-06-12", "x", "1.0", "", "", "", "", "", "4"],
                ["3", "600000", "浦发", "关于重大资产重组关注函", "2025-05-15", "x", "4.0", "", "", "", "", "", "5"],
                ["4", "", "空代码", "2024年年报问询函", "2025-05-01", "x", "1.0", "", "", "", "", "", "2"],
                ["5", "000001", "平安", "关于对平安年度报告的问询函", "2024-06-01", "x", "1.0", "", "", "", "", "", "6"],
                # Explicit regression guards: semi-annual (Type 2.0 / "半年报" / "半年度报告") & Type 10.0 MUST be rejected!
                ["6", "000005", "星源", "关于对星源2024年半年报的问询函", "2024-09-25", "x", "2.0", "", "", "", "", "", "5"],
                ["7", "000006", "振业", "关于对振业2024年半年度报告的问询函", "2024-09-26", "x", "2.0", "", "", "", "", "", "3"],
                ["8", "000007", "全新好", "关于并购重组事项的问询函", "2024-08-10", "x", "10.0", "", "", "", "", "", "4"],
                ["9", "000008", "神州", "关于对神州2024年半年度报告的问询函", "2024-09-20", "x", "3.0", "", "", "", "", "", "2"],
            ],
        )
        orig_inq = prep_mod.CMS_INQ_XLSX
        try:
            prep_mod.CMS_INQ_XLSX = inq_xlsx
            agg = prep_mod.load_csmar_annual_inquiries()
        finally:
            prep_mod.CMS_INQ_XLSX = orig_inq

        assert len(agg) == 2, f"Expected exactly 2 valid annual inquiries (rejecting semi-annual & Type 10), got {len(agg)}: {agg}"
        r_vk = agg[(agg["Stkcd"] == "000002") & (agg["Year"] == 2024)].iloc[0]
        assert int(r_vk["cms_inq_flag"]) == 1
        assert float(r_vk["cms_inq_qcount"]) == 12.0  # 8 + 4 summed
        assert r_vk["cms_inq_date"] == "2025-05-10"
        # Fallback date-1 for title without explicit year
        r_pa = agg[(agg["Stkcd"] == "000001") & (agg["Year"] == 2023)].iloc[0]
        assert int(r_pa["cms_inq_flag"]) == 1

        # Audit-firm sanctions: focal firm MUST be excluded!
        pun_xlsx = tdir / "cms_pun.xlsx"
        _write_minimal_csmar_xlsx(
            pun_xlsx,
            ["A", "B", "C", "FullName", "E", "Symbol", "DeclareDate", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "Party"],
            [
                ["1", "", "", "甲公司", "", "000001", "2022-08-01", "", "", "", "", "", "", "", "", "", "", "立信会计师事务所(特殊普通合伙)"],
                ["2", "", "", "乙公司", "", "000002", "2022-09-01", "", "", "", "", "", "", "", "", "", "", "非审计中介机构"],
                ["3", "", "", "丙公司", "", "000003", "2022-10-01", "", "", "", "", "", "", "", "", "", "", "天职国际会计师事务所"],
            ],
        )
        test_panel = pd.DataFrame({
            "Stkcd": ["000001", "000002", "000004"],
            "Year": [2022, 2022, 2022],
            "AuditFirmNorm": ["立信", "立信", "天职国际"],
        })
        orig_pun = prep_mod.CMS_PUNISH_XLSX
        try:
            prep_mod.CMS_PUNISH_XLSX = pun_xlsx
            s_flag, s_cnt, n_ev = prep_mod.build_auditfirm_sanctions(test_panel)
        finally:
            prep_mod.CMS_PUNISH_XLSX = orig_pun

        assert n_ev == 2
        assert s_flag.tolist() == [0, 1, 1], f"Focal client 000001 must be excluded! Got {s_flag}"
        assert s_cnt[0] == 0.0 and s_cnt[1] > 0.0
    print("[PASS] test_csmar_parsers_and_edge_cases")


def test_full_end_to_end_pipeline_synthetic() -> None:
    """Run 01_prepare_c1_panel.main() and 02_run_c1_empirical.main() end-to-end on synthetic panel."""
    rng = np.random.default_rng(2026)
    n_firms = 120
    years = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]
    dim = 64

    audit_firms = ["立信", "天健", "大华", "容诚", "毕马威华振", "中审众环"]
    provinces = ["北京市", "上海市", "浙江省", "广东省", "江苏省"]
    inds = ["C39", "C27", "I65", "F51", "K70", "M74"]
    majors = {"C39": "C", "C27": "C", "I65": "I", "F51": "F", "K70": "K", "M74": "M"}

    # Assign persistent firm characteristics + CPA pools (with CARD|pipe|format to verify no pipe-split bug!)
    cpa_pool = [f"CARD:审计师{k}|198{k%9}|201{k%5}|{'男' if k%2==0 else '女'}" for k in range(45)]
    firm_ind = {f"{i:06d}": inds[i % len(inds)] for i in range(1, n_firms + 1)}
    firm_prov = {f"{i:06d}": provinces[(i // 2) % len(provinces)] for i in range(1, n_firms + 1)}
    firm_af = {f"{i:06d}": audit_firms[(i // 3) % len(audit_firms)] for i in range(1, n_firms + 1)}
    firm_rot_yr = {f"{i:06d}": (2020 + (i % 3)) if i % 2 == 0 else None for i in range(1, n_firms + 1)}

    panel_rows = []
    gov_rows = []
    mda_meta_rows = []
    kam_meta_rows = []
    mda_embs = []
    kam_embs = []

    # Topic boilerplate prototypes
    topic_proto = rng.normal(0, 1.0, (4, dim)).astype(np.float32)
    topic_proto /= np.linalg.norm(topic_proto, axis=1, keepdims=True)

    for i in range(1, n_firms + 1):
        stk = f"{i:06d}"
        ind = firm_ind[stk]
        maj = majors[ind]
        prov = firm_prov[stk]
        af = firm_af[stk]
        big4 = 1 if af == "毕马威华振" else 0
        top8 = 1 if af in {"毕马威华振", "立信", "天健", "大华", "容诚"} else 0
        f_latent_risk = rng.normal(0, 0.5)
        rot_yr = firm_rot_yr[stk]

        for y in years:
            # Assign 2 CPAs per firm-year (ensure multi-client CPAs across industries)
            cpa1 = cpa_pool[(i + (y >= (rot_yr or 9999)) * 7) % len(cpa_pool)]
            cpa2 = cpa_pool[(i * 3 + 5) % len(cpa_pool)]
            switch = 1 if (y == 2021 and i % 10 == 0) else 0
            ev_time = (y - rot_yr) if rot_yr is not None else np.nan
            rot_ev = 1 if (rot_yr is not None and y == rot_yr) else 0
            rot_post = 1 if (rot_yr is not None and y >= rot_yr) else 0
            clean_op = 0 if (i % 19 == 0 and y == 2022) else 1
            op_code = 0 if clean_op == 1 else 1
            is_st = 1 if i == n_firms else 0
            size = 22.0 + 0.8 * (i % 5) + rng.normal(0, 0.3)
            lev = float(np.clip(0.45 + 0.1 * rng.normal(), 0.1, 0.9))
            roa = float(rng.normal(0.04, 0.06))
            loss = 1 if roa < 0 else 0
            fee_num = float(np.exp(13.5 + 0.3 * (size - 22.0) + 0.3 * big4 + rng.normal(0, 0.25)))
            ln_fee = float(np.log(fee_num))
            ab_tone = float(rng.normal(0, 0.15))

            # Build 3 MDA risk segments & 2 KAM items with realistic signal:
            # Higher latent risk -> lower MDA-KAM alignment -> higher Div_MK -> higher AuditFail
            base_v = rng.normal(0, 1.0, dim).astype(np.float32)
            base_v /= np.linalg.norm(base_v)
            align_strength = float(np.clip(0.45 - 0.15 * f_latent_risk - 0.10 * ab_tone + 0.08 * rot_ev, 0.05, 0.85))
            for m_idx in range(3):
                v_m = base_v + 0.35 * rng.normal(0, 1.0, dim).astype(np.float32)
                v_m /= np.linalg.norm(v_m)
                mda_embs.append(v_m.astype(np.float16))
                mda_meta_rows.append((stk, y, 1, 1.0 / 3.0))
            kam_cnt = 1 + ((i + y) % 3)
            for k_idx in range(kam_cnt):
                tp = (i + k_idx) % 4
                v_k = align_strength * base_v + 0.55 * topic_proto[tp] + 0.45 * rng.normal(0, 1.0, dim).astype(np.float32)
                v_k /= np.linalg.norm(v_k)
                kam_embs.append(v_k.astype(np.float16))
                kam_meta_rows.append((stk, y, af, ind, tp))

            # Binary outcomes driven by latent risk (so AuditFail & Fail_Viol have ~15% base rate)
            p_vio = 1.0 / (1.0 + np.exp(-(-1.8 + 0.9 * f_latent_risk + 0.4 * loss - 0.5 * big4)))
            p_res = 1.0 / (1.0 + np.exp(-(-2.4 + 0.6 * f_latent_risk + 0.3 * loss)))
            f_vio_all = int(rng.random() < p_vio)
            f_res_all = int(rng.random() < p_res)
            f_vio = f_vio_all if clean_op == 1 else 0
            f_res = f_res_all if clean_op == 1 else 0
            af_clean = int(f_vio == 1 or f_res == 1)

            inq_crid = int(rng.random() < (0.10 if y <= 2023 else 0.0))
            inq_dt = f"{y + 1}-05-15" if inq_crid == 1 else ""

            panel_rows.append({
                "Stkcd": stk, "Stkcd_num": i, "Year": y,
                "CSRC_Ind": ind, "CSRC_Major": maj, "Province": prov, "AuditFirmNorm": af,
                "IsST": is_st, "CleanOpinion": clean_op, "opinion_code": op_code,
                "KAM_Num": kam_cnt, "KAM_Len": float(6.8 + rng.normal(0, 0.25)),
                "KAM_ProcVerb_Density": float(3.2 + rng.normal(0, 0.5)),
                "Div_MK": float(rng.normal(0, 1)), "RawDiv": float(0.95), "Div_MK_lagpeer": float(rng.normal(0, 1)),
                "Rho_Self_Mean": float(0.0 if y == 2017 else 0.75),
                "Rho_Peer_Mean": float(0.45 if y == 2017 else 0.12),
                "Spec_Energy_Mean": float(0.55 if y == 2017 else 0.13),
                "Fail_Restate": f_res, "Fail_Viol": f_vio, "AuditFail": af_clean,
                "Fail_Restate_AllOp": f_res_all, "Fail_Viol_AllOp": f_vio_all,
                "Restate_ProfitDown_Mag": float(rng.random() * 0.05 if f_res == 1 else 0.0),
                "Abs_DA": float(abs(rng.normal(0.05, 0.03))), "DA_MJones": float(rng.normal(0, 0.05)),
                "AbTone_MDA": ab_tone, "Tone_MDA": float(ab_tone + 0.05), "TFIDF_Sim": float(np.clip(0.12 + rng.normal(0, 0.04), 0.01, 0.6)),
                "Size": size, "Lev": lev, "ROA": roa, "Loss": loss,
                "Growth": float(rng.normal(0.1, 0.2)), "InvRec": float(np.clip(0.25 + rng.normal(0, 0.08), 0.01, 0.8)),
                "CashRatio": float(np.clip(0.15 + rng.normal(0, 0.05), 0.01, 0.6)), "OCF": float(rng.normal(0.05, 0.06)),
                "Top1": float(np.clip(0.35 + rng.normal(0, 0.12), 0.05, 0.8)),
                "Indep": float(np.clip(0.37 + rng.normal(0, 0.04), 0.25, 0.6)),
                "Dual": int(rng.random() < 0.3), "Big4": big4, "Top8_Auditor": top8,
                "Auditor_IndSpec": int(rng.random() < 0.35),
                "Tenure": float(np.log1p(1 + (y - 2017) % 5)), "Switch": switch, "LnFee": ln_fee,
                "IC_Weakness": int(rng.random() < 0.08),
                "ClientImp": float(np.clip(rng.uniform(0.001, 0.05), 0.0005, 0.5)),
                "AuditLag": float(100 + rng.normal(0, 12)), "AbLag": float(rng.normal(0, 10)),
                "InstHold": float(np.clip(0.4 + rng.normal(0, 0.15), 0.0, 0.95)),
                "AnalystCov": float(np.log1p(rng.poisson(8))),
                "Inq_Curr_Flag": inq_crid, "Inq_Curr_QCount": float(inq_crid * 6),
                "MandatoryRot_Event": rot_ev, "MandatoryRot_Post": rot_post, "EventTime_Rot": ev_time,
                "Prov_Enforce_Intensity": float(np.clip(0.05 + 0.02 * (i % 5) + rng.normal(0, 0.01), 0.01, 0.2)),
                "Media_Neg_Count": float(np.log1p(rng.poisson(4))),
                "IV1_CPAPeerDiv": np.nan, "IV2_ProvFirmPeerDiv": np.nan, "Spillover_PeerInq_Lag1": 0.0,
            })
            gov_rows.append({
                "Stkcd": stk, "Year": y, "Signer1_UID": cpa1, "Signer2_UID": cpa2,
                "Inq_Curr_AnnounceDate": inq_dt, "inq_lag1_flag": 0, "inq_lag12_flag": 0,
                "AuditFirmNorm": af, "Province": prov, "AuditFee_num": fee_num,
            })

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        out_tab = tdir / "tables_cn"
        out_fig = tdir / "figures_cn"

        pd.DataFrame(panel_rows).to_parquet(tdir / "panel_c1_div_mk.parquet", index=False)
        pd.DataFrame(gov_rows).to_parquet(tdir / "02_audit_governance_panel.parquet", index=False)
        pd.DataFrame(mda_meta_rows, columns=["Stkcd", "Year", "is_risk_segment", "risk_weight"]).to_parquet(tdir / "04_mda_segments.parquet", index=False)
        pd.DataFrame(kam_meta_rows, columns=["Stkcd", "Year", "AuditFirmNorm", "CSRC_Ind", "topic_id"]).to_parquet(tdir / "04_kam_items.parquet", index=False)
        np.save(tdir / "raw_mda_embs.npy", np.stack(mda_embs))
        np.save(tdir / "raw_kam_embs.npy", np.stack(kam_embs))

        # Synthetic 2024 CMS inquiries (10 firms -> ~8.3%) & CSRC audit-firm sanctions
        inq_rows = [[str(k), f"{k:06d}", f"公司{k}", "关于2024年年报的问询函", "2025-05-12", "x", "1.0", "", "", "", "", "", "7"] for k in range(1, 13)]
        _write_minimal_csmar_xlsx(tdir / "cms_inq.xlsx", ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M"], inq_rows)
        pun_rows = [[str(k), "", "", f"受罚{k}", "", "999999", f"{2018 + k % 6}-07-01", "", "", "", "", "", "", "", "", "", "", f"{audit_firms[k % 4]}会计师事务所"] for k in range(8)]
        _write_minimal_csmar_xlsx(tdir / "cms_pun.xlsx", ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R"], pun_rows)

        # Synthetic RESSET SOE ownership panel (~30% SOE, ~5% missing)
        soe_rows = [
            {
                "Stkcd": r["Stkcd"],
                "Year": r["Year"],
                "SOE": np.nan if (int(r["Stkcd"]) % 20 == 0) else float(int(r["Stkcd"]) % 3 == 0),
                "SOE_Source": "MISSING" if (int(r["Stkcd"]) % 20 == 0) else "CACTCTRL",
            }
            for r in panel_rows
        ]
        pd.DataFrame(soe_rows).to_parquet(tdir / "resset_soe.parquet", index=False)

        # Monkeypatch Step 01 paths & run Step 01
        prep_mod.EMB_PANEL = tdir / "panel_c1_div_mk.parquet"
        prep_mod.RAW_MDA_EMB = tdir / "raw_mda_embs.npy"
        prep_mod.RAW_KAM_EMB = tdir / "raw_kam_embs.npy"
        prep_mod.MDA_SEG_PATH = tdir / "04_mda_segments.parquet"
        prep_mod.KAM_ITEM_PATH = tdir / "04_kam_items.parquet"
        prep_mod.GOV_PANEL = tdir / "02_audit_governance_panel.parquet"
        prep_mod.CMS_INQ_XLSX = tdir / "cms_inq.xlsx"
        prep_mod.CMS_PUNISH_XLSX = tdir / "cms_pun.xlsx"
        prep_mod.SOE_PANEL = tdir / "resset_soe.parquet"
        prep_mod.OUT_DIR = out_tab

        prep_mod.main()

        pq_path = out_tab / "c1_analysis_panel.parquet"
        dta_path = out_tab / "c1_analysis_panel.dta"
        assert pq_path.exists() and dta_path.exists()

        df_out = pd.read_parquet(pq_path)
        df_dta = pd.read_stata(dta_path)
        assert len(df_dta) == len(df_out)
        assert all(len(c) <= 32 for c in df_dta.columns), "Stata variable name > 32 chars!"

        clean_out = df_out[df_out["Sample_Clean"] == 1]
        # Verify 2024 inquiry coverage recovered by CSMAR supplement
        inq_2024 = clean_out[clean_out["Year"] == 2024]["Inq_Curr_Flag"].mean()
        assert inq_2024 > 0.05, f"2024 inquiry supplement failed: mean={inq_2024}"
        # Verify zero artificial self-copy norm collapse in v2.0 Div_MK
        corr_self = abs(clean_out["Div_MK"].corr(clean_out["Rho_Self_Mean"]))
        assert corr_self < 0.15, f"Div_MK v2.0 should not be confounded by Rho_Self_Mean: corr={corr_self}"
        # Verify lag alignment
        assert clean_out[clean_out["Year"] == 2017]["Div_MK_Lag1"].isna().all()
        assert clean_out[clean_out["Year"] == 2018]["Div_MK_Lag1"].notna().mean() > 0.9

        # Monkeypatch Step 02 paths & run all 6 modules end-to-end
        emp_mod.PANEL_PATH = pq_path
        emp_mod.TAB_DIR = out_tab
        emp_mod.FIG_DIR = out_fig
        emp_mod.main()

        # Verify all expected tables (CSV, MD, TEX, RTF), figures (PDF, PNG), and JSON exist
        expected_stems = [
            "table1a_descriptive_stats", "table1b_univariate_tests",
            "table2a_correlations", "table2b_construct_validity",
            "table3a_baseline_fe", "table3b_baseline_logit_ame", "table3c_baseline_stepwise",
            "table4a_iv_2sls", "table4b_did_shocks", "table4b_event_study_rotation",
            "table4c_biprobit", "table4d_psm_ebal",
            "table5_mechanisms",
            "table6a_heterogeneity_auditfail", "table6b_heterogeneity_failviol",
            "table7a_robustness_main", "table7b_robustness_hdfe_diag",
        ]
        for stem in expected_stems:
            for ext in (".csv", ".md", ".tex", ".rtf"):
                p = out_tab / f"{stem}{ext}"
                assert p.exists() and p.stat().st_size > 100, f"Missing or empty table: {p}"

        for fig_stem in ("fig1_mandatory_rotation_event_study", "fig2_heterogeneity_forest"):
            for ext in (".pdf", ".png"):
                fp = out_fig / f"{fig_stem}{ext}"
                assert fp.exists() and fp.stat().st_size > 1000, f"Missing or empty figure: {fp}"

        res_json = json.loads((out_tab / "c1_all_results.json").read_text(encoding="utf-8"))
        for m_key in ("module1", "module2", "module3", "module4", "module5", "module6"):
            assert m_key in res_json, f"Missing {m_key} in c1_all_results.json"
        assert np.isfinite(res_json["module2"]["firm_year_fe"]["AuditFail"]["b"])
        assert np.isfinite(res_json["module3"]["iv_lag_iy_af"]["kp_f"])
        assert np.isfinite(res_json["module3"]["biprobit_af"]["eq1_div_z"])
        assert np.isfinite(res_json["module3"]["ebal_af"]["b"])
        assert np.isfinite(res_json["module4"]["abtone_to_div_fy"]["b"])
    print("[PASS] test_full_end_to_end_pipeline_synthetic")


def test_boilerplate_nulling_and_pipe_uid_isolation() -> None:
    """Explicit edge-case tests: exact boilerplate nulling, alignment mismatch guard, and intact pipe UIDs."""
    # 1. Exact boilerplate nulling: identical KAM across same AuditFirm x Ind x Topic => anchor == kam => RawDiv == 1.0
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        dim = 16
        # Create 6 firms in 2018 with identical KAM vector v_boil and a distinct MDA vector v_mda
        # plus 1 firm with orthogonal KAM vector v_other so global mean != v_boil
        v_boil = np.zeros(dim, dtype=np.float32); v_boil[0] = 1.0
        v_other = np.zeros(dim, dtype=np.float32); v_other[1] = 1.0
        v_mda = np.zeros(dim, dtype=np.float32); v_mda[0] = 0.8; v_mda[2] = 0.6

        mda_rows = [(f"{i:06d}", 2018, 1, 1.0) for i in range(1, 8)]
        kam_rows = [(f"{i:06d}", 2018, "立信", "C39", 1) for i in range(1, 7)] + [("000007", 2018, "天健", "I65", 2)]
        mda_arr = np.tile(v_mda, (7, 1)).astype(np.float16)
        kam_arr = np.vstack([np.tile(v_boil, (6, 1)), v_other[None, :]]).astype(np.float16)

        pd.DataFrame(mda_rows, columns=["Stkcd", "Year", "is_risk_segment", "risk_weight"]).to_parquet(tdir / "mda.parquet", index=False)
        pd.DataFrame(kam_rows, columns=["Stkcd", "Year", "AuditFirmNorm", "CSRC_Ind", "topic_id"]).to_parquet(tdir / "kam.parquet", index=False)
        np.save(tdir / "mda.npy", mda_arr)
        np.save(tdir / "kam.npy", kam_arr)

        orig = (prep_mod.MDA_SEG_PATH, prep_mod.KAM_ITEM_PATH, prep_mod.RAW_MDA_EMB, prep_mod.RAW_KAM_EMB)
        try:
            prep_mod.MDA_SEG_PATH = tdir / "mda.parquet"
            prep_mod.KAM_ITEM_PATH = tdir / "kam.parquet"
            prep_mod.RAW_MDA_EMB = tdir / "mda.npy"
            prep_mod.RAW_KAM_EMB = tdir / "kam.npy"
            div_df, _ = prep_mod.compute_v2_peer_decoupled_div_mk()
            # Firms 1..6 share identical KAM within (2018, 立信, C39, topic=1), so LOO anchor == centered kam!
            boil_rows = div_df[div_df["Stkcd"].isin([f"{i:06d}" for i in range(1, 7)])]
            assert (boil_rows["Rho_Peer_Only"] > 0.999).all(), f"Expected pure boilerplate rho~1, got {boil_rows['Rho_Peer_Only'].tolist()}"
            assert (boil_rows["RawDiv_v2"] > 0.999).all(), f"Pure boilerplate must give RawDiv~1.0, got {boil_rows['RawDiv_v2'].tolist()}"

            # 2. True Leave-One-Firm-Out check: firm 000007 has TWO identical KAMs in same (2018, topic=2)
            # with NO other firm sharing topic=2 -> must NOT leak its own second KAM into peer anchor!
            kam_rows_dup = kam_rows + [("000007", 2018, "天健", "I65", 2)]
            kam_arr_dup = np.vstack([kam_arr, v_other[None, :].astype(np.float16)])
            pd.DataFrame(kam_rows_dup, columns=["Stkcd", "Year", "AuditFirmNorm", "CSRC_Ind", "topic_id"]).to_parquet(tdir / "kam.parquet", index=False)
            np.save(tdir / "kam.npy", kam_arr_dup)
            div_df_dup, _ = prep_mod.compute_v2_peer_decoupled_div_mk()
            r7 = div_df_dup[div_df_dup["Stkcd"] == "000007"].iloc[0]
            assert r7["Rho_Peer_Only"] < 1e-6, (
                f"Same-firm duplicate topic KAM leaked into LOO peer anchor! Rho_Peer_Only={r7['Rho_Peer_Only']}"
            )

            # 3. Alignment mismatch must raise ValueError
            np.save(tdir / "kam.npy", kam_arr[:-1])
            raised = False
            try:
                prep_mod.compute_v2_peer_decoupled_div_mk()
            except ValueError:
                raised = True
            assert raised, "Expected ValueError on embedding row mismatch!"
        finally:
            prep_mod.MDA_SEG_PATH, prep_mod.KAM_ITEM_PATH, prep_mod.RAW_MDA_EMB, prep_mod.RAW_KAM_EMB = orig

    # 3. Intact pipe UIDs must NEVER match on gender token (`男`) across different CPAs!
    df_pipe = pd.DataFrame({
        "Stkcd": ["000001", "000002", "000003"],
        "Year": [2020, 2020, 2020],
        "CSRC_Major": ["C", "I", "F"],
        "CSRC_Ind": ["C39", "I65", "F51"],
        "AuditFirmNorm": ["立信", "天健", "大华"],
        "Province": ["北京市", "上海市", "广东省"],
        "Signer1_UID": ["CARD:张三|1980|2010|男", "CARD:李四|1980|2010|男", "UNKNOWN_CPA"],
        "Signer2_UID": ["UNKNOWN_CPA", "UNKNOWN_CPA", ""],
        "Div_MK": [1.0, -1.0, 0.5],
        "Size": [22.0, 21.0, 23.0],
        "Lev": [0.4, 0.5, 0.6],
        "Loss": [0, 1, 0],
        "AuditFee_num": [1e6, 2e6, 1.5e6],
        "Inq_Curr_Flag": [0, 0, 0],
        "Inq_Curr_AnnounceDate": ["", "", ""],
        "IV1_CPAPeerDiv": [np.nan, np.nan, np.nan],
        "IV2_ProvFirmPeerDiv": [np.nan, np.nan, np.nan],
        "Spillover_PeerInq_Lag1": [0.0, 0.0, 0.0],
    })
    out_p, _ = prep_mod.reconstruct_clean_ivs_spillover_and_cpa_metrics(df_pipe)
    assert out_p["IV1_CPAPeerDiv"].isna().all(), (
        f"Different CPAs sharing '|1980|2010|男' MUST NOT match! Got {out_p['IV1_CPAPeerDiv'].tolist()}"
    )
    assert np.isnan(out_p.loc[2, "CPA_Busy_Mean"]), "UNKNOWN_CPA must not produce CPA busyness!"
    print("[PASS] test_boilerplate_nulling_and_pipe_uid_isolation")


if __name__ == "__main__":
    test_econ_utils_vs_statsmodels_and_iv_dgp()
    test_csmar_parsers_and_edge_cases()
    test_boilerplate_nulling_and_pipe_uid_isolation()
    test_full_end_to_end_pipeline_synthetic()
    print("\nALL C1-1 PIPELINE UNIT & INTEGRATION TESTS PASSED!")
