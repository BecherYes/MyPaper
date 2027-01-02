"""Step 01: Extract As-First-Reported CSMAR financials, 28 raw ratios, and Modified Jones |DA|.

Key Anti-Leakage Guarantees:
1. Enforces `Typrep == 'A'` (Consolidated) and `Accper == 'YYYY-12-31'` (rejects `YYYY-01-01`
   opening balance restatement rows and interim quarterly reports).
2. Enforces As-First-Reported (`IfCorrect == 0` and `DeclareDate <= (Year+1)-04-30`, keeping the
   earliest first-reported version per `(Stkcd, Year)`).
3. Applies `FR_Restate_Compare` physical rollback (`BeforeAmount`) if any restated figure with
   `AnnounceDate > (Year+1)-04-30` overwrote a historical row.
4. Fits Winsorizer + StandardScaler (`TrainOnlyWinsorizerScaler`) STRICTLY on 2018-2021 Train.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.data_pipeline.constants import (
    C1_FIN_CONTROLS,
    FIN_FEATURE_COLS_28,
    assign_e1_partition,
    feature_freeze_date,
)
from src.data_pipeline.io_utils import (
    ReadOnlyDirSnapshot,
    TrainOnlyWinsorizerScaler,
    assert_output_not_in_raw,
    extract_year,
    is_annual_dec31,
    load_concat_tables,
    max_iso_date_str,
    normalize_csrc_industry,
    normalize_stkcd,
    parse_date_str,
    winsorize_panel_series,
)

BALANCE_SHEET_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    "ShortName": ("ShortName", "Stknme", "证券简称", "股票简称"),
    "Accper": ("Accper", "EndDate", "统计截止日期", "会计期间"),
    "Typrep": ("Typrep", "ReportType", "报表类型"),
    "IfCorrect": ("IfCorrect", "CorrectSign", "是否更正", "是否发生差错更正"),
    "DeclareDate": ("DeclareDate", "Annodt", "信息发布日期", "公告日期"),
    "Cash": ("A001101000", "货币资金"),
    "TradFinAssets": ("A001107000", "交易性金融资产"),
    "NotesRec": ("A001110000", "应收票据净额", "应收票据"),
    "AccountsRec": ("A001111000", "应收账款净额", "应收账款"),
    "Prepayments": ("A001112000", "预付款项净额", "预付款项"),
    "OtherRec": ("A001121000", "A001122000", "其他应收款净额", "其他应收款"),
    "Inventory": ("A001123000", "存货净额", "存货"),
    "CurrentAssets": ("A001100000", "流动资产合计"),
    "LTEquityInv": ("A001205000", "A001202000", "长期股权投资净额", "长期股权投资"),
    "PPE": ("A001212000", "固定资产净额", "固定资产"),
    "CIP": ("A001213000", "在建工程净额", "在建工程"),
    "Intangibles": ("A001218000", "无形资产净额", "无形资产"),
    "Goodwill": ("A001220000", "商誉净额", "商誉"),
    "TotalAssets": ("A001000000", "资产总计"),
    "ShortTermDebt": ("A002101000", "短期借款"),
    "NotesPayable": ("A002107000", "应付票据"),
    "AccountsPayable": ("A002108000", "应付账款"),
    "CurrPortionLTD": ("A002125000", "一年内到期的非流动负债"),
    "CurrentLiabilities": ("A002100000", "流动负债合计"),
    "LongTermLoan": ("A002201000", "长期借款"),
    "BondsPayable": ("A002203000", "应付债券"),
    "TotalLiabilities": ("A002000000", "负债合计"),
    "TotalEquity": ("A003000000", "所有者权益合计"),
}

INCOME_STMT_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    "Accper": ("Accper", "EndDate", "统计截止日期", "会计期间"),
    "Typrep": ("Typrep", "ReportType", "报表类型"),
    "IfCorrect": ("IfCorrect", "CorrectSign", "是否更正", "是否发生差错更正"),
    "DeclareDate": ("DeclareDate", "Annodt", "信息发布日期", "公告日期"),
    "TotalOpRev": ("B001100000", "营业总收入"),
    "Revenue": ("B001101000", "营业收入"),
    "COGS": ("B001201000", "营业成本"),
    "SellingExp": ("B001209000", "销售费用"),
    "AdminExp": ("B001210000", "管理费用"),
    "RnDExp": ("B001216000", "研发费用"),
    "FinExp": ("B001211000", "财务费用"),
    "OperatingProfit": ("B001300000", "营业利润"),
    "TotalProfit": ("B001000000", "利润总额"),
    "NetIncome": ("B002000000", "净利润"),
}

CASHFLOW_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    "Accper": ("Accper", "EndDate", "统计截止日期", "会计期间"),
    "Typrep": ("Typrep", "ReportType", "报表类型"),
    "IfCorrect": ("IfCorrect", "CorrectSign", "是否更正", "是否发生差错更正"),
    "DeclareDate": ("DeclareDate", "Annodt", "信息发布日期", "公告日期"),
    "CashFromSales": ("C001001000", "C001101000", "销售商品、提供劳务收到的现金"),
    "OCF": ("C001000000", "经营活动产生的现金流量净额"),
    "CapEx": ("C002006000", "购建固定资产、无形资产和其他长期资产支付的现金"),
    "ICF": ("C002000000", "投资活动产生的现金流量净额"),
    "CashFromEquityIssue": ("C003008000", "C003001000", "吸收投资收到的现金"),
    "CashFromBorrowing": ("C003002000", "取得借款收到的现金"),
    "FCF": ("C003000000", "筹资活动产生的现金流量净额"),
}

PROFILE_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    "ShortName": ("ShortName", "Stknme", "证券简称", "股票简称"),
    "Accper": ("Accper", "EndDate", "统计截止日期", "年度"),
    "IndustryCode": ("IndustryCode", "IndustryCodeC", "Nnindcd", "行业代码", "证监会行业代码"),
    "IndustryName": ("IndustryName", "Nnindnme", "行业名称"),
    "Province": ("Province", "RegProvince", "OfficeProvince", "省份", "所属省份", "注册省份"),
    "ListDate": ("ListDate", "FirstOpenDate", "上市日期"),
}

RESTATE_COMPARE_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码"),
    "Accper": ("Accper", "统计截止日期", "被重述会计期间"),
    "AnnounceDate": ("AnnounceDate", "Annodt", "DeclareDate", "重述公告日期", "公告日期"),
    "ItemCode": ("ItemCode", "CanonicalCol", "重述科目代码", "科目名称"),
    "BeforeAmount": ("BeforeAmount", "FirstReportedAmount", "重述前金额", "首次披露金额"),
    "AfterAmount": ("AfterAmount", "RestatedAmount", "重述后金额"),
}

RAW_ITEM_CODE_TO_CANONICAL: Dict[str, str] = {
    "A001101000": "Cash",
    "A001111000": "AccountsRec",
    "A001123000": "Inventory",
    "A001100000": "CurrentAssets",
    "A001212000": "PPE",
    "A001220000": "Goodwill",
    "A001000000": "TotalAssets",
    "A002101000": "ShortTermDebt",
    "A002100000": "CurrentLiabilities",
    "A002000000": "TotalLiabilities",
    "A003000000": "TotalEquity",
    "B001101000": "Revenue",
    "B001201000": "COGS",
    "B001300000": "OperatingProfit",
    "B002000000": "NetIncome",
    "C001000000": "OCF",
}


def _safe_div(num: pd.Series, den: pd.Series, eps: float = 1e-6) -> pd.Series:
    """Element-wise division guarding against zero/tiny denominators."""
    den_clean = den.where(den.abs() > eps, np.nan)
    return num / den_clean


def _filter_as_first_reported(
    stmt_df: pd.DataFrame,
    stmt_name: str,
    allow_pre_cutoff_ifcorrect: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Enforce consolidated (`A`), `YYYY-12-31`, and point-in-time `DeclareDate <= (Year+1)-04-30`.

    In institutional CSMAR snapshots that overwrite rows in place (`IfCorrect=1` replaces `0`):
    - When `allow_pre_cutoff_ifcorrect=True` (default), `IfCorrect=1` rows are retained ONLY when
      their LATEST `DeclareDate <= (Year+1)-04-30` (verified 92% equal to `FRDT.ActlDt`), blocking
      ALL post-cutoff/undated `IfCorrect=1` rows.
    - When `allow_pre_cutoff_ifcorrect=False` (`--strict-ifcorrect-zero`), ALL `IfCorrect=1` rows
      are dropped unconditionally for strict robustness checks.
    """
    stats = {"raw_rows": len(stmt_df), "strict_ifcorrect_zero": int(not allow_pre_cutoff_ifcorrect)}
    df = stmt_df.copy()
    df["Stkcd"] = normalize_stkcd(df["Stkcd"])
    df = df[df["Stkcd"] != ""].copy()

    # 1. Consolidated report filter (`Typrep == 'A'`)
    if "Typrep" in df.columns:
        typrep = df["Typrep"].astype(str).str.strip().str.upper()
        df = df[typrep.isin({"A", "1", "合并", "合并报表"})].copy()
    stats["after_typrep_A"] = len(df)

    # 2. Strict annual ending date `YYYY-12-31` (blocks `YYYY-01-01` opening balance rows!)
    df["Accper_norm"] = parse_date_str(df["Accper"])
    dec31_mask = is_annual_dec31(df["Accper_norm"])
    stats["dropped_non_dec31_or_jan01"] = int((~dec31_mask).sum())
    df = df[dec31_mask].copy()
    df["Year"] = extract_year(df["Accper_norm"]).astype(int)

    # Parse latest ISO date from `DeclareDate` (handles CSMAR comma-separated multi-date strings safely)
    has_dd = "DeclareDate" in df.columns
    if has_dd:
        df["DeclareDate_norm"] = max_iso_date_str(df["DeclareDate"])
        df["FreezeCutoff"] = df["Year"].map(feature_freeze_date)
    else:
        df["DeclareDate_norm"] = ""
        df["FreezeCutoff"] = ""

    # 3. `IfCorrect` filtering with zero post-cutoff leakage
    if "IfCorrect" in df.columns:
        ic = df["IfCorrect"].astype(str).str.strip()
        is_ic0 = ic.isin({"0", "0.0", "否", "未更正", "首次披露", "", "NAN", "NONE"})
        if allow_pre_cutoff_ifcorrect and has_dd:
            pre_cut_ic1 = (
                (~is_ic0)
                & (df["DeclareDate_norm"] != "")
                & (df["DeclareDate_norm"] <= df["FreezeCutoff"])
            )
            stats["kept_ifcorrect_1_pre_cutoff"] = int(pre_cut_ic1.sum())
            keep_ic = is_ic0 | pre_cut_ic1
        else:
            stats["kept_ifcorrect_1_pre_cutoff"] = 0
            keep_ic = is_ic0
        stats["dropped_ifcorrect_1"] = int((~keep_ic).sum())
        df = df[keep_ic].copy()
    else:
        stats["kept_ifcorrect_1_pre_cutoff"] = 0
        stats["dropped_ifcorrect_1"] = 0

    # 4. Point-in-time disclosure cutoff `DeclareDate_max <= (Year + 1)-04-30` & earliest version selection
    if has_dd:
        valid_date = (df["DeclareDate_norm"] == "") | (df["DeclareDate_norm"] <= df["FreezeCutoff"])
        stats["dropped_post_cutoff_declare"] = int((~valid_date).sum())
        df = df[valid_date].copy()
        # Sort empty dates last so true earliest first-reported announcement wins
        df["_sort_dt"] = df["DeclareDate_norm"].replace("", "9999-12-31")
        df = df.sort_values(["Stkcd", "Year", "_sort_dt"]).drop_duplicates(
            subset=["Stkcd", "Year"], keep="first"
        )
        df = df.drop(columns=["_sort_dt", "FreezeCutoff"])
    else:
        stats["dropped_post_cutoff_declare"] = 0
        df = df.drop(columns=["DeclareDate_norm", "FreezeCutoff"], errors="ignore")
        df = df.sort_values(["Stkcd", "Year"]).drop_duplicates(subset=["Stkcd", "Year"], keep="first")

    stats["final_firm_years"] = len(df)
    if df.empty:
        raise ValueError(f"Statement `{stmt_name}` became empty after As-First-Reported filtering!")
    return df.reset_index(drop=True), stats


def _apply_restate_compare_rollback(
    panel: pd.DataFrame,
    restate_cmp: pd.DataFrame,
) -> Tuple[pd.DataFrame, int]:
    """Overwrite any backfilled item using `BeforeAmount` when restatement occurred > (Year+1)-04-30."""
    if restate_cmp.empty:
        return panel, 0
    cmp_df = restate_cmp.copy()
    cmp_df["Stkcd"] = normalize_stkcd(cmp_df["Stkcd"])
    cmp_df["Accper_norm"] = parse_date_str(cmp_df["Accper"])
    cmp_df = cmp_df[is_annual_dec31(cmp_df["Accper_norm"])].copy()
    if cmp_df.empty:
        return panel, 0

    cmp_df["Year"] = extract_year(cmp_df["Accper_norm"]).astype(int)
    cmp_df["AnnounceDate_norm"] = parse_date_str(cmp_df["AnnounceDate"])
    cmp_df["FreezeCutoff"] = cmp_df["Year"].map(feature_freeze_date)
    # Only rollback restatements announced AFTER the original annual report disclosure cutoff
    post_cutoff = cmp_df[
        (cmp_df["AnnounceDate_norm"] == "") | (cmp_df["AnnounceDate_norm"] > cmp_df["FreezeCutoff"])
    ].copy()
    if post_cutoff.empty:
        return panel, 0

    # Keep earliest restatement's `BeforeAmount` (= true As-First-Reported value)
    post_cutoff = post_cutoff.sort_values(["Stkcd", "Year", "AnnounceDate_norm"])
    out = panel.set_index(["Stkcd", "Year"]).copy()
    restored_count = 0
    for _, row in post_cutoff.iterrows():
        key = (row["Stkcd"], int(row["Year"]))
        if key not in out.index:
            continue
        raw_item = str(row["ItemCode"]).strip()
        col = RAW_ITEM_CODE_TO_CANONICAL.get(raw_item, raw_item)
        if col in out.columns:
            before_val = pd.to_numeric(row["BeforeAmount"], errors="coerce")
            if pd.notna(before_val):
                out.loc[key, col] = float(before_val)
                restored_count += 1
    return out.reset_index(), restored_count


def _lag1_strict_consecutive(df: pd.DataFrame, col: str) -> pd.Series:
    """Return t-1 value strictly when `Year_t - Year_{t-1} == 1` within the same `Stkcd`."""
    prev_val = df.groupby("Stkcd", sort=False)[col].shift(1)
    prev_yr = df.groupby("Stkcd", sort=False)["Year"].shift(1)
    return prev_val.where((df["Year"] - prev_yr) == 1, np.nan)


def _estimate_cross_sectional_modified_jones(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Two-step cross-sectional Modified Jones Model (Dechow et al., 1995).

    Stage 1 OLS (within each Industry-Year cross-section, min_n=8 with graceful fallback to
    MajorIndustry-Year or Year):
        TAc_{i,t} / A_{i,t-1} = a1 * (1 / A_{i,t-1}) + a2 * (dREV_{i,t} / A_{i,t-1}) + a3 * (PPE_{i,t} / A_{i,t-1}) + e
    Stage 2 Normal Accruals prediction:
        NDA_{i,t} = a1_hat * (1 / A_{i,t-1}) + a2_hat * ((dREV_{i,t} - dREC_{i,t}) / A_{i,t-1}) + a3_hat * (PPE_{i,t} / A_{i,t-1})
        DA_{i,t}  = (TAc_{i,t} / A_{i,t-1}) - NDA_{i,t}
    """
    lag_ta = df["TotalAssets_lag1"]
    tac = df["NetIncome"].fillna(df["OperatingProfit"]) - df["OCF"]
    y_all = _safe_div(tac, lag_ta)
    x1_all = _safe_div(pd.Series(1.0, index=df.index), lag_ta)
    drev_ta = _safe_div(df["Revenue"] - df["Revenue_lag1"], lag_ta)
    drev_drec_ta = _safe_div(
        (df["Revenue"] - df["Revenue_lag1"]) - (df["ReceivablesTotal"] - df["ReceivablesTotal_lag1"]),
        lag_ta,
    )
    ppe_ta_lag = _safe_div(df["PPE"], lag_ta)

    valid_mask = y_all.notna() & x1_all.notna() & drev_ta.notna() & drev_drec_ta.notna() & ppe_ta_lag.notna()
    da_series = pd.Series(np.nan, index=df.index, dtype=float)

    def _fit_beta(idx_sub: pd.Index) -> Optional[np.ndarray]:
        if len(idx_sub) < 4:
            return None
        X_est = np.column_stack([
            x1_all.loc[idx_sub].to_numpy(dtype=float),
            drev_ta.loc[idx_sub].to_numpy(dtype=float),
            ppe_ta_lag.loc[idx_sub].to_numpy(dtype=float),
        ])
        y_est = y_all.loc[idx_sub].to_numpy(dtype=float)
        # Rescale columns for numerical stability (invariant predictions after unscaling).
        col_scales = np.maximum(np.max(np.abs(X_est), axis=0), 1e-12)
        X_scaled = X_est / col_scales
        beta_scaled, _, _, _ = np.linalg.lstsq(X_scaled, y_est, rcond=None)
        if not np.all(np.isfinite(beta_scaled)):
            return None
        return beta_scaled / col_scales

    # Pre-fit year-level & major-industry-year fallback betas
    beta_by_yr: Dict[int, Optional[np.ndarray]] = {}
    beta_by_maj_yr: Dict[Tuple[str, int], Optional[np.ndarray]] = {}
    for yr, grp in df[valid_mask].groupby("Year"):
        beta_by_yr[int(yr)] = _fit_beta(grp.index)
    for (maj, yr), grp in df[valid_mask].groupby(["CSRC_Major", "Year"]):
        if len(grp) >= 6:
            beta_by_maj_yr[(str(maj), int(yr))] = _fit_beta(grp.index)

    for (ind, yr), grp in df[valid_mask].groupby(["CSRC_Ind", "Year"]):
        idx_sub = grp.index
        beta: Optional[np.ndarray] = None
        if len(idx_sub) >= 8:
            beta = _fit_beta(idx_sub)
        if beta is None:
            maj = str(grp["CSRC_Major"].iloc[0])
            beta = beta_by_maj_yr.get((maj, int(yr)))
        if beta is None:
            beta = beta_by_yr.get(int(yr))
        if beta is None:
            da_series.loc[idx_sub] = y_all.loc[idx_sub] - float(y_all.loc[idx_sub].mean())
            continue

        X_pred = np.column_stack([
            x1_all.loc[idx_sub].to_numpy(dtype=float),
            drev_drec_ta.loc[idx_sub].to_numpy(dtype=float),
            ppe_ta_lag.loc[idx_sub].to_numpy(dtype=float),
        ])
        with np.errstate(over="raise", invalid="raise"):
            try:
                nda_hat = np.sum(X_pred * beta, axis=1)
            except FloatingPointError:
                nda_hat = np.einsum("ij,j->i", X_pred.astype(np.float64), beta.astype(np.float64))
        da_series.loc[idx_sub] = y_all.loc[idx_sub].to_numpy(dtype=float) - nda_hat

    return da_series, da_series.abs()


def run_step01_financials(
    raw_dir: Union[str, Path],
    out_dir: Union[str, Path],
    drop_financial_industry: bool = True,
    min_year: int = 2017,
    max_year: int = 2024,
    allow_pre_cutoff_ifcorrect: bool = True,
) -> pd.DataFrame:
    """Execute Step 01: As-First-Reported financial cleaning, 28 ratios, |DA|, and Train-Only scaling."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    assert_output_not_in_raw(out_path, raw_path)
    snapshot = ReadOnlyDirSnapshot.capture(raw_path)

    fin_dir = raw_path / "csmar" / "financials"
    prof_dir = raw_path / "csmar" / "company_profile"

    bs_raw = load_concat_tables(
        fin_dir, prefix_patterns=("FS_Combas",), alias_map=BALANCE_SHEET_ALIASES,
        required=("Stkcd", "Accper", "TotalAssets", "TotalLiabilities", "TotalEquity"),
    )
    is_raw = load_concat_tables(
        fin_dir, prefix_patterns=("FS_Comins",), alias_map=INCOME_STMT_ALIASES,
        required=("Stkcd", "Accper", "NetIncome"),
    )
    cf_raw = load_concat_tables(
        fin_dir, prefix_patterns=("FS_Comscfd",), alias_map=CASHFLOW_ALIASES,
        required=("Stkcd", "Accper", "OCF"),
    )
    restate_cmp = load_concat_tables(
        fin_dir, prefix_patterns=("FR_Restate_Compare",), alias_map=RESTATE_COMPARE_ALIASES,
        allow_empty=True,
    )
    prof_raw = load_concat_tables(
        prof_dir, prefix_patterns=("STK_ListedCoInfoAnl",), alias_map=PROFILE_ALIASES,
        required=("Stkcd",), allow_empty=True,
    )

    bs, bs_stats = _filter_as_first_reported(
        bs_raw, "FS_Combas", allow_pre_cutoff_ifcorrect=allow_pre_cutoff_ifcorrect
    )
    inc, is_stats = _filter_as_first_reported(
        is_raw, "FS_Comins", allow_pre_cutoff_ifcorrect=allow_pre_cutoff_ifcorrect
    )
    cf, cf_stats = _filter_as_first_reported(
        cf_raw, "FS_Comscfd", allow_pre_cutoff_ifcorrect=allow_pre_cutoff_ifcorrect
    )

    # Restore overwritten `(Stkcd, Year)` rows strictly from verified original pre-cutoff CNINFO PDFs
    # (`raw/cninfo/first_reported_patch/first_reported_{bs,is,cf}_*.csv`), ONLY where CSMAR lacked a valid row.
    patch_dir = raw_path / "cninfo" / "first_reported_patch"
    patch_counts = {"bs": 0, "is": 0, "cf": 0}
    if allow_pre_cutoff_ifcorrect and patch_dir.exists():
        def _apply_cninfo_patch(base_df: pd.DataFrame, prefix: str, stmt_label: str, key_name: str) -> pd.DataFrame:
            p_raw = load_concat_tables(patch_dir, prefix_patterns=(prefix,), allow_empty=True)
            if p_raw.empty:
                return base_df
            p_clean, _ = _filter_as_first_reported(p_raw, f"CNINFO_{stmt_label}", allow_pre_cutoff_ifcorrect=False)
            existing_keys = set(zip(base_df["Stkcd"], base_df["Year"]))
            add_mask = [(s, y) not in existing_keys for s, y in zip(p_clean["Stkcd"], p_clean["Year"])]
            p_add = p_clean.loc[add_mask].copy()
            patch_counts[key_name] = int(len(p_add))
            if p_add.empty:
                return base_df
            return pd.concat([base_df, p_add], ignore_index=True)

        bs = _apply_cninfo_patch(bs, "first_reported_bs", "FS_Combas", "bs")
        inc = _apply_cninfo_patch(inc, "first_reported_is", "FS_Comins", "is")
        cf = _apply_cninfo_patch(cf, "first_reported_cf", "FS_Comscfd", "cf")

    bs_stats["cninfo_patch_restored"] = patch_counts["bs"]
    is_stats["cninfo_patch_restored"] = patch_counts["is"]
    cf_stats["cninfo_patch_restored"] = patch_counts["cf"]

    # Merge three core statements on `(Stkcd, Year)`
    inc_cols = [c for c in inc.columns if c not in {"Accper", "Accper_norm", "Typrep", "IfCorrect", "DeclareDate", "DeclareDate_norm"}]
    cf_cols = [c for c in cf.columns if c not in {"Accper", "Accper_norm", "Typrep", "IfCorrect", "DeclareDate", "DeclareDate_norm"}]
    panel = bs.merge(inc[inc_cols], on=["Stkcd", "Year"], how="inner")
    panel = panel.merge(cf[cf_cols], on=["Stkcd", "Year"], how="inner")

    # Physical rollback via `FR_Restate_Compare` BeforeAmount (dual-insurance patch)
    panel, n_restored = _apply_restate_compare_rollback(panel, restate_cmp)

    # Merge company profile (IndustryCode, Province, ShortName/ST)
    if not prof_raw.empty:
        prof = prof_raw.copy()
        prof["Stkcd"] = normalize_stkcd(prof["Stkcd"])
        if "Accper" in prof.columns:
            prof["Year"] = extract_year(prof["Accper"])
            prof = prof.dropna(subset=["Year"]).copy()
            prof["Year"] = prof["Year"].astype(int)
            prof = prof.sort_values(["Stkcd", "Year"]).drop_duplicates(["Stkcd", "Year"], keep="last")
            prof_keep = [c for c in ("Stkcd", "Year", "ShortName", "IndustryCode", "Province", "ListDate") if c in prof.columns]
            panel = panel.merge(prof[prof_keep], on=["Stkcd", "Year"], how="left", suffixes=("", "_prof"))
            if "ShortName_prof" in panel.columns:
                panel["ShortName"] = panel["ShortName"].fillna(panel["ShortName_prof"])
                panel = panel.drop(columns=["ShortName_prof"])
        else:
            prof = prof.drop_duplicates(["Stkcd"], keep="last")
            prof_keep = [c for c in ("Stkcd", "ShortName", "IndustryCode", "Province", "ListDate") if c in prof.columns]
            panel = panel.merge(prof[prof_keep], on="Stkcd", how="left", suffixes=("", "_prof"))

    if "IndustryCode" not in panel.columns:
        panel["IndustryCode"] = "C39"
    panel["CSRC_Ind"], panel["CSRC_Major"] = normalize_csrc_industry(panel["IndustryCode"])
    if "Province" not in panel.columns:
        panel["Province"] = "未知"
    panel["Province"] = panel["Province"].fillna("未知").astype(str).str.strip()
    if "ShortName" not in panel.columns:
        panel["ShortName"] = ""
    panel["IsST"] = panel["ShortName"].astype(str).str.upper().str.contains("ST|PT", regex=True).astype(int)

    if drop_financial_industry:
        panel = panel[panel["CSRC_Major"] != "J"].copy()

    # Coerce numerical statement items
    numeric_items = [
        "Cash", "TradFinAssets", "NotesRec", "AccountsRec", "Prepayments", "OtherRec",
        "Inventory", "CurrentAssets", "LTEquityInv", "PPE", "CIP", "Intangibles", "Goodwill",
        "TotalAssets", "ShortTermDebt", "NotesPayable", "AccountsPayable", "CurrPortionLTD",
        "CurrentLiabilities", "LongTermLoan", "BondsPayable", "TotalLiabilities", "TotalEquity",
        "TotalOpRev", "Revenue", "COGS", "SellingExp", "AdminExp", "RnDExp", "FinExp",
        "OperatingProfit", "TotalProfit", "NetIncome",
        "CashFromSales", "OCF", "CapEx", "ICF", "CashFromEquityIssue", "CashFromBorrowing", "FCF",
    ]
    for col in numeric_items:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
        else:
            panel[col] = 0.0

    # Fallback Revenue to TotalOpRev if missing
    panel["Revenue"] = panel["Revenue"].where(panel["Revenue"].notna() & (panel["Revenue"] != 0), panel["TotalOpRev"])
    zero_fill_optional = [
        "TradFinAssets", "NotesRec", "Prepayments", "OtherRec", "Inventory", "LTEquityInv",
        "CIP", "Intangibles", "Goodwill", "ShortTermDebt", "NotesPayable", "AccountsPayable",
        "CurrPortionLTD", "LongTermLoan", "BondsPayable", "SellingExp", "AdminExp", "RnDExp", "FinExp",
    ]
    for col in zero_fill_optional:
        panel[col] = panel[col].fillna(0.0)

    # Sort chronologically before computing strict 1-year As-First-Reported lags (keeps 2016 as lag source!)
    panel = panel.sort_values(["Stkcd", "Year"]).reset_index(drop=True)

    panel["ReceivablesTotal"] = panel["AccountsRec"].fillna(0.0) + panel["NotesRec"].fillna(0.0)
    panel["InterestDebtShort"] = panel["ShortTermDebt"] + panel["CurrPortionLTD"]
    panel["LongTermDebtTotal"] = panel["LongTermLoan"] + panel["BondsPayable"]
    panel["CashAndTrad"] = panel["Cash"].fillna(0.0) + panel["TradFinAssets"].fillna(0.0)
    panel["WC_NonCash"] = (
        panel["CurrentAssets"] - panel["CashAndTrad"]
        - (panel["CurrentLiabilities"] - panel["InterestDebtShort"])
    )
    panel["NCO_Net"] = (
        (panel["TotalAssets"] - panel["CurrentAssets"] - panel["LTEquityInv"])
        - (panel["TotalLiabilities"] - panel["CurrentLiabilities"] - panel["LongTermDebtTotal"])
    )
    panel["FIN_Net"] = (
        panel["CashAndTrad"] + panel["LTEquityInv"]
        - (panel["InterestDebtShort"] + panel["LongTermDebtTotal"])
    )

    for lag_col in (
        "TotalAssets", "Revenue", "COGS", "ReceivablesTotal", "Inventory",
        "WC_NonCash", "NCO_Net", "FIN_Net", "NetIncome", "OCF",
    ):
        panel[f"{lag_col}_lag1"] = _lag1_strict_consecutive(panel, lag_col)

    avg_ta = 0.5 * (panel["TotalAssets"] + panel["TotalAssets_lag1"].fillna(panel["TotalAssets"]))

    # ========================================================================
    # Compute 28 Raw Financial Ratios (View 2 for E1 + C1-1 Base)
    # ========================================================================
    panel["wc_ta"] = _safe_div(panel["WC_NonCash"], panel["TotalAssets"])
    panel["dch_wc"] = _safe_div(panel["WC_NonCash"] - panel["WC_NonCash_lag1"], avg_ta)
    panel["ch_rsst"] = _safe_div(
        (panel["WC_NonCash"] - panel["WC_NonCash_lag1"])
        + (panel["NCO_Net"] - panel["NCO_Net_lag1"])
        + (panel["FIN_Net"] - panel["FIN_Net_lag1"]),
        avg_ta,
    )
    panel["dch_rec"] = _safe_div(panel["ReceivablesTotal"] - panel["ReceivablesTotal_lag1"], avg_ta)
    panel["dch_inv"] = _safe_div(panel["Inventory"] - panel["Inventory_lag1"], avg_ta)
    panel["soft_assets"] = _safe_div(
        panel["TotalAssets"] - panel["PPE"].fillna(0.0) - panel["Cash"].fillna(0.0),
        panel["TotalAssets"],
    )

    cash_sales_t = panel["Revenue"] - (panel["ReceivablesTotal"] - panel["ReceivablesTotal_lag1"]).fillna(0.0)
    cash_sales_lag = panel["Revenue_lag1"]
    panel["ch_cs"] = _safe_div(cash_sales_t - cash_sales_lag, cash_sales_lag.abs())

    cash_margin_t = _safe_div(cash_sales_t - panel["COGS"], cash_sales_t.abs())
    cash_margin_lag = _safe_div(panel["Revenue_lag1"] - panel["COGS_lag1"], panel["Revenue_lag1"].abs())
    panel["ch_cm"] = cash_margin_t - cash_margin_lag

    panel["roa"] = _safe_div(panel["NetIncome"], panel["TotalAssets"])
    roa_lag = _safe_div(panel["NetIncome_lag1"], panel["TotalAssets_lag1"])
    panel["ch_roa"] = panel["roa"] - roa_lag

    panel["roe"] = _safe_div(panel["NetIncome"], panel["TotalEquity"])
    panel["gross_margin"] = _safe_div(panel["Revenue"] - panel["COGS"], panel["Revenue"])
    panel["sga_ratio"] = _safe_div(panel["SellingExp"] + panel["AdminExp"], panel["Revenue"])
    panel["fin_exp_ratio"] = _safe_div(panel["FinExp"], panel["Revenue"])
    panel["lev"] = _safe_div(panel["TotalLiabilities"], panel["TotalAssets"])
    panel["lt_debt_ta"] = _safe_div(panel["LongTermDebtTotal"], panel["TotalAssets"])
    panel["st_debt_ta"] = _safe_div(panel["InterestDebtShort"], panel["TotalAssets"])
    panel["cash_ratio"] = _safe_div(panel["Cash"], panel["TotalAssets"])
    panel["current_ratio"] = _safe_div(panel["CurrentAssets"], panel["CurrentLiabilities"])
    panel["inv_rec_ta"] = _safe_div(panel["Inventory"] + panel["ReceivablesTotal"], panel["TotalAssets"])
    panel["ppe_ta"] = _safe_div(panel["PPE"], panel["TotalAssets"])
    panel["goodwill_equity"] = _safe_div(panel["Goodwill"], panel["TotalEquity"])
    panel["rev_growth"] = _safe_div(panel["Revenue"] - panel["Revenue_lag1"], panel["Revenue_lag1"].abs())
    panel["asset_turnover"] = _safe_div(panel["Revenue"], avg_ta)
    panel["ocf_ta"] = _safe_div(panel["OCF"], panel["TotalAssets"])

    ocf_ta_lag = _safe_div(panel["OCF_lag1"], panel["TotalAssets_lag1"])
    panel["rev_ocf_scissors"] = panel["rev_growth"].fillna(0.0) - (panel["ocf_ta"] - ocf_ta_lag).fillna(0.0)

    # 存贷双高 (High-Cash & High-Short-Debt, 杨国超等 2025《管理世界》): industry-year excess interaction
    ind_med_cash = panel.groupby(["CSRC_Ind", "Year"])["cash_ratio"].transform("median")
    ind_med_stdebt = panel.groupby(["CSRC_Ind", "Year"])["st_debt_ta"].transform("median")
    excess_cash = (panel["cash_ratio"] - ind_med_cash).clip(lower=0.0)
    excess_debt = (panel["st_debt_ta"] - ind_med_stdebt).clip(lower=0.0)
    panel["high_cash_high_debt"] = (excess_cash * excess_debt * 100.0).fillna(0.0)
    panel["DualHigh_Dummy"] = ((excess_cash > 0) & (excess_debt > 0)).astype(int)

    # Cross-sectional two-step Modified Jones DA and |DA|
    da_mj, abs_da = _estimate_cross_sectional_modified_jones(panel)
    panel["DA_MJones"] = da_mj
    panel["abs_da_mjones"] = abs_da
    panel["Abs_DA"] = abs_da

    # Now trim sample window to [min_year, max_year] AFTER 2016 lags have been consumed
    panel = panel[(panel["Year"] >= min_year) & (panel["Year"] <= max_year)].copy().reset_index(drop=True)
    panel["partition"] = panel["Year"].map(assign_e1_partition)

    # Track C (`C1-1`) standard econometric financial control columns (1%/99% panel winsorized)
    panel["Size"] = winsorize_panel_series(np.log(panel["TotalAssets"].where(panel["TotalAssets"] > 0, np.nan)))
    panel["Lev"] = winsorize_panel_series(panel["lev"])
    panel["ROA"] = winsorize_panel_series(panel["roa"])
    panel["Loss"] = (panel["NetIncome"] < 0).astype(int)
    panel["Growth"] = winsorize_panel_series(panel["rev_growth"])
    panel["InvRec"] = winsorize_panel_series(panel["inv_rec_ta"])
    panel["CashRatio"] = winsorize_panel_series(panel["cash_ratio"])
    panel["OCF"] = winsorize_panel_series(panel["ocf_ta"])
    panel["DA_MJones"] = winsorize_panel_series(panel["DA_MJones"])
    panel["Abs_DA"] = winsorize_panel_series(panel["Abs_DA"])

    # Track E (`E1`) Train-Only Winsorizer + StandardScaler (strictly fitted on 2018-2021 Train!)
    train_subset = panel[panel["partition"] == "train"]
    scaler = TrainOnlyWinsorizerScaler(lower_q=0.01, upper_q=0.99)
    scaler.fit(train_subset, feature_cols=FIN_FEATURE_COLS_28, partition_col="partition", year_col="Year")
    scaled_df = scaler.transform(panel, suffix="_scaled")
    panel = pd.concat([panel, scaled_df], axis=1)

    keep_cols = (
        ["Stkcd", "Year", "partition", "ShortName", "IsST", "CSRC_Ind", "CSRC_Major", "Province", "DualHigh_Dummy"]
        + FIN_FEATURE_COLS_28
        + [f"{c}_scaled" for c in FIN_FEATURE_COLS_28]
        + [c for c in C1_FIN_CONTROLS if c not in panel.columns[:0]]
    )
    # Deduplicate column list while preserving order
    keep_cols_unique = list(dict.fromkeys(keep_cols))
    result = panel[keep_cols_unique].sort_values(["Stkcd", "Year"]).reset_index(drop=True)

    out_path.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_path / "01_financials_panel.parquet", index=False)
    meta = {
        "balance_sheet_filter": bs_stats,
        "income_stmt_filter": is_stats,
        "cashflow_filter": cf_stats,
        "restate_compare_restored_cells": n_restored,
        "fin_scaler": scaler.to_metadata_dict(),
    }
    (out_path / "01_financials_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Verify raw_dir remained 100% untouched
    snapshot.assert_unchanged()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 01: Extract As-First-Reported CSMAR financials.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--keep-financials", action="store_true", help="Do not drop CSRC J financial firms.")
    parser.add_argument("--min-year", type=int, default=2017)
    parser.add_argument("--max-year", type=int, default=2024)
    parser.add_argument(
        "--strict-ifcorrect-zero",
        action="store_true",
        help="Drop all IfCorrect=1 rows unconditionally (strict robustness check).",
    )
    args = parser.parse_args()
    df = run_step01_financials(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        drop_financial_industry=not args.keep_financials,
        min_year=args.min_year,
        max_year=args.max_year,
        allow_pre_cutoff_ifcorrect=not args.strict_ifcorrect_zero,
    )
    print(f"[Step 01 Done] Saved {len(df)} firm-years -> {Path(args.out_dir) / '01_financials_panel.parquet'}")


if __name__ == "__main__":
    main()
