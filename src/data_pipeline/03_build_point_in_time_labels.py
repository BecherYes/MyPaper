"""Step 03: Build May 1 Point-in-Time masked restatement/violation labels & C1-1 clean-opinion audit failure DVs.

Key Anti-Leakage & Auditing Theory Guarantees:
1. Maps restatements (`CNRDS EIQD` + `CSMAR FN_ErrorCorrect`) and regulatory accounting violations
   (`CSMAR VIOL_Main`) strictly back to the MISSTATED/VIOLATED fiscal year (`Accper`), never the
   announcement year! Multi-year strings (`"2019;2020"`, `"2018-2020"`) are unpacked to all affected years.
2. Filters strictly for SUBSTANTIVE prior-period accounting error corrections and financial statement
   fraud/misstatement sanctions (excluding accounting policy/standard changes, tax rate changes, and
   non-financial personal/environmental violations).
3. Enforces dynamic `May 1` Point-in-Time Label Masking for Track E (`E1`): at any historical cutoff
   `T_mask`, any event with `FirstAnnounceDate > T_mask` is masked to `0`!
   Specifically, Val (2022) uses `T_mask = 2024-04-30 < 2024-05-01` (zero overlap with Test screening).
4. Constructs Track C (`C1-1`) Clean-Opinion Audit Failure dependent variables (`Fail_Restate`,
   `Fail_Viol`, `AuditFail` strictly defined on `CleanOpinion == 1`) plus predetermined provincial
   CSRC enforcement intensity (`Prov_Enforce_Intensity`) for Partially Observable Bivariate Probit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.data_pipeline.constants import (
    FINANCIAL_VIOLATION_POSITIVE_KW,
    MASK_CUTOFF_TEST,
    MASK_CUTOFF_TRAIN_REFIT_2024,
    MASK_CUTOFF_TRAIN_TUNING,
    MASK_CUTOFF_VAL,
    NON_ERROR_RESTATE_EXCLUDE_KW,
    NON_FINANCIAL_VIOLATION_EXCLUDE_KW,
    SUBSTANTIVE_RESTATE_POSITIVE_KW,
    assign_e1_partition,
    feature_freeze_date,
)
from src.data_pipeline.io_utils import (
    ReadOnlyDirSnapshot,
    TemporalLeakageError,
    assert_output_not_in_raw,
    extract_year,
    load_concat_tables,
    normalize_stkcd,
    parse_date_str,
)

EIQD_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    "AnnounceDate": ("AnnounceDate", "FirstAnnounceDate", "DeclareDate", "Annodt", "重述公告日期", "首次公告日期", "公告日期"),
    "RestatedYear": ("RestatedYear", "TargetAccper", "CorrectPeriod", "ErrorYear", "被重述的会计年度", "被重述会计年度", "差错所属会计期间"),
    "RestateReason": ("RestateReason", "ErrorReason", "RestateType", "重述原因", "更正原因", "重述类型"),
    "ErrorFlag": ("ErrorFlag", "IsError", "是否会计差错", "差错标志"),
    "NetProfitAdj": ("NetProfitAdj", "AffectNetProfit", "净利润调整金额", "对净利润影响金额"),
}

VIOL_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    # Prefer public announcement date (`DeclareDate`) over internal decision date (`DisposalDate`) for May 1 Point-in-Time masking
    "AnnounceDate": ("DeclareDate", "AnnounceDate", "Annodt", "DisposalDate", "处罚公告日期", "违规公告日期", "处理公告日期", "公告日期"),
    "ViolationYear": ("ViolationYear", "TargetYear", "违规年度", "违规行为所属年度", "涉及年度"),
    "ViolationType": ("ViolationType", "ViolationCode", "ViolType", "违规类型", "违规代码"),
    "ViolationTypeID": ("ViolationTypeID", "违规类型编码"),
    "Supervisor": ("Supervisor", "PunishOrg", "处罚机关", "处理机构"),
}

CFND_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "Scode", "SCode", "证券代码", "股票代码"),
    "Accper": ("Year", "Date", "Accper", "年度", "统计日期", "统计截止日期"),
    "PaperNegNum": ("PaperNegNum", "报刊负面新闻篇数"),
    "NetNegNum": ("NetNegNum", "网络负面新闻篇数"),
    "MediaNegTotal": ("MediaNegTotal", "OrigNegNum", "Negnews_All", "负面新闻总篇数", "原创负面报道篇数", "负面新闻数（全部）"),
    "MediaNegOri": ("Negnews_Ori", "负面新闻数（原创）"),
}


def unpack_affected_fiscal_years(raw_val: object, min_valid_yr: int = 2010, max_valid_yr: int = 2030) -> List[int]:
    """Parse single year, ISO date (`2020-12-31`), multi-year list (`2018;2019`), or range (`2018-2020`)."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return []
    s = str(raw_val).strip()
    if not s or s.upper() in {"NAN", "NONE"}:
        return []

    # Check if single ISO date like `2020-12-31` or `2020/12/31`
    iso_m = re.fullmatch(r"((?:19|20)\d{2})[-/.]\d{1,2}[-/.]\d{1,2}", s)
    if iso_m:
        yr = int(iso_m.group(1))
        return [yr] if min_valid_yr <= yr <= max_valid_yr else []

    years_found: set[int] = set()
    # Expand explicit 4-digit year ranges like `2018-2020`, `2018~2020`, `2018至2020`
    for m in re.finditer(r"((?:19|20)\d{2})\s*(?:[-~—至到])\s*((?:19|20)\d{2})", s):
        y1, y2 = int(m.group(1)), int(m.group(2))
        if y1 <= y2 and (y2 - y1) <= 15:
            for y in range(y1, y2 + 1):
                if min_valid_yr <= y <= max_valid_yr:
                    years_found.add(y)

    # Also capture standalone 4-digit years
    for m in re.finditer(r"(?:19|20)\d{2}", s):
        y = int(m.group(0))
        if min_valid_yr <= y <= max_valid_yr:
            years_found.add(y)

    return sorted(years_found)


def is_substantive_restatement(reason: object, error_flag: object = None) -> bool:
    """Return True strictly for substantive prior-period accounting error restatements."""
    if error_flag is not None and pd.notna(error_flag):
        ef = str(error_flag).strip().upper()
        if ef in {"1", "1.0", "TRUE", "是", "Y"}:
            # Still reject if reason explicitly states pure policy/tax/merger change without error
            r_txt = str(reason or "")
            if any(ex in r_txt for ex in NON_ERROR_RESTATE_EXCLUDE_KW) and not any(
                pos in r_txt for pos in SUBSTANTIVE_RESTATE_POSITIVE_KW
            ):
                return False
            return True
        if ef in {"0", "0.0", "FALSE", "否", "N"}:
            return False

    txt = str(reason or "").strip()
    if not txt or txt.upper() in {"NAN", "NONE"}:
        return False
    has_pos = any(kw in txt for kw in SUBSTANTIVE_RESTATE_POSITIVE_KW)
    has_exc = any(kw in txt for kw in NON_ERROR_RESTATE_EXCLUDE_KW)
    if has_exc and not has_pos:
        return False
    return has_pos or (not has_exc and "更正" in txt)


def is_financial_statement_violation(viol_type: object) -> bool:
    """Return True strictly for financial reporting fraud, false records, or accounting omissions."""
    txt = str(viol_type or "").strip()
    if not txt or txt.upper() in {"NAN", "NONE"}:
        return False
    has_fin = any(kw in txt for kw in FINANCIAL_VIOLATION_POSITIVE_KW)
    if has_fin:
        return True
    has_nonfin = any(kw in txt for kw in NON_FINANCIAL_VIOLATION_EXCLUDE_KW)
    if has_nonfin:
        return False
    return False


def apply_point_in_time_mask(
    ever_flag: pd.Series,
    first_announce_date: pd.Series,
    cutoff_date: str,
) -> pd.Series:
    """Mask positive labels to 0 whenever `FirstAnnounceDate > cutoff_date` (or date missing)."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", cutoff_date):
        raise ValueError(f"cutoff_date must be YYYY-MM-DD, got `{cutoff_date}`")
    dt_clean = first_announce_date.fillna("").astype(str)
    revealed = (ever_flag.fillna(0).astype(int) == 1) & (dt_clean != "") & (dt_clean <= cutoff_date)
    return revealed.astype(int)


def _extract_restatement_events(restate_frames: List[pd.DataFrame]) -> pd.DataFrame:
    """Unify `CNRDS EIQD` and `CSMAR FN_ErrorCorrect` into `(Stkcd, Year, AnnounceDate, ProfitDownMag)`."""
    records: List[Dict[str, object]] = []
    for raw_df in restate_frames:
        if raw_df.empty:
            continue
        df = raw_df.copy()
        df["Stkcd"] = normalize_stkcd(df["Stkcd"])
        df["AnnounceDate_norm"] = parse_date_str(df["AnnounceDate"])
        for _, row in df.iterrows():
            stk = row["Stkcd"]
            ann_dt = str(row["AnnounceDate_norm"])
            if not stk or not ann_dt:
                continue
            if not is_substantive_restatement(row.get("RestateReason"), row.get("ErrorFlag")):
                continue
            target_years = unpack_affected_fiscal_years(row.get("RestatedYear"))
            adj_val = pd.to_numeric(row.get("NetProfitAdj", np.nan), errors="coerce")
            down_mag = float(abs(min(0.0, adj_val))) if pd.notna(adj_val) else 0.0
            for yr in target_years:
                # Ex-post annual report restatement must be announced AFTER fiscal year-end `yr-12-31`
                if ann_dt <= f"{yr}-12-31":
                    continue
                records.append(
                    {
                        "Stkcd": stk,
                        "Year": int(yr),
                        "Restate_AnnounceDate": ann_dt,
                        "Restate_ProfitDown": down_mag,
                    }
                )
    if not records:
        return pd.DataFrame(columns=["Stkcd", "Year", "Ever_Restate", "Earliest_Restate_Date", "Restate_ProfitDown_Mag"])

    ev = pd.DataFrame(records)
    agg = (
        ev.groupby(["Stkcd", "Year"], as_index=False)
        .agg(
            Earliest_Restate_Date=("Restate_AnnounceDate", "min"),
            Restate_ProfitDown_Mag=("Restate_ProfitDown", "max"),
        )
    )
    agg["Ever_Restate"] = 1
    return agg


def _extract_fiscal_years_from_activity(text: object, announce_date: str) -> List[int]:
    """Conservatively extract misstated annual-report fiscal years from CSRC penalty `Activity` text."""
    s = str(text or "").strip()
    if not s or s.upper() in {"NAN", "NONE"}:
        return []
    ann_m = re.match(r"^(\d{4})", announce_date or "")
    ann_yr = int(ann_m.group(1)) if ann_m else 9999
    years: set[int] = set()
    # Pattern 1: e.g. `2018年年度报告`, `2019、2020年年报`, `2017年至2019年财务报表`
    pat1 = re.compile(
        r"((?:20\d{2})(?:\s*[、,，/及和与至~—-]\s*(?:20\d{2}))*)\s*年(?:度)?\s*(?:年度报告|年报|财务报表|财务报告|财报)"
    )
    # Pattern 2: e.g. `2018-2020年虚增`, `2019年虚增收入`
    pat2 = re.compile(
        r"((?:20\d{2})(?:\s*[至~—-]\s*(?:20\d{2}))?)\s*年(?:度)?\s*(?:虚增|虚减|虚构|少计|多计|财务造假|业绩虚假)"
    )
    for pat in (pat1, pat2):
        for m in pat.finditer(s):
            for y in unpack_affected_fiscal_years(m.group(1)):
                if 2010 <= y < ann_yr:
                    years.add(y)
    return sorted(years)


def _extract_violation_events(viol_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract financial statement violations mapped to `(Stkcd, Year)` AND raw announcement log for provincial enforcement."""
    if viol_raw.empty:
        empty_agg = pd.DataFrame(columns=["Stkcd", "Year", "Ever_Viol", "Earliest_Viol_Date"])
        empty_ann = pd.DataFrame(columns=["Stkcd", "AnnounceYear"])
        return empty_agg, empty_ann

    df = viol_raw.copy()
    df["Stkcd"] = normalize_stkcd(df["Stkcd"])
    df["AnnounceDate_norm"] = parse_date_str(df["AnnounceDate"])

    fin_records: List[Dict[str, object]] = []
    ann_records: List[Dict[str, object]] = []

    for _, row in df.iterrows():
        stk = row["Stkcd"]
        ann_dt = str(row["AnnounceDate_norm"])
        if not stk or not ann_dt:
            continue
        ann_yr_m = re.match(r"^(\d{4})", ann_dt)
        if ann_yr_m:
            ann_records.append({"Stkcd": stk, "AnnounceYear": int(ann_yr_m.group(1))})

        raw_vy = row.get("ViolationYear")
        raw_vt = row.get("ViolationType")
        raw_vid = row.get("ViolationTypeID")
        vy_str = "" if pd.isna(raw_vy) else str(raw_vy).strip()
        vt_str = "" if pd.isna(raw_vt) else str(raw_vt).strip()
        vid_str = "" if pd.isna(raw_vid) else str(raw_vid).strip()

        # Exact per-year semicolon alignment (STK_Violation_Main aligns ViolationYear & ViolationType/ViolationTypeID 1-to-1)
        vy_parts = [p.strip() for p in vy_str.split(";")] if vy_str else []
        code_ref = vid_str if vid_str else vt_str
        vc_parts = [p.strip() for p in code_ref.split(";")] if code_ref else []
        vt_parts = [p.strip() for p in vt_str.split(";")] if vt_str else []

        target_years: List[int] = []
        if vy_parts and vc_parts and len(vy_parts) == len(vc_parts):
            seen_yrs: set[int] = set()
            for idx_p, (y_tok, c_tok) in enumerate(zip(vy_parts, vc_parts)):
                t_tok = vt_parts[idx_p] if len(vt_parts) == len(vy_parts) else ""
                combined_tok = f"{c_tok} {t_tok}".strip()
                if not is_financial_statement_violation(combined_tok):
                    continue
                for yr in unpack_affected_fiscal_years(y_tok):
                    if yr not in seen_yrs:
                        seen_yrs.add(yr)
                        target_years.append(yr)
            target_years.sort()
        else:
            combined_row = f"{vid_str} {vt_str}".strip()
            if not is_financial_statement_violation(combined_row):
                continue
            target_years = unpack_affected_fiscal_years(raw_vy)
            if not target_years and pd.notna(row.get("Activity")):
                target_years = _extract_fiscal_years_from_activity(row.get("Activity"), ann_dt)

        for yr in target_years:
            if ann_dt <= f"{yr}-12-31":
                continue
            fin_records.append(
                {
                    "Stkcd": stk,
                    "Year": int(yr),
                    "Viol_AnnounceDate": ann_dt,
                }
            )

    ann_df = pd.DataFrame(ann_records).drop_duplicates() if ann_records else pd.DataFrame(columns=["Stkcd", "AnnounceYear"])
    if not fin_records:
        return pd.DataFrame(columns=["Stkcd", "Year", "Ever_Viol", "Earliest_Viol_Date"]), ann_df

    ev = pd.DataFrame(fin_records)
    agg = (
        ev.groupby(["Stkcd", "Year"], as_index=False)
        .agg(Earliest_Viol_Date=("Viol_AnnounceDate", "min"))
    )
    agg["Ever_Viol"] = 1
    return agg, ann_df


def _compute_provincial_enforcement_intensity(
    panel_base: pd.DataFrame,
    ann_df: pd.DataFrame,
) -> pd.Series:
    """Compute lagged 3-year leave-one-firm-out provincial enforcement intensity (`[t-3, t-1]`)."""
    if ann_df.empty:
        return pd.Series(0.0, index=panel_base.index, dtype=float)

    stk_to_prov = dict(zip(panel_base["Stkcd"], panel_base["Province"]))
    ann = ann_df.copy()
    ann["Province"] = ann["Stkcd"].map(stk_to_prov).fillna("未知")

    # Distinct sanctioned firms per `(Province, AnnounceYear)`
    sanctioned_by_prov_yr: Dict[Tuple[str, int], set[str]] = {}
    for _, r in ann.iterrows():
        sanctioned_by_prov_yr.setdefault((str(r["Province"]), int(r["AnnounceYear"])), set()).add(str(r["Stkcd"]))

    firms_by_prov: Dict[str, set[str]] = {}
    for stk, prov in stk_to_prov.items():
        firms_by_prov.setdefault(str(prov), set()).add(str(stk))

    intensities: List[float] = []
    for _, row in panel_base.iterrows():
        stk_i = str(row["Stkcd"])
        prov_i = str(row["Province"])
        t = int(row["Year"])
        if prov_i in {"", "未知", "NAN", "NONE", "nan"}:
            intensities.append(0.0)
            continue
        denom_firms = firms_by_prov.get(prov_i, set()) - {stk_i}
        if not denom_firms:
            intensities.append(0.0)
            continue
        hit_firms: set[str] = set()
        for lag_y in (t - 3, t - 2, t - 1):
            # Restrict numerator to `denom_firms` so out-of-sample/financial/delisted firms never inflate ratio > 1.0
            hit_firms |= (sanctioned_by_prov_yr.get((prov_i, lag_y), set()) & denom_firms)
        intensities.append(len(hit_firms) / float(len(denom_firms)))

    return pd.Series(intensities, index=panel_base.index, dtype=float)


def run_step03_labels(
    raw_dir: Union[str, Path],
    out_dir: Union[str, Path],
    fin_panel: Optional[pd.DataFrame] = None,
    gov_panel: Optional[pd.DataFrame] = None,
    min_year: int = 2017,
    max_year: int = 2024,
) -> pd.DataFrame:
    """Execute Step 03: Construct Point-in-Time masked E1 labels & C1-1 clean-opinion audit failure DVs."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    assert_output_not_in_raw(out_path, raw_path)
    snapshot = ReadOnlyDirSnapshot.capture(raw_path)

    if fin_panel is None:
        fin_panel = pd.read_parquet(out_path / "01_financials_panel.parquet")
    if gov_panel is None:
        gov_panel = pd.read_parquet(out_path / "02_audit_governance_panel.parquet")

    eiqd_dir = raw_path / "cnrds" / "eiqd"
    rv_dir = raw_path / "csmar" / "restatement_violation"
    cfnd_dir = raw_path / "cnrds" / "cfnd"

    eiqd_raw = load_concat_tables(
        eiqd_dir, prefix_patterns=("EIQD",), alias_map=EIQD_ALIASES, allow_empty=True
    )
    # Handle real CNRDS EIQD schema (`Scode, Year, Occ_Explicit, Earning_Direction, Wn_Tax`, no `AnnounceDate`):
    # Derive exact Point-in-Time `AnnounceDate` from CNRDS `FRDT.ActlDt(Scode, Year)` (fallback: `(Year+1)-04-30`).
    if not eiqd_raw.empty and "Occ_Explicit" in eiqd_raw.columns and "AnnounceDate" not in eiqd_raw.columns:
        eq = eiqd_raw.copy()
        eq["Stkcd"] = normalize_stkcd(eq["Stkcd"] if "Stkcd" in eq.columns else eq["Scode"])
        eq["DiscYear"] = extract_year(eq["Year"] if "Year" in eq.columns else eq.get("会计年度", pd.Series("", index=eq.index)))
        eq = eq.dropna(subset=["DiscYear"]).copy()
        eq["DiscYear"] = eq["DiscYear"].astype(int)
        # Join exact annual report filing date from FRDT if available
        actl_map: Dict[Tuple[str, int], str] = {}
        frdt_raw = load_concat_tables(
            raw_path / "cnrds" / "frdt",
            prefix_patterns=("FRDT_Disclosure",),
            alias_map={"Stkcd": ("Scode", "SCode", "Stkcd", "股票代码"), "Date": ("Date", "统计日期"), "ActlDt": ("ActlDt", "实际披露时间", "实际披露日期")},
            allow_empty=True,
        )
        if not frdt_raw.empty and "Date" in frdt_raw.columns:
            fr = frdt_raw.copy()
            fr["Date_norm"] = parse_date_str(fr["Date"])
            # Strictly keep annual reports (`YYYY-12-31`) so Q1/interim filing dates never sneak in!
            fr = fr[fr["Date_norm"].str.endswith("-12-31")].copy()
            fr["Stkcd"] = normalize_stkcd(fr["Stkcd"])
            fr["Yr"] = extract_year(fr["Date_norm"])
            fr["Dt"] = parse_date_str(fr["ActlDt"])
            fr = fr[(fr["Stkcd"] != "") & fr["Yr"].notna() & (fr["Dt"] != "")]
            for s, y, d in zip(fr["Stkcd"], fr["Yr"].astype(int), fr["Dt"]):
                k = (s, y)
                if k not in actl_map or d < actl_map[k]:
                    actl_map[k] = d
        eq["AnnounceDate"] = [
            actl_map.get((s, int(y)), f"{int(y) + 1}-04-30")
            for s, y in zip(eq["Stkcd"], eq["DiscYear"])
        ]
        # Strictly exclude pure tax-law adjustments (`Wn_Tax == 1`) and vague `"以前年度"` rows (`Occ_Explicit` empty)
        wt = eq.get("Wn_Tax", pd.Series("0", index=eq.index)).fillna("0").astype(str).str.strip()
        eq["RestatedYear"] = eq["Occ_Explicit"].fillna("").astype(str).str.strip()
        eq["ErrorFlag"] = np.where((wt.isin({"0", "0.0", ""})) & (eq["RestatedYear"] != ""), "1", "0")
        eq["RestateReason"] = np.where(eq["ErrorFlag"] == "1", "前期会计差错更正", "税率调整")
        # EIQD omits RMB adjustment amounts; leave NetProfitAdj NaN so monetary Restate_ProfitDown_Mag stays pure RMB!
        eq["NetProfitAdj"] = np.nan
        eiqd_raw = eq[["Stkcd", "AnnounceDate", "RestatedYear", "RestateReason", "ErrorFlag", "NetProfitAdj"]].copy()
    fn_err_raw = load_concat_tables(
        rv_dir, prefix_patterns=("FN_ErrorCorrect",), alias_map=EIQD_ALIASES, allow_empty=True
    )
    aiq_restate_raw = load_concat_tables(
        rv_dir,
        prefix_patterns=("AIQ_LCFinRestatY",),
        alias_map={
            "Stkcd": ("Symbol", "Stkcd", "证券代码"),
            "AnnounceDate": ("DeclareDate", "公告日期"),
            "RestatedYear": ("RestatementYear", "重述年度"),
            "RestatementObject": ("RestatementObject", "重述对象"),
            "RestatementType": ("RestatementType", "重述类型"),
            "IsFinancialDataChange": ("IsFinancialDataChange", "是否涉及财务数据变更"),
            "Title": ("Title", "公告标题"),
            "ChangeDescription": ("ChangeDescription", "变更描述"),
            "SurplusChange": ("SurplusChange", "盈余变更方向"),
            "InfluenceAmount": ("InfluenceAmount", "影响金额"),
        },
        allow_empty=True,
    )
    aiq_restate_df = pd.DataFrame()
    if not aiq_restate_raw.empty:
        aq = aiq_restate_raw.copy()
        obj_s = aq["RestatementObject"].fillna("").astype(str).str.strip() if "RestatementObject" in aq.columns else pd.Series("1", index=aq.index)
        chg_s = aq["IsFinancialDataChange"].fillna("").astype(str).str.strip() if "IsFinancialDataChange" in aq.columns else pd.Series("1", index=aq.index)
        typ_s = aq["RestatementType"].fillna("").astype(str).str.strip() if "RestatementType" in aq.columns else pd.Series("", index=aq.index)
        # Keep annual/audit/financial reports (1,5,6), actual financial data changes (1),
        # and exclude pure accounting policy changes (10), stock splits (11), stock dividends (12).
        aq = aq[
            obj_s.isin({"1", "1.0", "5", "5.0", "6", "6.0"})
            & chg_s.isin({"1", "1.0"})
            & ~typ_s.isin({"10", "10.0", "11", "11.0", "12", "12.0"})
        ].copy()
        if not aq.empty:
            title_s = aq.get("Title", pd.Series("", index=aq.index)).fillna("").astype(str)
            desc_s = aq.get("ChangeDescription", pd.Series("", index=aq.index)).fillna("").astype(str)
            aq["RestateReason"] = (title_s + " " + desc_s).str.strip()
            # Keep only downward earnings adjustments as negative NetProfitAdj (SurplusChange==2 -> 调减)
            sc_s = aq.get("SurplusChange", pd.Series("", index=aq.index)).fillna("").astype(str).str.strip()
            amt = pd.to_numeric(aq.get("InfluenceAmount", np.nan), errors="coerce")
            aq["NetProfitAdj"] = np.where(sc_s.isin({"2", "2.0"}), -amt.abs(), np.nan)
            aq["ErrorFlag"] = np.nan
            aiq_restate_df = aq[["Stkcd", "AnnounceDate", "RestatedYear", "RestateReason", "ErrorFlag", "NetProfitAdj"]].copy()
    viol_raw = load_concat_tables(
        rv_dir, prefix_patterns=("VIOL", "STK_Violation"), alias_map=VIOL_ALIASES, allow_empty=True
    )
    # Complement/fallback with CSMAR `专题研究系列 -> 资本市场监管` official enforcement tables
    reg_dir = raw_path / "csmar" / "regulatory"
    reg_frames: List[pd.DataFrame] = []
    if not viol_raw.empty:
        reg_frames.append(viol_raw)
    cms_reg_aliases = {
        "Stkcd": ("Symbol", "Stkcd", "证券代码", "上市公司代码"),
        "AnnounceDate": ("DeclareDate", "SupervisionDate", "PunishmentDate", "公告日期"),
        "ViolationYear": ("ViolationYear", "违规年度"),
        "ViolationType": ("ViolationType", "违规类型"),
        "Activity": ("Activity", "违规行为"),
        "Supervisor": ("Supervisor", "作出处罚决定的机构", "作出处分决定机构", "出具监管决定书机构"),
        "IsListedCom": ("IsListedCom", "是否是上市公司"),
    }
    for pfx in ("CMS_ListedCoDisciplPunish", "CMS_RCSRCSupervLetter", "CMS_CSRCAdminPunish"):
        part = load_concat_tables(reg_dir, prefix_patterns=(pfx,), alias_map=cms_reg_aliases, allow_empty=True)
        if not part.empty:
            if "IsListedCom" in part.columns:
                part = part[part["IsListedCom"].fillna("1").astype(str).str.strip().isin({"1", "1.0", "是"})].copy()
            reg_frames.append(part)
    if reg_frames:
        viol_raw = pd.concat(reg_frames, ignore_index=True)

    cfnd_raw = load_concat_tables(
        cfnd_dir, prefix_patterns=("CFND",), alias_map=CFND_ALIASES, allow_empty=True
    )

    restate_agg = _extract_restatement_events([eiqd_raw, fn_err_raw, aiq_restate_df])
    viol_agg, viol_ann_log = _extract_violation_events(viol_raw)

    # Include CNRDS VPCE company-level violation announcements in provincial enforcement intensity log
    # (no `ViolationYear` column in VPCE, so never used to fabricate firm-year `Ever_Viol`).
    vpce_raw = load_concat_tables(
        raw_path / "cnrds" / "vpce",
        prefix_patterns=("VPCE_Company",),
        alias_map={"Stkcd": ("SCode", "Stkcd", "股票代码"), "AnnounceDate": ("AnncDate", "公告日期")},
        allow_empty=True,
    )
    if not vpce_raw.empty:
        vp = vpce_raw.copy()
        vp["Stkcd"] = normalize_stkcd(vp["Stkcd"])
        vp["Ann_dt"] = parse_date_str(vp["AnnounceDate"])
        vp["AnnounceYear"] = extract_year(vp["Ann_dt"])
        vp = vp[(vp["Stkcd"] != "") & vp["AnnounceYear"].notna()].copy()
        vp_ann = vp[["Stkcd", "AnnounceYear"]].copy()
        vp_ann["AnnounceYear"] = vp_ann["AnnounceYear"].astype(int)
        viol_ann_log = pd.concat([viol_ann_log, vp_ann], ignore_index=True).drop_duplicates()

    base = fin_panel[["Stkcd", "Year", "Province"]].merge(
        gov_panel[["Stkcd", "Year", "opinion_code", "CleanOpinion"]],
        on=["Stkcd", "Year"],
        how="left",
    )
    base["CleanOpinion"] = base["CleanOpinion"].fillna(1).astype(int)

    panel = base.merge(restate_agg, on=["Stkcd", "Year"], how="left")
    panel = panel.merge(viol_agg, on=["Stkcd", "Year"], how="left")

    panel["Ever_Restate"] = pd.to_numeric(panel["Ever_Restate"], errors="coerce").fillna(0).astype(int)
    panel["Ever_Viol"] = pd.to_numeric(panel["Ever_Viol"], errors="coerce").fillna(0).astype(int)
    panel["Earliest_Restate_Date"] = panel["Earliest_Restate_Date"].fillna("")
    panel["Earliest_Viol_Date"] = panel["Earliest_Viol_Date"].fillna("")
    panel["Restate_ProfitDown_Mag"] = np.log1p(
        pd.to_numeric(panel["Restate_ProfitDown_Mag"], errors="coerce").fillna(0.0)
    )

    panel["Ever_Misstate"] = np.maximum(panel["Ever_Restate"], panel["Ever_Viol"]).astype(int)

    def _min_nonempty_date(d1: str, d2: str) -> str:
        if d1 and d2:
            return min(d1, d2)
        return d1 or d2

    panel["FirstAnnounceDate"] = [
        _min_nonempty_date(str(d1), str(d2))
        for d1, d2 in zip(panel["Earliest_Restate_Date"], panel["Earliest_Viol_Date"])
    ]

    # Sanity check: No positive event may have `FirstAnnounceDate <= Year-12-31`
    invalid_early = panel[
        (panel["Ever_Misstate"] == 1)
        & (panel["FirstAnnounceDate"] != "")
        & (panel["FirstAnnounceDate"] <= (panel["Year"].astype(str) + "-12-31"))
    ]
    if not invalid_early.empty:
        raise TemporalLeakageError(
            f"Invalid restatement/violation date <= fiscal year-end detected: {len(invalid_early)} rows."
        )

    # ========================================================================
    # Track E (`E1`): Strict Out-of-Time Split & May 1 Point-in-Time Masking
    # ========================================================================
    panel["partition"] = panel["Year"].map(assign_e1_partition)
    panel["Y_train_tuning"] = apply_point_in_time_mask(
        panel["Ever_Misstate"], panel["FirstAnnounceDate"], MASK_CUTOFF_TRAIN_TUNING
    )
    panel["Y_train_refit_2024"] = apply_point_in_time_mask(
        panel["Ever_Misstate"], panel["FirstAnnounceDate"], MASK_CUTOFF_TRAIN_REFIT_2024
    )
    panel["Y_val"] = apply_point_in_time_mask(
        panel["Ever_Misstate"], panel["FirstAnnounceDate"], MASK_CUTOFF_VAL
    )
    panel["Y_test"] = apply_point_in_time_mask(
        panel["Ever_Misstate"], panel["FirstAnnounceDate"], MASK_CUTOFF_TEST
    )

    # Canonical active label per partition (`-1` on `prior_base` 2017 so it never enters loss!)
    y_active = np.full(len(panel), -1, dtype=int)
    m_tr = panel["partition"] == "train"
    m_va = panel["partition"] == "val"
    m_te = panel["partition"] == "test"
    y_active[m_tr] = panel.loc[m_tr, "Y_train_tuning"].to_numpy()
    y_active[m_va] = panel.loc[m_va, "Y_val"].to_numpy()
    y_active[m_te] = panel.loc[m_te, "Y_test"].to_numpy()
    panel["Y_e1_active"] = y_active

    # Point-in-Time `Is_FirstTime_Offender` (for E1 Table 4 Panel A Subgroup Stress Test 2):
    # Checks whether firm i had ANY prior fiscal year (< t) event announced ON OR BEFORE `(t+1)-04-30`!
    panel = panel.sort_values(["Stkcd", "Year"]).reset_index(drop=True)
    first_offender_flags: List[int] = []
    prior_events_by_stk: Dict[str, List[str]] = {}
    for _, row in panel.iterrows():
        stk = str(row["Stkcd"])
        yr = int(row["Year"])
        cutoff = feature_freeze_date(yr)
        known_prior = [dt for dt in prior_events_by_stk.get(stk, []) if dt and dt <= cutoff]
        first_offender_flags.append(int(len(known_prior) == 0))
        if int(row["Ever_Misstate"]) == 1 and str(row["FirstAnnounceDate"]):
            prior_events_by_stk.setdefault(stk, []).append(str(row["FirstAnnounceDate"]))
    panel["Is_FirstTime_Offender"] = first_offender_flags

    # ========================================================================
    # Track C (`C1-1`): Clean-Opinion Ex-Post Audit Failure Dependent Variables
    # ========================================================================
    # Baseline C1-1 definition: issued Standard Unqualified Opinion (`CleanOpinion == 1`) in year t,
    # yet year-t financial statements subsequently underwent substantive error restatement (within t+1..t+3
    # or observed post-period) or financial violation punishment.
    restate_within_3yr = (
        (panel["Ever_Restate"] == 1)
        & (panel["Earliest_Restate_Date"] != "")
        & (panel["Earliest_Restate_Date"] <= ((panel["Year"] + 3).astype(str) + "-12-31"))
    ).astype(int)

    panel["Fail_Restate_AllOp"] = restate_within_3yr
    panel["Fail_Viol_AllOp"] = panel["Ever_Viol"]
    panel["AuditFail_AllOp"] = np.maximum(panel["Fail_Restate_AllOp"], panel["Fail_Viol_AllOp"]).astype(int)

    # Clean-opinion restricted dependent variables (`NaN` when `CleanOpinion == 0` so baseline FE
    # automatically honors auditing theory definition; `*_AllOp` serves Table 5 Panel A robustness)
    clean_mask = panel["CleanOpinion"] == 1
    panel["Fail_Restate"] = np.where(clean_mask, panel["Fail_Restate_AllOp"], np.nan)
    panel["Fail_Viol"] = np.where(clean_mask, panel["Fail_Viol_AllOp"], np.nan)
    panel["AuditFail"] = np.where(clean_mask, panel["AuditFail_AllOp"], np.nan)

    # Partially Observable Bivariate Probit Exposure Equation Exclusives (Table 4 Panel C):
    panel["Prov_Enforce_Intensity"] = _compute_provincial_enforcement_intensity(panel, viol_ann_log)

    if not cfnd_raw.empty:
        cf = cfnd_raw.copy()
        cf["Stkcd"] = normalize_stkcd(cf["Stkcd"])
        cf["Year"] = extract_year(cf["Accper"])
        cf = cf.dropna(subset=["Year"]).copy()
        cf["Year"] = cf["Year"].astype(int)
        if "MediaNegTotal" in cf.columns:
            neg_n = pd.to_numeric(cf["MediaNegTotal"], errors="coerce").fillna(0.0)
        else:
            p_neg = pd.to_numeric(cf.get("PaperNegNum", 0.0), errors="coerce").fillna(0.0)
            n_neg = pd.to_numeric(cf.get("NetNegNum", 0.0), errors="coerce").fillna(0.0)
            neg_n = p_neg + n_neg
        cf["_neg_raw"] = neg_n.clip(lower=0.0)
        # Sum across daily rows (CNRDS CFND Paper + Web daily files); stays identical for single-row annual files!
        cf_agg = cf.groupby(["Stkcd", "Year"], as_index=False)["_neg_raw"].sum()
        cf_agg["Media_Neg_Count"] = np.log1p(cf_agg["_neg_raw"])
        panel = panel.merge(cf_agg[["Stkcd", "Year", "Media_Neg_Count"]], on=["Stkcd", "Year"], how="left")
    else:
        panel["Media_Neg_Count"] = 0.0
    panel["Media_Neg_Count"] = panel["Media_Neg_Count"].fillna(0.0)

    panel = panel[(panel["Year"] >= min_year) & (panel["Year"] <= max_year)].copy()
    panel = panel.drop(columns=["Province", "opinion_code"], errors="ignore")
    panel = panel.sort_values(["Stkcd", "Year"]).reset_index(drop=True)

    out_path.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_path / "03_labels_panel.parquet", index=False)

    summary = {
        "total_firm_years": int(len(panel)),
        "cutoffs": {
            "train_tuning": MASK_CUTOFF_TRAIN_TUNING,
            "train_refit_2024": MASK_CUTOFF_TRAIN_REFIT_2024,
            "val": MASK_CUTOFF_VAL,
            "test": MASK_CUTOFF_TEST,
        },
        "positives_by_partition": {
            part: {
                "n_obs": int((panel["partition"] == part).sum()),
                "ever_misstate": int(panel.loc[panel["partition"] == part, "Ever_Misstate"].sum()),
                "active_masked_pos": int((panel.loc[panel["partition"] == part, "Y_e1_active"] == 1).sum()),
            }
            for part in ("prior_base", "train", "val", "test")
        },
    }
    (out_path / "03_labels_meta.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    snapshot.assert_unchanged()
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 03: Build Point-in-Time labels & C1-1 audit failure DVs.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--min-year", type=int, default=2017)
    parser.add_argument("--max-year", type=int, default=2024)
    args = parser.parse_args()
    df = run_step03_labels(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        min_year=args.min_year,
        max_year=args.max_year,
    )
    print(f"[Step 03 Done] Saved {len(df)} firm-years -> {Path(args.out_dir) / '03_labels_panel.parquet'}")


if __name__ == "__main__":
    main()
