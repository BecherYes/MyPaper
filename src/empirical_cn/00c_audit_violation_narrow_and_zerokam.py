"""Phase 0 (Go/No-Go Gate 1): Event-level Narrow-DV Audit, Same-Engagement Auditor Accountability,
and 992 Clean-Opinion Zero-KAM Forensics.

Strictly READ-ONLY access to `data/` (`_shared_data`).
All outputs written strictly inside current worktree:
  - results/tables_cn/phase0_violation_event_bridge.parquet
  - results/tables_cn/phase0_firm_year_narrow_dvs.parquet
  - results/tables_cn/phase0_ambiguous_and_zero_audit.xlsx
  - results/tables_cn/phase0_go_nogo_summary.md
  - results/tables_cn/phase0_go_nogo_summary.json
  - docs/track_e1_linkage_memo.md (read-only memo; zero edits to `paper/`)
"""
from __future__ import annotations

import json
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# Allow importing econ_utils from same directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
import econ_utils as eu  # noqa: E402

# ---------------------------------------------------------------------------
# Paths (strictly read-only on data/)
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
PANEL_PATH = Path("results/tables_cn/c1_analysis_panel.parquet")
LABELS_PATH = DATA_DIR / "processed/03_labels_panel.parquet"
GOV_PATH = DATA_DIR / "processed/02_audit_governance_panel.parquet"
KAM_PROC_PATH = DATA_DIR / "processed/04_kam_items.parquet"

VIOL_XLSX = DATA_DIR / "raw/csmar/restatement_violation/STK_Violation_Main_2014_2026.xlsx"
RESTATE_CSMAR_XLSX = DATA_DIR / "raw/csmar/restatement_violation/AIQ_LCFinRestatY_2016_2021.xlsx"
RESTATE_CNINFO_CSV = DATA_DIR / "raw/csmar/restatement_violation/FN_ErrorCorrect_cninfo_2016_2026.csv"
RESTATE_EIQD_XLSX = DATA_DIR / "raw/cnrds/eiqd/EIQD_Restatement_2016_2026.xlsx"
FRDT_XLSX = DATA_DIR / "raw/cnrds/frdt/FRDT_Disclosure_2016_2025.xlsx"

PUNISH_XLSX = DATA_DIR / "raw/csmar/regulatory/CMS_CSRCAdminPunish_2014_2026.xlsx"
SUPERV_XLSX = DATA_DIR / "raw/csmar/regulatory/CMS_RCSRCSupervLetter_2014_2026.xlsx"
FIN_AUDIT_XLSX = DATA_DIR / "raw/csmar/audit/FIN_Audit_2012_2025.xlsx"
FIN_KAM_XLSX = DATA_DIR / "raw/csmar/audit/FIN_Audit_KAM_2016_2025.xlsx"

OUT_DIR = Path("results/tables_cn")
DOCS_DIR = Path("docs")

CONTROLS = [
    "AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len",
    "Size", "Lev", "ROA", "Loss", "Growth", "InvRec", "CashRatio", "OCF",
    "Top1", "Indep", "Dual", "Big4", "Tenure", "Switch", "LnFee", "IC_Weakness",
]

# ---------------------------------------------------------------------------
# Fast streaming XLSX reader (handles large CSMAR/CNRDS xlsx without openpyxl overhead)
# ---------------------------------------------------------------------------
def read_xlsx_fast(path: Path, keep_cols: Optional[Set[str]] = None) -> pd.DataFrame:
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        ss: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall("s:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        sheet = "xl/worksheets/sheet1.xml"
        header: Dict[str, str] = {}
        rows: List[Dict[str, str]] = []
        row_idx = 0
        for _, elem in ET.iterparse(z.open(sheet), events=("end",)):
            if elem.tag.endswith("}row"):
                vals: Dict[str, str] = {}
                for c in elem:
                    ref = "".join(ch for ch in c.attrib.get("r", "") if ch.isalpha())
                    if row_idx > 0 and keep_cols is not None and header.get(ref) not in keep_cols:
                        continue
                    t = c.attrib.get("t")
                    if t == "inlineStr":
                        vals[ref] = "".join(el.text or "" for el in c.findall(".//s:t", ns))
                    else:
                        v = c.find("s:v", ns)
                        if v is not None and v.text is not None:
                            vals[ref] = ss[int(v.text)] if (t == "s" and ss) else v.text
                if row_idx == 0:
                    header = {k: str(v).strip() for k, v in vals.items()}
                else:
                    # Map ref -> col name
                    rec = {header[k]: v for k, v in vals.items() if k in header}
                    if rec:
                        rows.append(rec)
                row_idx += 1
                elem.clear()
    df = pd.DataFrame(rows)
    return df


def _clean_date(s: object) -> str:
    txt = str(s or "").strip()
    m = re.search(r"(20\d{2})[-/\.](\d{1,2})[-/\.](\d{1,2})", txt)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    # Excel serial date fallback
    if re.match(r"^\d{5}(\.0)?$", txt):
        try:
            dt = pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(float(txt)))
            return dt.strftime("%Y-%m-%d")
        except Exception:
            pass
    return ""


def _extract_years_from_str(s: str) -> List[int]:
    yrs: Set[int] = set()
    # Range expressions like 2017年至2019年, 2017-2019, 2017~2019
    for m in re.finditer(r"(20[12]\d)\s*(?:年度|年)?\s*(?:至|到|-|—|~|－)\s*(20[12]\d)", s):
        y1, y2 = int(m.group(1)), int(m.group(2))
        if 2010 <= y1 <= y2 <= 2026 and (y2 - y1) <= 10:
            yrs.update(range(y1, y2 + 1))
    for m in re.finditer(r"(20[12]\d)", s):
        y = int(m.group(1))
        if 2010 <= y <= 2026:
            yrs.add(y)
    return sorted(yrs)


# ---------------------------------------------------------------------------
# 1. Load exact annual report filing dates (FRDT + AuditDate fallback)
# ---------------------------------------------------------------------------
def load_filing_dates(gov: pd.DataFrame) -> pd.DataFrame:
    frdt = read_xlsx_fast(FRDT_XLSX, keep_cols={"Scode", "Date", "ActlDt", "FrstAppt"})
    frdt = frdt[frdt["Scode"].astype(str).str.match(r"^\d{6}$", na=False)].copy()
    frdt["Stkcd"] = frdt["Scode"].astype(str).str.strip().str.zfill(6)
    frdt["Date_clean"] = frdt["Date"].map(_clean_date)
    frdt = frdt[frdt["Date_clean"].str.endswith("-12-31")].copy()
    frdt["Year"] = frdt["Date_clean"].str[:4].astype(int)
    frdt["FRDT_FilingDate"] = frdt["ActlDt"].map(_clean_date)
    frdt = frdt[frdt["FRDT_FilingDate"] != ""].sort_values(["Stkcd", "Year", "FRDT_FilingDate"])
    frdt = frdt.drop_duplicates(["Stkcd", "Year"], keep="first")[["Stkcd", "Year", "FRDT_FilingDate"]]

    g = gov[["Stkcd", "Year", "AuditDate_norm", "AuditFirmNorm", "OpinionRaw", "opinion_code", "Is_Disclaimer"]].copy()
    g["Stkcd"] = g["Stkcd"].astype(str).str.strip().str.zfill(6)
    g["Year"] = g["Year"].astype(int)
    g["AuditDate_clean"] = g["AuditDate_norm"].map(_clean_date)
    out = g.merge(frdt, on=["Stkcd", "Year"], how="left")
    out["FRDT_FilingDate"] = out["FRDT_FilingDate"].fillna("")
    # AnnualReportFilingDate: prefer exact FRDT ActlDt; fallback to AuditDate_norm; final fallback t+1-04-30
    out["FilingDate_Source"] = np.where(
        out["FRDT_FilingDate"] != "",
        "FRDT",
        np.where(out["AuditDate_clean"] != "", "AuditDate", "DefaultApr30"),
    )
    out["AnnualReportFilingDate"] = np.where(
        out["FRDT_FilingDate"] != "",
        out["FRDT_FilingDate"],
        np.where(
            out["AuditDate_clean"] != "",
            out["AuditDate_clean"],
            (out["Year"] + 1).astype(str) + "-04-30",
        ),
    )
    return out


# ---------------------------------------------------------------------------
# 2. Deterministic Rule-Based Classifier for STK_Violation_Main (100% blind to Div_MK)
# ---------------------------------------------------------------------------
FIN_VTYPE_CODES = {"P2501", "P2502", "P2503", "P2505", "P2506", "P2515"}
FIN_VTYPE_WORDS = ("虚构利润", "虚列资产", "虚假记载", "重大遗漏", "披露不实", "一般会计处理不当", "推迟披露")
CORE_ACCT_VTYPE_CODES = {"P2501", "P2502", "P2503", "P2515"}

FS_CONTENT_RE = re.compile(
    r"(营业收入|净利润|利润总额|归母净利润|扣非净利润|资产总额|净资产|负债|商誉|存货|"
    r"应收账款|其他应收款|坏账准备|减值准备|信用减值|研发费用|营业成本|销售费用|管理费用|"
    r"财务费用|在建工程|固定资产|无形资产|长期股权投资|递延所得税|货币资金|现金流|"
    r"财务报表|财务报告|财务数据|会计差错|追溯调整|前期差错|会计核算|会计处理|收入确认|"
    r"跨期确认|虚增|虚减|少计|多计|未计提|计提不充分|财务造假|重述|附注|关联交易|资金占用|违规担保)"
)

STRICT_FS_NUMBER_RE = re.compile(
    r"(营业收入|净利润|利润总额|资产总额|净资产|商誉|存货|应收账款|其他应收款|坏账准备|"
    r"减值准备|研发费用|营业成本|在建工程|固定资产|无形资产|长期股权投资|货币资金|"
    r"财务报表|财务报告|财务数据|会计差错|追溯调整|前期差错|会计核算|会计处理|收入确认|"
    r"跨期确认|虚增|虚减|少计|多计|未计提|计提不充分|财务造假|重述|合并报表|报表科目|附注)"
)

QUARTER_SEMI_RE = re.compile(
    r"(第一季度报告|一季报|半年度报告|半年报|中报|第三季度报告|三季报|季度报告|季报)"
)
FORECAST_RE = re.compile(r"(业绩预告|业绩快报|盈利预测)")
NON_FS_ADHOC_RE = re.compile(
    r"(短线交易|内幕交易|违规减持|超比例减持|窗口期买卖|敏感期买卖|权益变动报告书|"
    r"要约收购|股票回购|募集资金专项|募集资金使用|未及时披露重大合同|未及时披露诉讼|"
    r"未履行审议程序|股东大会|董事会审议|独立董事|高管任职|股票交易异常波动|操纵市场|"
    r"信披直通车|未按期披露业绩预告|股份质押未及时披露|股权冻结未及时披露)"
)


def classify_sanction_tier(supervisor: str, filename: str, pmeasure: str, ptype: str) -> str:
    txt = f"{filename} {pmeasure} {ptype}"
    sup = str(supervisor or "")
    if "行政处罚" in txt or "市场禁入" in txt or "P2604" in str(ptype) or "P2605" in str(ptype):
        return "AdminPenalty"
    if any(k in txt for k in ("责令改正", "警示函", "监管谈话", "行政监管措施", "责令公开说明", "监管措施")):
        return "AdminMeasure"
    if any(k in txt for k in ("公开谴责", "通报批评", "公开认定", "纪律处分")):
        return "SelfRegDisciplinary"
    if any(k in txt for k in ("监管关注", "监管函", "工作函", "口头警示", "提醒", "关注函")):
        return "RegulatoryFocus"
    if "证监会" in sup or "证监局" in sup:
        return "AdminMeasure"
    if "交易所" in sup:
        return "RegulatoryFocus"
    return "Other"


def check_mentions_annual_for_year(text: str, yr: int) -> bool:
    """True iff text explicitly references Year-yr annual report / audited financial statements."""
    # Direct pattern: 2019年年报 / 2019年年度报告 / 2019年度报告 / 2019年度财务报表 / 2019年报
    p_direct = re.compile(
        rf"{yr}\s*(?:年度|年)?\s*(?:年度报告|年报|经审计|审计报告|财务报告|财务报表|年度财务)"
    )
    if p_direct.search(text):
        return True
    # Multi-year list or range followed by 年报/年度报告/年度财务:
    # e.g., "2018年、2019年年度报告", "2018年至2020年年报", "2018-2020年度报告"
    for m in re.finditer(
        r"((?:20[12]\d(?:\s*年)?(?:\s*[、,，及和至到\-—~－]\s*)?){2,8})\s*(?:年度报告|年报|年度财务报表|年度财务报告|年财务报告)",
        text,
    ):
        span_yrs = _extract_years_from_str(m.group(1))
        if yr in span_yrs:
            return True
    # Generic "2019年...年度报告" within short window (<= 25 chars without crossing another report type)
    for m in re.finditer(rf"{yr}年([^。；\n]{{0,25}})(年度报告|年报|经审计|年度财务)", text):
        mid = m.group(1)
        if not QUARTER_SEMI_RE.search(mid) and not FORECAST_RE.search(mid):
            return True
    return False


def check_pre_filing_known_in_text(text: str, filing_date: str) -> Tuple[bool, str]:
    """Check if violation text explicitly states a public disclosure/correction date <= filing_date."""
    if not filing_date:
        return False, ""
    # Look for explicit dates accompanied by disclosure/correction/sanction keywords
    patterns = re.finditer(
        r"(20[12]\d)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日([^。；\n]{0,30})",
        text,
    )
    prior_hits: List[str] = []
    for m in patterns:
        dt = f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        ctx_after = m.group(4)
        start = max(0, m.start() - 20)
        ctx_before = text[start:m.start()]
        ctx = ctx_before + ctx_after
        if dt <= filing_date and any(
            k in ctx for k in ("更正", "披露上述", "公告上述", "自查", "立案调查", "收到", "警示函", "责令改正", "监管函", "补充披露")
        ):
            # Exclude annual report's own filing date phrasing ("2020年4月29日披露2019年年报")
            if not re.search(r"(披露|发布).{0,10}(年度报告|年报)", ctx):
                prior_hits.append(dt)
    if prior_hits:
        return True, min(prior_hits)
    return False, ""


def audit_violations_and_restatements(
    panel: pd.DataFrame,
    filing_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    # Map (Stkcd, Year) -> AnnualReportFilingDate
    fmap: Dict[Tuple[str, int], str] = {
        (r.Stkcd, int(r.Year)): r.AnnualReportFilingDate
        for r in filing_df.itertuples(index=False)
    }
    panel_keys: Set[Tuple[str, int]] = set(zip(panel["Stkcd"], panel["Year"].astype(int)))
    clean_keys: Set[Tuple[str, int]] = set(
        zip(
            panel.loc[panel["Sample_Clean"] == 1, "Stkcd"],
            panel.loc[panel["Sample_Clean"] == 1, "Year"].astype(int),
        )
    )

    # --- A. Parse STK_Violation_Main_2014_2026.xlsx ---
    vraw = read_xlsx_fast(VIOL_XLSX)
    vraw = vraw[vraw["Symbol"].astype(str).str.match(r"^\d{6}$", na=False)].copy()
    vraw["Stkcd"] = vraw["Symbol"].astype(str).str.strip().str.zfill(6)
    vraw["DisposalDate_c"] = vraw["DisposalDate"].map(_clean_date)
    vraw["DeclareDate_c"] = vraw["DeclareDate"].map(_clean_date)

    # Build event-level bridge
    event_rows: List[Dict[str, object]] = []
    raw_total_rows = len(vraw)
    raw_with_yr_2017_2024 = 0

    for rec in vraw.itertuples(index=False):
        stk = rec.Stkcd
        vy_str = str(getattr(rec, "ViolationYear", "") or "")
        act = str(getattr(rec, "Activity", "") or "")
        fname = str(getattr(rec, "FileName", "") or "")
        vtype = str(getattr(rec, "ViolationType", "") or "")
        vtid = str(getattr(rec, "ViolationTypeID", "") or "")
        sup = str(getattr(rec, "Supervisor", "") or "")
        pmeas = str(getattr(rec, "PunishmentMeasure", "") or "")
        ptype = str(getattr(rec, "PunishmentType", "") or "")
        docno = str(getattr(rec, "DocumentNumber", "") or "")
        is_viol = str(getattr(rec, "IsViolated", "") or "").strip()
        vid = str(getattr(rec, "ViolationID", "") or "")
        disp_dt = rec.DisposalDate_c
        decl_dt = rec.DeclareDate_c
        event_dt = min([d for d in (disp_dt, decl_dt) if d]) if (disp_dt or decl_dt) else ""

        # Parse years from ViolationYear
        vy_years = sorted({int(y) for y in re.findall(r"20[12]\d", vy_str) if 2017 <= int(y) <= 2024})
        if not vy_years:
            continue
        raw_with_yr_2017_2024 += 1

        text_all = f"{fname} {act}"
        tier = classify_sanction_tier(sup, fname, pmeas, ptype)
        has_fin_code = any(c in vtid for c in FIN_VTYPE_CODES)
        has_core_acct_code = any(c in vtid for c in CORE_ACCT_VTYPE_CODES)
        has_fin_word = any(w in vtype for w in FIN_VTYPE_WORDS)
        has_fs_content = bool(FS_CONTENT_RE.search(text_all))
        has_strict_fs_num = bool(STRICT_FS_NUMBER_RE.search(text_all))
        has_qtr_semi = bool(QUARTER_SEMI_RE.search(text_all))
        has_forecast = bool(FORECAST_RE.search(text_all))
        has_nonfs_adhoc = bool(NON_FS_ADHOC_RE.search(text_all))
        has_generic_annual = bool(re.search(r"(年度报告|年报|年度财务报表|年度财务报告)", text_all))
        has_periodic = bool(re.search(r"(定期报告|财务报告|财务报表|会计差错|追溯调整)", text_all))

        for yr in vy_years:
            if (stk, yr) not in panel_keys:
                continue
            fdt = fmap.get((stk, yr), f"{yr + 1}-04-30")
            explicit_ann_yr = check_mentions_annual_for_year(text_all, yr)
            # Also check if single-year ViolationYear and mentions 年报/年度报告 without citing another year's annual report
            single_yr_ann = (len(vy_years) == 1) and has_generic_annual and (not re.search(rf"(?!{yr})20[12]\d\s*(?:年度|年)?\s*(?:年度报告|年报)", text_all))
            mentions_ann = explicit_ann_yr or single_yr_ann

            # Classify ReportScope deterministically (mutually exclusive)
            if mentions_ann and has_strict_fs_num:
                scope = "AnnualReport_FS_Explicit"
            elif mentions_ann and (has_fs_content or has_fin_code):
                scope = "AnnualReport_General_Explicit"
            elif has_forecast and not mentions_ann and not has_generic_annual:
                scope = "Excluded_Forecast_Express"
            elif has_qtr_semi and not mentions_ann and not has_generic_annual:
                scope = "Excluded_Quarterly_Semi"
            elif (has_strict_fs_num or has_core_acct_code or has_periodic) and not has_forecast and not has_qtr_semi:
                scope = "Periodic_or_Ambiguous_FS"
            elif has_nonfs_adhoc and not mentions_ann and not has_strict_fs_num:
                scope = "Excluded_NonAnnual_Other"
            elif has_fs_content or has_fin_code:
                scope = "Periodic_or_Ambiguous_FS"
            else:
                scope = "Excluded_NonAnnual_Other"

            # Timing relative to annual report filing date
            post_filing_dt = bool(event_dt and fdt and event_dt > fdt)
            text_pre_known, text_pre_dt = check_pre_filing_known_in_text(act, fdt)
            strict_post_filing = post_filing_dt and (not text_pre_known)

            event_rows.append({
                "Source": "STK_Violation_Main",
                "EventID": vid,
                "Stkcd": stk,
                "Year": yr,
                "InCleanSample": int((stk, yr) in clean_keys),
                "AnnualReportFilingDate": fdt,
                "DisposalDate": disp_dt,
                "DeclareDate": decl_dt,
                "EventDate": event_dt,
                "DocumentNumber": docno[:80],
                "Supervisor": sup[:60],
                "SanctionTier": tier,
                "ViolationType": vtype[:100],
                "ViolationTypeID": vtid[:60],
                "ViolationYearRaw": vy_str[:60],
                "IsViolated_Firm": is_viol,
                "HasFinCode": int(has_fin_code),
                "HasStrictFSNum": int(has_strict_fs_num),
                "MentionsAnnualYr": int(mentions_ann),
                "ReportScope": scope,
                "PostFiling_EventDate": int(post_filing_dt),
                "PreFiling_KnownInText": int(text_pre_known),
                "PreFiling_TextDate": text_pre_dt,
                "Strict_PostFiling": int(strict_post_filing),
                "FileName": fname[:160],
                "ActivityExcerpt": act.replace("\r", " ").replace("\n", " ")[:400],
            })

    ev_viol = pd.DataFrame(event_rows)

    # --- B. Parse ALL 3 Restatement Sources ---
    rest_rows: List[Dict[str, object]] = []

    # B1. CSMAR AIQ_LCFinRestatY (2016-2021)
    r_csmar = read_xlsx_fast(RESTATE_CSMAR_XLSX)
    r_csmar = r_csmar[r_csmar["Symbol"].astype(str).str.match(r"^\d{6}$", na=False)].copy()
    for rec in r_csmar.itertuples(index=False):
        stk = str(rec.Symbol).strip().zfill(6)
        ry = _clean_date(getattr(rec, "RestatementYear", ""))
        dd = _clean_date(getattr(rec, "DeclareDate", ""))
        if not ry or len(ry) < 4:
            continue
        yr = int(ry[:4])
        if not (2017 <= yr <= 2024) or (stk, yr) not in panel_keys:
            continue
        robj = str(getattr(rec, "RestatementObject", "") or "").strip()
        rtype = str(getattr(rec, "RestatementType", "") or "").strip()
        title = str(getattr(rec, "Title", "") or "")
        desc = str(getattr(rec, "ChangeDescription", "") or "")
        is_fchg = str(getattr(rec, "IsFinancialDataChange", "") or "").strip()
        # Annual report restatement check: RestatementYear ends in -12-31 or RestatementObject == 1
        is_annual_obj = ry.endswith("-12-31") or robj in {"1", "1.0"}
        # Exclude pure accounting policy/tax changes; keep accounting error corrections
        is_error_txt = bool(re.search(r"(会计差错|前期差错|差错更正|追溯重述|更正公告)", f"{title} {desc}"))
        is_policy_only = bool(re.search(r"(会计政策变更|新金融工具|新收入准则|新租赁准则|税率调整)", f"{title} {desc}")) and not is_error_txt
        fdt = fmap.get((stk, yr), f"{yr + 1}-04-30")
        post_f = bool(dd and fdt and dd > fdt)
        rest_rows.append({
            "Source": "AIQ_LCFinRestatY",
            "Stkcd": stk,
            "Year": yr,
            "DeclareDate": dd,
            "AnnualReportFilingDate": fdt,
            "IsAnnualObj": int(is_annual_obj),
            "IsErrorCorrection": int(is_error_txt and not is_policy_only),
            "IsFinDataChange": int(is_fchg in {"1", "1.0"}),
            "PostFiling": int(post_f),
            "Title": title[:160],
            "DescExcerpt": desc.replace("\r", " ").replace("\n", " ")[:300],
        })

    # B2. CNINFO FN_ErrorCorrect (2016-2026)
    r_cninfo = pd.read_csv(RESTATE_CNINFO_CSV, dtype=str)
    for rec in r_cninfo.itertuples(index=False):
        stk = str(getattr(rec, "Stkcd", "") or "").strip().zfill(6)
        if not re.match(r"^\d{6}$", stk):
            continue
        dd = _clean_date(getattr(rec, "AnnounceDate", ""))
        ry_raw = str(getattr(rec, "RestatedYear", "") or "")
        reason = str(getattr(rec, "RestateReason", "") or "")
        yrs = [int(y) for y in re.findall(r"20[12]\d", ry_raw) if 2017 <= int(y) <= 2024]
        if not yrs:
            yrs = [int(y) for y in re.findall(r"20[12]\d", reason) if 2017 <= int(y) <= 2024]
        # Exclude pure quarterly/semi-annual announcements
        is_qtr_only = bool(QUARTER_SEMI_RE.search(reason)) and not bool(re.search(r"(年报|年度报告|前期会计差错|前期差错)", reason))
        for yr in sorted(set(yrs)):
            if (stk, yr) not in panel_keys:
                continue
            fdt = fmap.get((stk, yr), f"{yr + 1}-04-30")
            post_f = bool(dd and fdt and dd > fdt)
            rest_rows.append({
                "Source": "FN_ErrorCorrect_cninfo",
                "Stkcd": stk,
                "Year": yr,
                "DeclareDate": dd,
                "AnnualReportFilingDate": fdt,
                "IsAnnualObj": int(not is_qtr_only),
                "IsErrorCorrection": int(str(getattr(rec, "ErrorFlag", "1")) in {"1", "1.0", "True"}),
                "IsFinDataChange": 1,
                "PostFiling": int(post_f),
                "Title": reason[:160],
                "DescExcerpt": str(getattr(rec, "PDF_URL", ""))[:200],
            })

    # B3. CNRDS EIQD_Restatement (2016-2026)
    r_eiqd = read_xlsx_fast(RESTATE_EIQD_XLSX)
    r_eiqd = r_eiqd[r_eiqd["Scode"].astype(str).str.match(r"^\d{6}$", na=False)].copy()
    for rec in r_eiqd.itertuples(index=False):
        stk = str(rec.Scode).strip().zfill(6)
        dis_yr = str(getattr(rec, "Year", "") or "").strip()
        occ = str(getattr(rec, "Occ_Explicit", "") or getattr(rec, "Occ_Total", "") or "")
        wn_tax = str(getattr(rec, "Wn_Tax", "0") or "0").strip()
        yrs = [int(y) for y in re.findall(r"20[12]\d", occ) if 2017 <= int(y) <= 2024]
        for yr in sorted(set(yrs)):
            if (stk, yr) not in panel_keys:
                continue
            fdt = fmap.get((stk, yr), f"{yr + 1}-04-30")
            # EIQD Year is the restatement announcement fiscal year (usually > yr)
            post_f = bool(dis_yr.isdigit() and int(dis_yr) > yr)
            rest_rows.append({
                "Source": "CNRDS_EIQD",
                "Stkcd": stk,
                "Year": yr,
                "DeclareDate": f"{dis_yr}-12-31" if dis_yr.isdigit() else "",
                "AnnualReportFilingDate": fdt,
                "IsAnnualObj": 1,
                "IsErrorCorrection": int(wn_tax not in {"1", "1.0"}),
                "IsFinDataChange": 1,
                "PostFiling": int(post_f),
                "Title": f"EIQD_Year={dis_yr}, Occ={occ}, WnTax={wn_tax}",
                "DescExcerpt": "",
            })

    ev_rest = pd.DataFrame(rest_rows)

    # --- C. Same-Engagement Auditor Accountability (CMS_CSRCAdminPunish + CMS_RCSRCSupervLetter) ---
    # Build mapping (Stkcd, Year) -> AuditFirmNorm
    firm_map: Dict[Tuple[str, int], str] = {
        (r.Stkcd, int(r.Year)): str(r.AuditFirmNorm or "")
        for r in filing_df.itertuples(index=False)
    }
    # Build unique clean company shortname/fullname lookup if needed
    all_audit_firms = sorted(
        {f for f in firm_map.values() if len(f) >= 2 and f not in {"UNKNOWN_FIRM", "nan"}},
        key=len,
        reverse=True,
    )

    def _extract_auditor_sanctions(path: Path, src_name: str, is_superv: bool) -> List[Dict[str, object]]:
        df_r = read_xlsx_fast(path)
        out_r: List[Dict[str, object]] = []
        # Deduplicate at EventID + Party level
        for rec in df_r.itertuples(index=False):
            party = str(getattr(rec, "Party", "") or "")
            fname = str(getattr(rec, "FileName", "") or "")
            act = str(getattr(rec, "Activity", "") or "")
            rel = str(getattr(rec, "Relationship", "") or "") if hasattr(rec, "Relationship") else ""
            rel_id = str(getattr(rec, "RelationshipID", "") or "") if hasattr(rec, "RelationshipID") else ""
            pos = str(getattr(rec, "Position", "") or "")
            # Must target accounting firm or CPA (strict filter!)
            party_ctx = f"{party} {pos} {rel} {fname}"
            if not any(k in party_ctx for k in ("会计师事务所", "注册会计师", "签字会计师", "项目合伙人")):
                continue
            # Also exclude stock trading / insider trading / independence-only non-audit-quality cases if flagged
            act_fname = f"{fname} {act}"
            is_stock_trading_only = bool(re.search(r"(买卖.{0,8}股票|短线交易|内幕交易)", act_fname)) and not bool(
                re.search(r"(年报审计|年度财务报表审计|审计程序|函证|监盘|执业|审计准则)", act_fname)
            )
            # Determine target listed firm(s)
            syms: Set[str] = set()
            for col in ("Symbol", "InvolveSymbol"):
                if hasattr(rec, col):
                    val = str(getattr(rec, col) or "")
                    for m in re.findall(r"\b(\d{6})\b", val):
                        syms.add(m)
            if not syms:
                continue
            # Determine explicitly cited audit fiscal year(s) in Activity / FileName
            audit_yrs: Set[int] = set()
            for m in re.finditer(
                r"((?:20[12]\d(?:\s*年)?(?:\s*[、,，及和至到\-—~－]\s*)?){1,8})\s*(?:年度|年)?\s*(?:年报|年度报告|财务报表|财务报告|财报)?\s*审计",
                act_fname,
            ):
                audit_yrs.update(y for y in _extract_years_from_str(m.group(1)) if 2017 <= y <= 2024)
            # Secondary explicit pattern: "审计.*2019年" or "2019年报审计项目"
            if not audit_yrs:
                for m in re.finditer(r"(20[12]\d)\s*(?:年度|年)\s*(?:年度报告|年报|财务报表|财务报告)", act_fname):
                    y = int(m.group(1))
                    if 2017 <= y <= 2024:
                        audit_yrs.add(y)
            if not audit_yrs:
                continue
            # Identify sanctioned accounting firm name
            matched_af = ""
            for af in all_audit_firms:
                if af in party or af in fname or af in act[:200]:
                    matched_af = af
                    break
            decl_dt = _clean_date(getattr(rec, "DeclareDate", ""))
            sup_dt = _clean_date(getattr(rec, "SupervisionDate", ""))
            docno = str(getattr(rec, "DocumentNumber", "") or "")
            sup = str(getattr(rec, "Supervisor", "") or "")
            ev_id = str(getattr(rec, "EventID", "") or "")

            for stk in sorted(syms):
                for yr in sorted(audit_yrs):
                    if (stk, yr) not in panel_keys:
                        continue
                    panel_af = firm_map.get((stk, yr), "")
                    af_match = bool(matched_af and panel_af and (matched_af == panel_af or matched_af in panel_af or panel_af in matched_af))
                    out_r.append({
                        "Source": src_name,
                        "EventID": ev_id,
                        "Stkcd": stk,
                        "Year": yr,
                        "InCleanSample": int((stk, yr) in clean_keys),
                        "PanelAuditFirm": panel_af,
                        "SanctionedAuditFirm": matched_af,
                        "AuditFirmExactMatch": int(af_match),
                        "IsStockTradingOnly": int(is_stock_trading_only),
                        "SameEngagementVerified": int(af_match and not is_stock_trading_only),
                        "DeclareDate": decl_dt,
                        "SupervisionDate": sup_dt,
                        "DocumentNumber": docno[:80],
                        "Supervisor": sup[:60],
                        "Party": party[:100],
                        "FileName": fname[:160],
                        "ActivityExcerpt": act.replace("\r", " ").replace("\n", " ")[:350],
                    })
        return out_r

    aud_sanc_rows = _extract_auditor_sanctions(PUNISH_XLSX, "CMS_CSRCAdminPunish", is_superv=False)
    aud_sanc_rows += _extract_auditor_sanctions(SUPERV_XLSX, "CMS_RCSRCSupervLetter", is_superv=True)
    ev_aud = pd.DataFrame(aud_sanc_rows)
    if not ev_aud.empty:
        ev_aud = ev_aud.drop_duplicates(subset=["Source", "EventID", "Stkcd", "Year", "SanctionedAuditFirm"])

    # --- D. Aggregate to Firm-Year Level (all 35,313 panel rows) ---
    fy = panel[["Stkcd", "Year", "Sample_AllOp", "Sample_Clean", "CleanOpinion", "AuditFail", "Fail_Viol", "Fail_Restate"]].copy()
    fy["Year"] = fy["Year"].astype(int)
    fy = fy.merge(
        filing_df[["Stkcd", "Year", "AnnualReportFilingDate", "FilingDate_Source"]],
        on=["Stkcd", "Year"],
        how="left",
    )

    def _agg_flag(ev_df: pd.DataFrame, mask: pd.Series, col_name: str) -> pd.DataFrame:
        if ev_df.empty or not mask.any():
            return pd.DataFrame(columns=["Stkcd", "Year", col_name])
        sub = ev_df.loc[mask, ["Stkcd", "Year"]].drop_duplicates().copy()
        sub[col_name] = 1
        return sub

    # Violation layered indicators
    flag_specs = [
        (ev_viol, pd.Series(True, index=ev_viol.index), "V_RawMatched_Any"),
        (ev_viol, ev_viol["ReportScope"] == "AnnualReport_FS_Explicit", "V_Narrow_AnnualFS"),
        (ev_viol, (ev_viol["ReportScope"] == "AnnualReport_FS_Explicit") & (ev_viol["Strict_PostFiling"] == 1), "V_Narrow_AnnualFS_Post"),
        (ev_viol, ev_viol["ReportScope"].isin(["AnnualReport_FS_Explicit", "AnnualReport_General_Explicit"]), "V_Narrow_AnnualAll"),
        (ev_viol, ev_viol["ReportScope"].isin(["AnnualReport_FS_Explicit", "AnnualReport_General_Explicit"]) & (ev_viol["Strict_PostFiling"] == 1), "V_Narrow_AnnualAll_Post"),
        (ev_viol, ev_viol["ReportScope"].isin(["AnnualReport_FS_Explicit", "Periodic_or_Ambiguous_FS"]), "V_Narrow_InclAmbigFS"),
        (ev_viol, ev_viol["ReportScope"].isin(["AnnualReport_FS_Explicit", "Periodic_or_Ambiguous_FS"]) & (ev_viol["Strict_PostFiling"] == 1), "V_Narrow_InclAmbigFS_Post"),
        (ev_viol, ev_viol["ReportScope"] == "Periodic_or_Ambiguous_FS", "V_AmbiguousFS_Only"),
        (ev_viol, ev_viol["ReportScope"].isin(["Excluded_Quarterly_Semi", "Excluded_Forecast_Express", "Excluded_NonAnnual_Other"]), "V_Excluded_NonAnnual"),
        (ev_viol, ev_viol["ReportScope"] == "Excluded_Forecast_Express", "V_Excluded_Forecast"),
        (ev_viol, ev_viol["ReportScope"] == "Excluded_Quarterly_Semi", "V_Excluded_QtrSemi"),
        (ev_viol, ev_viol["ReportScope"] == "Excluded_NonAnnual_Other", "V_Excluded_AdHoc"),
        # Sanction tiers (within financial/annual violations and overall)
        (ev_viol, ev_viol["SanctionTier"] == "AdminPenalty", "V_Tier_AdminPenalty"),
        (ev_viol, ev_viol["SanctionTier"] == "AdminMeasure", "V_Tier_AdminMeasure"),
        (ev_viol, ev_viol["SanctionTier"] == "SelfRegDisciplinary", "V_Tier_SelfReg"),
        (ev_viol, ev_viol["SanctionTier"] == "RegulatoryFocus", "V_Tier_RegFocus"),
        (ev_viol, (ev_viol["SanctionTier"].isin(["AdminPenalty", "AdminMeasure"])) & (ev_viol["ReportScope"] == "AnnualReport_FS_Explicit"), "V_Narrow_AdminOnly"),
        # Pre-filing known check
        (ev_viol, ev_viol["Strict_PostFiling"] == 0, "V_PreFilingOrTextKnown"),
    ]
    for src_df, msk, cname in flag_specs:
        agg = _agg_flag(src_df, msk, cname)
        fy = fy.merge(agg, on=["Stkcd", "Year"], how="left")
        fy[cname] = fy[cname].fillna(0).astype(int)

    # Restatement narrow indicators
    r_specs = [
        (ev_rest, (ev_rest["IsAnnualObj"] == 1) & (ev_rest["IsErrorCorrection"] == 1), "R_Narrow_AnnualErr"),
        (ev_rest, (ev_rest["IsAnnualObj"] == 1) & (ev_rest["IsErrorCorrection"] == 1) & (ev_rest["PostFiling"] == 1), "R_Narrow_AnnualErr_Post"),
    ]
    for src_df, msk, cname in r_specs:
        agg = _agg_flag(src_df, msk, cname)
        fy = fy.merge(agg, on=["Stkcd", "Year"], how="left")
        fy[cname] = fy[cname].fillna(0).astype(int)

    # Auditor same-engagement accountability indicators
    if not ev_aud.empty:
        for msk, cname in [
            (ev_aud["SameEngagementVerified"] == 1, "Aud_SameEng_Verified"),
            ((ev_aud["SameEngagementVerified"] == 1) & (ev_aud["Source"] == "CMS_CSRCAdminPunish"), "Aud_SameEng_AdminPunish"),
            ((ev_aud["SameEngagementVerified"] == 1) & (ev_aud["Source"] == "CMS_RCSRCSupervLetter"), "Aud_SameEng_SupervLetter"),
        ]:
            agg = _agg_flag(ev_aud, msk, cname)
            fy = fy.merge(agg, on=["Stkcd", "Year"], how="left")
            fy[cname] = fy[cname].fillna(0).astype(int)
    else:
        for cname in ("Aud_SameEng_Verified", "Aud_SameEng_AdminPunish", "Aud_SameEng_SupervLetter"):
            fy[cname] = 0

    # Composite narrow targets (strictly clean-gated copies + all-op copies)
    # Important: restrict V_Narrow_* to overlap with existing Fail_Viol? NO! Keep BOTH unrestricted raw-clean
    # AND restricted-to-original-Fail_Viol so we see if original labels missed anything OR over-included!
    fy["Fail_AnnualFS_Narrow"] = ((fy["V_Narrow_AnnualFS"] == 1) | (fy["R_Narrow_AnnualErr"] == 1)).astype(int)
    fy["Fail_AnnualFS_Post"] = ((fy["V_Narrow_AnnualFS_Post"] == 1) | (fy["R_Narrow_AnnualErr_Post"] == 1)).astype(int)
    fy["Fail_AnnualInclAmbig_Post"] = ((fy["V_Narrow_InclAmbigFS_Post"] == 1) | (fy["R_Narrow_AnnualErr_Post"] == 1)).astype(int)

    # Purely excluded non-annual (has excluded violation, NO annual FS violation/restatement)
    fy["V_Purely_NonAnnual_Only"] = (
        (fy["Fail_Viol"] == 1) & (fy["V_Narrow_AnnualFS"] == 0) & (fy["V_Narrow_AnnualAll"] == 0) & (fy["V_AmbiguousFS_Only"] == 0)
    ).astype(int)

    # Mutually exclusive decomposition of original Fail_Viol / Fail_Restate
    fy["Viol_Only"] = ((fy["Fail_Viol"] == 1) & (fy["Fail_Restate"] == 0)).astype(int)
    fy["Restate_Only"] = ((fy["Fail_Viol"] == 0) & (fy["Fail_Restate"] == 1)).astype(int)
    fy["Both_VR"] = ((fy["Fail_Viol"] == 1) & (fy["Fail_Restate"] == 1)).astype(int)
    fy["Diff_VR"] = fy["Fail_Viol"].fillna(0) - fy["Fail_Restate"].fillna(0)

    # Decomposition of original 3,488 Clean Fail_Viol rows!
    c_fy = fy[fy["Sample_Clean"] == 1]
    orig_v = c_fy[c_fy["Fail_Viol"] == 1]
    orig_af = c_fy[c_fy["AuditFail"] == 1]

    meta = {
        "runtime_sec": round(time.time() - t0, 2),
        "raw_stk_violation_rows": int(raw_total_rows),
        "raw_stk_violation_rows_2017_2024": int(raw_with_yr_2017_2024),
        "expanded_panel_event_rows": int(len(ev_viol)),
        "expanded_clean_event_rows": int((ev_viol["InCleanSample"] == 1).sum()),
        "event_scope_counts_clean": ev_viol.loc[ev_viol["InCleanSample"] == 1, "ReportScope"].value_counts().to_dict(),
        "event_tier_counts_clean": ev_viol.loc[ev_viol["InCleanSample"] == 1, "SanctionTier"].value_counts().to_dict(),
        "clean_firm_years_total": int(len(c_fy)),
        "orig_AuditFail_clean": int(len(orig_af)),
        "orig_Fail_Viol_clean": int(len(orig_v)),
        "orig_Fail_Restate_clean": int((c_fy["Fail_Restate"] == 1).sum()),
        "orig_Fail_Viol_overlap_with_raw_any": int((orig_v["V_RawMatched_Any"] == 1).sum()),
        "orig_Fail_Viol_breakdown": {
            "has_AnnualReport_FS_Explicit": int((orig_v["V_Narrow_AnnualFS"] == 1).sum()),
            "has_AnnualReport_FS_Explicit_PostFiling": int((orig_v["V_Narrow_AnnualFS_Post"] == 1).sum()),
            "has_AnnualReport_General_Explicit_only": int(((orig_v["V_Narrow_AnnualAll"] == 1) & (orig_v["V_Narrow_AnnualFS"] == 0)).sum()),
            "has_AmbiguousFS_only": int(((orig_v["V_Narrow_AnnualAll"] == 0) & (orig_v["V_AmbiguousFS_Only"] == 1)).sum()),
            "purely_Excluded_NonAnnual": int((orig_v["V_Purely_NonAnnual_Only"] == 1).sum()),
            "not_matched_in_STK_Violation_Main": int((orig_v["V_RawMatched_Any"] == 0).sum()),
        },
        "clean_narrow_counts": {
            "V_Narrow_AnnualFS": int(c_fy["V_Narrow_AnnualFS"].sum()),
            "V_Narrow_AnnualFS_Post": int(c_fy["V_Narrow_AnnualFS_Post"].sum()),
            "V_Narrow_AnnualAll": int(c_fy["V_Narrow_AnnualAll"].sum()),
            "V_Narrow_AnnualAll_Post": int(c_fy["V_Narrow_AnnualAll_Post"].sum()),
            "V_Narrow_InclAmbigFS": int(c_fy["V_Narrow_InclAmbigFS"].sum()),
            "V_Narrow_InclAmbigFS_Post": int(c_fy["V_Narrow_InclAmbigFS_Post"].sum()),
            "R_Narrow_AnnualErr": int(c_fy["R_Narrow_AnnualErr"].sum()),
            "R_Narrow_AnnualErr_Post": int(c_fy["R_Narrow_AnnualErr_Post"].sum()),
            "Fail_AnnualFS_Narrow": int(c_fy["Fail_AnnualFS_Narrow"].sum()),
            "Fail_AnnualFS_Post": int(c_fy["Fail_AnnualFS_Post"].sum()),
            "Fail_AnnualInclAmbig_Post": int(c_fy["Fail_AnnualInclAmbig_Post"].sum()),
            "Aud_SameEng_Verified": int(c_fy["Aud_SameEng_Verified"].sum()),
            "Aud_SameEng_AdminPunish": int(c_fy["Aud_SameEng_AdminPunish"].sum()),
            "Aud_SameEng_SupervLetter": int(c_fy["Aud_SameEng_SupervLetter"].sum()),
            "V_Purely_NonAnnual_Only": int(c_fy["V_Purely_NonAnnual_Only"].sum()),
        },
        "filing_date_sources_clean": c_fy["FilingDate_Source"].value_counts().to_dict(),
    }

    # Export event bridge & firm-year DVs
    ev_viol.to_parquet(OUT_DIR / "phase0_violation_event_bridge.parquet", index=False)
    if not ev_aud.empty:
        ev_aud.to_parquet(OUT_DIR / "phase0_auditor_sanction_bridge.parquet", index=False)
    fy.to_parquet(OUT_DIR / "phase0_firm_year_narrow_dvs.parquet", index=False)

    # Export Wanda & Chengtun case check details
    case_check: Dict[str, object] = {}
    for stk, yr, name in [("300168", 2019, "Wanda_300168_2019"), ("600711", 2019, "Chengtun_600711_2019")]:
        case_check[name] = {
            "filing_date": fmap.get((stk, yr), ""),
            "panel_audit_firm": firm_map.get((stk, yr), ""),
            "violations": ev_viol[(ev_viol["Stkcd"] == stk) & (ev_viol["Year"] == yr)][
                ["EventID", "DocumentNumber", "EventDate", "SanctionTier", "ReportScope", "Strict_PostFiling", "PreFiling_TextDate", "FileName"]
            ].to_dict(orient="records"),
            "restatements": ev_rest[(ev_rest["Stkcd"] == stk) & (ev_rest["Year"] == yr)][
                ["Source", "DeclareDate", "IsAnnualObj", "IsErrorCorrection", "PostFiling", "Title"]
            ].to_dict(orient="records"),
            "auditor_sanctions_same_yr": ev_aud[(ev_aud["Stkcd"] == stk) & (ev_aud["Year"] == yr)][
                ["Source", "DocumentNumber", "SupervisionDate", "SanctionedAuditFirm", "AuditFirmExactMatch", "IsStockTradingOnly", "SameEngagementVerified", "FileName"]
            ].to_dict(orient="records") if not ev_aud.empty else [],
            "auditor_sanctions_all_yrs_for_firm": ev_aud[ev_aud["Stkcd"] == stk][
                ["Year", "Source", "DocumentNumber", "SanctionedAuditFirm", "IsStockTradingOnly", "SameEngagementVerified", "FileName"]
            ].to_dict(orient="records") if not ev_aud.empty else [],
        }
    meta["case_forensic_check"] = case_check

    # Export Ambiguous & Zero-Value Human Audit Workbook (xlsx via openpyxl/pandas)
    ambig = ev_viol[
        (ev_viol["InCleanSample"] == 1) & (ev_viol["ReportScope"] == "Periodic_or_Ambiguous_FS")
    ].copy()
    ambig["Human_Verified_IsAnnualReportFS(0/1)"] = ""
    ambig["Human_Verified_PostFiling(0/1)"] = ""
    ambig["Human_Notes"] = ""

    # Stratified random 100 zero-value clean firm-years (plus check if ANY raw STK_Violation_Main row exists!)
    rng = np.random.default_rng(2026)
    zeros = c_fy[c_fy["AuditFail"] == 0].copy()
    zero_sample = zeros.groupby("Year", group_keys=False).apply(
        lambda g: g.sample(n=min(len(g), 13), random_state=2026)
    ).head(100).copy()
    # Attach any STK_Violation_Main rows for those 100 zero-value firm-years (check false negatives!)
    zero_hits = ev_viol.merge(zero_sample[["Stkcd", "Year"]], on=["Stkcd", "Year"], how="inner")
    zero_sample["HasRawViolationRecord"] = zero_sample.set_index(["Stkcd", "Year"]).index.isin(
        set(zip(zero_hits["Stkcd"], zero_hits["Year"]))
    ).astype(int)
    zero_sample["Human_Verified_TrueZero(0/1)"] = ""
    zero_sample["Human_Notes"] = ""

    # Write multi-sheet audit workbook
    try:
        with pd.ExcelWriter(OUT_DIR / "phase0_ambiguous_and_zero_audit.xlsx", engine="openpyxl") as writer:
            ambig.head(1500).to_excel(writer, sheet_name="Ambiguous_FS_Events", index=False)
            zero_sample.to_excel(writer, sheet_name="Zero_Value_100_Audit", index=False)
            if not zero_hits.empty:
                zero_hits.to_excel(writer, sheet_name="Zero_Sample_RawHits", index=False)
            if not ev_aud.empty:
                ev_aud[ev_aud["InCleanSample"] == 1].to_excel(writer, sheet_name="Auditor_SameEng_Sanctions", index=False)
    except Exception as e:
        ambig.to_csv(OUT_DIR / "phase0_ambiguous_events.csv", index=False)
        zero_sample.to_csv(OUT_DIR / "phase0_zero_100_audit.csv", index=False)
        meta["excel_export_warning"] = str(e)

    meta["zero_sample_100_raw_hits"] = int(zero_sample["HasRawViolationRecord"].sum())
    meta["ambiguous_clean_events_count"] = int(len(ambig))
    return ev_viol, fy, meta


# ---------------------------------------------------------------------------
# 3. 992 Clean-Opinion KAM_Num == 0 Forensics & 2016 Early-Adopter KAM Check
# ---------------------------------------------------------------------------
def audit_zero_kam_and_2016(panel: pd.DataFrame, gov: pd.DataFrame) -> Dict[str, object]:
    nonfin_nonst = panel[(panel["CSRC_Major"] != "J") & (panel["IsST"] == 0)].copy()
    zero_kam = nonfin_nonst[nonfin_nonst["KAM_Num"] == 0].copy()
    zero_clean = zero_kam[zero_kam["CleanOpinion"] == 1].copy()

    # Load raw CSMAR FIN_Audit_KAM_2016_2025.xlsx
    raw_kam = read_xlsx_fast(FIN_KAM_XLSX, keep_cols={"Stkcd", "Accper", "ItemNo"})
    raw_kam = raw_kam[raw_kam["Stkcd"].astype(str).str.match(r"^\d{6}$", na=False)].copy()
    raw_kam["Stkcd"] = raw_kam["Stkcd"].astype(str).str.strip().str.zfill(6)
    raw_kam["Accper_c"] = raw_kam["Accper"].map(_clean_date)
    raw_kam = raw_kam[raw_kam["Accper_c"].str.endswith("-12-31")].copy()
    raw_kam["Year"] = raw_kam["Accper_c"].str[:4].astype(int)
    csmar_kam_keys: Set[Tuple[str, int]] = set(zip(raw_kam["Stkcd"], raw_kam["Year"]))
    csmar_kam_2016_firms = int(raw_kam.loc[raw_kam["Year"] == 2016, "Stkcd"].nunique())
    csmar_kam_2016_items = int((raw_kam["Year"] == 2016).sum())

    # Check processed 04_kam_items.parquet
    proc_kam = pd.read_parquet(KAM_PROC_PATH, columns=["Stkcd", "Year"])
    proc_kam["Stkcd"] = proc_kam["Stkcd"].astype(str).str.strip().str.zfill(6)
    proc_kam["Year"] = proc_kam["Year"].astype(int)
    proc_kam_keys: Set[Tuple[str, int]] = set(zip(proc_kam["Stkcd"], proc_kam["Year"]))

    # Check raw FIN_Audit_2012_2025.xlsx for the 992 clean-opinion zero-KAM rows
    raw_aud = read_xlsx_fast(FIN_AUDIT_XLSX, keep_cols={"Stkcd", "Accper", "Audittyp"})
    raw_aud = raw_aud[raw_aud["Stkcd"].astype(str).str.match(r"^\d{6}$", na=False)].copy()
    raw_aud["Stkcd"] = raw_aud["Stkcd"].astype(str).str.strip().str.zfill(6)
    raw_aud["Accper_c"] = raw_aud["Accper"].map(_clean_date)
    raw_aud = raw_aud[raw_aud["Accper_c"].str.endswith("-12-31")].copy()
    raw_aud["Year"] = raw_aud["Accper_c"].str[:4].astype(int)
    raw_aud = raw_aud.drop_duplicates(["Stkcd", "Year"], keep="last")

    zc = zero_clean[["Stkcd", "Year", "CSRC_Major", "OpinionRaw" if "OpinionRaw" in zero_clean.columns else "opinion_code"]].copy()
    zc = zc.merge(raw_aud[["Stkcd", "Year", "Audittyp"]], on=["Stkcd", "Year"], how="left")
    zc["In_CSMAR_FIN_Audit_KAM"] = [int((s, int(y)) in csmar_kam_keys) for s, y in zip(zc["Stkcd"], zc["Year"])]
    zc["In_Proc_04_kam_items"] = [int((s, int(y)) in proc_kam_keys) for s, y in zip(zc["Stkcd"], zc["Year"])]

    # Check 2017 clean firms that had 2016 KAM in CSMAR
    clean_2017 = panel[(panel["Sample_Clean"] == 1) & (panel["Year"] == 2017)]
    c17_has_2016_kam = sum(1 for s in clean_2017["Stkcd"] if (s, 2016) in csmar_kam_keys)

    return {
        "total_nonfin_nonst_zero_kam": int(len(zero_kam)),
        "zero_kam_by_opinion_code": {str(k): int(v) for k, v in zero_kam["opinion_code"].value_counts(dropna=False).items()},
        "zero_kam_all_by_year": {int(k): int(v) for k, v in zero_kam["Year"].value_counts().sort_index().items()},
        "zero_kam_clean_total": int(len(zc)),
        "zero_kam_clean_by_year": {int(k): int(v) for k, v in zc["Year"].value_counts().sort_index().items()},
        "zero_kam_clean_in_CSMAR_FIN_Audit_KAM": int(zc["In_CSMAR_FIN_Audit_KAM"].sum()),
        "zero_kam_clean_in_CSMAR_by_year": {
            int(k): int(v) for k, v in zc.groupby("Year")["In_CSMAR_FIN_Audit_KAM"].sum().items()
        },
        "zero_kam_clean_in_proc_04_kam": int(zc["In_Proc_04_kam_items"].sum()),
        "zero_kam_clean_raw_audittyp": zc["Audittyp"].fillna("MISSING").value_counts().head(10).to_dict(),
        "csmar_2016_kam_firms": csmar_kam_2016_firms,
        "csmar_2016_kam_items": csmar_kam_2016_items,
        "clean_2017_firms_with_2016_kam": int(c17_has_2016_kam),
    }


# ---------------------------------------------------------------------------
# 4. Exact Same-Sample Baseline Regressions (Go/No-Go Gate 1 Part A)
# ---------------------------------------------------------------------------
def run_gate1_narrow_regressions(panel: pd.DataFrame, fy: pd.DataFrame) -> List[Dict[str, object]]:
    df = panel[panel["Sample_Clean"] == 1].copy()
    df["Year"] = df["Year"].astype(int)
    add_cols = [c for c in fy.columns if c not in df.columns]
    df = df.merge(fy[["Stkcd", "Year"] + add_cols], on=["Stkcd", "Year"], how="left")

    # Lock exact baseline regression sample keys (non-missing Div_MK, Div_MK_Direct, CONTROLS)
    req = ["Div_MK", "Div_MK_Direct", "Div_MK_Fwd", "Div_MK_Bwd", "AuditFail"] + CONTROLS
    base = df.dropna(subset=req).copy()

    targets = [
        ("AuditFail", "原宽口径并集 (AuditFail)"),
        ("Fail_Viol", "原宽口径违规 (Fail_Viol)"),
        ("Fail_Restate", "原宽口径重述 (Fail_Restate)"),
        ("Viol_Only", "互斥: 仅违规 (Viol_Only)"),
        ("Restate_Only", "互斥: 仅重述 (Restate_Only)"),
        ("Both_VR", "互斥: 违规且重述 (Both_VR)"),
        ("Diff_VR", "差值: Fail_Viol - Fail_Restate"),
        ("V_Narrow_AnnualFS", "★窄口径1: 明确年报财报违规 (全时点)"),
        ("V_Narrow_AnnualFS_Post", "★窄口径1P: 明确年报财报违规 (披露后新增)"),
        ("Fail_AnnualFS_Narrow", "★窄口径1并集: 明确年报财报违规或年报差错重述"),
        ("Fail_AnnualFS_Post", "★窄口径1P并集: 明确年报财报违规或重述 (披露后)"),
        ("V_Narrow_AnnualAll_Post", "窄口径1b: 明确年报全部违规 (披露后)"),
        ("Fail_AnnualInclAmbig_Post", "窄口径1+2: 含模糊定期财报违规+年报重述 (披露后)"),
        ("V_Narrow_AdminOnly", "窄口径+行政级别: 明确年报财报且证监会/局处罚或措施"),
        ("V_Tier_AdminPenalty", "分层: 行政处罚 (AdminPenalty)"),
        ("V_Tier_AdminMeasure", "分层: 行政监管措施 (AdminMeasure)"),
        ("V_Tier_SelfReg", "分层: 交易所纪律处分 (SelfReg)"),
        ("V_Tier_RegFocus", "分层: 交易所监管关注 (RegFocus)"),
        ("V_Purely_NonAnnual_Only", "证伪对照: 纯非年报/季报/预告/临时违规"),
        ("V_Excluded_Forecast", "证伪对照: 纯业绩预告/快报违规"),
        ("V_Excluded_QtrSemi", "证伪对照: 纯季报/半年报违规"),
        ("Aud_SameEng_Verified", "★同项目审计追责 (证监会处罚+证监局警示函)"),
    ]

    rows: List[Dict[str, object]] = []
    for ycol, label in targets:
        if ycol not in base.columns:
            continue
        n_pos = int((base[ycol] == 1).sum()) if ycol != "Diff_VR" else -1
        rate = float(base[ycol].mean())
        for fe_name, fe_cols in [
            ("Firm+Year", ["Stkcd", "Year"]),
            ("Firm+Ind×Year", ["Stkcd", "IndYear_ID"]),
            ("Ind×Year", ["IndYear_ID"]),
        ]:
            res = eu.run_fe_ols(base, ycol, ["Div_MK"] + CONTROLS, fe_cols=fe_cols, cluster_col="Stkcd")
            res_fwd = eu.run_fe_ols(base, ycol, ["Div_MK_Fwd"] + CONTROLS, fe_cols=fe_cols, cluster_col="Stkcd")
            res_dir = eu.run_fe_ols(base, ycol, ["Div_MK_Direct"] + CONTROLS, fe_cols=fe_cols, cluster_col="Stkcd")
            rows.append({
                "ycol": ycol,
                "label": label,
                "fe": fe_name,
                "n_obs": int(res["nobs"]),
                "n_pos_base": n_pos,
                "mean_y": round(rate, 5),
                "b_div": round(float(res["params"]["Div_MK"]), 5),
                "t_div": round(float(res["tstats"]["Div_MK"]), 2),
                "p_div": round(float(res["pvalues"]["Div_MK"]), 4),
                "sig_div": eu.stars(float(res["pvalues"]["Div_MK"])),
                "b_fwd": round(float(res_fwd["params"]["Div_MK_Fwd"]), 5),
                "t_fwd": round(float(res_fwd["tstats"]["Div_MK_Fwd"]), 2),
                "p_fwd": round(float(res_fwd["pvalues"]["Div_MK_Fwd"]), 4),
                "b_dir": round(float(res_dir["params"]["Div_MK_Direct"]), 5),
                "t_dir": round(float(res_dir["tstats"]["Div_MK_Direct"]), 2),
                "p_dir": round(float(res_dir["pvalues"]["Div_MK_Direct"]), 4),
            })
    return rows


# ---------------------------------------------------------------------------
# 5. Generate Markdown Reports & Track E1 Read-Only Memo
# ---------------------------------------------------------------------------
def write_reports(meta: Dict[str, object], zkam: Dict[str, object], reg_rows: List[Dict[str, object]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    full_json = {"phase0_meta": meta, "zero_kam_audit": zkam, "narrow_regressions": reg_rows}
    (OUT_DIR / "phase0_go_nogo_summary.json").write_text(
        json.dumps(full_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Markdown summary report
    lines = [
        "# Phase 0（Go/No-Go 闸门 1）因变量窄口径清洗、同项目审计追责与 992 条零 KAM 溯源报告",
        "",
        "## 一、原始违规事件桥接与原 3,488 例 `Fail_Viol` 构成分解",
        f"- `STK_Violation_Main` 原始记录总数：**{meta['raw_stk_violation_rows']:,}** 条（涉及 2017–2024 违规年度 **{meta['raw_stk_violation_rows_2017_2024']:,}** 条）",
        f"- 展开至面板公司-年度事件数：**{meta['expanded_panel_event_rows']:,}** 条（清洁意见样本内 **{meta['expanded_clean_event_rows']:,}** 条）",
        f"- 清洁样本年报披露日来源分布：`{meta['filing_date_sources_clean']}`",
        f"- 清洁样本原 `Fail_Viol == 1` 共 **{meta['orig_Fail_Viol_clean']:,}** 例（与原始 `STK_Violation_Main` 重合 **{meta['orig_Fail_Viol_overlap_with_raw_any']:,}** 例），逐层拆解如下：",
    ]
    for k, v in meta["orig_Fail_Viol_breakdown"].items():
        pct = v / max(meta["orig_Fail_Viol_clean"], 1) * 100
        lines.append(f"  - `{k}`：**{v:,}** 例（占原 `Fail_Viol` 的 **{pct:.1f}%**）")

    lines += [
        "",
        "### 清洁样本各层级窄口径与同项目审计追责计数（N = 32,842）",
    ]
    for k, v in meta["clean_narrow_counts"].items():
        lines.append(f"- `{k}`：**{v:,}** 例（占比 {v / 32842 * 100:.2f}%）")

    lines += [
        f"- 疑难模糊财报违规事件数（已导出至 `phase0_ambiguous_and_zero_audit.xlsx`）：**{meta['ambiguous_clean_events_count']:,}** 条",
        f"- 随机抽取 100 条原零值样本中在 `STK_Violation_Main` 存在原始违规记录数：**{meta['zero_sample_100_raw_hits']} / 100**（已导出供核查漏配）",
        "",
        "## 二、同样本窄口径 vs 宽口径 vs 证伪对照基准回归（Firm + Year FE，N = 29,941）",
        "",
        "| 因变量口径 | 基准样本阳性数 | `Div_MK` 系数 (t值) | `Div_MK_Fwd` 系数 (t值) | `Div_MK_Direct` 系数 (t值) |",
        "| :--- | ---: | :---: | :---: | :---: |",
    ]
    for r in reg_rows:
        if r["fe"] == "Firm+Year":
            lines.append(
                f"| {r['label']} (`{r['ycol']}`) | {r['n_pos_base']:,} | "
                f"{r['b_div']:+.4f}{r['sig_div']} ({r['t_div']:+.2f}) | "
                f"{r['b_fwd']:+.4f}{eu.stars(r['p_fwd'])} ({r['t_fwd']:+.2f}) | "
                f"{r['b_dir']:+.4f}{eu.stars(r['p_dir'])} ({r['t_dir']:+.2f}) |"
            )

    lines += [
        "",
        "### 补充：Firm + Ind×Year FE 窄口径核对",
        "",
        "| 因变量口径 | 样本量 N | `Div_MK` 系数 (t值) | `Div_MK_Fwd` 系数 (t值) | `Div_MK_Direct` 系数 (t值) |",
        "| :--- | ---: | :---: | :---: | :---: |",
    ]
    for r in reg_rows:
        if r["fe"] == "Firm+Ind×Year" and r["ycol"] in {
            "AuditFail", "Fail_Viol", "Viol_Only", "Both_VR",
            "V_Narrow_AnnualFS", "V_Narrow_AnnualFS_Post", "Fail_AnnualFS_Narrow",
            "Fail_AnnualFS_Post", "Fail_AnnualInclAmbig_Post", "V_Narrow_AdminOnly",
            "V_Purely_NonAnnual_Only", "Aud_SameEng_Verified",
        }:
            lines.append(
                f"| {r['label']} | {r['n_obs']:,} | "
                f"{r['b_div']:+.4f}{r['sig_div']} ({r['t_div']:+.2f}) | "
                f"{r['b_fwd']:+.4f}{eu.stars(r['p_fwd'])} ({r['t_fwd']:+.2f}) | "
                f"{r['b_dir']:+.4f}{eu.stars(r['p_dir'])} ({r['t_dir']:+.2f}) |"
            )

    lines += [
        "",
        "## 三、表 8 两案逐事件倒查核验（万达信息 & 盛屯矿业）",
        "```json",
        json.dumps(meta["case_forensic_check"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 四、992 条清洁意见 `KAM_Num == 0` 精确溯源 & 2016 年先期执行 KAM 核查",
        f"- 非金融非 ST 中 `KAM_Num == 0` 共 **{zkam['total_nonfin_nonst_zero_kam']:,}** 条，按审计意见代码分布：`{zkam['zero_kam_by_opinion_code']}`",
        f"- 其中标准无保留意见（`opinion_code == 0`）共 **{zkam['zero_kam_clean_total']:,}** 条，年度分布：`{zkam['zero_kam_clean_by_year']}`",
        f"- **溯源铁证**：上述 992 条清洁意见零 KAM 中，在 CSMAR 原始库 `FIN_Audit_KAM_2016_2025.xlsx` 中实际存在记录的为 **{zkam['zero_kam_clean_in_CSMAR_FIN_Audit_KAM']}** 条（按年：`{zkam['zero_kam_clean_in_CSMAR_by_year']}`），在预处理 `04_kam_items.parquet` 中存在 **{zkam['zero_kam_clean_in_proc_04_kam']}** 条；其在原始审计意见库 `FIN_Audit_2012_2025.xlsx` 中的原始意见类型为 `{zkam['zero_kam_clean_raw_audittyp']}`。",
        f"- **2016 年先期执行 KAM 核查（回应 Astra P0-07）**：CSMAR `FIN_Audit_KAM` 中 2016 年度实有 **{zkam['csmar_2016_kam_firms']}** 家公司（**{zkam['csmar_2016_kam_items']}** 条 KAM），其中进入 2017 年清洁样本的为 **{zkam['clean_2017_firms_with_2016_kam']}** 家。",
    ]
    (OUT_DIR / "phase0_go_nogo_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # Track E1 Read-Only Linkage Memo (strictly zero edits to paper/)
    memo_lines = [
        "# Track E1（英文篇 `DeBoil-EDL`）跨轨道联动排查备忘录（只读记录）",
        "",
        "> **双轨边界声明**：本备忘录仅在中文篇 Track C1 的 Phase 0 数据取证过程中同步记录底层共享数据事实，**未对 `paper/` 目录下的英文稿件作出任何修改**。待中文篇修改稳定后，应另开独立任务处理以下英文篇排雷项。",
        "",
        "## 1. 992 条清洁意见 `KAM_Num == 0` 的事实误述（需修 `paper/sections/03_methodology.tex:20`）",
        f"- 英文稿目前将非金融非 ST 中被剔除的 1,106 条 `KAM_Num == 0` 统一描述为 CSA 1504 第六条无法表示意见法定豁免。",
        f"- 实测核查证实：1,106 条中仅 **109 条**为无法表示意见（`opinion_code==3`），**992 条（89.7%）**为标准无保留意见（年度分布：`{zkam['zero_kam_clean_by_year']}`）；",
        f"- 与原始 `FIN_Audit_KAM_2016_2025.xlsx` 交叉比对显示，这 992 条中 **{zkam['zero_kam_clean_in_CSMAR_FIN_Audit_KAM']}** 条在 CSMAR 原始 KAM 库中已有记录、其余为原始库/CNRDS 覆盖缺失，并非法定无法表示意见豁免。",
        "",
        "## 2. 底层标签源 `STK_Violation_Main` 的宽窄口径边界",
        f"- 原 `Fail_Viol`（清洁样本 3,488 例）中，仅 **{meta['orig_Fail_Viol_breakdown']['has_AnnualReport_FS_Explicit']}** 例在文书中明确指向对应年度经审年报财务报表，另有 **{meta['orig_Fail_Viol_breakdown']['purely_Excluded_NonAnnual']}** 例属于纯非年报（季报/业绩预告/临时公告等）违规。",
        "- 英文篇在构建监督预测标签与消融实验时，建议后续补充窄口径年报违规敏感性测试，以防御审稿人对标签噪声与 Look-ahead 的质疑。",
        "",
        "## 3. 联合均值中心化几何性质（待同步核查）",
        "- 中文篇 Phase 1 将量化对比联合中心化 vs 分模态独立中心化及纯方向余弦，英文篇 `DeBoil-EDL` 若沿用联合中心化与强度加权残差，建议后续同步评估几何消融稳健性。",
    ]
    (DOCS_DIR / "track_e1_linkage_memo.md").write_text("\n".join(memo_lines), encoding="utf-8")


def main() -> None:
    print("[Phase 0] Loading base panel, governance & filing dates...")
    panel = pd.read_parquet(PANEL_PATH)
    panel["Stkcd"] = panel["Stkcd"].astype(str).str.strip().str.zfill(6)
    panel["Year"] = panel["Year"].astype(int)
    gov = pd.read_parquet(GOV_PATH)
    gov["Stkcd"] = gov["Stkcd"].astype(str).str.strip().str.zfill(6)
    gov["Year"] = gov["Year"].astype(int)

    filing_df = load_filing_dates(gov)
    print(f"[Phase 0] Filing dates loaded: {filing_df['FilingDate_Source'].value_counts().to_dict()}")

    print("[Phase 0] Auditing STK_Violation_Main, Restatements & Same-Engagement Auditor Sanctions...")
    _, fy, meta = audit_violations_and_restatements(panel, filing_df)
    print("[Phase 0] Clean narrow counts:", json.dumps(meta["clean_narrow_counts"], ensure_ascii=False))
    print("[Phase 0] Orig Fail_Viol breakdown:", json.dumps(meta["orig_Fail_Viol_breakdown"], ensure_ascii=False))

    print("[Phase 0] Auditing 992 clean-opinion zero-KAM observations & 2016 early-adopter KAMs...")
    zkam = audit_zero_kam_and_2016(panel, gov)
    print("[Phase 0] Zero-KAM audit:", json.dumps(zkam, ensure_ascii=False))

    print("[Phase 0] Running exact same-sample Gate 1 regressions across wide/narrow/falsification targets...")
    reg_rows = run_gate1_narrow_regressions(panel, fy)
    for r in reg_rows:
        if r["fe"] == "Firm+Year":
            print(
                f"  {r['ycol']:28s} (pos={r['n_pos_base']:5d}) | "
                f"Div_MK={r['b_div']:+.4f}{r['sig_div']:3s} (t={r['t_div']:+5.2f}) | "
                f"Fwd={r['b_fwd']:+.4f} (t={r['t_fwd']:+5.2f}) | "
                f"Dir={r['b_dir']:+.4f} (t={r['t_dir']:+5.2f})"
            )

    write_reports(meta, zkam, reg_rows)
    print("[Phase 0] Done! Reports saved to results/tables_cn/phase0_go_nogo_summary.md and docs/track_e1_linkage_memo.md.")


if __name__ == "__main__":
    main()
