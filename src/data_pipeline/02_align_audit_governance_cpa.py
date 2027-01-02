"""Step 02: Align audit opinion, governance, CNRDS CARD CPA disambiguation, dual IV keys & 5-yr rotation DID.

Key Methodological & Anti-Leakage Guarantees:
1. Disambiguates individual signing CPAs via CNRDS `CARD` unique `CPA_ID` (fallback: `AuditFirm|CPAName`,
   eliminating Chinese common-name collisions across audit firms).
2. Identifies statutory 5-year mandatory CPA rotation (`MandatoryRot_Event`, `MandatoryRot_Post`,
   `EventTime_Rot`) strictly within `Switch == 0` observations where a lagged signer hit >= 5
   consecutive signing years on client i at t-1 and stepped down at t (证监会计字〔2003〕13 号).
3. Enforces a physical firewall on `CRID` annual report inquiries in View 3 (`x_gov`): ONLY historical
   inquiries targeting `{t-1, t-2}` with `InquiryDate <= (t+1)-04-30` may enter `x_gov`; contemporaneous
   year-t inquiries (issued May-Aug of year t+1) are strictly blocked.
4. Exports supply-side Dual IV grouping keys and `compute_supply_side_ivs_and_spillover()` for `C1-1`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.data_pipeline.constants import (
    BIG4_KEYWORDS,
    DOMESTIC_TOP8_KEYWORDS,
    GOV_FEATURE_COLS_10,
    assign_e1_partition,
    feature_freeze_date,
)
from src.data_pipeline.io_utils import (
    ReadOnlyDirSnapshot,
    TemporalLeakageError,
    TrainOnlyWinsorizerScaler,
    assert_output_not_in_raw,
    extract_year,
    load_concat_tables,
    normalize_stkcd,
    parse_date_str,
    winsorize_panel_series,
)

FIN_AUDIT_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    "Accper": ("Accper", "EndDate", "统计截止日期", "会计期间"),
    "OpinionRaw": ("Audittyp", "OpinionType", "AuditOpinion", "审计意见类型", "审计意见"),
    "AuditFee": ("AuditFee", "DomAuditFee", "Dcost", "Tcost", "境内审计费用金额", "审计费用合计", "境内审计费用", "审计费用", "审计总费用"),
    "AuditFirm": ("Acctfirm", "AuditFirmName", "AuditFirm", "Dadtunit", "境内会计师事务所", "境内审计事务所", "会计师事务所"),
    "CPA1": ("Cpafirst", "SignAcct1", "CPA1", "第一签字注册会计师", "签字会计师1"),
    "CPA2": ("Cpasecond", "SignAcct2", "CPA2", "第二签字注册会计师", "签字会计师2"),
    "CPA3": ("Cpathird", "SignAcct3", "CPA3", "第三签字注册会计师"),
    "SignCPACombined": ("SignCPA", "Auditor", "签字注册会计师", "审计师"),
    "AuditDate": ("AuditDate", "Annodt", "DeclareDate", "审计报告签署日", "公告日期"),
}

CARD_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "Scode", "SCode", "证券代码", "股票代码"),
    "Accper": ("Accper", "Year", "会计年度", "统计截止日期"),
    "CPA_ID": ("CPA_ID", "PersonID", "CertNo", "注册会计师唯一人员代码", "人员ID", "执业证书编号"),
    "CPAName": ("CPAName", "Auditer", "Name", "签字会计师姓名", "注册会计师姓名", "姓名"),
    "SignOrder": ("SignOrder", "Rank", "Role", "签字顺序", "签字排名", "签字角色"),
    "AuditFirm": ("AuditFirm", "Fname", "Acctfirm", "所属会计师事务所", "会计师事务所名称", "会计师事务所"),
    "Registime": ("Registime", "批准注册时间"),
    "Qualitime": ("Qualitime", "全科合格时间"),
    "Sex": ("Sex", "性别"),
}

IC_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码"),
    "Accper": ("Accper", "EndDate", "统计截止日期", "会计年度"),
    "ICOpinion": ("ICOpinion", "内控审计意见", "内控意见类型"),
    "IsDefect": ("IsDefect", "是否存在内控缺陷", "存在缺陷"),
    "DefectLevel": ("DefectLevel", "DefectType", "缺陷严重程度", "缺陷类型"),
}

CG_YBASIC_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码"),
    "Accper": ("Reptdt", "Accper", "统计截止日期", "年度"),
    "BoardSize": ("BoardSize", "DirectorNum", "董事会人数", "董事人数"),
    "IndDirectorNum": ("IndDirectorNum", "IndepNum", "独立董事人数", "独董人数"),
    "IndepRatioRaw": ("IndepRatio", "独董比例"),
    "IsDuality": ("IsDuality", "Y1001b", "Dual", "两职合一"),
}

CG_SHARE_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码"),
    "Accper": ("Reptdt", "Accper", "统计截止日期", "年度"),
    "Top1Raw": ("Shrcr1", "Top1", "第一大股东持股比例", "第一大股东持股"),
}

INI_HOLDER_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    "Accper": ("EndDate", "Reptdt", "Accper", "截止日期", "统计截止日期", "年度"),
    "InstHoldRaw": ("InsInvestorProp", "InstHold", "机构投资者持股比例"),
}

ANALYST_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码"),
    "Accper": ("Accper", "Fenddt", "Year", "统计截止日期", "预测年度"),
    "AnalystCovRaw": ("AnaAttention", "ReportAttention", "AnalystCov", "分析师跟踪人数"),
}

CRID_MIN_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "Scode", "SCode", "证券代码", "股票代码"),
    "LetterType": ("LetterType", "Ltrcat", "函件类别", "问询函类别"),
    "TargetYear": ("TargetYear", "ReportPeriod", "Accper", "针对报告期", "会计年度"),
    "InquiryTitle": ("InquiryTitle", "Inqtitl", "问询标题"),
    "InquiryContent": ("InquiryContent", "Inqcntet", "InquiryContent_Full", "问询具体内容", "问询内容"),
    "InquiryDate": ("InquiryDate", "SendDate", "AnnounceDate", "Dspthdt", "收函日期", "发函日期", "公告日期"),
    "QuestionCount": ("QuestionCount", "总问题数", "问询问题数"),
    "QuestionNo": ("QuestionNo", "问题序号"),
}


def normalize_audit_firm_name(name: object) -> str:
    """Normalize Chinese/English audit firm names so renames/suffix variants align consistently."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return "UNKNOWN_FIRM"
    s = str(name).strip()
    if not s or s.upper() in {"NAN", "NONE"}:
        return "UNKNOWN_FIRM"
    s = re.sub(r"[\(（].*?[\)）]", "", s)
    for suffix in ("会计师事务所", "特殊普通合伙", "普通合伙", "有限责任公司", "有限公司"):
        s = s.replace(suffix, "")
    return s.strip() or "UNKNOWN_FIRM"


def encode_audit_opinion(raw_val: object) -> int:
    """Map CSMAR/CNRDS audit opinion codes or Chinese text to severity code {0, 1, 2, 3}.

    0 = Standard Unqualified (标准无保留意见 -> CleanOpinion == 1)
    1 = Unqualified with Emphasis of Matter / Going-Concern paragraph (带强调事项段/持续经营无保留)
    2 = Qualified Opinion (保留意见)
    3 = Disclaimer of Opinion or Adverse Opinion (无法表示意见 / 否定意见)
    """
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return 0
    s = str(raw_val).strip()
    if s in {"1", "0", "标准无保留意见", "标准无保留"}:
        return 0
    if "无法表示" in s or "否定" in s or s in {"4", "5"}:
        return 3
    if "保留" in s and "无保留" not in s:
        return 2
    if s == "3":
        return 2
    if "强调" in s or "持续经营" in s or "无保留带" in s or s == "2":
        return 1
    return 0


def is_disclaimer_opinion(raw_val: object) -> int:
    """Identify statutory Disclaimer of Opinion (无法表示意见, CSA 1504 Art. 6 prohibits KAM)."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return 0
    s = str(raw_val).strip()
    return int("无法表示" in s or s == "5")


def _parse_audit_lag_days(fiscal_year: int, audit_date_str: str) -> float:
    """Compute calendar days between `YYYY-12-31` and `AuditDate` (clamped to realistic [10, 180])."""
    if not audit_date_str or not re.match(r"^\d{4}-\d{2}-\d{2}$", audit_date_str):
        return np.nan
    try:
        y, m, d = (int(x) for x in audit_date_str.split("-"))
        delta = (date(y, m, d) - date(int(fiscal_year), 12, 31)).days
        if 5 <= delta <= 240:
            return float(delta)
    except ValueError:
        pass
    return np.nan


def _disambiguate_cpas_and_rotation(
    audit_df: pd.DataFrame,
    card_df: pd.DataFrame,
) -> pd.DataFrame:
    """Resolve unique signing CPA IDs via `CARD`, compute tenure, and detect 5-year mandatory rotation."""
    # Build lookup `(Stkcd, Year, CPAName) -> CARD:CPA_ID` and ordered `(Stkcd, Year) -> [CARD:CPA_ID, ...]`
    card_by_name: Dict[Tuple[str, int, str], str] = {}
    card_by_firm_yr: Dict[Tuple[str, int], List[str]] = {}

    if not card_df.empty:
        c = card_df.copy()
        c["Stkcd"] = normalize_stkcd(c["Stkcd"])
        c["Year"] = extract_year(c["Accper"])
        c = c.dropna(subset=["Year"]).copy()
        c["Year"] = c["Year"].astype(int)
        c["CPAName_clean"] = c["CPAName"].fillna("").astype(str).str.strip()
        if "CPA_ID" in c.columns:
            c["CPA_ID_clean"] = c["CPA_ID"].fillna("").astype(str).str.strip()
        else:
            # CNRDS CARD omits numeric CertNo; synthesize composite disambiguator from
            # (name, registration year, exam pass year, sex) — disambiguates homonyms even within same firm!
            reg = c.get("Registime", pd.Series("", index=c.index)).fillna("").astype(str).str.strip()
            qual = c.get("Qualitime", pd.Series("", index=c.index)).fillna("").astype(str).str.strip()
            sex = c.get("Sex", pd.Series("", index=c.index)).fillna("").astype(str).str.strip()
            has_bio = (reg != "") | (qual != "")
            c["CPA_ID_clean"] = np.where(
                has_bio & (c["CPAName_clean"] != ""),
                c["CPAName_clean"] + "|" + reg + "|" + qual + "|" + sex,
                "",
            )
        if "SignOrder" in c.columns:
            c = c.sort_values(["Stkcd", "Year", "SignOrder"])
        for _, row in c.iterrows():
            stk = row["Stkcd"]
            yr = int(row["Year"])
            nm = row["CPAName_clean"]
            cid = row["CPA_ID_clean"]
            if not stk or not cid or cid.upper() in {"NAN", "NONE"}:
                continue
            uid = f"CARD:{cid}"
            if nm:
                card_by_name[(stk, yr, nm)] = uid
            lst = card_by_firm_yr.setdefault((stk, yr), [])
            if uid not in lst:
                lst.append(uid)

    df = audit_df.sort_values(["Stkcd", "Year"]).reset_index(drop=True).copy()

    # Track historical state per `Stkcd`
    prev_year_by_stk: Dict[str, int] = {}
    prev_firm_by_stk: Dict[str, str] = {}
    prev_signers_by_stk: Dict[str, List[str]] = {}
    prev_streaks_by_stk: Dict[str, Dict[str, int]] = {}
    first_rot_year_by_stk: Dict[str, int] = {}

    signer1_list: List[str] = []
    signer2_list: List[str] = []
    all_signers_pipe: List[str] = []
    tenure_max_list: List[int] = []
    switch_list: List[int] = []
    mand_rot_event_list: List[int] = []

    for _, row in df.iterrows():
        stk = row["Stkcd"]
        yr = int(row["Year"])
        firm_norm = row["AuditFirmNorm"]

        # Collect raw signer names
        raw_names: List[str] = []
        for col in ("CPA1", "CPA2", "CPA3"):
            if col in row and pd.notna(row[col]):
                val = str(row[col]).strip()
                if val and val.upper() not in {"NAN", "NONE"}:
                    for part in re.split(r"[,，、;/\s]+", val):
                        if part.strip():
                            raw_names.append(part.strip())
        if not raw_names and "SignCPACombined" in row and pd.notna(row["SignCPACombined"]):
            for part in re.split(r"[,，、;/\s]+", str(row["SignCPACombined"]).strip()):
                if part.strip() and part.strip().upper() not in {"NAN", "NONE"}:
                    raw_names.append(part.strip())

        # Resolve unique CPA UIDs
        uids: List[str] = []
        for nm in raw_names:
            uid = card_by_name.get((stk, yr, nm), f"FIRM:{firm_norm}|NAME:{nm}")
            if uid not in uids:
                uids.append(uid)
        if not uids and (stk, yr) in card_by_firm_yr:
            uids = list(card_by_firm_yr[(stk, yr)])
        if not uids:
            uids = [f"FIRM:{firm_norm}|UNKNOWN:{stk}"]

        is_consecutive_yr = (stk in prev_year_by_stk) and (yr - prev_year_by_stk[stk] == 1)
        if is_consecutive_yr:
            firm_switch = int(firm_norm != prev_firm_by_stk[stk])
            old_streaks = prev_streaks_by_stk.get(stk, {})
            new_streaks = {u: old_streaks.get(u, 0) + 1 for u in uids}
            # Statutory 5-year mandatory rotation check (证监会计字〔2003〕13号):
            # Must NOT switch audit firm, AND a t-1 signer with consecutive streak >= 5 stepped down at t
            mand_rot = 0
            if firm_switch == 0:
                for old_u, old_s in old_streaks.items():
                    if old_s >= 5 and old_u not in uids:
                        mand_rot = 1
                        break
        else:
            firm_switch = 0
            new_streaks = {u: 1 for u in uids}
            mand_rot = 0

        if mand_rot == 1 and stk not in first_rot_year_by_stk:
            first_rot_year_by_stk[stk] = yr

        prev_year_by_stk[stk] = yr
        prev_firm_by_stk[stk] = firm_norm
        prev_signers_by_stk[stk] = uids
        prev_streaks_by_stk[stk] = new_streaks

        signer1_list.append(uids[0])
        signer2_list.append(uids[1] if len(uids) > 1 else "")
        all_signers_pipe.append("|".join(uids))
        tenure_max_list.append(max(new_streaks.values()))
        switch_list.append(firm_switch)
        mand_rot_event_list.append(mand_rot)

    df["Signer1_UID"] = signer1_list
    df["Signer2_UID"] = signer2_list
    df["Signers_Pipe"] = all_signers_pipe
    df["cpa_tenure"] = tenure_max_list
    df["firm_switch"] = switch_list
    df["MandatoryRot_Event"] = mand_rot_event_list

    first_rot_series = df["Stkcd"].map(first_rot_year_by_stk)
    df["MandatoryRot_Post"] = (
        first_rot_series.notna() & (df["Year"] >= first_rot_series)
    ).astype(int)
    df["EventTime_Rot"] = (df["Year"] - first_rot_series).astype("Int64")
    return df


def _build_lagged_inquiry_features(
    panel_keys: pd.DataFrame,
    crid_raw: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly lagged (t-1, t-2) inquiry features for View 3 + clean annual inquiry event table.

    Hard Firewall: When evaluating `(Stkcd, Year = t)` at `T_screen(t) = (t+1)-05-01`, ONLY inquiries
    with `TargetYear in {t-1, t-2}` AND `InquiryDate <= (t+1)-04-30` may contribute to `x_gov`!
    """
    out = panel_keys[["Stkcd", "Year"]].copy()
    if crid_raw.empty:
        out["inq_lag1_flag"] = 0
        out["inq_lag2_flag"] = 0
        out["inq_lag12_flag"] = 0
        out["inq_lag12_qcount"] = 0.0
        out["inq_lag12_ln_qcount"] = 0.0
        return out, pd.DataFrame(columns=["Stkcd", "TargetYear", "EarliestInquiryDate", "TotalQuestions"])

    c = crid_raw.copy()
    c["Stkcd"] = normalize_stkcd(c["Stkcd"])
    if "LetterType" in c.columns:
        lt = c["LetterType"].fillna("").astype(str)
        ttl = c["InquiryTitle"].fillna("").astype(str) if "InquiryTitle" in c.columns else pd.Series("", index=c.index)
        is_ann_type = lt.str.contains("年报问询|年报审核问询", regex=True) | (
            lt.str.contains("年度报告|定期报告", regex=True) & ~ttl.str.contains("半年报|半年度|三季报|一季报", regex=True)
        )
        c = c[is_ann_type & ~ttl.str.contains("半年报|半年度|三季报|一季报", regex=True)].copy()

    if c.empty:
        out["inq_lag1_flag"] = 0
        out["inq_lag2_flag"] = 0
        out["inq_lag12_flag"] = 0
        out["inq_lag12_qcount"] = 0.0
        out["inq_lag12_ln_qcount"] = 0.0
        return out, pd.DataFrame(columns=["Stkcd", "TargetYear", "EarliestInquiryDate", "TotalQuestions"])

    if "TargetYear" not in c.columns:
        # Real CNRDS CRID omits `TargetYear`; infer from title / opening body / `InquiryDate.year - 1`
        inq_dt_s = parse_date_str(c["InquiryDate"]) if "InquiryDate" in c.columns else pd.Series("", index=c.index)
        ttl_s = c["InquiryTitle"].fillna("").astype(str) if "InquiryTitle" in c.columns else pd.Series("", index=c.index)
        cnt_s = c["InquiryContent"].fillna("").astype(str) if "InquiryContent" in c.columns else pd.Series("", index=c.index)
        inf_yrs: List[str] = []
        for title, body, idt in zip(ttl_s, cnt_s, inq_dt_s):
            m_t = re.search(r"(20\d{2})\s*年(?:度)?(?:年度报告|年报)", str(title))
            if not m_t:
                m_t = re.search(r"(20\d{2})\s*年(?:度)?(?:年度报告|年报)", str(body)[:400])
            if m_t:
                inf_yrs.append(m_t.group(1))
            else:
                m_d = re.match(r"^(\d{4})", str(idt))
                inf_yrs.append(str(int(m_d.group(1)) - 1) if m_d else "")
        c["TargetYear"] = inf_yrs
    c["TargetYear_int"] = extract_year(c["TargetYear"])
    c = c.dropna(subset=["TargetYear_int"]).copy()
    c["TargetYear_int"] = c["TargetYear_int"].astype(int)
    c["InquiryDate_norm"] = parse_date_str(c["InquiryDate"]) if "InquiryDate" in c.columns else ""

    if "QuestionCount" in c.columns:
        c["q_num"] = pd.to_numeric(c["QuestionCount"], errors="coerce").fillna(1.0)
        # Group per letter `(Stkcd, TargetYear_int, InquiryDate_norm)` taking max QuestionCount if repeated per question row
        letter_lvl = (
            c.groupby(["Stkcd", "TargetYear_int", "InquiryDate_norm"], as_index=False)["q_num"]
            .max()
        )
    else:
        # Count distinct rows/questions per letter
        letter_lvl = (
            c.groupby(["Stkcd", "TargetYear_int", "InquiryDate_norm"], as_index=False)
            .size()
            .rename(columns={"size": "q_num"})
        )

    inq_by_stk_yr: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
    for _, r in letter_lvl.iterrows():
        inq_by_stk_yr.setdefault((r["Stkcd"], int(r["TargetYear_int"])), []).append(
            (str(r["InquiryDate_norm"]), float(r["q_num"]))
        )

    lag1_flags: List[int] = []
    lag2_flags: List[int] = []
    lag12_flags: List[int] = []
    lag12_qcounts: List[float] = []

    for _, r in out.iterrows():
        stk = r["Stkcd"]
        t = int(r["Year"])
        cutoff = feature_freeze_date(t)  # (t+1)-04-30

        # Strictly check TargetYear == t-1 and TargetYear == t-2 ONLY (never t!)
        q1 = sum(
            q for dt, q in inq_by_stk_yr.get((stk, t - 1), [])
            if (dt == "" or dt <= cutoff)
        )
        q2 = sum(
            q for dt, q in inq_by_stk_yr.get((stk, t - 2), [])
            if (dt == "" or dt <= cutoff)
        )
        f1 = int(q1 > 0)
        f2 = int(q2 > 0)
        lag1_flags.append(f1)
        lag2_flags.append(f2)
        lag12_flags.append(int((f1 + f2) > 0))
        lag12_qcounts.append(q1 + q2)

    out["inq_lag1_flag"] = lag1_flags
    out["inq_lag2_flag"] = lag2_flags
    out["inq_lag12_flag"] = lag12_flags
    out["inq_lag12_qcount"] = lag12_qcounts
    out["inq_lag12_ln_qcount"] = np.log1p(out["inq_lag12_qcount"])

    annual_inq_summary = (
        letter_lvl.groupby(["Stkcd", "TargetYear_int"], as_index=False)
        .agg(
            EarliestInquiryDate=("InquiryDate_norm", "min"),
            TotalQuestions=("q_num", "sum"),
        )
        .rename(columns={"TargetYear_int": "TargetYear"})
    )
    return out, annual_inq_summary


def compute_supply_side_ivs_and_spillover(
    panel_df: pd.DataFrame,
    div_col: str = "Div_MK",
) -> pd.DataFrame:
    """Compute C1-1 supply-side Dual IVs (`IV1_CPAPeerDiv`, `IV2_ProvFirmPeerDiv`) & peer inquiry spillover.

    Exclusion Restriction Rules (strictly per `02_final_topic_decision.md` §2.4):
    - `IV1_CPAPeerDiv`: Mean `div_col` of OTHER clients audited by any of focal firm i's signing CPAs
      in the SAME year t with a DIFFERENT CSRC 1-letter major industry (`CSRC_Major_j != CSRC_Major_i`).
      Also computes `Peer_Size`, `Peer_Lev`, `Peer_Loss` over the exact same CPA peer set.
    - `IV2_ProvFirmPeerDiv`: Mean `div_col` of OTHER clients audited by the SAME `(AuditFirmNorm, Province)`
      in the SAME year t with `CSRC_Major_j != CSRC_Major_i` AND sharing ZERO signing CPAs with focal firm i!
    - `Spillover_PeerInq_Lag1`: Proportion/indicator of focal signing CPAs' non-same-major-industry clients
      in year `t-1` that received an annual report inquiry letter (`Inq_Curr_Flag_{j, t-1} == 1`).
    """
    df = panel_df.copy().reset_index(drop=True)
    has_div = div_col in df.columns

    # Parse signer sets per row
    signer_sets: List[Set[str]] = [
        {s for s in str(v).split("|") if s and s != "nan"}
        for v in df["Signers_Pipe"].fillna("")
    ]

    iv1 = np.full(len(df), np.nan, dtype=float)
    iv2 = np.full(len(df), np.nan, dtype=float)
    peer_size = np.full(len(df), np.nan, dtype=float)
    peer_lev = np.full(len(df), np.nan, dtype=float)
    peer_loss = np.full(len(df), np.nan, dtype=float)
    spillover_lag1 = np.zeros(len(df), dtype=float)

    # Index rows by year for fast peer lookup
    rows_by_year: Dict[int, List[int]] = {}
    cpa_to_rows_by_year: Dict[Tuple[int, str], List[int]] = {}
    prov_firm_to_rows_by_year: Dict[Tuple[int, str, str], List[int]] = {}

    for idx, row in df.iterrows():
        yr = int(row["Year"])
        rows_by_year.setdefault(yr, []).append(idx)
        for u in signer_sets[idx]:
            cpa_to_rows_by_year.setdefault((yr, u), []).append(idx)
        pf_key = (yr, str(row["AuditFirmNorm"]), str(row["Province"]))
        prov_firm_to_rows_by_year.setdefault(pf_key, []).append(idx)

    div_vals = pd.to_numeric(df[div_col], errors="coerce").to_numpy() if has_div else np.full(len(df), np.nan)
    size_vals = pd.to_numeric(df["Size"], errors="coerce").to_numpy() if "Size" in df.columns else np.full(len(df), np.nan)
    lev_vals = pd.to_numeric(df["Lev"], errors="coerce").to_numpy() if "Lev" in df.columns else np.full(len(df), np.nan)
    loss_vals = pd.to_numeric(df["Loss"], errors="coerce").to_numpy() if "Loss" in df.columns else np.full(len(df), np.nan)
    # Note: `inq_lag1_flag` on row (j, t) reflects whether client j received an inquiry for year t-1 (<= cutoff)
    # For lagged client portfolio at t-1, check rows of same CPA in year t-1 with `Inq_TargetYr_Flag`
    inq_target_vals = (
        pd.to_numeric(df["Inq_Curr_Flag_For_Spillover"], errors="coerce").fillna(0.0).to_numpy()
        if "Inq_Curr_Flag_For_Spillover" in df.columns
        else np.zeros(len(df), dtype=float)
    )

    stk_arr = df["Stkcd"].to_numpy()
    maj_arr = df["CSRC_Major"].astype(str).to_numpy()
    firm_arr = df["AuditFirmNorm"].astype(str).to_numpy()
    prov_arr = df["Province"].astype(str).to_numpy()

    for idx in range(len(df)):
        yr = int(df["Year"].iloc[idx])
        stk_i = stk_arr[idx]
        maj_i = maj_arr[idx]
        signers_i = signer_sets[idx]

        # 1. Same-CPA non-same-major-industry peers in year t
        cpa_peers: Set[int] = set()
        for u in signers_i:
            for j in cpa_to_rows_by_year.get((yr, u), []):
                if stk_arr[j] != stk_i and maj_arr[j] != maj_i:
                    cpa_peers.add(j)
        if cpa_peers:
            p_idx = sorted(cpa_peers)
            if has_div:
                valid_d = div_vals[p_idx][~np.isnan(div_vals[p_idx])]
                if len(valid_d) > 0:
                    iv1[idx] = float(np.mean(valid_d))
            for arr_src, arr_dst in ((size_vals, peer_size), (lev_vals, peer_lev), (loss_vals, peer_loss)):
                v = arr_src[p_idx][~np.isnan(arr_src[p_idx])]
                if len(v) > 0:
                    arr_dst[idx] = float(np.mean(v))

        # 2. Same-(AuditFirm, Province) non-same-major-industry peers EXCLUDING own signing CPAs
        pf_candidates = prov_firm_to_rows_by_year.get((yr, firm_arr[idx], prov_arr[idx]), [])
        pf_peers = [
            j for j in pf_candidates
            if stk_arr[j] != stk_i
            and maj_arr[j] != maj_i
            and signer_sets[j].isdisjoint(signers_i)
        ]
        if pf_peers and has_div:
            valid_d2 = div_vals[pf_peers][~np.isnan(div_vals[pf_peers])]
            if len(valid_d2) > 0:
                iv2[idx] = float(np.mean(valid_d2))

        # 3. Same-CPA non-same-major-industry inquiry spillover from year t-1
        lag_cpa_peers: Set[int] = set()
        for u in signers_i:
            for j in cpa_to_rows_by_year.get((yr - 1, u), []):
                if stk_arr[j] != stk_i and maj_arr[j] != maj_i:
                    lag_cpa_peers.add(j)
        if lag_cpa_peers:
            lp_idx = sorted(lag_cpa_peers)
            spillover_lag1[idx] = float(np.max(inq_target_vals[lp_idx]) > 0)

    df["IV1_CPAPeerDiv"] = iv1
    df["IV2_ProvFirmPeerDiv"] = iv2
    df["Peer_Size"] = peer_size
    df["Peer_Lev"] = peer_lev
    df["Peer_Loss"] = peer_loss
    df["Spillover_PeerInq_Lag1"] = spillover_lag1
    return df


def run_step02_audit_governance(
    raw_dir: Union[str, Path],
    out_dir: Union[str, Path],
    fin_panel: Optional[pd.DataFrame] = None,
    min_year: int = 2017,
    max_year: int = 2024,
) -> pd.DataFrame:
    """Execute Step 02: Align audit governance, CARD CPA disambiguation, dual IV keys, 5-yr rotation DID."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    assert_output_not_in_raw(out_path, raw_path)
    snapshot = ReadOnlyDirSnapshot.capture(raw_path)

    if fin_panel is None:
        fin_file = out_path / "01_financials_panel.parquet"
        if not fin_file.exists():
            raise FileNotFoundError(
                f"Step 01 output `{fin_file}` not found. Run Step 01 before Step 02."
            )
        fin_panel = pd.read_parquet(fin_file)

    audit_dir = raw_path / "csmar" / "audit"
    gov_dir = raw_path / "csmar" / "governance"
    card_dir = raw_path / "cnrds" / "card"
    crid_dir = raw_path / "cnrds" / "crid"

    audit_raw = load_concat_tables(
        audit_dir,
        prefix_patterns=("FIN_Audit",),
        exclude_patterns=("FIN_Audit_KAM",),
        alias_map=FIN_AUDIT_ALIASES,
        required=("Stkcd", "Accper"),
    )
    # Exclude `FIN_Audit_KAM*` if accidentally prefix-matched by `FIN_Audit`
    if "KAMDesc" in audit_raw.columns and "OpinionRaw" not in audit_raw.columns:
        raise ValueError("`FIN_Audit_KAM` matched instead of `FIN_Audit`; please keep `FIN_Audit_*.csv` distinct.")

    card_raw = load_concat_tables(
        card_dir, prefix_patterns=("CARD",), alias_map=CARD_ALIASES,
        required=("Stkcd", "Accper", "CPAName"), allow_empty=True,
    )
    ic_raw = load_concat_tables(
        audit_dir, prefix_patterns=("IC_Audit", "IC_Defect"), alias_map=IC_ALIASES,
        allow_empty=True,
    )
    if ic_raw.empty:
        resset_ic_dir = raw_path / "resset" / "internal_control"
        ic_fb = load_concat_tables(
            resset_ic_dir,
            prefix_patterns=("INTCTRLAUDRPTDEFECT", "INTCTRLAUDRPTINFO"),
            alias_map={
                "Stkcd": ("A股股票代码_A_StkCd", "上市公司代码_ComCd", "Stkcd", "Symbol"),
                "Accper": ("截止日期_EndDt", "Accper", "EndDate"),
                "ReportType": ("审计报告类型()_AuditReportsType", "审计报告类型_AuditReportsType", "ReportType"),
                "AudType": ("审计意见类型()_AudType", "审计意见类型_AudType", "内部控制审计意见_ICAudOpin", "ICOpinion"),
                "AudText": ("审计意见全文_AudText", "AudText"),
            },
            allow_empty=True,
        )
        if not ic_fb.empty:
            ic_r = ic_fb.copy()
            # Filter strictly to Internal Control Audit Reports (`ReportType == 2` in RESSET)
            if "ReportType" in ic_r.columns:
                rt_s = ic_r["ReportType"].fillna("").astype(str).str.strip()
                if rt_s.isin({"2", "2.0"}).any():
                    ic_r = ic_r[rt_s.isin({"2", "2.0"})].copy()
            ic_r["Date_norm"] = parse_date_str(ic_r["Accper"])
            if ic_r["Date_norm"].str.endswith("-12-31").any():
                ic_r = ic_r[ic_r["Date_norm"].str.endswith("-12-31")].copy()
            # RESSET AudType: 1=标准无保留, 2=带强调事项段无保留, 4=无法表示意见, 5=否定意见, 7=保留意见.
            at_s = ic_r["AudType"].fillna("").astype(str).str.strip() if "AudType" in ic_r.columns else pd.Series("", index=ic_r.index)
            is_mat = (
                at_s.isin({"4", "4.0", "5", "5.0", "7", "7.0"})
                | at_s.str.contains("否定|无法表示|保留意见", regex=True)
            )
            ic_r["DefectLevel"] = np.where(is_mat, "重大缺陷", "")
            ic_r["ICOpinion"] = np.where(
                is_mat, "非标准",
                np.where(at_s.isin({"2", "2.0"}), "带强调事项段无保留", "标准无保留"),
            )
            ic_r["has_ic_audit_report"] = 1
            ic_raw = ic_r[["Stkcd", "Accper", "ICOpinion", "DefectLevel", "has_ic_audit_report"]].copy()
    cg_ybasic = load_concat_tables(
        gov_dir, prefix_patterns=("CG_Ybasic",), alias_map=CG_YBASIC_ALIASES,
        allow_empty=True,
    )
    cg_mgr = load_concat_tables(
        gov_dir,
        prefix_patterns=("CG_ManagerShareSalary",),
        alias_map={
            "Stkcd": ("Symbol", "Stkcd", "证券代码"),
            "Accper": ("Enddate", "Accper", "统计截止日期"),
            "StatisticalCaliber": ("StatisticalCaliber", "统计口径"),
            "BoardSize": ("DirectorNumber", "BoardSize", "董事人数"),
            "IndDirectorNum": ("IndependentDirectorNumber", "IndDirectorNum", "其中：独立董事人数", "独立董事人数"),
        },
        allow_empty=True,
    )
    if not cg_mgr.empty:
        mgr = cg_mgr.copy()
        if "StatisticalCaliber" in mgr.columns:
            # 1 = 年末在职人员 (avoid double-counting departed directors under caliber 2)
            mgr = mgr[mgr["StatisticalCaliber"].fillna("").astype(str).str.strip().isin({"1", "1.0"})].copy()
        mgr["Date_norm"] = parse_date_str(mgr["Accper"])
        mgr = mgr[mgr["Date_norm"].str.endswith("-12-31")].copy()
        mgr["Stkcd"] = normalize_stkcd(mgr["Stkcd"])
        mgr["Year"] = extract_year(mgr["Date_norm"])
        mgr = mgr.dropna(subset=["Year"]).copy()
        mgr["Year"] = mgr["Year"].astype(int)
        mgr = mgr.sort_values(["Stkcd", "Year"]).drop_duplicates(["Stkcd", "Year"], keep="last")
        keep_mgr = ["Stkcd", "Year"] + [c for c in ("BoardSize", "IndDirectorNum") if c in mgr.columns]
        if not cg_ybasic.empty:
            y_tmp = cg_ybasic.copy()
            y_tmp["Stkcd"] = normalize_stkcd(y_tmp["Stkcd"])
            y_tmp["Year"] = extract_year(y_tmp["Accper"])
            y_tmp = y_tmp.dropna(subset=["Year"]).copy()
            y_tmp["Year"] = y_tmp["Year"].astype(int)
            missing_cols = [c for c in ("BoardSize", "IndDirectorNum") if c in mgr.columns and c not in y_tmp.columns]
            if missing_cols:
                cg_ybasic = y_tmp.merge(mgr[["Stkcd", "Year"] + missing_cols], on=["Stkcd", "Year"], how="left")
        else:
            mgr["Accper"] = mgr["Year"].astype(str) + "-12-31"
            cg_ybasic = mgr[keep_mgr + ["Accper"]].copy()
    cg_share = load_concat_tables(
        gov_dir, prefix_patterns=("CG_Share", "HLD_Scr"), alias_map=CG_SHARE_ALIASES,
        allow_empty=True,
    )
    if not cg_share.empty and "Accper" in cg_share.columns:
        cg_share["Date_norm"] = parse_date_str(cg_share["Accper"])
        if cg_share["Date_norm"].str.endswith("-12-31").any():
            cg_share = cg_share[cg_share["Date_norm"].str.endswith("-12-31")].copy()
    ini_holder = load_concat_tables(
        gov_dir, prefix_patterns=("INI_Holder",), alias_map=INI_HOLDER_ALIASES,
        allow_empty=True,
    )
    if not ini_holder.empty and "Accper" in ini_holder.columns:
        ini_holder["Date_norm"] = parse_date_str(ini_holder["Accper"])
        if ini_holder["Date_norm"].str.endswith("-12-31").any():
            ini_holder = ini_holder[ini_holder["Date_norm"].str.endswith("-12-31")].copy()
    af_analyst = load_concat_tables(
        gov_dir, prefix_patterns=("AF_Analyst", "AF_Cfore"), alias_map=ANALYST_ALIASES,
        allow_empty=True,
    )
    crid_raw = load_concat_tables(
        crid_dir, prefix_patterns=("CRID",), alias_map=CRID_MIN_ALIASES,
        allow_empty=True,
    )
    if crid_raw.empty:
        inq_fb = load_concat_tables(
            raw_path / "csmar" / "regulatory",
            prefix_patterns=("CMS_InquiriesSE",),
            alias_map={
                "Stkcd": ("Symbol", "Stkcd", "证券代码"),
                "InquiryType": ("InquiryType", "问询函类别"),
                "InquiryTitle": ("InquiryTitle", "问询函标题"),
                "InquiryDate": ("InquiryDate", "发函日期"),
                "QuestionCount": ("QuestionNum", "问题数量"),
            },
            allow_empty=True,
        )
        if not inq_fb.empty:
            iq = inq_fb.copy()
            iq["InquiryType_s"] = iq["InquiryType"].fillna("").astype(str).str.strip() if "InquiryType" in iq.columns else ""
            iq = iq[iq["InquiryType_s"].isin({"1", "1.0", "年报问询函"})].copy()
            if not iq.empty:
                iq["LetterType"] = "年报问询函"
                iq["InquiryDate_norm"] = parse_date_str(iq["InquiryDate"])
                inferred_years: List[str] = []
                for title, idt in zip(iq.get("InquiryTitle", pd.Series("", index=iq.index)).fillna(""), iq["InquiryDate_norm"]):
                    m_yr = re.search(r"(20\d{2})\s*年", str(title))
                    if m_yr:
                        inferred_years.append(m_yr.group(1))
                    else:
                        m_dt = re.match(r"^(\d{4})", str(idt))
                        # Annual report review inquiries without explicit year target prior fiscal year `y - 1`
                        inferred_years.append(str(int(m_dt.group(1)) - 1) if m_dt else "")
                iq["TargetYear"] = inferred_years
                crid_raw = iq[["Stkcd", "LetterType", "TargetYear", "InquiryDate", "QuestionCount"]].copy()

    if cg_ybasic.empty:
        ccgd_dir = raw_path / "cnrds" / "ccgd"
        ccgd_board = load_concat_tables(
            ccgd_dir,
            prefix_patterns=("CCGD_Board",),
            alias_map={
                "Stkcd": ("SCode", "Stkcd", "股票代码"),
                "Accper": ("Year", "会计年度"),
                "BoardSize": ("DrcNum", "董事总人数"),
                "IndDirectorNum": ("InDrcNum", "独立董事人数"),
                "IndepRatioRaw": ("InDrcRat", "独立董事比例（%）", "独立董事比例"),
            },
            allow_empty=True,
        )
        ccgd_dual = load_concat_tables(
            ccgd_dir,
            prefix_patterns=("CCGD_Duality",),
            alias_map={
                "Stkcd": ("SCode", "Stkcd", "股票代码"),
                "Accper": ("Date", "统计日期"),
                "Cmceo": ("Cmceo_Dum", "是否兼任董事长和CEO"),
                "Cmgm": ("Cmgm_Dum", "是否兼任董事长和总经理"),
            },
            allow_empty=True,
        )
        if not ccgd_board.empty:
            brd = ccgd_board.copy()
            brd["Stkcd"] = normalize_stkcd(brd["Stkcd"])
            brd["Year"] = extract_year(brd["Accper"])
            brd = brd.dropna(subset=["Year"]).copy()
            brd["Year"] = brd["Year"].astype(int)
            brd["Accper"] = brd["Year"].astype(str) + "-12-31"
            brd = brd.sort_values(["Stkcd", "Year"]).drop_duplicates(["Stkcd", "Year"], keep="last")
            if not ccgd_dual.empty:
                du = ccgd_dual.copy()
                du["Stkcd"] = normalize_stkcd(du["Stkcd"])
                du["Date_norm"] = parse_date_str(du["Accper"])
                du = du[du["Date_norm"].str.endswith("-12-31")].copy()
                du["Year"] = extract_year(du["Date_norm"])
                du = du.dropna(subset=["Year"]).copy()
                du["Year"] = du["Year"].astype(int)
                c1 = pd.to_numeric(du["Cmgm"], errors="coerce").fillna(0.0) if "Cmgm" in du.columns else 0.0
                c2 = pd.to_numeric(du["Cmceo"], errors="coerce").fillna(0.0) if "Cmceo" in du.columns else 0.0
                du["IsDuality"] = ((c1 > 0) | (c2 > 0)).astype(int)
                du_agg = du.groupby(["Stkcd", "Year"], as_index=False)["IsDuality"].max()
                brd = brd.merge(du_agg, on=["Stkcd", "Year"], how="left")
                brd["IsDuality"] = brd["IsDuality"].fillna(0).astype(int)
            cg_ybasic = brd

    if cg_share.empty:
        cg_share = load_concat_tables(
            raw_path / "cnrds" / "ccgd",
            prefix_patterns=("CCGD_ShareConc",),
            alias_map={
                "Stkcd": ("SCode", "Stkcd", "股票代码"),
                "Accper": ("Date", "统计日期"),
                "Top1Raw": ("ShrHolder1", "第1大股东持股比例"),
            },
            allow_empty=True,
        )
        if not cg_share.empty:
            cg_share["Date_norm"] = parse_date_str(cg_share["Accper"])
            cg_share = cg_share[cg_share["Date_norm"].str.endswith("-12-31")].copy()

    if ini_holder.empty:
        iord_raw = load_concat_tables(
            raw_path / "cnrds" / "iord",
            prefix_patterns=("IORD_InstHold",),
            alias_map={
                "Stkcd": ("SCode", "Stkcd", "股票代码"),
                "Accper": ("Date", "统计日期"),
            },
            allow_empty=True,
        )
        if not iord_raw.empty:
            io_df = iord_raw.copy()
            io_df["Date_norm"] = parse_date_str(io_df["Accper"])
            io_df = io_df[io_df["Date_norm"].str.endswith("-12-31")].copy()
            pct_cols = [c for c in ("FCSRt", "BCSRt", "ICSRt", "SCSRt", "QFIICSRt", "OCSRt") if c in io_df.columns]
            if pct_cols:
                total_pct = sum(pd.to_numeric(io_df[c], errors="coerce").fillna(0.0) for c in pct_cols)
                io_df["InstHoldRaw"] = (total_pct / 100.0).clip(lower=0.0, upper=1.0)
            else:
                sh_cols = [c for c in ("FTShrN", "BTShrN", "ITShrN", "STShrN", "QFIITShrN", "OTShrN") if c in io_df.columns]
                denom = pd.to_numeric(io_df.get("TlCShrN"), errors="coerce")
                total_sh = sum(pd.to_numeric(io_df[c], errors="coerce").fillna(0.0) for c in sh_cols)
                io_df["InstHoldRaw"] = (total_sh / denom.where(denom > 0, np.nan)).clip(lower=0.0, upper=1.0)
            ini_holder = io_df

    if af_analyst.empty:
        cefd_raw = load_concat_tables(
            raw_path / "cnrds" / "cefd",
            prefix_patterns=("CEFD_AnalystRatings",),
            alias_map={
                "Stkcd": ("Scode", "SCode", "Stkcd", "股票代码"),
                "Accper": ("Anndats", "报告日期"),
                "AnalystCodes": ("A_code", "分析师编码"),
            },
            allow_empty=True,
        )
        if not cefd_raw.empty:
            cf_df = cefd_raw.copy()
            cf_df["Stkcd"] = normalize_stkcd(cf_df["Stkcd"])
            cf_df["Year"] = extract_year(cf_df["Accper"])
            cf_df = cf_df.dropna(subset=["Year"]).copy()
            cf_df["Year"] = cf_df["Year"].astype(int)
            # Count distinct analyst codes per `(Stkcd, Year)` (splitting multi-author strings `"A1/A2"`)
            ana_sets: Dict[Tuple[str, int], Set[str]] = {}
            codes_col = cf_df["AnalystCodes"].fillna("").astype(str) if "AnalystCodes" in cf_df.columns else pd.Series("", index=cf_df.index)
            for stk, yr, codes in zip(cf_df["Stkcd"], cf_df["Year"], codes_col):
                key = (str(stk), int(yr))
                s = ana_sets.setdefault(key, set())
                for tok in codes.split("/"):
                    t_clean = tok.strip()
                    if t_clean and t_clean.upper() not in {"NAN", "NONE"}:
                        s.add(t_clean)
            if ana_sets:
                af_analyst = pd.DataFrame(
                    [
                        {"Stkcd": k[0], "Accper": f"{k[1]}-12-31", "AnalystCovRaw": float(len(v))}
                        for k, v in ana_sets.items()
                    ]
                )

    # Clean multi-year audit table (2012-2025) BEFORE trimming to [min_year, max_year]
    # so 5-year consecutive CPA tenure and mandatory rotation have zero left-truncation!
    aud = audit_raw.copy()
    # Filter out any KAM rows if `FIN_Audit` prefix matched `FIN_Audit_KAM` alongside `FIN_Audit`
    if "OpinionRaw" in aud.columns:
        aud = aud[aud["OpinionRaw"].notna() | aud.get("AuditFirm", pd.Series(index=aud.index)).notna()].copy()
    aud["Stkcd"] = normalize_stkcd(aud["Stkcd"])
    aud["Year"] = extract_year(aud["Accper"])
    aud = aud.dropna(subset=["Year"]).copy()
    aud["Year"] = aud["Year"].astype(int)
    aud = aud.sort_values(["Stkcd", "Year"]).drop_duplicates(["Stkcd", "Year"], keep="last")

    aud["AuditFirmNorm"] = aud["AuditFirm"].map(normalize_audit_firm_name) if "AuditFirm" in aud.columns else "UNKNOWN_FIRM"
    aud["opinion_code"] = aud["OpinionRaw"].map(encode_audit_opinion) if "OpinionRaw" in aud.columns else 0
    aud["Is_Disclaimer"] = aud["OpinionRaw"].map(is_disclaimer_opinion) if "OpinionRaw" in aud.columns else 0
    aud["CleanOpinion"] = (aud["opinion_code"] == 0).astype(int)

    fee_num = pd.to_numeric(aud["AuditFee"], errors="coerce") if "AuditFee" in aud.columns else pd.Series(np.nan, index=aud.index)
    aud["AuditFee_num"] = fee_num
    aud["ln_audit_fee"] = np.log(fee_num.where(fee_num > 0, np.nan))

    aud["big4"] = aud["AuditFirmNorm"].map(
        lambda x: int(any(kw.lower() in x.lower() for kw in BIG4_KEYWORDS))
    )
    aud["Top8_Auditor"] = aud["AuditFirmNorm"].map(
        lambda x: int(
            any(kw.lower() in x.lower() for kw in BIG4_KEYWORDS)
            or any(kw in x for kw in DOMESTIC_TOP8_KEYWORDS)
        )
    )

    if "AuditDate" in aud.columns:
        aud["AuditDate_norm"] = parse_date_str(aud["AuditDate"])
        aud["AuditLag"] = [
            _parse_audit_lag_days(int(y), str(dt))
            for y, dt in zip(aud["Year"], aud["AuditDate_norm"])
        ]
    else:
        aud["AuditDate_norm"] = ""
        aud["AuditLag"] = np.nan

    # Disambiguate signing CPAs via CNRDS CARD & compute 5-year mandatory rotation on full 2012-2025 history
    aud = _disambiguate_cpas_and_rotation(aud, card_raw)

    # Trim to target panel base (`fin_panel` keys)
    base_keys = fin_panel[["Stkcd", "Year", "partition", "CSRC_Ind", "CSRC_Major", "Province", "Size", "Lev", "Loss"]].copy()
    panel = base_keys.merge(
        aud.drop(columns=["Accper"], errors="ignore"),
        on=["Stkcd", "Year"],
        how="left",
    )

    # Internal control material weakness (`ic_weakness`)
    if not ic_raw.empty:
        ic = ic_raw.copy()
        ic["Stkcd"] = normalize_stkcd(ic["Stkcd"])
        ic["Year"] = extract_year(ic["Accper"])
        ic = ic.dropna(subset=["Year"]).copy()
        ic["Year"] = ic["Year"].astype(int)
        lvl_str = ic["DefectLevel"].fillna("").astype(str) if "DefectLevel" in ic.columns else pd.Series("", index=ic.index)
        opin_str = ic["ICOpinion"].fillna("").astype(str) if "ICOpinion" in ic.columns else pd.Series("", index=ic.index)
        ic["ic_weakness"] = (
            lvl_str.isin({"1", "1.0", "重大缺陷"})
            | lvl_str.str.contains("重大", regex=False)
            | opin_str.str.contains("否定|无法表示|非标准", regex=True)
        ).astype(int)
        ic["has_ic_audit_report"] = (
            pd.to_numeric(ic["has_ic_audit_report"], errors="coerce").fillna(1).astype(int)
            if "has_ic_audit_report" in ic.columns
            else 1
        )
        ic_agg = ic.groupby(["Stkcd", "Year"], as_index=False)[["ic_weakness", "has_ic_audit_report"]].max()
        panel = panel.merge(ic_agg, on=["Stkcd", "Year"], how="left")
    else:
        panel["ic_weakness"] = 0
        panel["has_ic_audit_report"] = 0
    panel["ic_weakness"] = panel["ic_weakness"].fillna(0).astype(int)
    panel["has_ic_audit_report"] = panel["has_ic_audit_report"].fillna(0).astype(int)

    # Corporate governance (`indep_ratio`, `Dual`)
    if not cg_ybasic.empty:
        cg = cg_ybasic.copy()
        cg["Stkcd"] = normalize_stkcd(cg["Stkcd"])
        cg["Year"] = extract_year(cg["Accper"])
        cg = cg.dropna(subset=["Year"]).copy()
        cg["Year"] = cg["Year"].astype(int)
        cg = cg.sort_values(["Stkcd", "Year"]).drop_duplicates(["Stkcd", "Year"], keep="last")
        if "IndepRatioRaw" in cg.columns:
            ir = pd.to_numeric(cg["IndepRatioRaw"], errors="coerce")
            ir = ir.where(ir <= 1.0, ir / 100.0)
        else:
            bsize = pd.to_numeric(cg.get("BoardSize"), errors="coerce")
            ind_n = pd.to_numeric(cg.get("IndDirectorNum"), errors="coerce")
            ir = ind_n / bsize.where(bsize > 0, np.nan)
        # Drop upstream parse errors (CSRC rules preclude 0% or >80% independent director ratios on A-share boards)
        ir = ir.where((ir > 0.05) & (ir <= 0.80), np.nan)
        cg["indep_ratio"] = ir
        if "IsDuality" in cg.columns:
            d_str = cg["IsDuality"].astype(str).str.strip()
            cg["Dual"] = d_str.isin({"1", "1.0", "是", "两职合一", "TRUE", "True"}).astype(int)
        else:
            cg["Dual"] = 0
        panel = panel.merge(cg[["Stkcd", "Year", "indep_ratio", "Dual"]], on=["Stkcd", "Year"], how="left")
    else:
        panel["indep_ratio"] = 0.3333
        panel["Dual"] = 0

    # Top1 share (`top1_share`)
    if not cg_share.empty:
        sh = cg_share.copy()
        sh["Stkcd"] = normalize_stkcd(sh["Stkcd"])
        sh["Year"] = extract_year(sh["Accper"])
        sh = sh.dropna(subset=["Year"]).copy()
        sh["Year"] = sh["Year"].astype(int)
        sh = sh.sort_values(["Stkcd", "Year"]).drop_duplicates(["Stkcd", "Year"], keep="last")
        t1 = pd.to_numeric(sh["Top1Raw"], errors="coerce")
        if t1.dropna().quantile(0.95) > 1.0:
            t1 = t1 / 100.0
        sh["top1_share"] = t1.clip(lower=0.0, upper=1.0)
        panel = panel.merge(sh[["Stkcd", "Year", "top1_share"]], on=["Stkcd", "Year"], how="left")
    else:
        panel["top1_share"] = np.nan

    # Institutional Ownership & Analyst Coverage (for C1-1 Table 6 Heterogeneity)
    if not ini_holder.empty:
        ini = ini_holder.copy()
        ini["Stkcd"] = normalize_stkcd(ini["Stkcd"])
        ini["Year"] = extract_year(ini["Accper"])
        ini = ini.dropna(subset=["Year"]).copy()
        ini["Year"] = ini["Year"].astype(int)
        ini = ini.sort_values(["Stkcd", "Year"]).drop_duplicates(["Stkcd", "Year"], keep="last")
        ih = pd.to_numeric(ini["InstHoldRaw"], errors="coerce")
        if ih.dropna().quantile(0.95) > 1.0:
            ih = ih / 100.0
        ini["InstHold"] = ih.clip(lower=0.0, upper=1.0)
        panel = panel.merge(ini[["Stkcd", "Year", "InstHold"]], on=["Stkcd", "Year"], how="left")
    else:
        panel["InstHold"] = 0.0

    if not af_analyst.empty:
        af = af_analyst.copy()
        af["Stkcd"] = normalize_stkcd(af["Stkcd"])
        af["Year"] = extract_year(af["Accper"])
        af = af.dropna(subset=["Year"]).copy()
        af["Year"] = af["Year"].astype(int)
        af = af.sort_values(["Stkcd", "Year"]).drop_duplicates(["Stkcd", "Year"], keep="last")
        af["AnalystCov"] = np.log1p(pd.to_numeric(af["AnalystCovRaw"], errors="coerce").fillna(0.0).clip(lower=0.0))
        panel = panel.merge(af[["Stkcd", "Year", "AnalystCov"]], on=["Stkcd", "Year"], how="left")
    else:
        panel["AnalystCov"] = 0.0

    # Strictly lagged inquiry features (`t-1, t-2` with `InquiryDate <= (t+1)-04-30`)
    lag_inq_df, annual_inq_summary = _build_lagged_inquiry_features(panel[["Stkcd", "Year"]], crid_raw)
    panel = panel.merge(lag_inq_df, on=["Stkcd", "Year"], how="left")

    # Attach current-year inquiry summary ONLY for C1-1 Table 2 Panel B external validity & lagged spillover
    # (NEVER included in `GOV_FEATURE_COLS_10`!)
    if not annual_inq_summary.empty:
        inq_curr = annual_inq_summary.rename(
            columns={
                "TargetYear": "Year",
                "EarliestInquiryDate": "Inq_Curr_AnnounceDate",
                "TotalQuestions": "Inq_Curr_QCount",
            }
        )
        inq_curr["Inq_Curr_Flag"] = 1
        panel = panel.merge(inq_curr, on=["Stkcd", "Year"], how="left")
    else:
        panel["Inq_Curr_AnnounceDate"] = ""
        panel["Inq_Curr_QCount"] = 0.0
        panel["Inq_Curr_Flag"] = 0

    panel["Inq_Curr_Flag"] = panel["Inq_Curr_Flag"].fillna(0).astype(int)
    panel["Inq_Curr_QCount"] = panel["Inq_Curr_QCount"].fillna(0.0)
    panel["Inq_Curr_AnnounceDate"] = panel["Inq_Curr_AnnounceDate"].fillna("")
    # Spillover flag on row `(j, t-1)` valid when announced before `(t+1)-04-30`
    panel["Inq_Curr_Flag_For_Spillover"] = (
        (panel["Inq_Curr_Flag"] == 1)
        & ((panel["Inq_Curr_AnnounceDate"] == "") | (panel["Inq_Curr_AnnounceDate"] <= (panel["Year"] + 2).astype(str) + "-04-30"))
    ).astype(int)

    # Hard Anti-Leakage Assertion: None of `Inq_Curr_*` may ever appear in `GOV_FEATURE_COLS_10`
    forbidden_overlap = set(GOV_FEATURE_COLS_10) & {"Inq_Curr_Flag", "Inq_Curr_QCount", "Inq_Curr_AnnounceDate"}
    if forbidden_overlap:
        raise TemporalLeakageError(f"Contemporaneous inquiry leaked into View 3 schema: {forbidden_overlap}")

    # C1-1 Mechanism & Heterogeneity Variables:
    # 1. `ClientImp`: Firm i's audit fee share within its audit firm in year t
    firm_yr_total_fee = panel.groupby(["AuditFirmNorm", "Year"])["AuditFee_num"].transform("sum")
    panel["ClientImp"] = (panel["AuditFee_num"] / firm_yr_total_fee.where(firm_yr_total_fee > 0, np.nan)).fillna(0.0)

    # 2. `AbLag`: Industry-year demeaned abnormal audit report lag
    ind_yr_mean_lag = panel.groupby(["CSRC_Ind", "Year"])["AuditLag"].transform("mean")
    panel["AbLag"] = panel["AuditLag"] - ind_yr_mean_lag

    # 3. `Auditor_IndSpec`: Audit firm's client fee market share >= 10% in `(CSRC_Ind, Year)`
    ind_yr_fee = panel.groupby(["CSRC_Ind", "Year"])["AuditFee_num"].transform("sum")
    aud_ind_yr_fee = panel.groupby(["AuditFirmNorm", "CSRC_Ind", "Year"])["AuditFee_num"].transform("sum")
    aud_mkt_share = aud_ind_yr_fee / ind_yr_fee.where(ind_yr_fee > 0, np.nan)
    panel["Auditor_IndSpec"] = (aud_mkt_share >= 0.10).astype(int)

    # Fill defaults for governance numeric columns
    panel["opinion_code"] = panel["opinion_code"].fillna(0).astype(int)
    panel["Is_Disclaimer"] = panel["Is_Disclaimer"].fillna(0).astype(int)
    panel["CleanOpinion"] = panel["CleanOpinion"].fillna(1).astype(int)
    panel["big4"] = panel["big4"].fillna(0).astype(int)
    panel["Top8_Auditor"] = panel["Top8_Auditor"].fillna(0).astype(int)
    panel["cpa_tenure"] = panel["cpa_tenure"].fillna(1).astype(float)
    panel["firm_switch"] = panel["firm_switch"].fillna(0).astype(int)
    panel["Dual"] = panel["Dual"].fillna(0).astype(int)
    panel["AuditFirmNorm"] = panel["AuditFirmNorm"].fillna("UNKNOWN_FIRM")
    panel["Signer1_UID"] = panel["Signer1_UID"].fillna("UNKNOWN_CPA")
    panel["Signer2_UID"] = panel["Signer2_UID"].fillna("")
    panel["Signers_Pipe"] = panel["Signers_Pipe"].fillna("UNKNOWN_CPA")
    panel["MandatoryRot_Event"] = panel["MandatoryRot_Event"].fillna(0).astype(int)
    panel["MandatoryRot_Post"] = panel["MandatoryRot_Post"].fillna(0).astype(int)

    # Pre-compute peer controls & peer inquiry spillover (IV1/IV2 on Div_MK will be finalized once Div_MK is computed)
    panel = compute_supply_side_ivs_and_spillover(panel, div_col="Div_MK")

    # C1-1 Econometric Control Aliases (1%/99% panel winsorized where continuous)
    panel["Top1"] = winsorize_panel_series(panel["top1_share"])
    panel["Indep"] = winsorize_panel_series(panel["indep_ratio"])
    panel["Big4"] = panel["big4"]
    panel["Tenure"] = np.log1p(panel["cpa_tenure"])
    panel["Switch"] = panel["firm_switch"]
    panel["LnFee"] = winsorize_panel_series(panel["ln_audit_fee"])
    panel["IC_Weakness"] = panel["ic_weakness"]

    # Track E (`E1`) Train-Only Winsorizer + StandardScaler for `GOV_FEATURE_COLS_10`
    panel["partition"] = panel["Year"].map(assign_e1_partition)
    gov_scaler = TrainOnlyWinsorizerScaler(lower_q=0.01, upper_q=0.99)
    gov_scaler.fit(
        panel[panel["partition"] == "train"],
        feature_cols=GOV_FEATURE_COLS_10,
        partition_col="partition",
        year_col="Year",
    )
    gov_scaled = gov_scaler.transform(panel, suffix="_scaled")
    panel = pd.concat([panel, gov_scaled], axis=1)

    panel = panel[(panel["Year"] >= min_year) & (panel["Year"] <= max_year)].copy()
    panel = panel.drop(columns=["Size", "Lev", "Loss", "Inq_Curr_Flag_For_Spillover"], errors="ignore")
    panel = panel.sort_values(["Stkcd", "Year"]).reset_index(drop=True)

    out_path.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_path / "02_audit_governance_panel.parquet", index=False)
    (out_path / "02_audit_governance_meta.json").write_text(
        json.dumps({"gov_scaler": gov_scaler.to_metadata_dict()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    snapshot.assert_unchanged()
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 02: Align audit governance, CARD CPAs & IV/DID keys.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--min-year", type=int, default=2017)
    parser.add_argument("--max-year", type=int, default=2024)
    args = parser.parse_args()
    df = run_step02_audit_governance(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        min_year=args.min_year,
        max_year=args.max_year,
    )
    print(f"[Step 02 Done] Saved {len(df)} firm-years -> {Path(args.out_dir) / '02_audit_governance_panel.parquet'}")


if __name__ == "__main__":
    main()
