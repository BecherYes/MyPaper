"""Step 01: Prepare clean C1-1 empirical analysis panel from frozen read-only data base.

Read-only inputs (NEVER modified):
- data/embeddings/panel_c1_div_mk.parquet
- data/embeddings/raw_mda_embs.npy
- data/embeddings/raw_kam_embs.npy
- data/processed/04_mda_segments.parquet
- data/processed/04_kam_items.parquet
- data/processed/02_audit_governance_panel.parquet
- data/raw/csmar/regulatory/CMS_InquiriesSE_2014_2026.xlsx
- data/raw/csmar/regulatory/CMS_CSRCAdminPunish_2014_2026.xlsx

Outputs (strictly under results/tables_cn/):
- results/tables_cn/c1_analysis_panel.parquet
- results/tables_cn/c1_analysis_panel.dta  (Stata 15+ UTF-8, version=118)
- results/tables_cn/00_data_audit_summary.json

Methodological & data-audit resolutions implemented cleanly here:
1. Resolves Issue 1 (v1.0 `Rho_Self_Mean` norm-collapse & level-vs-change confounding):
   Computes deterministic v2.0 `Div_MK` directly from frozen `BGE-M3` raw embeddings using
   joint training-mean centering (2018-2021, zero look-ahead) and Leave-One-Out two-stage
   Empirical Bayes cross-firm peer-boilerplate orthogonal decoupling (stripping audit-firm &
   industry-topic boilerplate templates WITHOUT stripping the firm's own persistent risk history),
   measured bidirectionally (50% MD&A->KAM coverage gap + 50% KAM->MD&A grounding gap).
   Preserves `Div_MK_Fwd`, `Div_MK_Bwd`, `Div_MK_LagPeer` (strictly t-1 peer anchor),
   `Div_MK_Direct` (undecoupled ablation), and frozen `Div_MK_v1` for full transparency.
2. Resolves Issue 2 (Intact-UID IVs & Predetermined Dual-Lag IVs):
   Reconstructs `IV1_CPAPeerDiv` and `IV2_ProvFirmPeerDiv` strictly from intact
   `(Signer1_UID, Signer2_UID)` under 2-digit `CSRC_Ind` exclusion (plus `_Major` sensitivity),
   and builds strictly consecutive-year lagged IVs (`Div_MK_Lag1`, `Div_MK_Lag2`).
3. Resolves Issue 4 (2024 inquiry right-censoring & mechanism variables):
   Supplements CNRDS `CRID` annual report inquiries with official CSMAR `CMS_InquiriesSE`
   (recovering 2024 annual report inquiries from 0.02% to ~6.0%), rebuilds `Spillover_PeerInq_Lag1`
   on the unioned inquiry series, extracts exogenous `AuditFirm_Sanction` (strictly excluding focal
   firm) from CSMAR `CMS_CSRCAdminPunish`, and constructs `AbFee`, `Ln_CPA_Busy`,
   `ClientImp_Office`, and `ClientImp_CPA`.
"""
from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyhdfe

EMB_PANEL = Path("data/embeddings/panel_c1_div_mk.parquet")
RAW_MDA_EMB = Path("data/embeddings/raw_mda_embs.npy")
RAW_KAM_EMB = Path("data/embeddings/raw_kam_embs.npy")
MDA_SEG_PATH = Path("data/processed/04_mda_segments.parquet")
KAM_ITEM_PATH = Path("data/processed/04_kam_items.parquet")
GOV_PANEL = Path("data/processed/02_audit_governance_panel.parquet")
CMS_INQ_XLSX = Path("data/raw/csmar/regulatory/CMS_InquiriesSE_2014_2026.xlsx")
CMS_PUNISH_XLSX = Path("data/raw/csmar/regulatory/CMS_CSRCAdminPunish_2014_2026.xlsx")
SOE_PANEL = Path("data/processed/resset_soe_panel_2017_2024.parquet")
OUT_DIR = Path("results/tables_cn")


def winsorize_series(s: pd.Series, low: float = 0.01, high: float = 0.99) -> pd.Series:
    valid = s.dropna()
    if len(valid) < 20:
        return s.copy()
    ql = float(valid.quantile(low))
    qh = float(valid.quantile(high))
    return s.clip(lower=ql, upper=qh)


def _norm_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def _read_xlsx_columns(path: Path, col_letters: Set[str], skip_rows: int = 3) -> List[Dict[str, str]]:
    """Dependency-free stdlib reader for CSMAR .xlsx files (supports inlineStr & sharedStrings)."""
    rows_out: List[Dict[str, str]] = []
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        ss: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall("s:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        for idx, r in enumerate(root.findall(".//s:row", ns)):
            if idx < skip_rows:
                continue
            vals: Dict[str, str] = {}
            for c in r.findall("s:c", ns):
                ref = re.sub(r"[0-9]", "", c.attrib["r"])
                if ref not in col_letters:
                    continue
                t = c.attrib.get("t")
                if t == "inlineStr":
                    vals[ref] = "".join(el.text or "" for el in c.findall(".//s:t", ns))
                else:
                    v = c.find("s:v", ns)
                    if v is not None and v.text is not None:
                        vals[ref] = ss[int(v.text)] if (t == "s" and ss) else v.text
            if vals:
                rows_out.append(vals)
    return rows_out


def compute_v2_peer_decoupled_div_mk() -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compute deterministic v2.0 Peer-Boilerplate-Decoupled Div_MK directly from frozen BGE-M3 embeddings."""
    t0 = time.time()
    mda_df = pd.read_parquet(
        MDA_SEG_PATH,
        columns=["Stkcd", "Year", "is_risk_segment", "risk_weight"],
    )
    kam_df = pd.read_parquet(
        KAM_ITEM_PATH,
        columns=["Stkcd", "Year", "AuditFirmNorm", "CSRC_Ind", "topic_id"],
    )

    risk_idx = np.where((mda_df["is_risk_segment"] == 1).to_numpy())[0]
    mda_risk_df = mda_df.iloc[risk_idx].reset_index(drop=True)

    mda_mmap = np.load(RAW_MDA_EMB, mmap_mode="r")
    kam_mmap = np.load(RAW_KAM_EMB, mmap_mode="r")
    if len(mda_df) != mda_mmap.shape[0] or len(kam_df) != kam_mmap.shape[0]:
        raise ValueError(
            f"Embedding alignment mismatch: mda_df={len(mda_df)} vs {mda_mmap.shape[0]}, "
            f"kam_df={len(kam_df)} vs {kam_mmap.shape[0]}"
        )

    mda_raw = np.array(mda_mmap[risk_idx], dtype=np.float32)
    kam_raw = np.array(kam_mmap[:], dtype=np.float32)

    # Zero-look-ahead joint mean-centering estimated strictly on training window (2018-2021)
    tr_m = mda_risk_df["Year"].between(2018, 2021).to_numpy()
    tr_k = kam_df["Year"].between(2018, 2021).to_numpy()
    if not tr_m.any():
        tr_m = np.ones(len(mda_risk_df), dtype=bool)
    if not tr_k.any():
        tr_k = np.ones(len(kam_df), dtype=bool)
    mu_joint = 0.5 * (
        mda_raw[tr_m].mean(axis=0, keepdims=True)
        + kam_raw[tr_k].mean(axis=0, keepdims=True)
    )
    mda_c = _norm_rows(mda_raw - mu_joint)
    kam_c = _norm_rows(kam_raw - mu_joint)

    # Hierarchical two-stage Empirical Bayes peer-boilerplate anchor (m1=m2=5, eta=0.6)
    # Strictly Leave-One-Firm-Out (excluding ALL KAMs of focal firm s in same topic_id):
    #   (a) Contemporary LOO cross-firm EB anchor in Year t
    #   (b) Strictly lagged t-1 cross-firm EB anchor (2018-2024, also excluding focal firm's t-1 KAM)
    n_kam, dim = kam_c.shape
    yrs = kam_df["Year"].astype(int).to_numpy()
    stks = kam_df["Stkcd"].astype(str).to_numpy()
    firms = kam_df["AuditFirmNorm"].fillna("UNKNOWN_FIRM").astype(str).to_numpy()
    inds = kam_df["CSRC_Ind"].fillna("UNK").astype(str).to_numpy()
    tops = kam_df["topic_id"].astype(int).to_numpy()
    df_k = pd.DataFrame({"y": yrs, "s": stks, "f": firms, "c": inds, "t": tops})

    def _grp_sums(cols: List[str]) -> Tuple[Dict[Tuple, np.ndarray], Dict[Tuple, int]]:
        g = df_k.groupby(cols, sort=False).indices
        sums = {k: kam_c[idxs].sum(axis=0) for k, idxs in g.items()}
        cnts = {k: len(idxs) for k, idxs in g.items()}
        return sums, cnts

    s_yt, n_yt = _grp_sums(["y", "t"])
    s_yft, n_yft = _grp_sums(["y", "f", "t"])
    s_yct, n_yct = _grp_sums(["y", "c", "t"])
    s_yfct, n_yfct = _grp_sums(["y", "f", "c", "t"])
    # Firm-year-topic sums for exact Leave-One-Firm-Out exclusion (handles firms with >1 KAM in same topic)
    s_yst, n_yst = _grp_sums(["y", "s", "t"])
    s_ysft, n_ysft = _grp_sums(["y", "s", "f", "t"])
    s_ysct, n_ysct = _grp_sums(["y", "s", "c", "t"])
    s_ysfct, n_ysfct = _grp_sums(["y", "s", "f", "c", "t"])

    anc_loo = np.zeros_like(kam_c)
    anc_lag = np.zeros_like(kam_c)
    m1, m2, eta = 5.0, 5.0, 0.6
    zvec = np.zeros(dim, dtype=np.float32)

    for i in range(n_kam):
        y, s, f, c, t = int(yrs[i]), stks[i], firms[i], inds[i], int(tops[i])
        # (a) Contemporary Leave-One-Firm-Out EB peer anchor
        vs_t, ns_t = s_yst[(y, s, t)], n_yst[(y, s, t)]
        vs_ft, ns_ft = s_ysft[(y, s, f, t)], n_ysft[(y, s, f, t)]
        vs_ct, ns_ct = s_ysct[(y, s, c, t)], n_ysct[(y, s, c, t)]
        vs_fct, ns_fct = s_ysfct[(y, s, f, c, t)], n_ysfct[(y, s, f, c, t)]

        nt = n_yt[(y, t)] - ns_t
        mt = (s_yt[(y, t)] - vs_t) / nt if nt > 0 else zvec
        nft = n_yft[(y, f, t)] - ns_ft
        mu_ft = (s_yft[(y, f, t)] - vs_ft + m1 * mt) / (nft + m1)
        nct = n_yct[(y, c, t)] - ns_ct
        mct = (s_yct[(y, c, t)] - vs_ct + m1 * mt) / (nct + m1)
        nfct = n_yfct[(y, f, c, t)] - ns_fct
        anc_loo[i] = (
            s_yfct[(y, f, c, t)] - vs_fct + m2 * (eta * mu_ft + (1.0 - eta) * mct)
        ) / (nfct + m2)

        # (b) Strictly lagged t-1 Leave-Focal-Firm-Out EB peer anchor (zero simultaneity & zero self-leakage)
        yp = y - 1
        if (yp, t) in n_yt:
            vsp_t, nsp_t = s_yst.get((yp, s, t), zvec), n_yst.get((yp, s, t), 0)
            vsp_ft, nsp_ft = s_ysft.get((yp, s, f, t), zvec), n_ysft.get((yp, s, f, t), 0)
            vsp_ct, nsp_ct = s_ysct.get((yp, s, c, t), zvec), n_ysct.get((yp, s, c, t), 0)
            vsp_fct, nsp_fct = s_ysfct.get((yp, s, f, c, t), zvec), n_ysfct.get((yp, s, f, c, t), 0)

            nt_p = n_yt[(yp, t)] - nsp_t
            mt_p = (s_yt[(yp, t)] - vsp_t) / nt_p if nt_p > 0 else zvec
            nft_p = max(0, n_yft.get((yp, f, t), 0) - nsp_ft)
            sft_p = s_yft.get((yp, f, t), zvec) - vsp_ft
            mu_ft_p = (sft_p + m1 * mt_p) / (nft_p + m1)
            nct_p = max(0, n_yct.get((yp, c, t), 0) - nsp_ct)
            sct_p = s_yct.get((yp, c, t), zvec) - vsp_ct
            mct_p = (sct_p + m1 * mt_p) / (nct_p + m1)
            nfct_p = max(0, n_yfct.get((yp, f, c, t), 0) - nsp_fct)
            sfct_p = s_yfct.get((yp, f, c, t), zvec) - vsp_fct
            anc_lag[i] = (
                sfct_p + m2 * (eta * mu_ft_p + (1.0 - eta) * mct_p)
            ) / (nfct_p + m2)

    anc_loo = _norm_rows(anc_loo)
    anc_lag = _norm_rows(anc_lag)

    # Non-negative cone orthogonal projection (pure cross-firm boilerplate stripping)
    c_loo = np.maximum(0.0, np.sum(kam_c * anc_loo, axis=1))
    k_spec_loo = kam_c - c_loo[:, None] * anc_loo
    rho_peer_only = c_loo ** 2

    c_lag = np.maximum(0.0, np.sum(kam_c * anc_lag, axis=1))
    k_spec_lag = kam_c - c_lag[:, None] * anc_lag

    # Aggregate to firm-year level
    mda_grp = mda_risk_df.groupby(["Stkcd", "Year"], sort=False).indices
    kam_grp = kam_df.groupby(["Stkcd", "Year"], sort=False).indices
    rw_arr = mda_risk_df["risk_weight"].to_numpy(dtype=np.float32)
    common_keys = sorted(set(mda_grp.keys()) & set(kam_grp.keys()))

    rows = []
    for key in common_keys:
        mi = mda_grp[key]
        ki = kam_grp[key]
        w = rw_arr[mi]
        ws = float(w.sum())
        w = w / ws if ws > 1e-8 else np.full(len(mi), 1.0 / len(mi), dtype=np.float32)

        # Peer-deboiled bidirectional divergence
        sim_mat = np.maximum(0.0, mda_c[mi] @ k_spec_loo[ki].T)
        r_fwd = float(np.dot(w, 1.0 - sim_mat.max(axis=1)))
        r_bwd = float(1.0 - sim_mat.max(axis=0).mean())
        r_sym = 0.5 * (r_fwd + r_bwd)

        # Direct undecoupled bidirectional divergence (ablation benchmark)
        sim_dir = np.maximum(0.0, mda_c[mi] @ kam_c[ki].T)
        r_dir_fwd = float(np.dot(w, 1.0 - sim_dir.max(axis=1)))
        r_dir_bwd = float(1.0 - sim_dir.max(axis=0).mean())
        r_dir_sym = 0.5 * (r_dir_fwd + r_dir_bwd)

        # Strictly lagged t-1 peer anchor (2018-2024)
        if int(key[1]) >= 2018:
            sim_lag = np.maximum(0.0, mda_c[mi] @ k_spec_lag[ki].T)
            r_lag_fwd = float(np.dot(w, 1.0 - sim_lag.max(axis=1)))
            r_lag_bwd = float(1.0 - sim_lag.max(axis=0).mean())
            r_lag_sym = 0.5 * (r_lag_fwd + r_lag_bwd)
        else:
            r_lag_sym = np.nan

        rows.append((
            str(key[0]),
            int(key[1]),
            r_sym,
            r_fwd,
            r_bwd,
            r_lag_sym,
            r_dir_sym,
            float(np.mean(rho_peer_only[ki])),
            float(1.0 - np.mean(rho_peer_only[ki])),
        ))

    div_df = pd.DataFrame(
        rows,
        columns=[
            "Stkcd", "Year",
            "RawDiv_v2", "RawDiv_Fwd", "RawDiv_Bwd", "RawDiv_LagPeer_v2", "RawDiv_Direct",
            "Rho_Peer_Only", "Spec_Energy_PeerOnly",
        ],
    )
    diag = {
        "n_risk_mda_segs": int(len(mda_risk_df)),
        "n_kam_items": int(n_kam),
        "n_firm_years_computed": int(len(div_df)),
        "compute_seconds": round(time.time() - t0, 2),
    }
    return div_df, diag


def load_csmar_annual_inquiries() -> pd.DataFrame:
    """Extract official CSMAR annual report inquiries (2014-2026) to eliminate CRID 2024 right-censoring."""
    raw_rows = _read_xlsx_columns(CMS_INQ_XLSX, {"B", "D", "E", "G", "M"}, skip_rows=3)
    cms = pd.DataFrame(raw_rows).rename(
        columns={"B": "Stkcd", "D": "Title", "E": "Date", "G": "Type", "M": "QNum"}
    )
    if cms.empty or "Stkcd" not in cms.columns:
        return pd.DataFrame(columns=["Stkcd", "Year", "cms_inq_flag", "cms_inq_qcount", "cms_inq_date"])
    cms = cms[cms["Stkcd"].notna() & (cms["Stkcd"].astype(str).str.strip() != "")].copy()
    cms["Stkcd"] = cms["Stkcd"].astype(str).str.strip().str.zfill(6)
    cms["Type"] = cms.get("Type", pd.Series("", index=cms.index)).fillna("").astype(str).str.strip()
    cms["Title"] = cms.get("Title", pd.Series("", index=cms.index)).fillna("").astype(str)
    cms["Date"] = cms.get("Date", pd.Series("", index=cms.index)).fillna("").astype(str).str.strip().str[:10]
    cms["QNum"] = pd.to_numeric(cms.get("QNum", pd.Series(0.0, index=cms.index)), errors="coerce").fillna(0.0)

    # Strictly select annual report inquiries (InquiryType == 1) and explicitly reject
    # semi-annual/quarterly inquiries ("半年报"/"半年度报告" contain substrings "年报"/"年度报告"!)
    # and Type 2 (半年报), Type 9 (三季报), Type 10 (融资并购类, which starts with "1"!).
    is_semi_or_qtr = cms["Title"].str.contains("半年报|半年度|中报|季报|季度报告", na=False)
    is_type_annual = cms["Type"].isin({"1", "1.0", "年报问询函"})
    is_type_non_annual = cms["Type"].isin({"2", "2.0", "9", "9.0", "10", "10.0"})
    is_title_annual = cms["Title"].str.contains("年报|年度报告", na=False) & (~is_semi_or_qtr)
    is_annual = (is_type_annual | is_title_annual) & (~is_semi_or_qtr) & (~is_type_non_annual)
    cms_ann = cms.loc[is_annual].copy()

    def _infer_rpt_year(row: pd.Series) -> float:
        m = re.search(r"(201[4-9]|202[0-5])(?:年(?:度)?)?(?:年报|年度报告|报告)", row["Title"])
        if m:
            return float(m.group(1))
        dt = row["Date"]
        if len(dt) >= 4 and dt[:4].isdigit():
            return float(int(dt[:4]) - 1)
        return np.nan

    cms_ann["Year"] = cms_ann.apply(_infer_rpt_year, axis=1)
    cms_ann = cms_ann.dropna(subset=["Year"]).copy()
    cms_ann["Year"] = cms_ann["Year"].astype(int)
    cms_ann = cms_ann[cms_ann["Year"].between(2016, 2024)].copy()

    def _min_valid_date(s: pd.Series) -> str:
        valid = [str(x).strip() for x in s if str(x).strip() not in {"", "nan", "None", "NaT"}]
        return min(valid) if valid else ""

    agg = (
        cms_ann.groupby(["Stkcd", "Year"], as_index=False)
        .agg(
            cms_inq_flag=("Title", lambda s: 1),
            cms_inq_qcount=("QNum", "sum"),
            cms_inq_date=("Date", _min_valid_date),
        )
    )
    return agg


def build_auditfirm_sanctions(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, int]:
    """Extract CSRC administrative sanctions against accounting firms (strictly excluding focal client)."""
    unique_firms = sorted(
        [str(f) for f in df["AuditFirmNorm"].dropna().unique() if str(f) not in {"", "UNKNOWN_FIRM", "nan"}],
        key=len,
        reverse=True,
    )
    raw_rows = _read_xlsx_columns(CMS_PUNISH_XLSX, {"D", "F", "G", "R"}, skip_rows=3)
    sanction_pairs: Set[Tuple[str, int, str]] = set()
    for vals in raw_rows:
        party = f"{vals.get('R', '')} {vals.get('D', '')}"
        if "会计师事务所" not in party:
            continue
        dt = str(vals.get("G", ""))
        if len(dt) < 4 or not dt[:4].isdigit():
            continue
        sy = int(dt[:4])
        stk = str(vals.get("F", "")).strip().zfill(6) if vals.get("F") else ""
        for uf in unique_firms:
            if len(uf) >= 2 and uf in party:
                sanction_pairs.add((uf, sy, stk))
                break

    sanc_by_fy: Dict[Tuple[str, int], Set[str]] = {}
    for uf, sy, stk in sanction_pairs:
        sanc_by_fy.setdefault((uf, sy), set()).add(stk)

    n = len(df)
    sanc_flag = np.zeros(n, dtype=int)
    sanc_cnt = np.zeros(n, dtype=float)
    firms_arr = df["AuditFirmNorm"].fillna("UNKNOWN_FIRM").astype(str).to_numpy()
    yrs_arr = df["Year"].astype(int).to_numpy()
    stk_arr = df["Stkcd"].astype(str).to_numpy()

    # Annual report for fiscal year t is audited in early t+1 (Jan-Apr t+1),
    # so CSRC penalties announced during calendar year t on OTHER clients strictly precede audit sign-off.
    for i in range(n):
        others = sanc_by_fy.get((firms_arr[i], int(yrs_arr[i])), set()) - {stk_arr[i]}
        if others:
            sanc_flag[i] = 1
            sanc_cnt[i] = float(np.log1p(len(others)))
    return sanc_flag, sanc_cnt, len(sanction_pairs)


def reconstruct_clean_ivs_spillover_and_cpa_metrics(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Recompute supply-side Dual IVs, CPA busyness, office/CPA client importance, and inquiry spillover."""
    out = df.copy().reset_index(drop=True)

    s1_arr = out["Signer1_UID"].fillna("").astype(str).str.strip().to_numpy()
    s2_arr = out["Signer2_UID"].fillna("").astype(str).str.strip().to_numpy()
    invalid_tokens = {"", "nan", "None", "UNKNOWN_CPA"}

    signer_sets: List[Set[str]] = []
    for a, b in zip(s1_arr, s2_arr):
        st: Set[str] = set()
        if a not in invalid_tokens:
            st.add(a)
        if b not in invalid_tokens:
            st.add(b)
        signer_sets.append(st)

    yr_arr = out["Year"].astype(int).to_numpy()
    stk_arr = out["Stkcd"].astype(str).to_numpy()
    maj_arr = out["CSRC_Major"].fillna("UNK").astype(str).to_numpy()
    ind_arr = out["CSRC_Ind"].fillna("UNK").astype(str).to_numpy()
    firm_arr = out["AuditFirmNorm"].fillna("UNKNOWN_FIRM").astype(str).to_numpy()
    prov_arr = out["Province"].fillna("UNK").astype(str).to_numpy()

    div_vals = pd.to_numeric(out["Div_MK"], errors="coerce").to_numpy(dtype=float)
    size_vals = pd.to_numeric(out["Size"], errors="coerce").to_numpy(dtype=float)
    lev_vals = pd.to_numeric(out["Lev"], errors="coerce").to_numpy(dtype=float)
    loss_vals = pd.to_numeric(out["Loss"], errors="coerce").to_numpy(dtype=float)
    fee_vals = pd.to_numeric(out["AuditFee_num"], errors="coerce").to_numpy(dtype=float)

    # Supplemented inquiry indicator for spillover:
    # For a peer firm-year j in fiscal year (y - 1), its annual report inquiry must be
    # announced <= (y + 1)-04-30 = (yr_arr[j] + 2)-04-30 (strictly prior to focal year y sign-off).
    inq_flag = pd.to_numeric(out["Inq_Curr_Flag"], errors="coerce").fillna(0).astype(int).to_numpy()
    inq_dt = (
        out["Inq_Curr_AnnounceDate"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace({"nan": "", "None": "", "NaT": ""})
        .to_numpy()
    )
    inq_valid_spill = np.zeros(len(out), dtype=int)
    for i in range(len(out)):
        if inq_flag[i] == 1:
            cutoff_str = f"{yr_arr[i] + 2}-04-30"
            if inq_dt[i] == "" or inq_dt[i] <= cutoff_str:
                inq_valid_spill[i] = 1

    cpa_to_rows: Dict[Tuple[int, str], List[int]] = {}
    pf_to_rows: Dict[Tuple[int, str, str], List[int]] = {}

    for idx in range(len(out)):
        y = int(yr_arr[idx])
        for u in signer_sets[idx]:
            cpa_to_rows.setdefault((y, u), []).append(idx)
        if firm_arr[idx] != "UNKNOWN_FIRM" and prov_arr[idx] not in {"", "UNK", "nan"}:
            pf_to_rows.setdefault((y, firm_arr[idx], prov_arr[idx]), []).append(idx)

    n = len(out)
    iv1_ind = np.full(n, np.nan, dtype=float)
    iv1_major = np.full(n, np.nan, dtype=float)
    iv2_pf_ind = np.full(n, np.nan, dtype=float)
    iv2_pf_major = np.full(n, np.nan, dtype=float)
    peer_size = np.full(n, np.nan, dtype=float)
    peer_lev = np.full(n, np.nan, dtype=float)
    peer_loss = np.full(n, np.nan, dtype=float)
    cpa_busy_mean = np.full(n, np.nan, dtype=float)
    cpa_busy_max = np.full(n, np.nan, dtype=float)
    ci_office = np.full(n, np.nan, dtype=float)
    ci_cpa = np.full(n, np.nan, dtype=float)

    spill_lag1_ind = np.full(n, np.nan, dtype=float)
    spill_lag1_ind_zf = np.zeros(n, dtype=float)
    spill_lag1_major = np.full(n, np.nan, dtype=float)
    spill_lag1_major_zf = np.zeros(n, dtype=float)

    for idx in range(n):
        y = int(yr_arr[idx])
        stk_i = stk_arr[idx]
        maj_i = maj_arr[idx]
        ind_i = ind_arr[idx]
        sig_i = signer_sets[idx]

        # CPA Busyness & Individual-CPA Client Importance
        if sig_i:
            cnts = []
            fee_ratios = []
            for u in sig_i:
                rows_u = cpa_to_rows.get((y, u), [])
                cnts.append(len({stk_arr[j] for j in rows_u}))
                if np.isfinite(fee_vals[idx]) and fee_vals[idx] > 0:
                    tot_u = float(np.nansum(fee_vals[rows_u]))
                    if tot_u > 0:
                        fee_ratios.append(fee_vals[idx] / tot_u)
            if cnts:
                cpa_busy_mean[idx] = float(np.mean(cnts))
                cpa_busy_max[idx] = float(np.max(cnts))
            if fee_ratios:
                ci_cpa[idx] = float(np.mean(fee_ratios))

        # Office-level (AuditFirm x Province) Client Importance
        pf_cands = pf_to_rows.get((y, firm_arr[idx], prov_arr[idx]), [])
        if np.isfinite(fee_vals[idx]) and fee_vals[idx] > 0 and len(pf_cands) >= 2:
            tot_pf = float(np.nansum(fee_vals[pf_cands]))
            if tot_pf > 0:
                ci_office[idx] = fee_vals[idx] / tot_pf

        # IV1: Same signing CPA, same year t, different CSRC_Ind (primary 2-digit) & CSRC_Major (sensitivity)
        cpa_peers_ind: Set[int] = set()
        cpa_peers_maj: Set[int] = set()
        for u in sig_i:
            for j in cpa_to_rows.get((y, u), []):
                if stk_arr[j] != stk_i:
                    if ind_arr[j] != ind_i:
                        cpa_peers_ind.add(j)
                    if maj_arr[j] != maj_i:
                        cpa_peers_maj.add(j)

        if cpa_peers_ind:
            p_idx = sorted(cpa_peers_ind)
            vd = div_vals[p_idx]
            vd = vd[np.isfinite(vd)]
            if len(vd) > 0:
                iv1_ind[idx] = float(np.mean(vd))
            for src, dst in ((size_vals, peer_size), (lev_vals, peer_lev), (loss_vals, peer_loss)):
                vv = src[p_idx]
                vv = vv[np.isfinite(vv)]
                if len(vv) > 0:
                    dst[idx] = float(np.mean(vv))

        if cpa_peers_maj:
            p_idx2 = sorted(cpa_peers_maj)
            vd2 = div_vals[p_idx2]
            vd2 = vd2[np.isfinite(vd2)]
            if len(vd2) > 0:
                iv1_major[idx] = float(np.mean(vd2))

        # IV2: Same (AuditFirmNorm, Province), same year t, different CSRC_Ind / CSRC_Major, disjoint CPAs
        pf_peers_ind = [
            j for j in pf_cands
            if stk_arr[j] != stk_i
            and ind_arr[j] != ind_i
            and (not sig_i or signer_sets[j].isdisjoint(sig_i))
        ]
        if pf_peers_ind:
            vd = div_vals[pf_peers_ind]
            vd = vd[np.isfinite(vd)]
            if len(vd) > 0:
                iv2_pf_ind[idx] = float(np.mean(vd))

        pf_peers_maj = [
            j for j in pf_cands
            if stk_arr[j] != stk_i
            and maj_arr[j] != maj_i
            and (not sig_i or signer_sets[j].isdisjoint(sig_i))
        ]
        if pf_peers_maj:
            vd = div_vals[pf_peers_maj]
            vd = vd[np.isfinite(vd)]
            if len(vd) > 0:
                iv2_pf_major[idx] = float(np.mean(vd))

        # Spillover: Same signing CPA, year t-1, non-same-ind / non-same-major client received inquiry
        lag_peers_ind: Set[int] = set()
        lag_peers_maj: Set[int] = set()
        for u in sig_i:
            for j in cpa_to_rows.get((y - 1, u), []):
                if stk_arr[j] != stk_i:
                    if ind_arr[j] != ind_i:
                        lag_peers_ind.add(j)
                    if maj_arr[j] != maj_i:
                        lag_peers_maj.add(j)

        if lag_peers_ind:
            val_i = float(np.max(inq_valid_spill[sorted(lag_peers_ind)]) > 0)
            spill_lag1_ind[idx] = val_i
            spill_lag1_ind_zf[idx] = val_i
        if lag_peers_maj:
            val_m = float(np.max(inq_valid_spill[sorted(lag_peers_maj)]) > 0)
            spill_lag1_major[idx] = val_m
            spill_lag1_major_zf[idx] = val_m

    out["IV1_CPAPeerDiv_orig"] = out["IV1_CPAPeerDiv"]
    out["IV2_ProvFirmPeerDiv_orig"] = out["IV2_ProvFirmPeerDiv"]
    out["Spillover_PeerInq_Lag1_orig"] = out["Spillover_PeerInq_Lag1"]

    # Primary supply-side IVs use 2-digit CSRC_Ind exclusion (clean non-same-industry peers),
    # with strict 1-letter CSRC_Major exclusion preserved as `_Major` sensitivity.
    out["IV1_CPAPeerDiv"] = iv1_ind
    out["IV1_CPAPeerDiv_Major"] = iv1_major
    out["IV2_ProvFirmPeerDiv"] = iv2_pf_ind
    out["IV2_ProvFirmPeerDiv_Major"] = iv2_pf_major
    out["Peer_Size"] = peer_size
    out["Peer_Lev"] = peer_lev
    out["Peer_Loss"] = peer_loss
    out["CPA_Busy_Mean"] = cpa_busy_mean
    out["CPA_Busy_Max"] = cpa_busy_max
    out["Ln_CPA_Busy"] = np.log1p(cpa_busy_mean)
    out["ClientImp_Office"] = ci_office
    out["ClientImp_CPA"] = ci_cpa
    out["Spillover_PeerInq_Lag1"] = spill_lag1_ind_zf
    out["Spillover_PeerInq_Lag1_Matched"] = spill_lag1_ind
    out["Spillover_PeerInq_Major"] = spill_lag1_major_zf
    out["Spillover_PeerInq_Major_M"] = spill_lag1_major

    diag = {
        "iv1_ind_nonnull": int(np.isfinite(iv1_ind).sum()),
        "iv1_major_nonnull": int(np.isfinite(iv1_major).sum()),
        "iv2_pf_ind_nonnull": int(np.isfinite(iv2_pf_ind).sum()),
        "iv2_pf_major_nonnull": int(np.isfinite(iv2_pf_major).sum()),
        "spill_ind_matched": int(np.isfinite(spill_lag1_ind).sum()),
        "spill_ind_pos": int((spill_lag1_ind_zf == 1.0).sum()),
        "spill_major_matched": int(np.isfinite(spill_lag1_major).sum()),
        "spill_major_pos": int((spill_lag1_major_zf == 1.0).sum()),
        "cpa_busy_nonnull": int(np.isfinite(cpa_busy_mean).sum()),
    }
    return out, diag


def compute_abnormal_audit_fee(df: pd.DataFrame) -> pd.Series:
    """Compute Abnormal Audit Fee (AbFee) as residual of LnFee on standard fee determinants + Ind×Year FE."""
    fee_cols = ["LnFee", "Size", "Lev", "ROA", "Loss", "InvRec", "Big4", "Switch", "IndYear_ID"]
    mask = (df["Sample_AllOp"] == 1) & df[fee_cols].notna().all(axis=1)
    sub = df.loc[mask, fee_cols]
    ids = pd.Categorical(sub["IndYear_ID"]).codes.reshape(-1, 1).astype(np.int64)
    alg = pyhdfe.create(ids, drop_singletons=False)
    M = alg.residualize(
        sub[["LnFee", "Size", "Lev", "ROA", "Loss", "InvRec", "Big4", "Switch"]].to_numpy(dtype=float)
    )
    beta = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
    resid = M[:, 0] - M[:, 1:] @ beta
    abfee = pd.Series(np.nan, index=df.index, dtype=float)
    abfee.loc[sub.index] = resid
    return abfee


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(EMB_PANEL)
    gov = pd.read_parquet(
        GOV_PANEL,
        columns=[
            "Stkcd", "Year", "Signer1_UID", "Signer2_UID",
            "Inq_Curr_AnnounceDate", "inq_lag1_flag", "inq_lag12_flag",
            "AuditFirmNorm", "Province", "AuditFee_num",
        ],
    )
    gov = gov.rename(columns={"AuditFirmNorm": "AuditFirmNorm_gov", "Province": "Province_gov"})
    merged = df.merge(gov, on=["Stkcd", "Year"], how="left")
    merged["AuditFirmNorm"] = merged["AuditFirmNorm"].fillna(merged["AuditFirmNorm_gov"])
    merged["Province"] = merged["Province"].fillna(merged["Province_gov"])
    merged = merged.drop(columns=["AuditFirmNorm_gov", "Province_gov"])

    # Preserve frozen v1.0 Div_MK columns before upgrading to v2.0 Peer-Boilerplate-Decoupled Div_MK
    merged["Div_MK_v1"] = merged["Div_MK"]
    merged["RawDiv_v1"] = merged["RawDiv"]
    merged["Div_MK_lagpeer_v1"] = merged["Div_MK_lagpeer"]

    # Step 1: Compute deterministic v2.0 Peer-Boilerplate-Decoupled Div_MK from frozen raw BGE-M3 embeddings
    div_v2_df, emb_diag = compute_v2_peer_decoupled_div_mk()
    merged = merged.merge(div_v2_df, on=["Stkcd", "Year"], how="left")

    # Step 2: Supplement Inq_Curr_Flag & Inq_Curr_QCount with official CSMAR CMS_InquiriesSE (fixing 2024 right-censoring!)
    cms_inq = load_csmar_annual_inquiries()
    merged = merged.merge(cms_inq, on=["Stkcd", "Year"], how="left")
    merged["Inq_Curr_Flag_CRID"] = merged["Inq_Curr_Flag"]
    merged["Inq_Curr_Flag"] = (
        (merged["Inq_Curr_Flag"].fillna(0) == 1) | (merged["cms_inq_flag"].fillna(0) == 1)
    ).astype(int)
    merged["Inq_Curr_QCount"] = np.maximum(
        pd.to_numeric(merged["Inq_Curr_QCount"], errors="coerce").fillna(0.0),
        pd.to_numeric(merged["cms_inq_qcount"], errors="coerce").fillna(0.0),
    )
    orig_dt = (
        merged["Inq_Curr_AnnounceDate"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace({"nan": "", "None": "", "NaT": ""})
    )
    cms_dt = (
        merged["cms_inq_date"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace({"nan": "", "None": "", "NaT": ""})
    )
    merged["Inq_Curr_AnnounceDate"] = np.where(orig_dt != "", orig_dt, cms_dt)
    merged = merged.drop(columns=["cms_inq_flag", "cms_inq_qcount", "cms_inq_date"])

    # Step 2b: Read-only left-join of RESSET SOE ownership panel (strict InfoPubDt <= YYYY-12-31)
    soe_diag: Dict[str, object] = {"loaded": False}
    if SOE_PANEL.exists():
        soe_df = pd.read_parquet(SOE_PANEL)
        keep_soe = [c for c in ["Stkcd", "Year", "SOE", "SOE_Source"] if c in soe_df.columns]
        soe_df = soe_df[keep_soe].copy()
        soe_df["Stkcd"] = soe_df["Stkcd"].astype(str).str.strip().str.zfill(6)
        soe_df["Year"] = pd.to_numeric(soe_df["Year"], errors="coerce").astype("Int64")
        soe_df = soe_df.dropna(subset=["Year"]).drop_duplicates(subset=["Stkcd", "Year"], keep="last")
        soe_df["Year"] = soe_df["Year"].astype(int)
        soe_df["SOE"] = pd.to_numeric(soe_df["SOE"], errors="coerce")
        merged["Stkcd"] = merged["Stkcd"].astype(str).str.strip().str.zfill(6)
        merged = merged.merge(soe_df, on=["Stkcd", "Year"], how="left")
        soe_diag["loaded"] = True
        soe_diag["source_file"] = str(SOE_PANEL)
        soe_diag["full_nonnull"] = int(merged["SOE"].notna().sum())
        soe_diag["full_coverage_pct"] = round(float(merged["SOE"].notna().mean() * 100.0), 2)
        soe_diag["full_soe1_pct"] = round(float(merged["SOE"].mean() * 100.0), 2)
        if "SOE_Source" in merged.columns:
            soe_diag["source_counts"] = {
                str(k): int(v) for k, v in merged["SOE_Source"].fillna("MISSING").value_counts().items()
            }

    # Step 3: Sample flags and IDs
    merged["AuditFail_AllOp"] = (
        (merged["Fail_Restate_AllOp"] == 1) | (merged["Fail_Viol_AllOp"] == 1)
    ).astype(int)
    merged["NonCleanOp"] = (merged["CleanOpinion"] == 0).astype(int)
    merged["IndYear"] = merged["CSRC_Ind"].astype(str) + "_" + merged["Year"].astype(str)
    merged["MajorYear"] = merged["CSRC_Major"].astype(str) + "_" + merged["Year"].astype(str)
    merged["ProvYear"] = merged["Province"].fillna("UNK").astype(str) + "_" + merged["Year"].astype(str)
    merged["Ind_ID"] = pd.Categorical(merged["CSRC_Ind"]).codes
    merged["IndYear_ID"] = pd.Categorical(merged["IndYear"]).codes
    merged["Prov_ID"] = pd.Categorical(merged["Province"].fillna("UNK")).codes
    merged["ProvYear_ID"] = pd.Categorical(merged["ProvYear"]).codes
    merged["AuditFirm_ID"] = pd.Categorical(merged["AuditFirmNorm"].fillna("UNKNOWN_FIRM")).codes

    merged["Sample_AllOp"] = (
        (merged["CSRC_Major"] != "J")
        & (merged["IsST"] == 0)
        & (merged["KAM_Num"] >= 1)
        & (merged["RawDiv_v2"].notna())
    ).astype(int)
    merged["Sample_Clean"] = (
        (merged["Sample_AllOp"] == 1) & (merged["CleanOpinion"] == 1)
    ).astype(int)

    # Step 4: Industry-Year standardization of v2.0 Div_MK variants within valid AllOp sample
    mask_all = merged["Sample_AllOp"] == 1
    std_pairs = [
        ("RawDiv_v2", "Div_MK"),
        ("RawDiv_Fwd", "Div_MK_Fwd"),
        ("RawDiv_Bwd", "Div_MK_Bwd"),
        ("RawDiv_LagPeer_v2", "Div_MK_lagpeer"),
        ("RawDiv_Direct", "Div_MK_Direct"),
    ]
    for raw_c, z_c in std_pairs:
        merged[z_c] = np.nan
        grp = merged.loc[mask_all].groupby(["CSRC_Ind", "Year"])[raw_c]
        sd = grp.transform("std").replace(0.0, np.nan)
        merged.loc[mask_all, z_c] = (merged.loc[mask_all, raw_c] - grp.transform("mean")) / sd

    merged["RawDiv"] = merged["RawDiv_v2"]
    merged["Template_Ratio"] = merged["Rho_Peer_Only"]
    merged["Template_Ratio_v1"] = 1.0 - merged["Spec_Energy_Mean"]

    # Step 5: Strictly consecutive-year lagged Div_MK & lagged AuditFail (for predetermined dual-lag IV & serial-corr defense)
    merged = merged.sort_values(["Stkcd", "Year"]).reset_index(drop=True)
    y_lag1 = merged.groupby("Stkcd")["Year"].shift(1)
    y_lag2 = merged.groupby("Stkcd")["Year"].shift(2)
    merged["Div_MK_Lag1"] = np.where(y_lag1 == merged["Year"] - 1, merged.groupby("Stkcd")["Div_MK"].shift(1), np.nan)
    merged["Div_MK_Lag2"] = np.where(y_lag2 == merged["Year"] - 2, merged.groupby("Stkcd")["Div_MK"].shift(2), np.nan)
    merged["AuditFail_Lag1"] = np.where(y_lag1 == merged["Year"] - 1, merged.groupby("Stkcd")["AuditFail"].shift(1), np.nan)
    merged["Fail_Viol_Lag1"] = np.where(y_lag1 == merged["Year"] - 1, merged.groupby("Stkcd")["Fail_Viol"].shift(1), np.nan)

    # Step 6: Extract CSRC audit-firm administrative sanctions (excluding focal client)
    sanc_flag, sanc_cnt, n_sanc_events = build_auditfirm_sanctions(merged)
    merged["AuditFirm_Sanction"] = sanc_flag
    merged["AuditFirm_Sanction_Cnt"] = sanc_cnt

    # Step 7: Reconstruct intact-UID supply-side IVs, CPA busyness, office/CPA ClientImp, and spillover
    clean_df, iv_diag = reconstruct_clean_ivs_spillover_and_cpa_metrics(merged)

    # Step 8: Compute Abnormal Audit Fee (AbFee)
    clean_df["AbFee"] = compute_abnormal_audit_fee(clean_df)

    # Step 9: Winsorize continuous variables at 1% & 99% within the valid AllOp sample
    # (Do NOT winsorize >99%-zero `Restate_ProfitDown_Mag`!)
    cont_cols = [
        "Div_MK", "RawDiv", "Div_MK_Fwd", "Div_MK_Bwd", "Div_MK_lagpeer", "Div_MK_Direct",
        "Div_MK_v1", "RawDiv_v1", "Div_MK_lagpeer_v1",
        "Div_MK_Lag1", "Div_MK_Lag2",
        "Template_Ratio", "Template_Ratio_v1", "Rho_Peer_Only", "Spec_Energy_PeerOnly",
        "Rho_Self_Mean", "Rho_Peer_Mean", "Spec_Energy_Mean",
        "Abs_DA", "DA_MJones",
        "AbTone_MDA", "Tone_MDA", "TFIDF_Sim", "KAM_Len", "KAM_ProcVerb_Density",
        "Size", "Lev", "ROA", "Growth", "InvRec", "CashRatio", "OCF",
        "Top1", "Indep", "Tenure", "LnFee", "AbFee", "ClientImp", "ClientImp_Office", "ClientImp_CPA",
        "AuditLag", "AbLag", "Ln_CPA_Busy", "CPA_Busy_Mean",
        "InstHold", "AnalystCov",
        "IV1_CPAPeerDiv", "IV1_CPAPeerDiv_Major", "IV2_ProvFirmPeerDiv", "IV2_ProvFirmPeerDiv_Major",
        "Peer_Size", "Peer_Lev", "Peer_Loss",
        "Prov_Enforce_Intensity", "Media_Neg_Count",
    ]
    mask_all = clean_df["Sample_AllOp"] == 1
    for c in cont_cols:
        if c in clean_df.columns:
            clean_df.loc[mask_all, c] = winsorize_series(clean_df.loc[mask_all, c], 0.01, 0.99)

    # Save Parquet & Stata .dta (UTF-8 version=118)
    pq_out = OUT_DIR / "c1_analysis_panel.parquet"
    dta_out = OUT_DIR / "c1_analysis_panel.dta"
    clean_df.to_parquet(pq_out, index=False)

    drop_for_dta = [
        "Signer1_UID", "Signer2_UID", "Inq_Curr_AnnounceDate",
        "IV1_CPAPeerDiv_orig", "IV2_ProvFirmPeerDiv_orig", "Spillover_PeerInq_Lag1_orig",
        "IndYear", "MajorYear", "ProvYear", "SOE_Source",
    ]
    stata_df = clean_df.drop(columns=[c for c in drop_for_dta if c in clean_df.columns]).copy()
    for col in stata_df.columns:
        if str(stata_df[col].dtype) == "Int64":
            stata_df[col] = stata_df[col].astype("float64")
        elif stata_df[col].dtype == object:
            stata_df[col] = stata_df[col].fillna("").astype(str)
    stata_df.to_stata(dta_out, write_index=False, version=118)

    # Audit summary diagnostics
    sub = clean_df[clean_df["Sample_Clean"] == 1]
    corr_tbl = sub[[
        "Div_MK", "Div_MK_Fwd", "Div_MK_Bwd", "Div_MK_Direct", "Div_MK_v1",
        "Rho_Self_Mean", "Rho_Peer_Only",
        "IV1_CPAPeerDiv", "IV2_ProvFirmPeerDiv", "Div_MK_Lag1",
        "AuditFail", "Fail_Restate", "Fail_Viol", "Abs_DA",
        "Inq_Curr_Flag", "AbTone_MDA", "TFIDF_Sim", "KAM_Len", "LnFee", "AbFee", "Ln_CPA_Busy",
    ]].corr()["Div_MK"].round(4).to_dict()

    yr_inq = sub.groupby("Year")[["Inq_Curr_Flag_CRID", "Inq_Curr_Flag"]].mean().round(4).to_dict()
    yr_raw = sub.groupby("Year")[["RawDiv_v1", "RawDiv", "Rho_Self_Mean", "Rho_Peer_Only"]].mean().round(4).to_dict()

    if soe_diag.get("loaded") and "SOE" in sub.columns:
        soe_diag["clean_nonnull"] = int(sub["SOE"].notna().sum())
        soe_diag["clean_coverage_pct"] = round(float(sub["SOE"].notna().mean() * 100.0), 2)
        soe_diag["clean_soe1_pct"] = round(float(sub["SOE"].mean() * 100.0), 2)

    missing_list = [] if soe_diag.get("loaded") else [
        "SOE (ownership panel not found at data/processed/resset_soe_panel_2017_2024.parquet)"
    ]

    summary = {
        "raw_rows": int(len(df)),
        "sample_allop_rows": int(clean_df["Sample_AllOp"].sum()),
        "sample_allop_firms": int(clean_df.loc[clean_df["Sample_AllOp"] == 1, "Stkcd"].nunique()),
        "sample_clean_rows": int(clean_df["Sample_Clean"].sum()),
        "sample_clean_firms": int(clean_df.loc[clean_df["Sample_Clean"] == 1, "Stkcd"].nunique()),
        "v2_embedding_decoupling": emb_diag,
        "csrc_auditfirm_sanction_events_matched": int(n_sanc_events),
        "soe_ownership_alignment": soe_diag,
        "iv_and_spillover_reconstructed": iv_diag,
        "year_inquiry_coverage_before_vs_after": yr_inq,
        "year_rawdiv_v1_vs_v2": yr_raw,
        "clean_sample_corr_with_Div_MK_v2": corr_tbl,
        "missing_from_base_panel": missing_list,
    }
    (OUT_DIR / "00_data_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
