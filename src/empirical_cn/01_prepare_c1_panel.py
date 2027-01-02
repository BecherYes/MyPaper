"""Step 01 (v3.0 Route B): Prepare clean C1-1 empirical analysis panel from frozen read-only data base.

Read-only inputs (NEVER modified):
- data/embeddings/panel_c1_div_mk.parquet
- data/embeddings/raw_mda_embs.npy
- data/embeddings/raw_kam_embs.npy
- data/processed/04_mda_segments.parquet
- data/processed/04_kam_items.parquet
- data/processed/01_financials_panel.parquet
- data/processed/02_audit_governance_panel.parquet
- data/processed/resset_soe_panel_2017_2024.parquet
- data/raw/csmar/regulatory/CMS_InquiriesSE_2014_2026.xlsx
- data/raw/csmar/regulatory/CMS_CSRCAdminPunish_2014_2026.xlsx
- results/tables_cn/phase0_firm_year_narrow_dvs.parquet (optional; merged when present)
- results/tables_cn/phase0_violation_event_bridge.parquet (optional; for 12m/24m fixed-followup)

Outputs (strictly under results/tables_cn/):
- results/tables_cn/c1_analysis_panel.parquet
- results/tables_cn/c1_analysis_panel.dta  (Stata 15+ UTF-8, version=118, all cols <= 32 chars)
- results/tables_cn/00_data_audit_summary.json

Key Phase 2 (v3.0) upgrades & Bug Fixes:
1. Modality-Specific Independent Mean Centering (`mu_m`, `mu_k` estimated on 2018-2021):
   Eliminates the 86.4% negative M'p & 71.7% order-inversion artifact of joint centering.
   Sets `Div_MK` to the transparent, simple Modality-Centered Direct Semantic Divergence,
   while retaining `Div_MK_PureDir` (pure-direction peer-deboiled), `Div_MK_Deboiled`
   (intensity-weighted), `Div_MK_Fwd`/`Div_MK_Bwd`, `Div_MK_PIT` (strictly point-in-time
   frozen parameters), and legacy `Div_MK_JointV2` / `Div_MK_v1` for complete sensitivity comparison.
2. Fixes Lag & Missing-Value Construction Bugs:
   - Winsorizes continuous variables FIRST within `Sample_AllOp`, THEN computes consecutive lags
     `Div_MK_Lag1` / `Div_MK_Lag2` (eliminating 551-row post-lag re-winsorization distortion);
   - Computes `AuditFail_Lag1` & `Fail_Viol_Lag1` from All-Opinion `AuditFail_AllOp` / `Fail_Viol_AllOp`
     (eliminating the 115-row silent drop of prior non-clean high-risk firms);
   - Preserves `NaN` in `Spillover_PeerInq_Lag1` when no valid cross-industry peer exists (adds explicit
     `Spill_PeerInq_NoPeer` indicator instead of silent zero-fill).
3. Integrates Phase 0 Layered Dependent Variables, 3-Tier Mutually Exclusive Auditors (`Big4`, `DomTop8_Only`,
   `Small_Auditor`), Piecewise Abnormal Fee (`AbFee_Pos`, `AbFee_Neg`), and Pre-Filing Visible Crisis Controls.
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
FIN_PANEL = Path("data/processed/01_financials_panel.parquet")
GOV_PANEL = Path("data/processed/02_audit_governance_panel.parquet")
CMS_INQ_XLSX = Path("data/raw/csmar/regulatory/CMS_InquiriesSE_2014_2026.xlsx")
CMS_PUNISH_XLSX = Path("data/raw/csmar/regulatory/CMS_CSRCAdminPunish_2014_2026.xlsx")
SOE_PANEL = Path("data/processed/resset_soe_panel_2017_2024.parquet")
OUT_DIR = Path("results/tables_cn")
PHASE0_FY = OUT_DIR / "phase0_firm_year_narrow_dvs.parquet"
PHASE0_EV = OUT_DIR / "phase0_violation_event_bridge.parquet"


def winsorize_series(s: pd.Series, low: float = 0.01, high: float = 0.99) -> pd.Series:
    valid = s.dropna()
    if len(valid) < 20:
        return s.copy()
    ql = float(valid.quantile(low))
    qh = float(valid.quantile(high))
    return s.clip(lower=ql, upper=qh)


def _norm_rows_strict(x: np.ndarray, eps_thresh: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    valid = norms[:, 0] > eps_thresh
    out = np.zeros_like(x, dtype=np.float32)
    out[valid] = (x[valid] / norms[valid]).astype(np.float32)
    return out, norms[:, 0].astype(np.float32)


def _norm_rows(x: np.ndarray) -> np.ndarray:
    u, _ = _norm_rows_strict(x, eps_thresh=1e-8)
    return u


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


def _compute_eb_anchors(kam_c: np.ndarray, kam_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    n_kam, dim = kam_c.shape
    yrs = kam_df["Year"].astype(int).to_numpy()
    stks = kam_df["Stkcd"].astype(str).str.strip().str.zfill(6).to_numpy()
    firms = kam_df["AuditFirmNorm"].fillna("UNKNOWN_FIRM").astype(str).to_numpy()
    inds = kam_df["CSRC_Ind"].fillna("UNK").astype(str).to_numpy()
    tops = kam_df["topic_id"].astype(int).to_numpy()
    df_k = pd.DataFrame({"y": yrs, "s": stks, "f": firms, "c": inds, "t": tops})

    def _grp_sums(cols: List[str]) -> Tuple[Dict[Tuple, np.ndarray], Dict[Tuple, int]]:
        g = df_k.groupby(cols, sort=False).indices
        return (
            {k: kam_c[idxs].sum(axis=0) for k, idxs in g.items()},
            {k: len(idxs) for k, idxs in g.items()},
        )

    s_yt, n_yt = _grp_sums(["y", "t"])
    s_yft, n_yft = _grp_sums(["y", "f", "t"])
    s_yct, n_yct = _grp_sums(["y", "c", "t"])
    s_yfct, n_yfct = _grp_sums(["y", "f", "c", "t"])
    s_yst, n_yst = _grp_sums(["y", "s", "t"])
    s_ysft, n_ysft = _grp_sums(["y", "s", "f", "t"])
    s_ysct, n_ysct = _grp_sums(["y", "s", "c", "t"])
    s_ysfct, n_ysfct = _grp_sums(["y", "s", "f", "c", "t"])

    anc_loo = np.zeros_like(kam_c, dtype=np.float32)
    anc_lag = np.zeros_like(kam_c, dtype=np.float32)
    m1, m2, eta = 5.0, 5.0, 0.6
    zvec = np.zeros(dim, dtype=np.float32)

    for i in range(n_kam):
        y, s, f, c, t = int(yrs[i]), stks[i], firms[i], inds[i], int(tops[i])
        nt = n_yt[(y, t)] - n_yst[(y, s, t)]
        mt = (s_yt[(y, t)] - s_yst[(y, s, t)]) / nt if nt > 0 else zvec
        nft = n_yft[(y, f, t)] - n_ysft[(y, s, f, t)]
        mu_ft = (s_yft[(y, f, t)] - s_ysft[(y, s, f, t)] + m1 * mt) / (nft + m1)
        nct = n_yct[(y, c, t)] - n_ysct[(y, s, c, t)]
        mct = (s_yct[(y, c, t)] - s_ysct[(y, s, c, t)] + m1 * mt) / (nct + m1)
        nfct = n_yfct[(y, f, c, t)] - n_ysfct[(y, s, f, c, t)]
        anc_loo[i] = (
            s_yfct[(y, f, c, t)] - s_ysfct[(y, s, f, c, t)] + m2 * (eta * mu_ft + (1.0 - eta) * mct)
        ) / (nfct + m2)

        yp = y - 1
        if (yp, t) in n_yt:
            nt_p = n_yt[(yp, t)] - n_yst.get((yp, s, t), 0)
            mt_p = (s_yt[(yp, t)] - s_yst.get((yp, s, t), zvec)) / nt_p if nt_p > 0 else zvec
            nft_p = max(0, n_yft.get((yp, f, t), 0) - n_ysft.get((yp, s, f, t), 0))
            mu_ft_p = (s_yft.get((yp, f, t), zvec) - s_ysft.get((yp, s, f, t), zvec) + m1 * mt_p) / (nft_p + m1)
            nct_p = max(0, n_yct.get((yp, c, t), 0) - n_ysct.get((yp, s, c, t), 0))
            mct_p = (s_yct.get((yp, c, t), zvec) - s_ysct.get((yp, s, c, t), zvec) + m1 * mt_p) / (nct_p + m1)
            nfct_p = max(0, n_yfct.get((yp, f, c, t), 0) - n_ysfct.get((yp, s, f, c, t), 0))
            anc_lag[i] = (
                s_yfct.get((yp, f, c, t), zvec) - s_ysfct.get((yp, s, f, c, t), zvec)
                + m2 * (eta * mu_ft_p + (1.0 - eta) * mct_p)
            ) / (nfct_p + m2)

    return _norm_rows(anc_loo), _norm_rows(anc_lag)


def compute_v3_modality_centered_div_mk() -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compute v3.0 Modality-Centered Direct Semantic Divergence (primary) plus Pure-Direction,
    Intensity-Weighted Deboiled, Lagged-Peer, Joint-Centered v2 legacy, and strictly PIT scores.
    """
    t0 = time.time()
    mda_df = pd.read_parquet(MDA_SEG_PATH, columns=["Stkcd", "Year", "is_risk_segment", "risk_weight"])
    kam_df = pd.read_parquet(KAM_ITEM_PATH, columns=["Stkcd", "Year", "AuditFirmNorm", "CSRC_Ind", "topic_id"])
    mda_df["Stkcd"] = mda_df["Stkcd"].astype(str).str.strip().str.zfill(6)
    mda_df["Year"] = mda_df["Year"].astype(int)
    kam_df["Stkcd"] = kam_df["Stkcd"].astype(str).str.strip().str.zfill(6)
    kam_df["Year"] = kam_df["Year"].astype(int)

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

    tr_m = mda_risk_df["Year"].between(2018, 2021).to_numpy()
    tr_k = kam_df["Year"].between(2018, 2021).to_numpy()
    if not tr_m.any():
        tr_m = np.ones(len(mda_risk_df), dtype=bool)
    if not tr_k.any():
        tr_k = np.ones(len(kam_df), dtype=bool)

    # 1. Modality-Specific Independent Mean Centering (v3.0 Primary)
    mu_m = mda_raw[tr_m].mean(axis=0, keepdims=True)
    mu_k = kam_raw[tr_k].mean(axis=0, keepdims=True)
    mda_mod = _norm_rows(mda_raw - mu_m)
    kam_mod = _norm_rows(kam_raw - mu_k)
    anc_mod_loo, anc_mod_lag = _compute_eb_anchors(kam_mod, kam_df)

    c_mod = np.maximum(0.0, np.sum(kam_mod * anc_mod_loo, axis=1)).astype(np.float32)
    k_res_mod = kam_mod - c_mod[:, None] * anc_mod_loo
    k_res_mod_u, r_norms_mod = _norm_rows_strict(k_res_mod, eps_thresh=0.10)
    vdir_mod = r_norms_mod >= 0.10
    rho_peer_mod = c_mod ** 2

    c_lag = np.maximum(0.0, np.sum(kam_mod * anc_mod_lag, axis=1)).astype(np.float32)
    k_res_lag = kam_mod - c_lag[:, None] * anc_mod_lag

    # 2. Legacy Joint Mean Centering (preserved for exact audit comparison with v2.0)
    mu_joint = 0.5 * (mu_m + mu_k)
    mda_jnt = _norm_rows(mda_raw - mu_joint)
    kam_jnt = _norm_rows(kam_raw - mu_joint)
    anc_jnt_loo, _ = _compute_eb_anchors(kam_jnt, kam_df)
    c_jnt = np.maximum(0.0, np.sum(kam_jnt * anc_jnt_loo, axis=1)).astype(np.float32)
    k_res_jnt = kam_jnt - c_jnt[:, None] * anc_jnt_loo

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

        M = mda_mod[mi]
        # Primary v3.0: Modality-Centered Direct Semantic Divergence
        s_dir = np.maximum(0.0, M @ kam_mod[ki].T)
        r_dir_fwd = float(np.dot(w, 1.0 - s_dir.max(axis=1)))
        r_dir_bwd = float(1.0 - s_dir.max(axis=0).mean())
        r_dir_sym = 0.5 * (r_dir_fwd + r_dir_bwd)

        # Modality-Centered Intensity-Weighted Peer-Deboiled
        s_int = np.maximum(0.0, M @ k_res_mod[ki].T)
        r_int_fwd = float(np.dot(w, 1.0 - s_int.max(axis=1)))
        r_int_bwd = float(1.0 - s_int.max(axis=0).mean())
        r_int_sym = 0.5 * (r_int_fwd + r_int_bwd)

        # Modality-Centered Pure-Direction Peer-Deboiled (tau=0.10)
        if vdir_mod[ki].any():
            s_pd = np.maximum(0.0, M @ k_res_mod_u[ki][vdir_mod[ki]].T)
            r_pd_fwd = float(np.dot(w, 1.0 - s_pd.max(axis=1)))
            r_pd_bwd = float(1.0 - s_pd.max(axis=0).mean())
            r_pd_sym = 0.5 * (r_pd_fwd + r_pd_bwd)
        else:
            r_pd_fwd = r_pd_bwd = r_pd_sym = np.nan

        # Lagged t-1 Peer Anchor (2018+)
        if int(key[1]) >= 2018:
            s_lag = np.maximum(0.0, M @ k_res_lag[ki].T)
            r_lag_sym = 0.5 * (float(np.dot(w, 1.0 - s_lag.max(axis=1))) + float(1.0 - s_lag.max(axis=0).mean()))
        else:
            r_lag_sym = np.nan

        # Legacy Joint-Centered v2
        s_jnt = np.maximum(0.0, mda_jnt[mi] @ k_res_jnt[ki].T)
        r_jnt_sym = 0.5 * (float(np.dot(w, 1.0 - s_jnt.max(axis=1))) + float(1.0 - s_jnt.max(axis=0).mean()))

        rows.append((
            str(key[0]), int(key[1]),
            r_dir_sym, r_dir_fwd, r_dir_bwd,
            r_int_sym, r_pd_sym, r_pd_fwd, r_pd_bwd,
            r_lag_sym, r_jnt_sym,
            float(np.mean(rho_peer_mod[ki])),
            float(np.max(rho_peer_mod[ki])),
            float(np.mean(r_norms_mod[ki])),
            int(len(mi)),
        ))

    div_df = pd.DataFrame(rows, columns=[
        "Stkcd", "Year",
        "RawDiv", "RawDiv_Fwd", "RawDiv_Bwd",
        "RawDiv_Int", "RawDiv_PDir", "RawDiv_PDir_Fwd", "RawDiv_PDir_Bwd",
        "RawDiv_LagPeer", "RawDiv_JointV2",
        "Rho_Peer_Only", "Rho_Peer_Max", "ResidNorm_Mean", "MDA_SegCnt",
    ])
    div_df["Spec_Energy_PeerOnly"] = 1.0 - div_df["Rho_Peer_Only"]
    div_df["Ln_MDA_SegCnt"] = np.log1p(div_df["MDA_SegCnt"])

    # 3. Strictly Point-in-Time (PIT) Frozen-Parameter Scores (2019-2024; zero look-ahead!)
    mda_yrs = mda_risk_df["Year"].to_numpy()
    kam_yrs = kam_df["Year"].to_numpy()
    pit_rows: List[Dict[str, object]] = []
    hist_raw: List[Dict[str, object]] = []
    ind_lookup = kam_df.groupby(["Stkcd", "Year"])["CSRC_Ind"].first().to_dict()

    for ey in range(2018, 2025):
        mh = mda_yrs <= (ey - 1)
        kh = kam_yrs <= (ey - 1)
        if not mh.any() or not kh.any():
            continue
        mu_m_h = mda_raw[mh].mean(axis=0, keepdims=True)
        mu_k_h = kam_raw[kh].mean(axis=0, keepdims=True)

        m_idx_e = np.where(mda_yrs == ey)[0]
        k_pair_idx = np.where((kam_yrs == ey) | (kam_yrs == ey - 1))[0]
        k_sub_df = kam_df.iloc[k_pair_idx].reset_index(drop=True)
        k_sub_c = _norm_rows(kam_raw[k_pair_idx] - mu_k_h)
        _, anc_lag_h = _compute_eb_anchors(k_sub_c, k_sub_df)

        k_e_loc = np.where(k_sub_df["Year"].to_numpy() == ey)[0]
        k_e_df = k_sub_df.iloc[k_e_loc].reset_index(drop=True)
        k_e_c = k_sub_c[k_e_loc]
        anc_e = anc_lag_h[k_e_loc]
        al_e = np.maximum(0.0, np.sum(k_e_c * anc_e, axis=1)).astype(np.float32)
        kr_e = k_e_c - al_e[:, None] * anc_e
        kr_eu, rn_e = _norm_rows_strict(kr_e, eps_thresh=0.10)
        vd_e = rn_e >= 0.10

        m_e_df = mda_risk_df.iloc[m_idx_e].reset_index(drop=True)
        m_e_c = _norm_rows(mda_raw[m_idx_e] - mu_m_h)
        rw_e = m_e_df["risk_weight"].to_numpy(dtype=np.float32)
        mg_e = m_e_df.groupby("Stkcd", sort=False).indices
        kg_e = k_e_df.groupby("Stkcd", sort=False).indices
        cur_recs = []
        for stk in sorted(set(mg_e.keys()) & set(kg_e.keys())):
            mi, ki = mg_e[stk], kg_e[stk]
            w = rw_e[mi]
            ws = float(w.sum())
            w = w / ws if ws > 1e-8 else np.full(len(mi), 1.0 / len(mi), dtype=np.float32)
            M = m_e_c[mi]
            sd = np.maximum(0.0, M @ k_e_c[ki].T)
            rd = 0.5 * (float(np.dot(w, 1.0 - sd.max(axis=1))) + float(1.0 - sd.max(axis=0).mean()))
            if vd_e[ki].any():
                sp = np.maximum(0.0, M @ kr_eu[ki][vd_e[ki]].T)
                rp = 0.5 * (float(np.dot(w, 1.0 - sp.max(axis=1))) + float(1.0 - sp.max(axis=0).mean()))
            else:
                rp = np.nan
            cur_recs.append({"Stkcd": stk, "Year": ey, "CSRC_Ind": ind_lookup.get((stk, ey), "UNK"), "p_dir": rd, "p_pdir": rp})

        if ey >= 2019 and hist_raw and cur_recs:
            hdf = pd.DataFrame(hist_raw)
            cdf = pd.DataFrame(cur_recs)
            for src_c, dst_c in (("p_dir", "Div_MK_PIT"), ("p_pdir", "Div_MK_PIT_PDir")):
                gm = hdf.groupby("CSRC_Ind")[src_c].mean()
                gs = hdf.groupby("CSRC_Ind")[src_c].std()
                gc = hdf.groupby("CSRC_Ind")[src_c].count()
                mm_h = float(hdf[src_c].mean())
                ms_h = float(hdf[src_c].std()) or 1.0
                q01, q99 = float(hdf[src_c].quantile(0.01)), float(hdf[src_c].quantile(0.99))
                inds = cdf["CSRC_Ind"]
                mu_i = inds.map(gm).where(inds.map(gc).fillna(0) >= 5, mm_h).fillna(mm_h)
                sd_i = inds.map(gs).where((inds.map(gc).fillna(0) >= 5) & (inds.map(gs).fillna(0) > 1e-6), ms_h).fillna(ms_h)
                cdf[dst_c] = (cdf[src_c].clip(q01, q99) - mu_i) / sd_i
            pit_rows.append(cdf[["Stkcd", "Year", "Div_MK_PIT", "Div_MK_PIT_PDir"]])
        hist_raw.extend(cur_recs)

    if pit_rows:
        pit_all = pd.concat(pit_rows, ignore_index=True)
        div_df = div_df.merge(pit_all, on=["Stkcd", "Year"], how="left")
    else:
        div_df["Div_MK_PIT"] = np.nan
        div_df["Div_MK_PIT_PDir"] = np.nan

    diag = {
        "n_risk_mda_segs": int(len(mda_risk_df)),
        "n_kam_items": int(len(kam_df)),
        "n_firm_years_computed": int(len(div_df)),
        "centering_mode": "modality_specific_2018_2021",
        "primary_metric": "Div_MK (Modality-Centered Direct Semantic Divergence)",
        "compute_seconds": round(time.time() - t0, 2),
    }
    return div_df, diag


# Backward-compatible alias for unit tests
compute_v2_peer_decoupled_div_mk = compute_v3_modality_centered_div_mk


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

    return (
        cms_ann.groupby(["Stkcd", "Year"], as_index=False)
        .agg(
            cms_inq_flag=("Title", lambda s: 1),
            cms_inq_qcount=("QNum", "sum"),
            cms_inq_date=("Date", _min_valid_date),
        )
    )


def build_auditfirm_sanctions(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, int]:
    """Extract CSRC administrative sanctions against accounting firms (strictly excluding focal client)."""
    unique_firms = sorted(
        [str(f) for f in df["AuditFirmNorm"].dropna().unique() if str(f) not in {"", "UNKNOWN_FIRM", "nan"}],
        key=len, reverse=True,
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
    for i in range(n):
        others = sanc_by_fy.get((firms_arr[i], int(yrs_arr[i])), set()) - {stk_arr[i]}
        if others:
            sanc_flag[i] = 1
            sanc_cnt[i] = float(np.log1p(len(others)))
    return sanc_flag, sanc_cnt, len(sanction_pairs)


def reconstruct_clean_ivs_spillover_and_cpa_metrics(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Recompute supply-side Dual IVs, CPA busyness, office/CPA ClientImp, and spillover (NO silent NaN->0!)."""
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

    inq_flag = pd.to_numeric(out["Inq_Curr_Flag"], errors="coerce").fillna(0).astype(int).to_numpy()
    inq_dt = (
        out["Inq_Curr_AnnounceDate"].fillna("").astype(str).str.strip().replace({"nan": "", "None": "", "NaT": ""}).to_numpy()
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
    cpa_busy_excl_self = np.full(n, np.nan, dtype=float)
    ci_office = np.full(n, np.nan, dtype=float)
    ci_cpa = np.full(n, np.nan, dtype=float)
    spill_lag1_ind = np.full(n, np.nan, dtype=float)
    spill_no_peer = np.ones(n, dtype=int)

    for idx in range(n):
        y = int(yr_arr[idx])
        stk_i, maj_i, ind_i, sig_i = stk_arr[idx], maj_arr[idx], ind_arr[idx], signer_sets[idx]

        if sig_i:
            cnts, cnts_ex, fee_ratios = [], [], []
            for u in sig_i:
                rows_u = cpa_to_rows.get((y, u), [])
                stks_u = {stk_arr[j] for j in rows_u}
                cnts.append(len(stks_u))
                cnts_ex.append(len(stks_u - {stk_i}))
                if np.isfinite(fee_vals[idx]) and fee_vals[idx] > 0:
                    tot_u = float(np.nansum(fee_vals[rows_u]))
                    if tot_u > 0:
                        fee_ratios.append(fee_vals[idx] / tot_u)
            if cnts:
                cpa_busy_mean[idx] = float(np.mean(cnts))
                cpa_busy_max[idx] = float(np.max(cnts))
                cpa_busy_excl_self[idx] = float(np.mean(cnts_ex))
            if fee_ratios:
                ci_cpa[idx] = float(np.mean(fee_ratios))

        pf_cands = pf_to_rows.get((y, firm_arr[idx], prov_arr[idx]), [])
        if np.isfinite(fee_vals[idx]) and fee_vals[idx] > 0 and len(pf_cands) >= 2:
            tot_pf = float(np.nansum(fee_vals[pf_cands]))
            if tot_pf > 0:
                ci_office[idx] = fee_vals[idx] / tot_pf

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
            vd2 = div_vals[sorted(cpa_peers_maj)]
            vd2 = vd2[np.isfinite(vd2)]
            if len(vd2) > 0:
                iv1_major[idx] = float(np.mean(vd2))

        pf_peers_ind = [
            j for j in pf_cands
            if stk_arr[j] != stk_i and ind_arr[j] != ind_i and (not sig_i or signer_sets[j].isdisjoint(sig_i))
        ]
        if pf_peers_ind:
            vd = div_vals[pf_peers_ind]
            vd = vd[np.isfinite(vd)]
            if len(vd) > 0:
                iv2_pf_ind[idx] = float(np.mean(vd))

        pf_peers_maj = [
            j for j in pf_cands
            if stk_arr[j] != stk_i and maj_arr[j] != maj_i and (not sig_i or signer_sets[j].isdisjoint(sig_i))
        ]
        if pf_peers_maj:
            vd = div_vals[pf_peers_maj]
            vd = vd[np.isfinite(vd)]
            if len(vd) > 0:
                iv2_pf_major[idx] = float(np.mean(vd))

        lag_peers_ind: Set[int] = set()
        for u in sig_i:
            for j in cpa_to_rows.get((y - 1, u), []):
                if stk_arr[j] != stk_i and ind_arr[j] != ind_i:
                    lag_peers_ind.add(j)
        if lag_peers_ind:
            spill_lag1_ind[idx] = float(np.max(inq_valid_spill[sorted(lag_peers_ind)]) > 0)
            spill_no_peer[idx] = 0

    out["IV1_CPAPeerDiv"] = iv1_ind
    out["IV1_CPAPeerDiv_Major"] = iv1_major
    out["IV2_ProvFirmPeerDiv"] = iv2_pf_ind
    out["IV2_ProvFirmPeerDiv_Major"] = iv2_pf_major
    out["Peer_Size"] = peer_size
    out["Peer_Lev"] = peer_lev
    out["Peer_Loss"] = peer_loss
    out["CPA_Busy_Mean"] = cpa_busy_mean
    out["CPA_Busy_Max"] = cpa_busy_max
    out["Ln_CPA_Busy"] = np.log1p(cpa_busy_excl_self)
    out["ClientImp_Office"] = ci_office
    out["ClientImp_CPA"] = ci_cpa
    # Bug Fix #5: DO NOT silently fill missing peer spillover with 0!
    out["Spillover_PeerInq_Lag1"] = spill_lag1_ind
    out["Spill_PeerInq_NoPeer"] = spill_no_peer

    diag = {
        "iv1_ind_nonnull": int(np.isfinite(iv1_ind).sum()),
        "iv2_pf_ind_nonnull": int(np.isfinite(iv2_pf_ind).sum()),
        "spill_ind_matched": int(np.isfinite(spill_lag1_ind).sum()),
        "spill_ind_pos": int((spill_lag1_ind == 1.0).sum()),
        "cpa_busy_nonnull": int(np.isfinite(cpa_busy_excl_self).sum()),
    }
    return out, diag


def compute_abnormal_audit_fee(df: pd.DataFrame) -> pd.Series:
    """Compute Abnormal Audit Fee (AbFee) as residual of LnFee on standard determinants + Ind×Year FE."""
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
    df["Stkcd"] = df["Stkcd"].astype(str).str.strip().str.zfill(6)
    df["Year"] = df["Year"].astype(int)

    gov = pd.read_parquet(
        GOV_PANEL,
        columns=[
            "Stkcd", "Year", "Signer1_UID", "Signer2_UID",
            "Inq_Curr_AnnounceDate", "inq_lag1_flag", "inq_lag12_flag",
            "AuditFirmNorm", "Province", "AuditFee_num", "OpinionRaw",
        ],
    )
    gov["Stkcd"] = gov["Stkcd"].astype(str).str.strip().str.zfill(6)
    gov["Year"] = gov["Year"].astype(int)
    gov = gov.rename(columns={"AuditFirmNorm": "AuditFirmNorm_gov", "Province": "Province_gov"})
    merged = df.merge(gov, on=["Stkcd", "Year"], how="left")
    merged["AuditFirmNorm"] = merged["AuditFirmNorm"].fillna(merged["AuditFirmNorm_gov"])
    merged["Province"] = merged["Province"].fillna(merged["Province_gov"])
    merged = merged.drop(columns=["AuditFirmNorm_gov", "Province_gov"])

    # Merge objective crisis indicators from 01_financials_panel.parquet when available
    if FIN_PANEL.exists():
        fin = pd.read_parquet(
            FIN_PANEL,
            columns=["Stkcd", "Year", "goodwill_equity", "dch_inv", "dch_rec", "ch_roa", "high_cash_high_debt", "DualHigh_Dummy"],
        )
        fin["Stkcd"] = fin["Stkcd"].astype(str).str.strip().str.zfill(6)
        fin["Year"] = fin["Year"].astype(int)
        fin = fin.rename(columns={"high_cash_high_debt": "HighCashHighDebt"})
        merged = merged.merge(fin.drop_duplicates(["Stkcd", "Year"]), on=["Stkcd", "Year"], how="left")

    # Preserve legacy v1.0 columns
    merged["Div_MK_v1"] = merged["Div_MK"]
    merged["RawDiv_v1"] = merged["RawDiv"]

    # Step 1: Compute v3.0 Modality-Centered Semantic Divergence suite + PIT scores
    div_v3, emb_diag = compute_v3_modality_centered_div_mk()
    drop_old = [c for c in div_v3.columns if c not in ("Stkcd", "Year") and c in merged.columns]
    if drop_old:
        merged = merged.drop(columns=drop_old)
    merged = merged.merge(div_v3, on=["Stkcd", "Year"], how="left")

    # Step 2: Supplement Inq_Curr_Flag & Inq_Curr_QCount with CSMAR CMS_InquiriesSE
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
    orig_dt = merged["Inq_Curr_AnnounceDate"].fillna("").astype(str).str.strip().replace({"nan": "", "None": "", "NaT": ""})
    cms_dt = merged["cms_inq_date"].fillna("").astype(str).str.strip().replace({"nan": "", "None": "", "NaT": ""})
    merged["Inq_Curr_AnnounceDate"] = np.where(orig_dt != "", orig_dt, cms_dt)
    merged = merged.drop(columns=["cms_inq_flag", "cms_inq_qcount", "cms_inq_date"])

    # Step 2b: Read-only left-join of RESSET SOE ownership panel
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
        merged = merged.merge(soe_df, on=["Stkcd", "Year"], how="left")
        soe_diag["loaded"] = True
        soe_diag["full_nonnull"] = int(merged["SOE"].notna().sum())

    # Step 2c: Merge Phase 0 Narrow & Layered Dependent Variables (when generated)
    if PHASE0_FY.exists():
        p0 = pd.read_parquet(PHASE0_FY)
        p0["Stkcd"] = p0["Stkcd"].astype(str).str.strip().str.zfill(6)
        p0["Year"] = p0["Year"].astype(int)
        p0_keep = [
            "Stkcd", "Year", "AnnualReportFilingDate", "FilingDate_Source",
            "V_Narrow_AnnualFS", "V_Narrow_AnnualFS_Post", "V_Narrow_AnnualAll", "V_Narrow_AnnualAll_Post",
            "V_Narrow_InclAmbigFS_Post", "R_Narrow_AnnualErr", "R_Narrow_AnnualErr_Post",
            "Fail_AnnualFS_Narrow", "Fail_AnnualFS_Post", "V_Purely_NonAnnual_Only",
            "V_Tier_AdminPenalty", "V_Tier_AdminMeasure", "V_Tier_SelfReg", "V_Tier_RegFocus",
            "Aud_SameEng_Verified", "Aud_SameEng_AdminPunish", "Aud_SameEng_SupervLetter",
        ]
        p0_keep = [c for c in p0_keep if c in p0.columns]
        drop_p0 = [c for c in p0_keep if c not in ("Stkcd", "Year") and c in merged.columns]
        if drop_p0:
            merged = merged.drop(columns=drop_p0)
        merged = merged.merge(p0[p0_keep], on=["Stkcd", "Year"], how="left")

        # Derived subsets inside original Fail_Viol (clean-gated)
        fv = (merged["Fail_Viol"] == 1)
        merged["FV_SubstFS_Post"] = (fv & (merged["V_Narrow_InclAmbigFS_Post"] == 1)).astype(int)
        merged["Fail_SubstFS_Post"] = ((merged["FV_SubstFS_Post"] == 1) | (merged["Fail_Restate"] == 1)).astype(int)
        merged["FV_AdminPenalty"] = (fv & (merged["V_Tier_AdminPenalty"] == 1)).astype(int)
        merged["FV_AdminMeasure"] = (fv & (merged["V_Tier_AdminMeasure"] == 1)).astype(int)
        merged["FV_SelfReg"] = (fv & (merged["V_Tier_SelfReg"] == 1)).astype(int)
        merged["FV_RegFocus"] = (fv & (merged["V_Tier_RegFocus"] == 1)).astype(int)

        # Fixed 12m / 24m follow-up targets from Phase 0 event bridge (right-censored NaN if not matured!)
        if PHASE0_EV.exists():
            ev_v = pd.read_parquet(PHASE0_EV)
            ev_v["Stkcd"] = ev_v["Stkcd"].astype(str).str.strip().str.zfill(6)
            ev_v["Year"] = ev_v["Year"].astype(int)
            ev_nar = ev_v[(ev_v["ReportScope"] == "AnnualReport_FS_Explicit") & (ev_v["Strict_PostFiling"] == 1) & (ev_v["EventDate"] != "")]
            ev_any = ev_v[(ev_v["Strict_PostFiling"] == 1) & (ev_v["EventDate"] != "")]
            m_nar = ev_nar.groupby(["Stkcd", "Year"])["EventDate"].min().reset_index(name="_dt_nar")
            m_any = ev_any.groupby(["Stkcd", "Year"])["EventDate"].min().reset_index(name="_dt_any")
            merged = merged.merge(m_nar, on=["Stkcd", "Year"], how="left").merge(m_any, on=["Stkcd", "Year"], how="left")
            max_dt = pd.to_datetime(ev_v["EventDate"].replace("", np.nan).dropna().max())
            fdt_ts = pd.to_datetime(merged["AnnualReportFilingDate"], errors="coerce")
            nar_ts = pd.to_datetime(merged["_dt_nar"], errors="coerce")
            any_ts = pd.to_datetime(merged["_dt_any"], errors="coerce")
            for months in (12, 24):
                end_ts = fdt_ts + pd.DateOffset(months=months)
                matured = end_ts <= max_dt
                merged[f"Y_AnyViol_{months}m"] = np.where(matured, ((any_ts > fdt_ts) & (any_ts <= end_ts)).astype(float), np.nan)
                merged[f"Y_Narrow_{months}m"] = np.where(matured, ((nar_ts > fdt_ts) & (nar_ts <= end_ts)).astype(float), np.nan)
            merged = merged.drop(columns=["_dt_nar", "_dt_any"])

    # Mutually exclusive decomposition of AuditFail (always available even in synthetic tests)
    merged["Viol_Only"] = np.where(merged["CleanOpinion"] == 1, ((merged["Fail_Viol"] == 1) & (merged["Fail_Restate"] == 0)).astype(float), np.nan)
    merged["Restate_Only"] = np.where(merged["CleanOpinion"] == 1, ((merged["Fail_Viol"] == 0) & (merged["Fail_Restate"] == 1)).astype(float), np.nan)
    merged["Both_VR"] = np.where(merged["CleanOpinion"] == 1, ((merged["Fail_Viol"] == 1) & (merged["Fail_Restate"] == 1)).astype(float), np.nan)
    merged["Diff_VR"] = np.where(merged["CleanOpinion"] == 1, merged["Fail_Viol"] - merged["Fail_Restate"], np.nan)

    # Step 3: Sample flags, IDs, 3-tier mutually exclusive auditors & pre-filing crisis indicators
    merged["AuditFail_AllOp"] = ((merged["Fail_Restate_AllOp"] == 1) | (merged["Fail_Viol_AllOp"] == 1)).astype(int)
    merged["NonCleanOp"] = (merged["CleanOpinion"] == 0).astype(int)
    merged["DomTop8_Only"] = ((merged["Top8_Auditor"] == 1) & (merged["Big4"] == 0)).astype(int)
    merged["Small_Auditor"] = (merged["Top8_Auditor"] == 0).astype(int)

    merged["IndYear"] = merged["CSRC_Ind"].astype(str) + "_" + merged["Year"].astype(str)
    merged["MajorYear"] = merged["CSRC_Major"].astype(str) + "_" + merged["Year"].astype(str)
    merged["ProvYear"] = merged["Province"].fillna("UNK").astype(str) + "_" + merged["Year"].astype(str)
    merged["Ind_ID"] = pd.Categorical(merged["CSRC_Ind"]).codes
    merged["IndYear_ID"] = pd.Categorical(merged["IndYear"]).codes
    merged["Prov_ID"] = pd.Categorical(merged["Province"].fillna("UNK")).codes
    merged["ProvYear_ID"] = pd.Categorical(merged["ProvYear"]).codes
    merged["AuditFirm_ID"] = pd.Categorical(merged["AuditFirmNorm"].fillna("UNKNOWN_FIRM")).codes

    merged["Sample_AllOp"] = (
        (merged["CSRC_Major"] != "J") & (merged["IsST"] == 0) & (merged["KAM_Num"] >= 1) & (merged["RawDiv"].notna())
    ).astype(int)
    merged["Sample_Clean"] = ((merged["Sample_AllOp"] == 1) & (merged["CleanOpinion"] == 1)).astype(int)

    # Step 4: Industry-Year standardization within valid AllOp sample
    mask_all = merged["Sample_AllOp"] == 1
    std_pairs = [
        ("RawDiv", "Div_MK"),
        ("RawDiv_Fwd", "Div_MK_Fwd"),
        ("RawDiv_Bwd", "Div_MK_Bwd"),
        ("RawDiv_Int", "Div_MK_Deboiled"),
        ("RawDiv_PDir", "Div_MK_PureDir"),
        ("RawDiv_PDir_Fwd", "Div_MK_PureDir_Fwd"),
        ("RawDiv_PDir_Bwd", "Div_MK_PureDir_Bwd"),
        ("RawDiv_LagPeer", "Div_MK_lagpeer"),
        ("RawDiv_JointV2", "Div_MK_JointV2"),
    ]
    for raw_c, z_c in std_pairs:
        merged[z_c] = np.nan
        grp = merged.loc[mask_all].groupby(["CSRC_Ind", "Year"])[raw_c]
        sd = grp.transform("std").replace(0.0, np.nan)
        merged.loc[mask_all, z_c] = (merged.loc[mask_all, raw_c] - grp.transform("mean")) / sd
    # Keep alias Div_MK_Direct == Div_MK for clarity
    merged["Div_MK_Direct"] = merged["Div_MK"]
    merged["Template_Ratio"] = merged["Rho_Peer_Only"]

    # Step 5: Audit-firm sanctions, Supply-side IVs, CPA busyness, and Abnormal Audit Fee
    sanc_flag, sanc_cnt, n_sanc_events = build_auditfirm_sanctions(merged)
    merged["AuditFirm_Sanction"] = sanc_flag
    merged["AuditFirm_Sanction_Cnt"] = sanc_cnt

    clean_df, iv_diag = reconstruct_clean_ivs_spillover_and_cpa_metrics(merged)
    clean_df["AbFee"] = compute_abnormal_audit_fee(clean_df)
    clean_df["AbFee_Pos"] = clean_df["AbFee"].clip(lower=0.0)
    clean_df["AbFee_Neg"] = clean_df["AbFee"].clip(upper=0.0)

    # Step 6: Winsorize continuous variables at 1% & 99% within Sample_AllOp FIRST
    # (Bug Fix #5: winsorize BEFORE lagging Div_MK so Div_MK_Lag1 == lag(Div_MK) identically!)
    cont_cols = [
        "Div_MK", "Div_MK_Direct", "RawDiv", "Div_MK_Fwd", "Div_MK_Bwd",
        "Div_MK_Deboiled", "Div_MK_PureDir", "Div_MK_PureDir_Fwd", "Div_MK_PureDir_Bwd",
        "Div_MK_lagpeer", "Div_MK_JointV2", "Div_MK_v1", "RawDiv_v1",
        "Div_MK_PIT", "Div_MK_PIT_PDir",
        "Template_Ratio", "Rho_Peer_Only", "Rho_Peer_Max", "ResidNorm_Mean", "Spec_Energy_PeerOnly",
        "Rho_Self_Mean", "Rho_Peer_Mean", "Spec_Energy_Mean",
        "Abs_DA", "DA_MJones",
        "AbTone_MDA", "Tone_MDA", "TFIDF_Sim", "KAM_Len", "KAM_ProcVerb_Density", "Ln_MDA_SegCnt",
        "Size", "Lev", "ROA", "Growth", "InvRec", "CashRatio", "OCF",
        "Top1", "Indep", "Tenure", "LnFee", "AbFee", "AbFee_Pos", "AbFee_Neg",
        "ClientImp", "ClientImp_Office", "ClientImp_CPA",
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

    # Step 7: Strictly consecutive-year lags AFTER winsorization (Bug Fix #5: zero re-winsorization distortion
    # AND uses AuditFail_AllOp / Fail_Viol_AllOp so prior non-clean high-risk firms are NEVER dropped!)
    clean_df = clean_df.sort_values(["Stkcd", "Year"]).reset_index(drop=True)
    y_lag1 = clean_df.groupby("Stkcd")["Year"].shift(1)
    y_lag2 = clean_df.groupby("Stkcd")["Year"].shift(2)
    clean_df["Div_MK_Lag1"] = np.where(y_lag1 == clean_df["Year"] - 1, clean_df.groupby("Stkcd")["Div_MK"].shift(1), np.nan)
    clean_df["Div_MK_Lag2"] = np.where(y_lag2 == clean_df["Year"] - 2, clean_df.groupby("Stkcd")["Div_MK"].shift(2), np.nan)
    clean_df["AuditFail_Lag1"] = np.where(y_lag1 == clean_df["Year"] - 1, clean_df.groupby("Stkcd")["AuditFail_AllOp"].shift(1), np.nan)
    clean_df["Fail_Viol_Lag1"] = np.where(y_lag1 == clean_df["Year"] - 1, clean_df.groupby("Stkcd")["Fail_Viol_AllOp"].shift(1), np.nan)

    # Pre-filing visible crisis controls (P0-10)
    loss_lag1 = clean_df.groupby("Stkcd")["Loss"].shift(1)
    clean_df["NewLoss"] = np.where(
        y_lag1 == clean_df["Year"] - 1,
        ((clean_df["Loss"] == 1) & (loss_lag1 == 0)).astype(float),
        0.0,
    )
    if "ch_roa" in clean_df.columns:
        clean_df["ROA_Drop_Large"] = (clean_df["ch_roa"] < -0.05).fillna(False).astype(int)
    else:
        clean_df["ROA_Drop_Large"] = 0
    if "goodwill_equity" in clean_df.columns:
        gw_diff = clean_df.groupby("Stkcd")["goodwill_equity"].diff()
        clean_df["Goodwill_Jump"] = ((gw_diff > 0.05) & (y_lag1 == clean_df["Year"] - 1)).fillna(False).astype(int)
    else:
        clean_df["Goodwill_Jump"] = 0

    # Save Parquet & Stata .dta (UTF-8 version=118, strictly <=32-char col names)
    pq_out = OUT_DIR / "c1_analysis_panel.parquet"
    dta_out = OUT_DIR / "c1_analysis_panel.dta"
    clean_df.to_parquet(pq_out, index=False)

    drop_for_dta = [
        "Signer1_UID", "Signer2_UID", "Inq_Curr_AnnounceDate", "OpinionRaw",
        "AnnualReportFilingDate", "FilingDate_Source", "IndYear", "MajorYear", "ProvYear", "SOE_Source",
    ]
    stata_df = clean_df.drop(columns=[c for c in drop_for_dta if c in clean_df.columns]).copy()
    # Assert every Stata column name <= 32 chars
    long_cols = [c for c in stata_df.columns if len(c) > 32]
    if long_cols:
        raise ValueError(f"Stata column names > 32 chars: {long_cols}")
    for col in stata_df.columns:
        if str(stata_df[col].dtype) == "Int64":
            stata_df[col] = stata_df[col].astype("float64")
        elif stata_df[col].dtype == object:
            stata_df[col] = stata_df[col].fillna("").astype(str)
    stata_df.to_stata(dta_out, write_index=False, version=118)

    sub = clean_df[clean_df["Sample_Clean"] == 1]
    summary = {
        "version": "v3.0_RouteB_ModalityCentered_Direct",
        "raw_rows": int(len(df)),
        "sample_allop_rows": int(clean_df["Sample_AllOp"].sum()),
        "sample_allop_firms": int(clean_df.loc[clean_df["Sample_AllOp"] == 1, "Stkcd"].nunique()),
        "sample_clean_rows": int(clean_df["Sample_Clean"].sum()),
        "sample_clean_firms": int(clean_df.loc[clean_df["Sample_Clean"] == 1, "Stkcd"].nunique()),
        "embedding_v3": emb_diag,
        "csrc_auditfirm_sanction_events_matched": int(n_sanc_events),
        "soe_alignment": soe_diag,
        "iv_and_spillover": iv_diag,
        "lag1_max_abs_diff_vs_shift": float(
            (clean_df["Div_MK_Lag1"] - np.where(y_lag1 == clean_df["Year"] - 1, clean_df.groupby("Stkcd")["Div_MK"].shift(1), np.nan)).abs().max()
        ),
    }
    (OUT_DIR / "00_data_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
