"""Phase 1 (Go/No-Go Gate 2): Frozen BGE-M3 Geometry Ablation, Pseudo-Pairing Placebos,
Risk-Change x Self-Reuse 2x2 Test, Strict PIT Fixed-Followup Out-of-Sample Evaluation,
and Hand-Verifiable Case Inner-Product Audit.

Strictly READ-ONLY access to `data/` (`_shared_data`).
All outputs written strictly inside current worktree under `results/tables_cn/`:
  - phase1_geometry_placebo_pit_report.md
  - phase1_geometry_placebo_pit_summary.json
  - phase1_case_inner_product_audit.csv
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import econ_utils as eu  # noqa: E402

DATA_DIR = Path("data")
OUT_DIR = Path("results/tables_cn")

PANEL_PATH = OUT_DIR / "c1_analysis_panel.parquet"
PHASE0_FY_PATH = OUT_DIR / "phase0_firm_year_narrow_dvs.parquet"
PHASE0_EV_PATH = OUT_DIR / "phase0_violation_event_bridge.parquet"

MDA_SEG_PATH = DATA_DIR / "processed/04_mda_segments.parquet"
KAM_ITEM_PATH = DATA_DIR / "processed/04_kam_items.parquet"
FIN_PANEL_PATH = DATA_DIR / "processed/01_financials_panel.parquet"
RAW_MDA_EMB = DATA_DIR / "embeddings/raw_mda_embs.npy"
RAW_KAM_EMB = DATA_DIR / "embeddings/raw_kam_embs.npy"

CONTROLS = [
    "AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len",
    "Size", "Lev", "ROA", "Loss", "Growth", "InvRec", "CashRatio", "OCF",
    "Top1", "Indep", "Dual", "Big4", "Tenure", "Switch", "LnFee", "IC_Weakness",
]
FIN_GOV_BASE = [
    "Size", "Lev", "ROA", "Loss", "Growth", "InvRec", "CashRatio", "OCF",
    "Top1", "Indep", "Dual", "Big4", "Tenure", "Switch", "LnFee", "IC_Weakness",
]


def _norm_rows_strict(X: np.ndarray, eps_thresh: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    valid = (norms[:, 0] > eps_thresh)
    out = np.zeros_like(X, dtype=np.float32)
    out[valid] = (X[valid] / norms[valid]).astype(np.float32)
    return out, norms[:, 0].astype(np.float32)


def _winsorize_series(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    valid = s.dropna()
    if len(valid) < 10:
        return s
    ql, qh = float(valid.quantile(lo)), float(valid.quantile(hi))
    return s.clip(lower=ql, upper=qh)


def _std_within_iy(df: pd.DataFrame, col: str, mask: pd.Series) -> pd.Series:
    s = pd.Series(np.nan, index=df.index, dtype=float)
    grp = df.loc[mask].groupby(["CSRC_Ind", "Year"])[col]
    sd = grp.transform("std").replace(0.0, np.nan)
    s.loc[mask] = (df.loc[mask, col] - grp.transform("mean")) / sd
    # 1%-99% winsorize on AllOp sample
    s.loc[mask] = _winsorize_series(s.loc[mask], 0.01, 0.99)
    return s


def compute_eb_peer_anchors(
    kam_c: np.ndarray,
    kam_df: pd.DataFrame,
    m1: float = 5.0,
    m2: float = 5.0,
    eta: float = 0.6,
    mode: str = "eb_full",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Leave-One-Firm-Out contemporary & strictly lagged (t-1) peer anchors."""
    n_kam, dim = kam_c.shape
    yrs = kam_df["Year"].astype(int).to_numpy()
    stks = kam_df["Stkcd"].astype(str).to_numpy()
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

        if mode == "market_topic_only":
            anc_loo[i] = mt
        elif mode == "firm_only":
            anc_loo[i] = mu_ft
        elif mode == "ind_only":
            anc_loo[i] = mct
        else:
            anc_loo[i] = (
                s_yfct[(y, f, c, t)] - s_ysfct[(y, s, f, c, t)]
                + m2 * (eta * mu_ft + (1.0 - eta) * mct)
            ) / (nfct + m2)

        # Strictly lagged t-1 anchor (zero current-year peers!)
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

    anc_loo_u, _ = _norm_rows_strict(anc_loo)
    anc_lag_u, _ = _norm_rows_strict(anc_lag)
    return anc_loo_u, anc_lag_u


def compute_divergence_suite(
    mda_c: np.ndarray,
    kam_c: np.ndarray,
    anc_u: np.ndarray,
    mda_grp: Dict[Tuple[str, int], np.ndarray],
    kam_grp: Dict[Tuple[str, int], np.ndarray],
    rw_arr: np.ndarray,
    common_keys: List[Tuple[str, int]],
    tau_dir: float = 0.10,
    fixed_m_subsample: Optional[int] = None,
    rng_seed: int = 42,
    key_remap_mda: Optional[Dict[Tuple[str, int], Tuple[str, int]]] = None,
    alt_mda_c: Optional[np.ndarray] = None,
    alt_mda_grp: Optional[Dict[Tuple[str, int], np.ndarray]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute direct, intensity-weighted deboiled, and pure-direction deboiled divergence metrics."""
    # Non-negative projection onto unit peer anchor
    alpha = np.maximum(0.0, np.sum(kam_c * anc_u, axis=1)).astype(np.float32)
    k_resid = kam_c - alpha[:, None] * anc_u
    k_resid_u, r_norms = _norm_rows_strict(k_resid, eps_thresh=tau_dir)
    rho_peer = alpha ** 2
    valid_dir_mask = r_norms >= tau_dir

    rng = np.random.default_rng(rng_seed) if fixed_m_subsample is not None else None

    rows = []
    # Geometry sign diagnostics accumulators
    n_pairs_total = 0
    n_mp_neg = 0
    n_dir_zero = 0
    n_deb_zero = 0
    mp_sum = 0.0
    n_fy_dir_undef = 0

    src_mda_c = alt_mda_c if alt_mda_c is not None else mda_c
    src_mda_grp = alt_mda_grp if alt_mda_grp is not None else mda_grp

    for key in common_keys:
        mda_key = key_remap_mda[key] if key_remap_mda is not None else key
        mi = src_mda_grp.get(mda_key)
        ki = kam_grp[key]
        if mi is None or len(mi) == 0:
            continue

        if fixed_m_subsample is not None and len(mi) > fixed_m_subsample:
            sel = rng.choice(len(mi), size=fixed_m_subsample, replace=False)
            mi = mi[sel]

        if alt_mda_c is not None:
            w = np.full(len(mi), 1.0 / len(mi), dtype=np.float32)
        else:
            w = rw_arr[mi]
            ws = float(w.sum())
            w = w / ws if ws > 1e-8 else np.full(len(mi), 1.0 / len(mi), dtype=np.float32)

        M = src_mda_c[mi]      # (m, d)
        K = kam_c[ki]          # (l, d)
        R = k_resid[ki]        # (l, d)
        Ru = k_resid_u[ki]     # (l, d)
        P = anc_u[ki]          # (l, d)
        vdir = valid_dir_mask[ki]

        raw_mk = M @ K.T       # (m, l)
        raw_mr = M @ R.T       # (m, l)
        raw_mp = M @ P.T       # (m, l)

        n_pairs_total += raw_mk.size
        n_mp_neg += int((raw_mp < 0).sum())
        n_dir_zero += int((raw_mk <= 0).sum())
        n_deb_zero += int((raw_mr <= 0).sum())
        mp_sum += float(raw_mp.sum())

        # 1. Direct undecoupled
        s_dir = np.maximum(0.0, raw_mk)
        d_dir_fwd = float(np.dot(w, 1.0 - s_dir.max(axis=1)))
        d_dir_bwd = float(1.0 - s_dir.max(axis=0).mean())
        d_dir_sym = 0.5 * (d_dir_fwd + d_dir_bwd)

        # 2. Intensity-weighted deboiled (v2 original formula)
        s_int = np.maximum(0.0, raw_mr)
        d_int_fwd = float(np.dot(w, 1.0 - s_int.max(axis=1)))
        d_int_bwd = float(1.0 - s_int.max(axis=0).mean())
        d_int_sym = 0.5 * (d_int_fwd + d_int_bwd)

        # 3. Pure-direction deboiled (only over KAMs with ||r|| >= tau_dir)
        if vdir.any():
            s_pdir = np.maximum(0.0, M @ Ru[vdir].T)
            d_pdir_fwd = float(np.dot(w, 1.0 - s_pdir.max(axis=1)))
            d_pdir_bwd = float(1.0 - s_pdir.max(axis=0).mean())
            d_pdir_sym = 0.5 * (d_pdir_fwd + d_pdir_bwd)
        else:
            d_pdir_fwd = np.nan
            d_pdir_bwd = np.nan
            d_pdir_sym = np.nan
            n_fy_dir_undef += 1

        rows.append((
            key[0], key[1],
            d_dir_sym, d_dir_fwd, d_dir_bwd,
            d_int_sym, d_int_fwd, d_int_bwd,
            d_pdir_sym, d_pdir_fwd, d_pdir_bwd,
            float(rho_peer[ki].mean()),
            float(rho_peer[ki].max()),
            float(r_norms[ki].mean()),
            int(len(mi)),
        ))

    df = pd.DataFrame(rows, columns=[
        "Stkcd", "Year",
        "Raw_Dir", "Raw_Dir_Fwd", "Raw_Dir_Bwd",
        "Raw_Int", "Raw_Int_Fwd", "Raw_Int_Bwd",
        "Raw_PDir", "Raw_PDir_Fwd", "Raw_PDir_Bwd",
        "Rho_Mean", "Rho_Max", "ResidNorm_Mean", "MDA_SegCnt",
    ])
    inv_int = float((df["Raw_Int"] < df["Raw_Dir"]).mean())
    inv_pdir = float((df["Raw_PDir"] < df["Raw_Dir"]).mean())
    geom_diag = {
        "n_firm_years": int(len(df)),
        "share_mp_negative": round(n_mp_neg / max(n_pairs_total, 1), 4),
        "mean_mp": round(mp_sum / max(n_pairs_total, 1), 4),
        "share_pairs_zero_direct": round(n_dir_zero / max(n_pairs_total, 1), 4),
        "share_pairs_zero_deboiled": round(n_deb_zero / max(n_pairs_total, 1), 4),
        "share_kam_below_tau": round(float((~valid_dir_mask).mean()), 4),
        "n_fy_pdir_undefined": int(n_fy_dir_undef),
        "mean_Raw_Dir": round(float(df["Raw_Dir"].mean()), 4),
        "mean_Raw_Int": round(float(df["Raw_Int"].mean()), 4),
        "mean_Raw_PDir": round(float(df["Raw_PDir"].mean()), 4),
        "inversion_rate_Int_lt_Dir": round(inv_int, 4),
        "inversion_rate_PDir_lt_Dir": round(inv_pdir, 4),
        "ceil99_rate_Int": round(float((df["Raw_Int"] >= 0.99).mean()), 4),
        "ceil99_rate_PDir": round(float((df["Raw_PDir"] >= 0.99).mean()), 4),
    }
    return df, geom_diag


def compute_topic_self_reuse(
    kam_c: np.ndarray, kam_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute strictly topic-matched prior-year self-similarity (cosine + number-masked text Jaccard)."""
    # Build lookup (Stkcd, Year, topic_id) -> list of indices
    k_grp = kam_df.groupby(["Stkcd", "Year", "topic_id"], sort=False).indices
    texts = kam_df["kam_text"].fillna("").astype(str).tolist()
    # Pre-tokenize 2-char shingles after masking numbers for text-level copy detection
    def _masked_shingles(txt: str) -> set:
        s = re.sub(r"\d+(?:[\.,]\d+)?", "<N>", txt)
        s = re.sub(r"[\s，。、；：（）()《》“”\"'—\-]", "", s)
        if len(s) < 4:
            return set()
        return {s[i:i+3] for i in range(0, min(len(s) - 2, 1200))}

    fy_grp = kam_df.groupby(["Stkcd", "Year"], sort=False).indices
    rows = []
    for (stk, yr), idxs in fy_grp.items():
        cos_vals = []
        jac_vals = []
        for idx in idxs:
            tid = int(kam_df["topic_id"].iat[idx])
            prev_idxs = k_grp.get((stk, yr - 1, tid))
            if prev_idxs is None or len(prev_idxs) == 0:
                continue
            # Max cosine against same-topic prior-year KAMs
            cmax = float(np.max(kam_c[idx] @ kam_c[prev_idxs].T))
            cos_vals.append(max(0.0, cmax))
            sh_cur = _masked_shingles(texts[idx])
            if sh_cur:
                jmax = 0.0
                for pi in prev_idxs:
                    sh_prev = _masked_shingles(texts[pi])
                    if sh_prev:
                        union = len(sh_cur | sh_prev)
                        if union > 0:
                            jmax = max(jmax, len(sh_cur & sh_prev) / union)
                jac_vals.append(jmax)
        if cos_vals:
            rows.append((stk, yr, 1, float(np.mean(cos_vals)), float(np.mean(jac_vals)) if jac_vals else np.nan))
        else:
            rows.append((stk, yr, 0, np.nan, np.nan))
    return pd.DataFrame(rows, columns=["Stkcd", "Year", "Has_PriorSameTopic", "Rho_Self_Topic_Cos", "SelfReuse_NumMasked_Jac"])


def build_strict_pit_scores(
    mda_raw: np.ndarray,
    kam_raw: np.ndarray,
    mda_risk_df: pd.DataFrame,
    kam_df: pd.DataFrame,
    panel: pd.DataFrame,
    centering: str = "modality",
) -> pd.DataFrame:
    """Strictly Point-in-Time (PIT) scores for t in {2019..2024}:
    All centers, peer anchors, winsorization quantiles & industry-year z-params frozen on <= t-1.
    """
    mda_yrs = mda_risk_df["Year"].astype(int).to_numpy()
    kam_yrs = kam_df["Year"].astype(int).to_numpy()
    rw_arr = mda_risk_df["risk_weight"].to_numpy(dtype=np.float32)

    # Pre-group firm-year indices
    mda_grp_all = mda_risk_df.groupby(["Stkcd", "Year"], sort=False).indices
    kam_grp_all = kam_df.groupby(["Stkcd", "Year"], sort=False).indices
    iy_map = dict(zip(zip(panel["Stkcd"], panel["Year"].astype(int)), panel["CSRC_Ind"].astype(str)))

    out_rows = []
    # Collect historical raw scores strictly up to t-1 for frozen standardization
    hist_raw_records: List[Dict[str, object]] = []

    for eval_yr in range(2018, 2025):
        # Freeze centering strictly on years <= eval_yr - 1
        m_hist = mda_yrs <= (eval_yr - 1)
        k_hist = kam_yrs <= (eval_yr - 1)
        if not m_hist.any() or not k_hist.any():
            continue
        mu_m = mda_raw[m_hist].mean(axis=0, keepdims=True)
        mu_k = kam_raw[k_hist].mean(axis=0, keepdims=True)
        if centering == "joint":
            mu_j = 0.5 * (mu_m + mu_k)
            mu_m_use, mu_k_use = mu_j, mu_j
        else:
            mu_m_use, mu_k_use = mu_m, mu_k

        # Center only eval_yr and eval_yr-1 (needed for t-1 anchor)
        k_mask_pair = (kam_yrs == eval_yr) | (kam_yrs == eval_yr - 1)
        k_sub_idx = np.where(k_mask_pair)[0]
        kam_sub_df = kam_df.iloc[k_sub_idx].reset_index(drop=True)
        kam_sub_c, _ = _norm_rows_strict(kam_raw[k_sub_idx] - mu_k_use)

        # Compute t-1 lagged peer anchor strictly from eval_yr - 1
        _, anc_lag = compute_eb_peer_anchors(kam_sub_c, kam_sub_df)
        k_eval_local = np.where(kam_sub_df["Year"].to_numpy() == eval_yr)[0]
        kam_eval_df = kam_sub_df.iloc[k_eval_local].reset_index(drop=True)
        kam_eval_c = kam_sub_c[k_eval_local]
        anc_eval = anc_lag[k_eval_local]

        alpha = np.maximum(0.0, np.sum(kam_eval_c * anc_eval, axis=1)).astype(np.float32)
        k_res = kam_eval_c - alpha[:, None] * anc_eval
        k_res_u, r_norms = _norm_rows_strict(k_res, eps_thresh=0.10)
        vdir = r_norms >= 0.10

        # Center eval_yr MD&A segments
        m_eval_idx = np.where(mda_yrs == eval_yr)[0]
        mda_eval_df = mda_risk_df.iloc[m_eval_idx].reset_index(drop=True)
        mda_eval_c, _ = _norm_rows_strict(mda_raw[m_eval_idx] - mu_m_use)
        rw_eval = mda_eval_df["risk_weight"].to_numpy(dtype=np.float32)

        m_grp = mda_eval_df.groupby("Stkcd", sort=False).indices
        k_grp = kam_eval_df.groupby("Stkcd", sort=False).indices
        common_stks = sorted(set(m_grp.keys()) & set(k_grp.keys()))

        cur_raw_rows = []
        for stk in common_stks:
            mi = m_grp[stk]
            ki = k_grp[stk]
            w = rw_eval[mi]
            ws = float(w.sum())
            w = w / ws if ws > 1e-8 else np.full(len(mi), 1.0 / len(mi), dtype=np.float32)

            M = mda_eval_c[mi]
            s_dir = np.maximum(0.0, M @ kam_eval_c[ki].T)
            s_int = np.maximum(0.0, M @ k_res[ki].T)
            r_dir_fwd = float(np.dot(w, 1.0 - s_dir.max(axis=1)))
            r_dir_sym = 0.5 * (r_dir_fwd + float(1.0 - s_dir.max(axis=0).mean()))
            r_int_fwd = float(np.dot(w, 1.0 - s_int.max(axis=1)))
            r_int_sym = 0.5 * (r_int_fwd + float(1.0 - s_int.max(axis=0).mean()))
            if vdir[ki].any():
                s_pd = np.maximum(0.0, M @ k_res_u[ki][vdir[ki]].T)
                r_pd_fwd = float(np.dot(w, 1.0 - s_pd.max(axis=1)))
                r_pd_sym = 0.5 * (r_pd_fwd + float(1.0 - s_pd.max(axis=0).mean()))
            else:
                r_pd_fwd, r_pd_sym = np.nan, np.nan

            cur_raw_rows.append({
                "Stkcd": stk,
                "Year": eval_yr,
                "CSRC_Ind": iy_map.get((stk, eval_yr), "UNK"),
                "PIT_Raw_Dir": r_dir_sym,
                "PIT_Raw_Dir_Fwd": r_dir_fwd,
                "PIT_Raw_Int": r_int_sym,
                "PIT_Raw_Int_Fwd": r_int_fwd,
                "PIT_Raw_PDir": r_pd_sym,
                "PIT_Raw_PDir_Fwd": r_pd_fwd,
            })

        # Standardize eval_yr using ONLY historical raw distribution from <= eval_yr - 1!
        if eval_yr >= 2019 and hist_raw_records:
            hist_df = pd.DataFrame(hist_raw_records)
            cur_df = pd.DataFrame(cur_raw_rows)
            for col in ("PIT_Raw_Dir", "PIT_Raw_Dir_Fwd", "PIT_Raw_Int", "PIT_Raw_Int_Fwd", "PIT_Raw_PDir", "PIT_Raw_PDir_Fwd"):
                # Industry mean/sd on historical years (fallback to market historical mean/sd if < 5 obs)
                g_mean = hist_df.groupby("CSRC_Ind")[col].mean()
                g_sd = hist_df.groupby("CSRC_Ind")[col].std()
                g_cnt = hist_df.groupby("CSRC_Ind")[col].count()
                mkt_mean = float(hist_df[col].mean())
                mkt_sd = float(hist_df[col].std()) or 1.0
                q01, q99 = float(hist_df[col].quantile(0.01)), float(hist_df[col].quantile(0.99))

                inds = cur_df["CSRC_Ind"]
                mu = inds.map(g_mean).where(inds.map(g_cnt).fillna(0) >= 5, mkt_mean).fillna(mkt_mean)
                sd = inds.map(g_sd).where((inds.map(g_cnt).fillna(0) >= 5) & (inds.map(g_sd).fillna(0) > 1e-6), mkt_sd).fillna(mkt_sd)
                clipped = cur_df[col].clip(q01, q99)
                cur_df[col.replace("PIT_Raw_", "PIT_Z_")] = (clipped - mu) / sd
            out_rows.append(cur_df)

        hist_raw_records.extend(cur_raw_rows)

    return pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()


def eval_pit_oos(
    df_pit: pd.DataFrame,
    target_col: str,
    test_years: List[int],
    subset_name: str = "AllClean",
    un_inquired_only: bool = False,
) -> Dict[str, object]:
    """Rolling out-of-sample logistic regression (zero future FE, zero firm FE) at fixed review budgets."""
    sub = df_pit.copy()
    if un_inquired_only:
        sub = sub[sub["Inq_Curr_Flag"] == 0].copy()

    specs = {
        "1_FinGov_Base": FIN_GOV_BASE,
        "2_Plus_ConvText": FIN_GOV_BASE + ["AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len"],
        "3_Plus_PIT_Direct": FIN_GOV_BASE + ["AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len", "PIT_Z_Dir"],
        "4_Plus_PIT_Int": FIN_GOV_BASE + ["AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len", "PIT_Z_Int"],
        "5_Plus_PIT_PDir": FIN_GOV_BASE + ["AbTone_MDA", "TFIDF_Sim", "KAM_Num", "KAM_Len", "PIT_Z_PDir"],
    }
    req_all = sorted({c for cols in specs.values() for c in cols} | {target_col, "Year", "Stkcd"})
    sub = sub.dropna(subset=req_all).copy()

    preds_by_spec: Dict[str, List[pd.DataFrame]] = {k: [] for k in specs}
    for ty in test_years:
        # Strictly train on years <= ty - 2 (for 24m matured follow-up) or <= ty - 1 (for 12m)
        tr = sub[sub["Year"] <= ty - 2] if "24m" in target_col else sub[sub["Year"] <= ty - 1]
        te = sub[sub["Year"] == ty]
        if len(tr) < 200 or len(te) < 100 or tr[target_col].sum() < 15 or te[target_col].sum() < 5:
            continue
        y_tr = tr[target_col].astype(int).to_numpy()
        for sname, cols in specs.items():
            sc = StandardScaler()
            X_tr = sc.fit_transform(tr[cols].to_numpy(dtype=float))
            X_te = sc.transform(te[cols].to_numpy(dtype=float))
            clf = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
            clf.fit(X_tr, y_tr)
            p_te = clf.predict_proba(X_te)[:, 1]
            preds_by_spec[sname].append(
                pd.DataFrame({"Stkcd": te["Stkcd"].to_numpy(), "Year": ty, "y": te[target_col].astype(int).to_numpy(), "p": p_te})
            )

    summary = {}
    pooled_dfs = {}
    for sname, parts in preds_by_spec.items():
        if not parts:
            continue
        pdf = pd.concat(parts, ignore_index=True)
        pooled_dfs[sname] = pdf
        y = pdf["y"].to_numpy()
        p = pdf["p"].to_numpy()
        ap = float(average_precision_score(y, p))
        brier = float(brier_score_loss(y, p))
        # Per-year Top-100 hits & Top-5% recall averaged across test years
        hits100_list, prec5_list, rec5_list = [], [], []
        for ty, g in pdf.groupby("Year"):
            gs = g.sort_values("p", ascending=False)
            k100 = min(100, len(gs))
            k5 = max(1, int(round(0.05 * len(gs))))
            hits100_list.append(int(gs.head(k100)["y"].sum()))
            prec5_list.append(float(gs.head(k5)["y"].mean()))
            rec5_list.append(float(gs.head(k5)["y"].sum() / max(gs["y"].sum(), 1)))
        summary[sname] = {
            "n_test": int(len(pdf)),
            "n_pos": int(y.sum()),
            "base_rate": round(float(y.mean()), 4),
            "pr_auc": round(ap, 4),
            "brier": round(brier, 5),
            "mean_hits_at_100": round(float(np.mean(hits100_list)), 2),
            "mean_prec_at_5pct": round(float(np.mean(prec5_list)), 4),
            "mean_recall_at_5pct": round(float(np.mean(rec5_list)), 4),
        }

    # Firm-clustered paired bootstrap CI for PR-AUC diff (Plus_PIT_Int vs Plus_ConvText, Plus_PIT_Direct vs Plus_ConvText)
    boot_diffs = {}
    if "2_Plus_ConvText" in pooled_dfs:
        base_pdf = pooled_dfs["2_Plus_ConvText"]
        firms = base_pdf["Stkcd"].unique()
        rng = np.random.default_rng(2026)
        firm_to_idx = base_pdf.groupby("Stkcd").indices
        for cand in ("3_Plus_PIT_Direct", "4_Plus_PIT_Int", "5_Plus_PIT_PDir"):
            if cand not in pooled_dfs:
                continue
            cand_pdf = pooled_dfs[cand]
            y_all = base_pdf["y"].to_numpy()
            pb_all = base_pdf["p"].to_numpy()
            pc_all = cand_pdf["p"].to_numpy()
            obs_diff = float(average_precision_score(y_all, pc_all) - average_precision_score(y_all, pb_all))
            diffs = []
            for _ in range(300):
                bf = rng.choice(firms, size=len(firms), replace=True)
                idx = np.concatenate([firm_to_idx[f] for f in bf])
                yb = y_all[idx]
                if yb.sum() == 0:
                    continue
                diffs.append(float(average_precision_score(yb, pc_all[idx]) - average_precision_score(yb, pb_all[idx])))
            lo, hi = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))) if diffs else (np.nan, np.nan)
            boot_diffs[f"{cand}_minus_ConvText"] = {
                "delta_pr_auc": round(obs_diff, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
            }

    return {"subset": subset_name, "target": target_col, "metrics": summary, "bootstrap_delta_pr_auc": boot_diffs}


def export_case_inner_products(
    mda_c: np.ndarray,
    kam_c: np.ndarray,
    anc_u: np.ndarray,
    mda_risk_df: pd.DataFrame,
    kam_df: pd.DataFrame,
    label_prefix: str,
) -> pd.DataFrame:
    """Export hand-verifiable per-segment & per-KAM inner products for Wanda (300168, 2019) & Chengtun (600711, 2019)."""
    alpha = np.maximum(0.0, np.sum(kam_c * anc_u, axis=1)).astype(np.float32)
    k_res = kam_c - alpha[:, None] * anc_u
    k_res_u, r_norms = _norm_rows_strict(k_res, eps_thresh=0.10)

    out_rows = []
    for stk, yr, cname in [("300168", 2019, "万达信息"), ("600711", 2019, "盛屯矿业")]:
        m_sub = mda_risk_df[(mda_risk_df["Stkcd"] == stk) & (mda_risk_df["Year"] == yr)]
        k_sub = kam_df[(kam_df["Stkcd"] == stk) & (kam_df["Year"] == yr)]
        mi = m_sub.index.to_numpy()
        ki = k_sub.index.to_numpy()
        w = m_sub["risk_weight"].to_numpy(dtype=np.float32)
        w = w / w.sum() if w.sum() > 0 else np.full(len(mi), 1.0 / len(mi))
        for im, m_idx in enumerate(mi):
            for ik, k_idx in enumerate(ki):
                mk = float(np.dot(mda_c[m_idx], kam_c[k_idx]))
                mp = float(np.dot(mda_c[m_idx], anc_u[k_idx]))
                mr = float(np.dot(mda_c[m_idx], k_res[k_idx]))
                mpd = float(np.dot(mda_c[m_idx], k_res_u[k_idx]))
                out_rows.append({
                    "Centering": label_prefix,
                    "Firm": cname,
                    "Stkcd": stk,
                    "Year": yr,
                    "MDA_SegIdx": int(mda_risk_df["seg_idx"].iat[m_idx]),
                    "MDA_RiskWeight": round(float(w[im]), 4),
                    "KAM_Idx": int(kam_df["kam_idx"].iat[k_idx]),
                    "KAM_Topic": str(kam_df["topic_name"].iat[k_idx]),
                    "KAM_Title": str(kam_df["kam_title"].iat[k_idx])[:80],
                    "Alpha_Kp": round(float(alpha[k_idx]), 4),
                    "Rho_Peer": round(float(alpha[k_idx] ** 2), 4),
                    "ResidNorm": round(float(r_norms[k_idx]), 4),
                    "Dot_MK_Direct": round(mk, 4),
                    "Dot_Mp_Peer": round(mp, 4),
                    "Dot_Mr_DeboiledInt": round(mr, 4),
                    "Dot_Mru_PureDir": round(mpd, 4),
                    "MDA_Excerpt": str(mda_risk_df["seg_text"].iat[m_idx]).replace("\n", " ")[:180],
                })
    return pd.DataFrame(out_rows)


def main() -> None:
    t0 = time.time()
    print("[Phase 1] Loading base panel, Phase 0 narrow DVs, financials, text metadata & frozen BGE-M3 embeddings...")
    panel = pd.read_parquet(PANEL_PATH)
    panel["Stkcd"] = panel["Stkcd"].astype(str).str.strip().str.zfill(6)
    panel["Year"] = panel["Year"].astype(int)

    p0_fy = pd.read_parquet(PHASE0_FY_PATH)
    p0_fy["Stkcd"] = p0_fy["Stkcd"].astype(str).str.strip().str.zfill(6)
    p0_fy["Year"] = p0_fy["Year"].astype(int)
    add_p0 = [c for c in p0_fy.columns if c not in panel.columns]
    panel = panel.merge(p0_fy[["Stkcd", "Year"] + add_p0], on=["Stkcd", "Year"], how="left")

    fin = pd.read_parquet(
        FIN_PANEL_PATH,
        columns=["Stkcd", "Year", "goodwill_equity", "dch_inv", "dch_rec", "ch_roa", "rev_growth", "DualHigh_Dummy"],
    )
    fin["Stkcd"] = fin["Stkcd"].astype(str).str.strip().str.zfill(6)
    fin["Year"] = fin["Year"].astype(int)
    panel = panel.merge(fin.drop_duplicates(["Stkcd", "Year"]), on=["Stkcd", "Year"], how="left")

    mda_df = pd.read_parquet(MDA_SEG_PATH, columns=["Stkcd", "Year", "seg_idx", "is_risk_segment", "risk_weight", "seg_text"])
    kam_df = pd.read_parquet(KAM_ITEM_PATH, columns=["Stkcd", "Year", "AuditFirmNorm", "CSRC_Ind", "kam_idx", "topic_id", "topic_name", "kam_title", "kam_text"])
    mda_df["Stkcd"] = mda_df["Stkcd"].astype(str).str.strip().str.zfill(6)
    mda_df["Year"] = mda_df["Year"].astype(int)
    kam_df["Stkcd"] = kam_df["Stkcd"].astype(str).str.strip().str.zfill(6)
    kam_df["Year"] = kam_df["Year"].astype(int)

    mda_mmap = np.load(RAW_MDA_EMB, mmap_mode="r")
    kam_mmap = np.load(RAW_KAM_EMB, mmap_mode="r")

    risk_mask = (mda_df["is_risk_segment"] == 1).to_numpy()
    risk_idx = np.where(risk_mask)[0]
    mda_risk_df = mda_df.iloc[risk_idx].reset_index(drop=True)
    mda_raw = np.array(mda_mmap[risk_idx], dtype=np.float32)
    kam_raw = np.array(kam_mmap[:], dtype=np.float32)

    # Non-risk MD&A segments for Placebo Group B (sample up to 8 non-risk segments per firm-year to keep RAM tiny!)
    nonrisk_df = mda_df[mda_df["is_risk_segment"] == 0].copy()
    nonrisk_df["_orig_idx"] = nonrisk_df.index.to_numpy()
    nonrisk_samp = nonrisk_df.groupby(["Stkcd", "Year"], sort=False).head(8).reset_index(drop=True)
    mda_nonrisk_raw = np.array(mda_mmap[nonrisk_samp["_orig_idx"].to_numpy()], dtype=np.float32)
    nonrisk_grp = nonrisk_samp.groupby(["Stkcd", "Year"], sort=False).indices

    mda_grp = mda_risk_df.groupby(["Stkcd", "Year"], sort=False).indices
    kam_grp = kam_df.groupby(["Stkcd", "Year"], sort=False).indices
    rw_arr = mda_risk_df["risk_weight"].to_numpy(dtype=np.float32)
    common_keys = sorted(set(mda_grp.keys()) & set(kam_grp.keys()))

    tr_m = mda_risk_df["Year"].between(2018, 2021).to_numpy()
    tr_k = kam_df["Year"].between(2018, 2021).to_numpy()
    mu_m = mda_raw[tr_m].mean(axis=0, keepdims=True)
    mu_k = kam_raw[tr_k].mean(axis=0, keepdims=True)
    mu_joint = 0.5 * (mu_m + mu_k)

    # =========================================================================
    # TEST 1 & 2: Centering Comparison (Joint vs Modality-Specific vs Uncentered)
    #             & Direction vs Intensity vs Fwd/Bwd + Same-Raw-Scale Delta
    # =========================================================================
    print("[Phase 1] Test 1 & 2: Geometry ablation across centering modes, pure direction, Fwd/Bwd & fixed-M...")
    mask_all = panel["Sample_AllOp"] == 1
    clean_base_idx = panel["Sample_Clean"] == 1

    # Targets for evaluation: Wide + Narrow Annual FS + Narrow PostFiling + Excluded Falsification
    eval_targets = [
        "AuditFail",
        "Fail_Viol",
        "V_Narrow_AnnualFS",
        "V_Narrow_AnnualFS_Post",
        "Fail_AnnualFS_Narrow",
        "Fail_AnnualFS_Post",
        "V_Purely_NonAnnual_Only",
    ]
    eval_targets = [t for t in eval_targets if t in panel.columns]

    geom_summary: Dict[str, object] = {}
    reg_ablation_rows: List[Dict[str, object]] = []
    case_ip_frames: List[pd.DataFrame] = []

    schemes = {
        "Joint_Centered": (mu_joint, mu_joint),
        "Modality_Centered": (mu_m, mu_k),
        "Uncentered_Raw": (np.zeros_like(mu_m), np.zeros_like(mu_k)),
    }

    stored_modal_vecs = {}
    for sname, (mm, mk) in schemes.items():
        mc, _ = _norm_rows_strict(mda_raw - mm)
        kc, _ = _norm_rows_strict(kam_raw - mk)
        anc_loo, _ = compute_eb_peer_anchors(kc, kam_df)
        div_df, gdiag = compute_divergence_suite(mc, kc, anc_loo, mda_grp, kam_grp, rw_arr, common_keys, tau_dir=0.10)
        geom_summary[sname] = gdiag
        print(f"  [{sname}] {gdiag}")

        if sname in ("Joint_Centered", "Modality_Centered"):
            case_ip_frames.append(export_case_inner_products(mc, kc, anc_loo, mda_risk_df, kam_df, sname))
        if sname == "Modality_Centered":
            stored_modal_vecs = {"mc": mc, "kc": kc, "anc_loo": anc_loo, "div_df": div_df, "mm": mm, "mk": mk}

        # Merge and run Firm+Year FE regressions on locked clean sample
        tmp = panel[["Stkcd", "Year", "CSRC_Ind", "IndYear_ID", "Sample_AllOp", "Sample_Clean"] + eval_targets + CONTROLS].merge(
            div_df, on=["Stkcd", "Year"], how="left"
        )
        m_all = tmp["Sample_AllOp"] == 1
        # Standardize variants within Ind x Year
        for raw_c in ("Raw_Dir", "Raw_Dir_Fwd", "Raw_Dir_Bwd", "Raw_Int", "Raw_Int_Fwd", "Raw_Int_Bwd", "Raw_PDir", "Raw_PDir_Fwd", "Raw_PDir_Bwd"):
            tmp["Z_" + raw_c] = _std_within_iy(tmp, raw_c, m_all)
        # Same-raw-scale Delta = Raw_Int - Raw_Dir and Raw_PDir - Raw_Dir (NO separate standardization!)
        tmp["Delta_Int_Raw"] = tmp["Raw_Int"] - tmp["Raw_Dir"]
        tmp["Delta_PDir_Raw"] = tmp["Raw_PDir"] - tmp["Raw_Dir"]
        tmp["Ln_MDA_SegCnt"] = np.log1p(tmp["MDA_SegCnt"].fillna(0))

        sub = tmp[(tmp["Sample_Clean"] == 1)].dropna(subset=["Z_Raw_Int", "Z_Raw_Dir", "Z_Raw_PDir"] + CONTROLS).copy()

        for ycol in eval_targets:
            # 1) Single-metric specs
            for xcol, xlbl in [
                ("Z_Raw_Dir", "Direct_Sym"),
                ("Z_Raw_Dir_Fwd", "Direct_Fwd"),
                ("Z_Raw_Int", "Deboiled_Int_Sym"),
                ("Z_Raw_Int_Fwd", "Deboiled_Int_Fwd"),
                ("Z_Raw_Int_Bwd", "Deboiled_Int_Bwd"),
                ("Z_Raw_PDir", "Deboiled_PureDir_Sym"),
                ("Z_Raw_PDir_Fwd", "Deboiled_PureDir_Fwd"),
                ("Z_Raw_PDir_Bwd", "Deboiled_PureDir_Bwd"),
            ]:
                r = eu.run_fe_ols(sub, ycol, [xcol] + CONTROLS, fe_cols=["Stkcd", "Year"], cluster_col="Stkcd")
                reg_ablation_rows.append({
                    "scheme": sname, "ycol": ycol, "spec": xlbl, "n_obs": int(r["nobs"]),
                    "b": round(float(r["params"][xcol]), 5),
                    "t": round(float(r["tstats"][xcol]), 2),
                    "p": round(float(r["pvalues"][xcol]), 4),
                    "sig": eu.stars(float(r["pvalues"][xcol])),
                })
            # 2) Same-raw-scale Delta horse-race (Raw_Dir + Delta_Int_Raw)
            r_di = eu.run_fe_ols(sub, ycol, ["Raw_Dir", "Delta_Int_Raw"] + CONTROLS, fe_cols=["Stkcd", "Year"], cluster_col="Stkcd")
            reg_ablation_rows.append({
                "scheme": sname, "ycol": ycol, "spec": "HorseRace_RawScale_DeltaInt", "n_obs": int(r_di["nobs"]),
                "b": round(float(r_di["params"]["Delta_Int_Raw"]), 5),
                "t": round(float(r_di["tstats"]["Delta_Int_Raw"]), 2),
                "p": round(float(r_di["pvalues"]["Delta_Int_Raw"]), 4),
                "sig": eu.stars(float(r_di["pvalues"]["Delta_Int_Raw"])),
                "b_base_dir": round(float(r_di["params"]["Raw_Dir"]), 5),
                "t_base_dir": round(float(r_di["tstats"]["Raw_Dir"]), 2),
            })
            # 3) Same-raw-scale Delta horse-race (Raw_Dir + Delta_PDir_Raw)
            r_dp = eu.run_fe_ols(sub, ycol, ["Raw_Dir", "Delta_PDir_Raw"] + CONTROLS, fe_cols=["Stkcd", "Year"], cluster_col="Stkcd")
            reg_ablation_rows.append({
                "scheme": sname, "ycol": ycol, "spec": "HorseRace_RawScale_DeltaPDir", "n_obs": int(r_dp["nobs"]),
                "b": round(float(r_dp["params"]["Delta_PDir_Raw"]), 5),
                "t": round(float(r_dp["tstats"]["Delta_PDir_Raw"]), 2),
                "p": round(float(r_dp["pvalues"]["Delta_PDir_Raw"]), 4),
                "sig": eu.stars(float(r_dp["pvalues"]["Delta_PDir_Raw"])),
                "b_base_dir": round(float(r_dp["params"]["Raw_Dir"]), 5),
                "t_base_dir": round(float(r_dp["tstats"]["Raw_Dir"]), 2),
            })
            # 4) PureDir controlling for Boilerplate_Only (Rho_Mean, Rho_Max, ResidNorm_Mean, Ln_MDA_SegCnt)
            r_bp = eu.run_fe_ols(
                sub, ycol,
                ["Z_Raw_PDir", "Rho_Mean", "Rho_Max", "ResidNorm_Mean", "Ln_MDA_SegCnt"] + CONTROLS,
                fe_cols=["Stkcd", "Year"], cluster_col="Stkcd",
            )
            reg_ablation_rows.append({
                "scheme": sname, "ycol": ycol, "spec": "PureDir_Ctrl_BoilerplateAndSegCnt", "n_obs": int(r_bp["nobs"]),
                "b": round(float(r_bp["params"]["Z_Raw_PDir"]), 5),
                "t": round(float(r_bp["tstats"]["Z_Raw_PDir"]), 2),
                "p": round(float(r_bp["pvalues"]["Z_Raw_PDir"]), 4),
                "sig": eu.stars(float(r_bp["pvalues"]["Z_Raw_PDir"])),
            })
            # 5) Joint Fwd + Bwd (test whether auditor-independent Bwd differs in sign from Fwd)
            r_fb = eu.run_fe_ols(
                sub, ycol, ["Z_Raw_PDir_Fwd", "Z_Raw_PDir_Bwd"] + CONTROLS,
                fe_cols=["Stkcd", "Year"], cluster_col="Stkcd",
            )
            reg_ablation_rows.append({
                "scheme": sname, "ycol": ycol, "spec": "Joint_PDir_Fwd_vs_Bwd", "n_obs": int(r_fb["nobs"]),
                "b": round(float(r_fb["params"]["Z_Raw_PDir_Fwd"]), 5),
                "t": round(float(r_fb["tstats"]["Z_Raw_PDir_Fwd"]), 2),
                "p": round(float(r_fb["pvalues"]["Z_Raw_PDir_Fwd"]), 4),
                "sig": eu.stars(float(r_fb["pvalues"]["Z_Raw_PDir_Fwd"])),
                "b_bwd": round(float(r_fb["params"]["Z_Raw_PDir_Bwd"]), 5),
                "t_bwd": round(float(r_fb["tstats"]["Z_Raw_PDir_Bwd"]), 2),
            })

    # Export hand-verifiable case inner products
    if case_ip_frames:
        pd.concat(case_ip_frames, ignore_index=True).to_csv(OUT_DIR / "phase1_case_inner_product_audit.csv", index=False)

    # Tau sensitivity & Fixed-M=5 subsampling sensitivity (on Modality_Centered)
    mc = stored_modal_vecs["mc"]
    kc = stored_modal_vecs["kc"]
    anc_loo = stored_modal_vecs["anc_loo"]
    div_mod = stored_modal_vecs["div_df"]

    tau_sens = {}
    for tau in (0.05, 0.10, 0.15, 0.20):
        _, gd = compute_divergence_suite(mc, kc, anc_loo, mda_grp, kam_grp, rw_arr, common_keys, tau_dir=tau)
        tau_sens[f"tau_{tau:.2f}"] = {
            "share_kam_below_tau": gd["share_kam_below_tau"],
            "n_fy_pdir_undefined": gd["n_fy_pdir_undefined"],
            "mean_Raw_PDir": gd["mean_Raw_PDir"],
            "inversion_rate_PDir_lt_Dir": gd["inversion_rate_PDir_lt_Dir"],
        }

    div_fixm, gd_fixm = compute_divergence_suite(
        mc, kc, anc_loo, mda_grp, kam_grp, rw_arr, common_keys, tau_dir=0.10, fixed_m_subsample=5, rng_seed=42
    )
    tmp_fm = panel[["Stkcd", "Year", "CSRC_Ind", "Sample_AllOp", "Sample_Clean"] + eval_targets + CONTROLS].merge(
        div_fixm, on=["Stkcd", "Year"], how="left"
    )
    for rc in ("Raw_Dir", "Raw_Int", "Raw_PDir"):
        tmp_fm["Z_" + rc] = _std_within_iy(tmp_fm, rc, tmp_fm["Sample_AllOp"] == 1)
    sub_fm = tmp_fm[tmp_fm["Sample_Clean"] == 1].dropna(subset=["Z_Raw_Int", "Z_Raw_PDir"] + CONTROLS)
    fixed_m_res = {}
    for ycol in [t for t in ("AuditFail", "Fail_Viol", "V_Narrow_AnnualFS", "Fail_AnnualFS_Post") if t in sub_fm.columns]:
        fixed_m_res[ycol] = {}
        for xcol in ("Z_Raw_Dir", "Z_Raw_Int", "Z_Raw_PDir"):
            rf = eu.run_fe_ols(sub_fm, ycol, [xcol] + CONTROLS, fe_cols=["Stkcd", "Year"], cluster_col="Stkcd")
            fixed_m_res[ycol][xcol] = {
                "b": round(float(rf["params"][xcol]), 5),
                "t": round(float(rf["tstats"][xcol]), 2),
                "p": round(float(rf["pvalues"][xcol]), 4),
            }

    # =========================================================================
    # TEST 3: Pseudo-Pairing Placebos (P0-06 Core Gate 2!)
    # =========================================================================
    print("[Phase 1] Test 3: Running Pseudo-Pairing Placebos (Group A: 25 matched MD&A permutations; Group B: own non-risk MD&A)...")
    # Build matching strata: (Year, CSRC_Ind, Primary_KAM_Topic) -> fallback (Year, CSRC_Ind) -> fallback (Year)
    prim_topic = kam_df.groupby(["Stkcd", "Year"])["topic_id"].first().to_dict()
    fy_ind = dict(zip(zip(panel["Stkcd"], panel["Year"]), panel["CSRC_Ind"].astype(str)))
    strata_fine: Dict[Tuple, List[Tuple[str, int]]] = {}
    strata_coarse: Dict[Tuple, List[Tuple[str, int]]] = {}
    for key in common_keys:
        ind = fy_ind.get(key, "UNK")
        tp = prim_topic.get(key, -1)
        strata_fine.setdefault((key[1], ind, tp), []).append(key)
        strata_coarse.setdefault((key[1], ind), []).append(key)

    # Precompute real baseline regressions on Modality_Centered (and Joint_Centered) for exact comparison
    tmp_real = panel[["Stkcd", "Year", "CSRC_Ind", "Sample_AllOp", "Sample_Clean"] + eval_targets + CONTROLS].merge(
        div_mod, on=["Stkcd", "Year"], how="left"
    )
    for rc in ("Raw_Dir", "Raw_Int", "Raw_PDir", "Raw_Dir_Fwd", "Raw_Int_Fwd", "Raw_PDir_Fwd"):
        tmp_real["Z_" + rc] = _std_within_iy(tmp_real, rc, tmp_real["Sample_AllOp"] == 1)
    sub_real = tmp_real[tmp_real["Sample_Clean"] == 1].dropna(subset=["Z_Raw_Int", "Z_Raw_PDir"] + CONTROLS).copy()

    placebo_targets = [t for t in ("AuditFail", "Fail_Viol", "V_Narrow_AnnualFS", "Fail_AnnualFS_Post") if t in sub_real.columns]
    placebo_metrics = ["Z_Raw_Dir", "Z_Raw_Int", "Z_Raw_PDir", "Z_Raw_Dir_Fwd", "Z_Raw_PDir_Fwd"]

    real_coefs: Dict[str, Dict[str, Dict[str, float]]] = {y: {} for y in placebo_targets}
    for y in placebo_targets:
        for xm in placebo_metrics:
            rr = eu.run_fe_ols(sub_real, y, [xm] + CONTROLS, fe_cols=["Stkcd", "Year"], cluster_col="Stkcd")
            real_coefs[y][xm] = {
                "b": round(float(rr["params"][xm]), 5),
                "t": round(float(rr["tstats"][xm]), 2),
                "p": round(float(rr["pvalues"][xm]), 4),
            }

    # Group A: 25 cross-firm matched MD&A permutations (strictly j != i within same Year x Ind x Topic, fallback Year x Ind)
    n_perm_placebo = 25
    rng_p = np.random.default_rng(202601)
    perm_b: Dict[str, Dict[str, List[float]]] = {y: {xm: [] for xm in placebo_metrics} for y in placebo_targets}
    perm_t: Dict[str, Dict[str, List[float]]] = {y: {xm: [] for xm in placebo_metrics} for y in placebo_targets}
    pseudo_raw_accum = {c: np.zeros(len(div_mod), dtype=np.float64) for c in ("Raw_Dir", "Raw_Int", "Raw_PDir", "Raw_Dir_Fwd", "Raw_PDir_Fwd")}
    key_to_row = {(r.Stkcd, int(r.Year)): i for i, r in enumerate(div_mod.itertuples(index=False))}

    for draw in range(n_perm_placebo):
        remap: Dict[Tuple[str, int], Tuple[str, int]] = {}
        for key in common_keys:
            ind = fy_ind.get(key, "UNK")
            tp = prim_topic.get(key, -1)
            pool = strata_fine[(key[1], ind, tp)]
            if len(pool) < 2:
                pool = strata_coarse[(key[1], ind)]
            if len(pool) < 2:
                pool = common_keys
            # Pick random peer strictly != key
            cand = pool[int(rng_p.integers(0, len(pool)))]
            if cand == key and len(pool) >= 2:
                cand = pool[(pool.index(key) + 1 + int(rng_p.integers(0, len(pool) - 1))) % len(pool)]
            remap[key] = cand

        df_p, _ = compute_divergence_suite(
            mc, kc, anc_loo, mda_grp, kam_grp, rw_arr, common_keys, tau_dir=0.10, key_remap_mda=remap
        )
        for col in pseudo_raw_accum:
            # Align by key
            aligned = df_p.set_index(["Stkcd", "Year"])[col].reindex(
                pd.MultiIndex.from_frame(div_mod[["Stkcd", "Year"]])
            ).to_numpy(dtype=float)
            pseudo_raw_accum[col] += np.nan_to_num(aligned, nan=0.0) / n_perm_placebo

        tmp_p = panel[["Stkcd", "Year", "CSRC_Ind", "Sample_AllOp", "Sample_Clean"] + placebo_targets + CONTROLS].merge(
            df_p[["Stkcd", "Year", "Raw_Dir", "Raw_Int", "Raw_PDir", "Raw_Dir_Fwd", "Raw_PDir_Fwd"]],
            on=["Stkcd", "Year"], how="left",
        )
        for rc in ("Raw_Dir", "Raw_Int", "Raw_PDir", "Raw_Dir_Fwd", "Raw_PDir_Fwd"):
            tmp_p["Z_" + rc] = _std_within_iy(tmp_p, rc, tmp_p["Sample_AllOp"] == 1)
        sub_p = tmp_p[tmp_p["Sample_Clean"] == 1].dropna(subset=placebo_metrics + CONTROLS)
        for y in placebo_targets:
            for xm in placebo_metrics:
                rp = eu.run_fe_ols(sub_p, y, [xm] + CONTROLS, fe_cols=["Stkcd", "Year"], cluster_col="Stkcd")
                perm_b[y][xm].append(float(rp["params"][xm]))
                perm_t[y][xm].append(float(rp["tstats"][xm]))

    placebo_a_summary = {}
    for y in placebo_targets:
        placebo_a_summary[y] = {}
        for xm in placebo_metrics:
            arr_b = np.array(perm_b[y][xm])
            arr_t = np.array(perm_t[y][xm])
            rb = real_coefs[y][xm]["b"]
            rt = real_coefs[y][xm]["t"]
            placebo_a_summary[y][xm] = {
                "real_b": rb,
                "real_t": rt,
                "pseudoA_mean_b": round(float(arr_b.mean()), 5),
                "pseudoA_sd_b": round(float(arr_b.std()), 5),
                "pseudoA_p95_b": round(float(np.percentile(arr_b, 95)), 5),
                "pseudoA_mean_t": round(float(arr_t.mean()), 2),
                "pseudoA_max_b": round(float(arr_b.max()), 5),
                "share_pseudo_ge_real": round(float((arr_b >= rb).mean()), 4),
            }

    # Test Excess-over-PseudoA (Real minus expected mismatch against peer MD&As!)
    div_excess = div_mod[["Stkcd", "Year"]].copy()
    for col in pseudo_raw_accum:
        div_excess[f"Excess_{col}"] = div_mod[col].to_numpy(dtype=float) - pseudo_raw_accum[col]
    tmp_ex = panel[["Stkcd", "Year", "CSRC_Ind", "Sample_AllOp", "Sample_Clean"] + placebo_targets + CONTROLS].merge(
        div_excess, on=["Stkcd", "Year"], how="left"
    )
    for col in ("Excess_Raw_Dir", "Excess_Raw_Int", "Excess_Raw_PDir", "Excess_Raw_Dir_Fwd", "Excess_Raw_PDir_Fwd"):
        tmp_ex["Z_" + col] = _std_within_iy(tmp_ex, col, tmp_ex["Sample_AllOp"] == 1)
    sub_ex = tmp_ex[tmp_ex["Sample_Clean"] == 1].dropna(subset=["Z_Excess_Raw_Int", "Z_Excess_Raw_PDir"] + CONTROLS)
    excess_over_pseudo_res = {}
    for y in placebo_targets:
        excess_over_pseudo_res[y] = {}
        for xm in ("Z_Excess_Raw_Dir", "Z_Excess_Raw_Int", "Z_Excess_Raw_PDir", "Z_Excess_Raw_Dir_Fwd", "Z_Excess_Raw_PDir_Fwd"):
            rx = eu.run_fe_ols(sub_ex, y, [xm] + CONTROLS, fe_cols=["Stkcd", "Year"], cluster_col="Stkcd")
            excess_over_pseudo_res[y][xm] = {
                "b": round(float(rx["params"][xm]), 5),
                "t": round(float(rx["tstats"][xm]), 2),
                "p": round(float(rx["pvalues"][xm]), 4),
                "sig": eu.stars(float(rx["pvalues"][xm])),
            }

    # Group B: Same-firm NON-RISK MD&A segments replacing risk segments
    mc_nonrisk, _ = _norm_rows_strict(mda_nonrisk_raw - stored_modal_vecs["mm"])
    df_pb, gd_pb = compute_divergence_suite(
        mc, kc, anc_loo, mda_grp, kam_grp, rw_arr, common_keys, tau_dir=0.10,
        alt_mda_c=mc_nonrisk, alt_mda_grp=nonrisk_grp,
    )
    tmp_pb = panel[["Stkcd", "Year", "CSRC_Ind", "Sample_AllOp", "Sample_Clean"] + placebo_targets + CONTROLS].merge(
        df_pb[["Stkcd", "Year", "Raw_Dir", "Raw_Int", "Raw_PDir", "Raw_Dir_Fwd", "Raw_PDir_Fwd"]],
        on=["Stkcd", "Year"], how="left",
    )
    for rc in ("Raw_Dir", "Raw_Int", "Raw_PDir", "Raw_Dir_Fwd", "Raw_PDir_Fwd"):
        tmp_pb["Z_" + rc] = _std_within_iy(tmp_pb, rc, tmp_pb["Sample_AllOp"] == 1)
    sub_pb = tmp_pb[tmp_pb["Sample_Clean"] == 1].dropna(subset=placebo_metrics + CONTROLS)
    placebo_b_summary = {}
    for y in placebo_targets:
        placebo_b_summary[y] = {}
        for xm in placebo_metrics:
            rpb = eu.run_fe_ols(sub_pb, y, [xm] + CONTROLS, fe_cols=["Stkcd", "Year"], cluster_col="Stkcd")
            placebo_b_summary[y][xm] = {
                "b": round(float(rpb["params"][xm]), 5),
                "t": round(float(rpb["tstats"][xm]), 2),
                "p": round(float(rpb["pvalues"][xm]), 4),
                "sig": eu.stars(float(rpb["pvalues"][xm])),
            }

    # =========================================================================
    # TEST 4: Risk-Change x Self-Reuse 2x2 Test & 2017 Gap Audit (P0-07)
    # =========================================================================
    print("[Phase 1] Test 4: Computing topic-matched Self-Reuse (cosine & number-masked Jaccard) x Objective RiskChange...")
    self_df = compute_topic_self_reuse(kc, kam_df)
    tmp_sr = panel.merge(self_df, on=["Stkcd", "Year"], how="left")
    tmp_sr = tmp_sr.merge(div_mod[["Stkcd", "Year", "Raw_Dir", "Raw_Int", "Raw_PDir"]], on=["Stkcd", "Year"], how="left")
    for rc in ("Raw_Dir", "Raw_Int", "Raw_PDir"):
        tmp_sr["Z_" + rc] = _std_within_iy(tmp_sr, rc, tmp_sr["Sample_AllOp"] == 1)

    # Objective text-independent RiskChange indicator
    tmp_sr = tmp_sr.sort_values(["Stkcd", "Year"]).reset_index(drop=True)
    loss_lag = tmp_sr.groupby("Stkcd")["Loss"].shift(1)
    yr_lag = tmp_sr.groupby("Stkcd")["Year"].shift(1)
    new_loss = ((tmp_sr["Loss"] == 1) & (loss_lag == 0) & (yr_lag == tmp_sr["Year"] - 1)).astype(int)
    gw_jump = (tmp_sr.groupby("Stkcd")["goodwill_equity"].diff() > 0.05) & (yr_lag == tmp_sr["Year"] - 1)
    inv_jump = tmp_sr["dch_inv"].abs() > tmp_sr["dch_inv"].abs().quantile(0.90)
    rec_jump = tmp_sr["dch_rec"].abs() > tmp_sr["dch_rec"].abs().quantile(0.90)
    roa_drop = tmp_sr["ch_roa"] < -0.05
    tmp_sr["RiskChange_Obj"] = (new_loss.astype(bool) | gw_jump.fillna(False) | inv_jump.fillna(False) | rec_jump.fillna(False) | roa_drop.fillna(False)).astype(int)

    # Strictly restrict to firm-years with prior same-topic KAM (NEVER code missing prior as 0!)
    sub_sr = tmp_sr[(tmp_sr["Sample_Clean"] == 1) & (tmp_sr["Has_PriorSameTopic"] == 1)].dropna(
        subset=["Rho_Self_Topic_Cos", "SelfReuse_NumMasked_Jac", "Z_Raw_PDir", "Z_Raw_Int"] + CONTROLS
    ).copy()
    sub_sr["SelfCos_c"] = sub_sr["Rho_Self_Topic_Cos"] - sub_sr["Rho_Self_Topic_Cos"].mean()
    sub_sr["SelfJac_c"] = sub_sr["SelfReuse_NumMasked_Jac"] - sub_sr["SelfReuse_NumMasked_Jac"].mean()
    sub_sr["SelfCos_x_RC"] = sub_sr["SelfCos_c"] * sub_sr["RiskChange_Obj"]
    sub_sr["SelfJac_x_RC"] = sub_sr["SelfJac_c"] * sub_sr["RiskChange_Obj"]

    self_reuse_2x2 = {
        "n_prior_same_topic_clean": int(len(sub_sr)),
        "risk_change_rate": round(float(sub_sr["RiskChange_Obj"].mean()), 4),
        "mean_SelfCos": round(float(sub_sr["Rho_Self_Topic_Cos"].mean()), 4),
        "mean_SelfNumMaskedJac": round(float(sub_sr["SelfReuse_NumMasked_Jac"].mean()), 4),
        "regressions": {},
    }
    for ycol in placebo_targets:
        r_cos = eu.run_fe_ols(
            sub_sr, ycol, ["Z_Raw_PDir", "SelfCos_c", "RiskChange_Obj", "SelfCos_x_RC"] + CONTROLS,
            fe_cols=["Stkcd", "Year"], cluster_col="Stkcd",
        )
        r_jac = eu.run_fe_ols(
            sub_sr, ycol, ["Z_Raw_PDir", "SelfJac_c", "RiskChange_Obj", "SelfJac_x_RC"] + CONTROLS,
            fe_cols=["Stkcd", "Year"], cluster_col="Stkcd",
        )
        self_reuse_2x2["regressions"][ycol] = {
            "cos_spec": {
                "Z_Raw_PDir": [round(float(r_cos["params"]["Z_Raw_PDir"]), 5), round(float(r_cos["tstats"]["Z_Raw_PDir"]), 2)],
                "SelfCos": [round(float(r_cos["params"]["SelfCos_c"]), 5), round(float(r_cos["tstats"]["SelfCos_c"]), 2)],
                "SelfCos_x_RC": [round(float(r_cos["params"]["SelfCos_x_RC"]), 5), round(float(r_cos["tstats"]["SelfCos_x_RC"]), 2)],
            },
            "num_masked_jac_spec": {
                "Z_Raw_PDir": [round(float(r_jac["params"]["Z_Raw_PDir"]), 5), round(float(r_jac["tstats"]["Z_Raw_PDir"]), 2)],
                "SelfJac": [round(float(r_jac["params"]["SelfJac_c"]), 5), round(float(r_jac["tstats"]["SelfJac_c"]), 2)],
                "SelfJac_x_RC": [round(float(r_jac["params"]["SelfJac_x_RC"]), 5), round(float(r_jac["tstats"]["SelfJac_x_RC"]), 2)],
            },
        }

    # 2017 RawDiv_v1 vs RawDiv_v2 exact audit (Astra P0-07 mandatory check)
    c17 = panel[(panel["Sample_Clean"] == 1) & (panel["Year"] == 2017)]
    audit_2017_gap = {
        "n_2017_clean": int(len(c17)),
        "mean_RawDiv_v1": round(float(c17["RawDiv_v1"].mean()), 4),
        "mean_RawDiv_v2": round(float(c17["RawDiv"].mean()), 4),
        "mean_RawDiv_Fwd_v2": round(float(c17["RawDiv_Fwd"].mean()), 4),
        "mean_RawDiv_Bwd_v2": round(float(c17["RawDiv_Bwd"].mean()), 4),
        "mean_Rho_Self_Mean_2017": round(float(c17["Rho_Self_Mean"].mean()), 4),
        "mean_Rho_Peer_Mean_v1_2017": round(float(c17["Rho_Peer_Mean"].mean()), 4),
        "mean_Rho_Peer_Only_v2_2017": round(float(c17["Rho_Peer_Only"].mean()), 4),
        "corr_RawDiv_v1_vs_Fwd_v2_2017": round(float(c17["RawDiv_v1"].corr(c17["RawDiv_Fwd"])), 4),
        "corr_RawDiv_v1_vs_Sym_v2_2017": round(float(c17["RawDiv_v1"].corr(c17["RawDiv"])), 4),
    }

    # =========================================================================
    # TEST 5: Strict PIT Frozen Scores & Fixed 12m/24m/36m Follow-up OOS (P0-09)
    # =========================================================================
    print("[Phase 1] Test 5: Computing strictly Point-in-Time (PIT) scores & 12m/24m/36m fixed-followup OOS tests...")
    pit_scores = build_strict_pit_scores(mda_raw, kam_raw, mda_risk_df, kam_df, panel, centering="modality")

    # Build strict fixed follow-up targets (12m, 24m, 36m from AnnualReportFilingDate) from Phase 0 event bridge!
    ev_v = pd.read_parquet(PHASE0_EV_PATH)
    ev_v["Stkcd"] = ev_v["Stkcd"].astype(str).str.strip().str.zfill(6)
    ev_v["Year"] = ev_v["Year"].astype(int)
    # Earliest strict post-filing narrow annual FS event date per (Stkcd, Year)
    ev_nar = ev_v[(ev_v["ReportScope"] == "AnnualReport_FS_Explicit") & (ev_v["Strict_PostFiling"] == 1) & (ev_v["EventDate"] != "")]
    min_ev_nar = ev_nar.groupby(["Stkcd", "Year"])["EventDate"].min().reset_index(name="First_Narrow_EventDate")
    ev_any = ev_v[(ev_v["Strict_PostFiling"] == 1) & (ev_v["EventDate"] != "")]
    min_ev_any = ev_any.groupby(["Stkcd", "Year"])["EventDate"].min().reset_index(name="First_AnyViol_EventDate")

    pit_df = panel[panel["Sample_Clean"] == 1].merge(pit_scores, on=["Stkcd", "Year"], how="inner")
    pit_df = pit_df.merge(min_ev_nar, on=["Stkcd", "Year"], how="left")
    pit_df = pit_df.merge(min_ev_any, on=["Stkcd", "Year"], how="left")

    # Data cutoff date: check max EventDate in STK_Violation_Main
    max_data_dt = pd.to_datetime(ev_v["EventDate"].replace("", np.nan).dropna().max())
    fdt_ts = pd.to_datetime(pit_df["AnnualReportFilingDate"], errors="coerce")
    nar_ts = pd.to_datetime(pit_df["First_Narrow_EventDate"], errors="coerce")
    any_ts = pd.to_datetime(pit_df["First_AnyViol_EventDate"], errors="coerce")

    for months in (12, 24, 36):
        end_ts = fdt_ts + pd.DateOffset(months=months)
        matured = end_ts <= max_data_dt
        # Narrow annual FS within fixed horizon (right-censored = NaN if not matured!)
        hit_nar = (nar_ts > fdt_ts) & (nar_ts <= end_ts)
        hit_any = (any_ts > fdt_ts) & (any_ts <= end_ts)
        pit_df[f"Y_Narrow_{months}m"] = np.where(matured, hit_nar.astype(float), np.nan)
        pit_df[f"Y_AnyViol_{months}m"] = np.where(matured, hit_any.astype(float), np.nan)

    # Fixed follow-up panel regression with strictly PIT scores
    pit_panel_regs = {}
    for target in ("Y_AnyViol_12m", "Y_AnyViol_24m", "Y_AnyViol_36m", "Y_Narrow_12m", "Y_Narrow_24m", "Y_Narrow_36m"):
        sub_t = pit_df.dropna(subset=[target, "PIT_Z_Dir", "PIT_Z_Int", "PIT_Z_PDir"] + CONTROLS)
        pit_panel_regs[target] = {
            "n_obs": int(len(sub_t)),
            "n_pos": int(sub_t[target].sum()),
            "years": sorted(sub_t["Year"].unique().tolist()),
        }
        for xm in ("PIT_Z_Dir", "PIT_Z_Int", "PIT_Z_PDir", "PIT_Z_PDir_Fwd"):
            r = eu.run_fe_ols(sub_t, target, [xm] + CONTROLS, fe_cols=["Stkcd", "Year"], cluster_col="Stkcd")
            pit_panel_regs[target][xm] = {
                "b": round(float(r["params"][xm]), 5),
                "t": round(float(r["tstats"][xm]), 2),
                "p": round(float(r["pvalues"][xm]), 4),
                "sig": eu.stars(float(r["pvalues"][xm])),
            }

    # Out-of-sample rolling predictions (2021-2023 for 24m; 2021-2024 for 12m)
    oos_results = [
        eval_pit_oos(pit_df, "Y_AnyViol_24m", [2021, 2022, 2023], "AllClean", False),
        eval_pit_oos(pit_df, "Y_AnyViol_24m", [2021, 2022, 2023], "UnInquired", True),
        eval_pit_oos(pit_df, "Y_Narrow_24m", [2021, 2022, 2023], "AllClean", False),
        eval_pit_oos(pit_df, "Y_Narrow_24m", [2021, 2022, 2023], "UnInquired", True),
        eval_pit_oos(pit_df, "Y_AnyViol_12m", [2021, 2022, 2023, 2024], "AllClean", False),
        eval_pit_oos(pit_df, "Y_Narrow_12m", [2021, 2022, 2023, 2024], "AllClean", False),
    ]

    # =========================================================================
    # Write JSON & Markdown Gate 2 Report
    # =========================================================================
    full_out = {
        "runtime_sec": round(time.time() - t0, 2),
        "max_violation_event_date": str(max_data_dt.date()),
        "geometry_centering_comparison": geom_summary,
        "tau_sensitivity": tau_sens,
        "fixed_m5_sensitivity": fixed_m_res,
        "regression_ablations": reg_ablation_rows,
        "placebo_group_a_matched_perm": placebo_a_summary,
        "excess_over_pseudo_a": excess_over_pseudo_res,
        "placebo_group_b_own_nonrisk": placebo_b_summary,
        "self_reuse_2x2": self_reuse_2x2,
        "audit_2017_v1_vs_v2": audit_2017_gap,
        "pit_fixed_followup_fe_regs": pit_panel_regs,
        "pit_oos_evaluation": oos_results,
    }
    (OUT_DIR / "phase1_geometry_placebo_pit_summary.json").write_text(
        json.dumps(full_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# Phase 1（Go/No-Go 闸门 2）原始 BGE-M3 向量几何消融、伪配对安慰剂、自复制×风险变化与严格 PIT 回测报告",
        "",
        f"> 运行耗时：{full_out['runtime_sec']} s | 违规数据截止日：`{full_out['max_violation_event_date']}` | 严格只读访问 `_shared_data`",
        "",
        "## 一、中心化模式与几何符号反转核查（回应 P0-06 & P1-B）",
        "",
        "| 中心化方式 | $\\mathbf{M}'\\mathbf{p}<0$ 占比 | 原始零截断率 | 去投影零截断率 | `Raw_Dir` 均值 | `Raw_Int` 均值 | `Raw_PDir` 均值 | 反转率 (`Int < Dir`) | 反转率 (`PDir < Dir`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sname, gd in geom_summary.items():
        md.append(
            f"| {sname} | {gd['share_mp_negative']*100:.1f}% | {gd['share_pairs_zero_direct']*100:.1f}% | "
            f"{gd['share_pairs_zero_deboiled']*100:.1f}% | {gd['mean_Raw_Dir']:.4f} | {gd['mean_Raw_Int']:.4f} | "
            f"{gd['mean_Raw_PDir']:.4f} | **{gd['inversion_rate_Int_lt_Dir']*100:.2f}%** | **{gd['inversion_rate_PDir_lt_Dir']*100:.2f}%** |"
        )

    md += [
        "",
        "## 二、核心几何消融回归对比（Firm + Year FE，按中心化模式 × 宽/窄口径）",
        "",
        "| 中心化 | 因变量 | Direct (Sym) | Deboiled Int (Sym) | PureDir (Sym) | PureDir Fwd / Bwd (联合) | 同原始尺度 $\\Delta_{\\text{Int}}$ (t) | 同原始尺度 $\\Delta_{\\text{PDir}}$ (t) | PureDir 控共性与段数 (t) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    df_ra = pd.DataFrame(reg_ablation_rows)
    for sname in ("Joint_Centered", "Modality_Centered", "Uncentered_Raw"):
        for ycol in [t for t in ("AuditFail", "Fail_Viol", "V_Narrow_AnnualFS", "Fail_AnnualFS_Post", "V_Purely_NonAnnual_Only") if t in eval_targets]:
            sub_r = df_ra[(df_ra["scheme"] == sname) & (df_ra["ycol"] == ycol)].set_index("spec")
            def _fmt(sp):
                if sp not in sub_r.index:
                    return "—"
                r = sub_r.loc[sp]
                return f"{r['b']:+.4f}{r['sig']} ({r['t']:+.2f})"
            fb = sub_r.loc["Joint_PDir_Fwd_vs_Bwd"] if "Joint_PDir_Fwd_vs_Bwd" in sub_r.index else None
            fb_str = f"F:{fb['b']:+.4f}({fb['t']:+.2f}) / B:{fb['b_bwd']:+.4f}({fb['t_bwd']:+.2f})" if fb is not None else "—"
            md.append(
                f"| {sname} | `{ycol}` | {_fmt('Direct_Sym')} | {_fmt('Deboiled_Int_Sym')} | {_fmt('Deboiled_PureDir_Sym')} | "
                f"{fb_str} | {_fmt('HorseRace_RawScale_DeltaInt')} | {_fmt('HorseRace_RawScale_DeltaPDir')} | {_fmt('PureDir_Ctrl_BoilerplateAndSegCnt')} |"
            )

    md += [
        "",
        "## 三、伪配对安慰剂生死门（Modality_Centered，回应 P0-06 核心质疑）",
        "",
        "### 3.1 组 A：同年度 × 同行业 × 同主主题跨公司打乱 MD&A（25 次独立置换）",
        "",
        "| 因变量 | 指标 | 真实配对 $b$ (t) | 伪配对均值 $b$ (t) | 伪配对 95% 分位 $b$ | 伪配对 $\\ge$ 真实比例 | **超额净配对 (Real − PseudoA) $b$ (t)** |",
        "| :--- | :--- | :---: | :---: | :---: | ---: | :---: |",
    ]
    for y in placebo_targets:
        for xm in placebo_metrics:
            pa = placebo_a_summary[y][xm]
            ex_k = xm.replace("Z_", "Z_Excess_")
            ex = excess_over_pseudo_res[y][ex_k]
            md.append(
                f"| `{y}` | `{xm}` | {pa['real_b']:+.4f} ({pa['real_t']:+.2f}) | "
                f"{pa['pseudoA_mean_b']:+.4f} ({pa['pseudoA_mean_t']:+.2f}) | {pa['pseudoA_p95_b']:+.4f} | "
                f"{pa['share_pseudo_ge_real']*100:.1f}% | **{ex['b']:+.4f}{ex['sig']} ({ex['t']:+.2f})** |"
            )

    md += [
        "",
        "### 3.2 组 B：同公司非风险 MD&A 段落替换风险段落",
        "",
        "| 因变量 | `Z_Raw_Dir` | `Z_Raw_Int` | `Z_Raw_PDir` | `Z_Raw_Dir_Fwd` | `Z_Raw_PDir_Fwd` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for y in placebo_targets:
        cells = [f"{placebo_b_summary[y][xm]['b']:+.4f}{placebo_b_summary[y][xm]['sig']} ({placebo_b_summary[y][xm]['t']:+.2f})" for xm in placebo_metrics]
        md.append(f"| `{y}` | " + " | ".join(cells) + " |")

    md += [
        "",
        "## 四、客观风险变化 × 跨期同主题自复制 $2\\times 2$ 检验 & 2017 差距核查（回应 P0-07）",
        f"- 有上期同主题 KAM 的清洁样本：$N = {self_reuse_2x2['n_prior_same_topic_clean']:,}$，客观风险变化占比 {self_reuse_2x2['risk_change_rate']*100:.1f}%，余弦自复制均值 {self_reuse_2x2['mean_SelfCos']:.4f}，遮盖数字后文本 3-gram Jaccard 均值 {self_reuse_2x2['mean_SelfNumMaskedJac']:.4f}。",
        "",
        "| 因变量 | 余弦版: `Z_Raw_PDir` | 余弦版: `SelfCos` | 余弦版: `SelfCos × RiskChange` | 遮数字文本版: `SelfJac` | 遮数字文本版: `SelfJac × RiskChange` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for y, d in self_reuse_2x2["regressions"].items():
        cs, js = d["cos_spec"], d["num_masked_jac_spec"]
        md.append(
            f"| `{y}` | {cs['Z_Raw_PDir'][0]:+.4f} ({cs['Z_Raw_PDir'][1]:+.2f}) | "
            f"{cs['SelfCos'][0]:+.4f} ({cs['SelfCos'][1]:+.2f}) | **{cs['SelfCos_x_RC'][0]:+.4f} ({cs['SelfCos_x_RC'][1]:+.2f})** | "
            f"{js['SelfJac'][0]:+.4f} ({js['SelfJac'][1]:+.2f}) | **{js['SelfJac_x_RC'][0]:+.4f} ({js['SelfJac_x_RC'][1]:+.2f})** |"
        )

    md += [
        "",
        f"- **2017 年 v1 vs v2 差距核查**：`{audit_2017_gap}`",
        "",
        "## 五、严格 PIT 冻结参数与 12/24/36 个月固定随访检验（回应 P0-09）",
        "",
        "### 5.1 严格 PIT 指标在固定随访队列上的 Firm + Year FE 回归",
        "",
        "| 固定随访因变量 | 完整随访 $N$ (阳性数) | `PIT_Z_Dir` | `PIT_Z_Int` | `PIT_Z_PDir` | `PIT_Z_PDir_Fwd` |",
        "| :--- | ---: | :---: | :---: | :---: | :---: |",
    ]
    for tgt, d in pit_panel_regs.items():
        md.append(
            f"| `{tgt}` | {d['n_obs']:,} ({d['n_pos']:,}) | "
            f"{d['PIT_Z_Dir']['b']:+.4f}{d['PIT_Z_Dir']['sig']} ({d['PIT_Z_Dir']['t']:+.2f}) | "
            f"{d['PIT_Z_Int']['b']:+.4f}{d['PIT_Z_Int']['sig']} ({d['PIT_Z_Int']['t']:+.2f}) | "
            f"{d['PIT_Z_PDir']['b']:+.4f}{d['PIT_Z_PDir']['sig']} ({d['PIT_Z_PDir']['t']:+.2f}) | "
            f"{d['PIT_Z_PDir_Fwd']['b']:+.4f}{d['PIT_Z_PDir_Fwd']['sig']} ({d['PIT_Z_PDir_Fwd']['t']:+.2f}) |"
        )

    md += [
        "",
        "### 5.2 滚动样本外（OOS）固定复核名额排序增益",
        "",
        "| 场景与目标 | 模型 | 测试集 $N$ (阳性) | PR-AUC | Brier | Hits@100 (年均) | Prec@5% | Recall@5% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for oos in oos_results:
        for sname, m in oos["metrics"].items():
            md.append(
                f"| {oos['subset']} / `{oos['target']}` | `{sname}` | {m['n_test']:,} ({m['n_pos']:,}) | "
                f"{m['pr_auc']:.4f} | {m['brier']:.5f} | {m['mean_hits_at_100']:.2f} | "
                f"{m['mean_prec_at_5pct']*100:.2f}% | {m['mean_recall_at_5pct']*100:.2f}% |"
            )
        if oos["bootstrap_delta_pr_auc"]:
            md.append(f"  - 配对 Bootstrap $\\Delta$PR-AUC (vs ConvText): `{oos['bootstrap_delta_pr_auc']}`")

    (OUT_DIR / "phase1_geometry_placebo_pit_report.md").write_text("\n".join(md), encoding="utf-8")
    print("[Phase 1] Done! Report saved to results/tables_cn/phase1_geometry_placebo_pit_report.md.")


if __name__ == "__main__":
    main()
