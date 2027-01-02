"""Reusable econometric estimation and three-line academic table export utilities (v3.0).

Implements Stata `reghdfe` / `ivreghdfe` / `clogit` / `ebalance` / `psmatch2` equivalents in Python
with full audit-trail metadata (sample-key SHA-256, switcher counts, within-FE SD, LPM OOB rate):
- High-dimensional FE OLS / WLS (`pyhdfe` singleton-dropping + 1-way or 2-way Cameron-Gelbach-Miller clustering)
- High-dimensional FE IV-2SLS with cluster-robust KP rk Wald F, KP rk LM, Hansen J, Reduced Form & Anderson-Rubin 95% CI
- Panel Logit with firm-clustered SE and Average Marginal Effects (AME)
- Exact Chamberlain (1980) Conditional Fixed-Effects Logit (`clogit`) with firm-clustered sandwich SE
- Tie-corrected Mann-Whitney U + firm-clustered univariate mean/proportion difference test
- Hainmueller (2012) Entropy Balancing (mean + variance matching)
- Fixed 1:1 PSM (without replacement OR unique control rows with frequency weights — ZERO duplicate-row inflation)
- Cluster-robust Pooled Interaction + Fully-Interacted Stacked Difference Test (preserving cross-group firm clustering)
- Benjamini-Hochberg (FDR) and Holm-Bonferroni family-wise multiple-testing p-value adjustments
- Multi-format academic three-line table exporter (CSV, Markdown, LaTeX, RTF)
"""
from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyhdfe
import statsmodels.api as sm
from scipy import optimize, stats
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=RuntimeWarning)


def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def fmt_coef(val: float, p: float, digits: int = 4) -> str:
    if not np.isfinite(val):
        return ""
    return f"{val:.{digits}f}{stars(p)}"


def fmt_tstat(t: float, digits: int = 2) -> str:
    if not np.isfinite(t):
        return ""
    return f"({t:.{digits}f})"


def winsorize_series(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    valid = s.dropna()
    if len(valid) < 10:
        return s
    ql, qh = float(valid.quantile(lo)), float(valid.quantile(hi))
    return s.clip(lower=ql, upper=qh)


def _sample_key_hash(df: pd.DataFrame) -> str:
    if "Stkcd" in df.columns and "Year" in df.columns:
        keys = sorted(f"{s}_{int(y)}" for s, y in zip(df["Stkcd"].astype(str), df["Year"]))
    else:
        keys = sorted(str(i) for i in df.index)
    return hashlib.sha256("|".join(keys).encode("utf-8")).hexdigest()[:16]


def _encode_fe_ids(df: pd.DataFrame, fe_cols: Sequence[str]) -> np.ndarray:
    cols = []
    for c in fe_cols:
        codes = pd.Categorical(df[c]).codes
        cols.append(codes.astype(np.int64))
    return np.column_stack(cols)


def _cluster_vcov(
    X: np.ndarray,
    resid: np.ndarray,
    clusters: np.ndarray,
    k_fe: int = 0,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Cluster-robust variance-covariance matrix with Stata reghdfe small-sample correction."""
    n, k = X.shape
    if weights is not None:
        w = weights.reshape(-1)
        XtWX = X.T @ (X * w[:, None])
        scores = X * (w * resid)[:, None]
    else:
        XtWX = X.T @ X
        scores = X * resid[:, None]

    XtWX_inv = np.linalg.pinv(XtWX)

    cl_codes, cl_inv = np.unique(clusters, return_inverse=True)
    G = len(cl_codes)
    S = np.zeros((G, k), dtype=np.float64)
    np.add.at(S, cl_inv, scores)
    meat = S.T @ S

    denom_dof = max(1, n - k_fe - k)
    scale = (G / max(1, G - 1)) * ((n - 1) / denom_dof)
    return scale * (XtWX_inv @ meat @ XtWX_inv)


def _twoway_cluster_vcov(
    X: np.ndarray,
    resid: np.ndarray,
    cl1: np.ndarray,
    cl2: np.ndarray,
    k_fe: int = 0,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Cameron-Gelbach-Miller (2011) two-way cluster-robust VCOV with PSD eigen-flooring."""
    V1 = _cluster_vcov(X, resid, cl1, k_fe=k_fe, weights=weights)
    V2 = _cluster_vcov(X, resid, cl2, k_fe=k_fe, weights=weights)
    cl12 = np.array([f"{a}__{b}" for a, b in zip(cl1, cl2)])
    V12 = _cluster_vcov(X, resid, cl12, k_fe=k_fe, weights=weights)
    V_2way = V1 + V2 - V12
    # Enforce positive semi-definiteness (CGM standard eigen-truncation)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (V_2way + V_2way.T))
    if np.any(eigvals < 0):
        V_2way = eigvecs @ np.diag(np.maximum(eigvals, 0.0)) @ eigvecs.T
    g_min = int(min(len(np.unique(cl1)), len(np.unique(cl2))))
    return V_2way, g_min


def run_fe_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: Sequence[str],
    fe_cols: Sequence[str],
    cluster_col: str = "Stkcd_num",
    weight_col: Optional[str] = None,
    cluster_col2: Optional[str] = None,
) -> Dict[str, object]:
    """High-dimensional FE OLS / WLS matching Stata `reghdfe y x, absorb(fe) vce(cluster c1 [c2])`."""
    extra_id = [c for c in ("Stkcd", "Year") if c in df.columns]
    needed = list(
        dict.fromkeys(
            [y_col, cluster_col]
            + ([cluster_col2] if cluster_col2 else [])
            + list(x_cols)
            + list(fe_cols)
            + ([weight_col] if weight_col else [])
            + extra_id
        )
    )
    sub = df[needed].dropna().copy()
    if len(sub) < len(x_cols) + 10:
        raise ValueError(f"Insufficient observations ({len(sub)}) for {y_col}")

    ids = _encode_fe_ids(sub, fe_cols)
    alg = pyhdfe.create(ids, drop_singletons=True)
    keep_mask = np.ones(len(sub), dtype=bool)
    n_singletons = 0
    if getattr(alg, "_singleton_indices", None) is not None:
        si = np.asarray(alg._singleton_indices)
        keep_mask[si] = False
        n_singletons = int(np.sum(si)) if si.dtype == bool else int(len(si))

    sub_k = sub.loc[keep_mask].reset_index(drop=True)
    ids_k = _encode_fe_ids(sub_k, fe_cols)
    alg_k = pyhdfe.create(ids_k, drop_singletons=False)

    y_raw = sub_k[y_col].to_numpy(dtype=np.float64).reshape(-1, 1)
    X_raw = sub_k[list(x_cols)].to_numpy(dtype=np.float64)
    cl_arr = sub_k[cluster_col].to_numpy()
    w_k = sub_k[weight_col].to_numpy(dtype=np.float64) if weight_col else None

    M = np.hstack([y_raw, X_raw])
    if w_k is not None:
        M_dm = alg_k.residualize(M, weights=w_k.reshape(-1, 1))
    else:
        M_dm = alg_k.residualize(M)

    y_dm = M_dm[:, 0]
    X_dm = M_dm[:, 1:]

    col_norms = np.linalg.norm(X_dm, axis=0)
    active_idx = np.where(col_norms > 1e-10)[0]
    active_names = [x_cols[i] for i in active_idx]
    Xa = X_dm[:, active_idx]

    if w_k is not None:
        sw = np.sqrt(w_k)
        beta, _, _, _ = np.linalg.lstsq(Xa * sw[:, None], y_dm * sw, rcond=None)
    else:
        beta, _, _, _ = np.linalg.lstsq(Xa, y_dm, rcond=None)

    resid = y_dm - Xa @ beta
    k_fe = int(alg_k.degrees)

    if cluster_col2 is not None:
        cl2_arr = sub_k[cluster_col2].to_numpy()
        vcov, G_dof = _twoway_cluster_vcov(Xa, resid, cl_arr, cl2_arr, k_fe=k_fe, weights=w_k)
        G = int(len(np.unique(cl_arr)))
    else:
        vcov = _cluster_vcov(Xa, resid, cl_arr, k_fe=k_fe, weights=w_k)
        G = int(len(np.unique(cl_arr)))
        G_dof = G

    se = np.sqrt(np.maximum(np.diag(vcov), 1e-30))
    tstats = beta / se
    pvals = 2.0 * stats.t.sf(np.abs(tstats), df=max(1, G_dof - 1))

    if w_k is not None:
        y_bar = np.average(y_raw[:, 0], weights=w_k)
        sst_tot = float(np.sum(w_k * (y_raw[:, 0] - y_bar) ** 2))
        sst_w = float(np.sum(w_k * y_dm ** 2))
        ssr = float(np.sum(w_k * resid ** 2))
    else:
        sst_tot = float(np.sum((y_raw[:, 0] - np.mean(y_raw[:, 0])) ** 2))
        sst_w = float(np.sum(y_dm ** 2))
        ssr = float(np.sum(resid ** 2))

    n = len(sub_k)
    k_act = len(active_idx)
    r2_total = 1.0 - ssr / max(sst_tot, 1e-30)
    r2_within = 1.0 - ssr / max(sst_w, 1e-30)
    adj_r2 = 1.0 - (1.0 - r2_total) * (n - 1) / max(1, n - k_fe - k_act)

    # Diagnostic metadata (Astra P0-11 & P1-C 09)
    y_vec = y_raw[:, 0]
    y_hat = y_vec - resid
    uniq_y = np.unique(y_vec)
    is_binary_y = len(uniq_y) <= 2 and set(uniq_y.tolist()).issubset({0.0, 1.0})
    n_events = int(np.sum(y_vec == 1.0)) if is_binary_y else -1
    oob_rate = float(np.mean((y_hat < 0.0) | (y_hat > 1.0))) if is_binary_y else np.nan
    if is_binary_y:
        cl_means = pd.Series(y_vec).groupby(cl_arr).mean()
        n_switchers = int(((cl_means > 0.0) & (cl_means < 1.0)).sum())
    else:
        n_switchers = -1
    x0_within_sd = float(np.std(X_dm[:, 0], ddof=1)) if X_dm.shape[1] > 0 else np.nan

    params_dict = {c: np.nan for c in x_cols}
    se_dict = {c: np.nan for c in x_cols}
    t_dict = {c: np.nan for c in x_cols}
    p_dict = {c: np.nan for c in x_cols}
    for name, b, s, t, p in zip(active_names, beta, se, tstats, pvals):
        params_dict[name] = float(b)
        se_dict[name] = float(s)
        t_dict[name] = float(t)
        p_dict[name] = float(p)

    return {
        "nobs": n,
        "n_clusters": G,
        "n_clusters_dof": G_dof,
        "n_singletons_dropped": n_singletons,
        "k_fe": k_fe,
        "n_events": n_events,
        "n_switchers": n_switchers,
        "mean_y": float(np.mean(y_vec)),
        "x0_within_sd": x0_within_sd,
        "oob_rate": oob_rate,
        "sample_key_sha256": _sample_key_hash(sub_k),
        "r2": float(r2_total),
        "adj_r2": float(adj_r2),
        "r2_within": float(r2_within),
        "params": params_dict,
        "se": se_dict,
        "tstats": t_dict,
        "pvalues": p_dict,
        "vcov_active": vcov,
        "active_names": active_names,
    }


def run_fe_iv2sls(
    df: pd.DataFrame,
    y_col: str,
    endog_col: str,
    iv_cols: Sequence[str],
    exog_cols: Sequence[str],
    fe_cols: Sequence[str],
    cluster_col: str = "Stkcd_num",
    compute_ar_ci: bool = True,
) -> Dict[str, object]:
    """High-dimensional FE IV-2SLS matching Stata `ivreghdfe` with OLS benchmark,
    Reduced Form, KP rk LM, KP rk Wald F, Hansen J, and Anderson-Rubin 95% confidence set.
    """
    extra_id = [c for c in ("Stkcd", "Year") if c in df.columns]
    needed = list(
        dict.fromkeys([y_col, endog_col, cluster_col] + list(iv_cols) + list(exog_cols) + list(fe_cols) + extra_id)
    )
    sub = df[needed].dropna().copy()
    ids = _encode_fe_ids(sub, fe_cols)
    alg = pyhdfe.create(ids, drop_singletons=True)
    keep_mask = np.ones(len(sub), dtype=bool)
    if getattr(alg, "_singleton_indices", None) is not None:
        keep_mask[alg._singleton_indices] = False

    sub_k = sub.loc[keep_mask].reset_index(drop=True)
    ids_k = _encode_fe_ids(sub_k, fe_cols)
    alg_k = pyhdfe.create(ids_k, drop_singletons=False)
    k_fe = int(alg_k.degrees)

    all_vars = [y_col, endog_col] + list(iv_cols) + list(exog_cols)
    M = sub_k[all_vars].to_numpy(dtype=np.float64)
    M_dm = alg_k.residualize(M)

    y = M_dm[:, 0]
    d = M_dm[:, 1]
    n_iv = len(iv_cols)
    Z_excl = M_dm[:, 2 : 2 + n_iv]
    W_raw = M_dm[:, 2 + n_iv :]
    cl_arr = sub_k[cluster_col].to_numpy()
    cl_codes, cl_inv = np.unique(cl_arr, return_inverse=True)
    G = len(cl_codes)
    n = len(sub_k)

    w_norms = np.linalg.norm(W_raw, axis=0)
    w_act = np.where(w_norms > 1e-10)[0]
    W = W_raw[:, w_act]
    exog_active = [exog_cols[i] for i in w_act]

    # --- Same-sample OLS benchmark ---
    X_ols = np.hstack([d.reshape(-1, 1), W])
    ols_beta, _, _, _ = np.linalg.lstsq(X_ols, y, rcond=None)
    ols_resid = y - X_ols @ ols_beta
    ols_vcov = _cluster_vcov(X_ols, ols_resid, cl_arr, k_fe=k_fe)
    ols_se0 = float(np.sqrt(max(ols_vcov[0, 0], 1e-30)))
    ols_t0 = float(ols_beta[0] / ols_se0)
    ols_p0 = float(2.0 * stats.t.sf(abs(ols_t0), df=max(1, G - 1)))

    # --- First stage: d ~ Z_excl + W ---
    Z_full = np.hstack([Z_excl, W])
    fs_beta, _, _, _ = np.linalg.lstsq(Z_full, d, rcond=None)
    fs_resid = d - Z_full @ fs_beta
    fs_vcov = _cluster_vcov(Z_full, fs_resid, cl_arr, k_fe=k_fe)
    fs_se = np.sqrt(np.maximum(np.diag(fs_vcov), 1e-30))
    fs_t = fs_beta / fs_se
    fs_p = 2.0 * stats.t.sf(np.abs(fs_t), df=max(1, G - 1))

    # --- Reduced form: y ~ Z_excl + W ---
    rf_beta, _, _, _ = np.linalg.lstsq(Z_full, y, rcond=None)
    rf_resid = y - Z_full @ rf_beta
    rf_vcov = _cluster_vcov(Z_full, rf_resid, cl_arr, k_fe=k_fe)
    rf_se = np.sqrt(np.maximum(np.diag(rf_vcov), 1e-30))
    rf_t = rf_beta / rf_se
    rf_p = 2.0 * stats.t.sf(np.abs(rf_t), df=max(1, G - 1))

    pi_z = fs_beta[:n_iv]
    V_z = fs_vcov[:n_iv, :n_iv]
    kp_wald_f = float((pi_z.T @ np.linalg.pinv(V_z) @ pi_z) / n_iv)

    d_perp = d - W @ np.linalg.lstsq(W, d, rcond=None)[0]
    y_perp = y - W @ np.linalg.lstsq(W, y, rcond=None)[0]
    Z_perp = Z_excl - W @ np.linalg.lstsq(W, Z_excl, rcond=None)[0]
    g_lm = Z_perp * d_perp[:, None]
    S_lm = np.zeros((G, n_iv), dtype=np.float64)
    np.add.at(S_lm, cl_inv, g_lm)
    g_sum = np.sum(g_lm, axis=0)
    Omega_lm = S_lm.T @ S_lm
    kp_lm_stat = float(g_sum.T @ np.linalg.pinv(Omega_lm) @ g_sum)
    kp_lm_p = float(stats.chi2.sf(kp_lm_stat, df=n_iv))

    # --- Second stage: 2SLS ---
    X = np.hstack([d.reshape(-1, 1), W])
    Pz_X = Z_full @ np.linalg.lstsq(Z_full, X, rcond=None)[0]
    beta_2sls, _, _, _ = np.linalg.lstsq(Pz_X, y, rcond=None)
    u_2sls = y - X @ beta_2sls

    k_ss = X.shape[1]
    XtPzX_inv = np.linalg.pinv(Pz_X.T @ X)
    scores_ss = Pz_X * u_2sls[:, None]
    S_ss = np.zeros((G, k_ss), dtype=np.float64)
    np.add.at(S_ss, cl_inv, scores_ss)
    meat_ss = S_ss.T @ S_ss
    denom_dof = max(1, n - k_fe - k_ss)
    scale_ss = (G / max(1, G - 1)) * ((n - 1) / denom_dof)
    vcov_ss = scale_ss * (XtPzX_inv @ meat_ss @ XtPzX_inv)
    se_ss = np.sqrt(np.maximum(np.diag(vcov_ss), 1e-30))
    t_ss = beta_2sls / se_ss
    p_ss = 2.0 * stats.t.sf(np.abs(t_ss), df=max(1, G - 1))

    # --- Anderson-Rubin weak-IV-robust Wald test at H0: beta=0 and 95% AR confidence set ---
    def _ar_stat(b0: float) -> float:
        e0 = y_perp - b0 * d_perp
        Zu = Z_perp * e0[:, None]
        S_ar = np.zeros((G, n_iv), dtype=np.float64)
        np.add.at(S_ar, cl_inv, Zu)
        m_vec = np.sum(Zu, axis=0)
        Om = (G / max(1, G - 1)) * (S_ar.T @ S_ar)
        return float(m_vec.T @ np.linalg.pinv(Om) @ m_vec)

    ar_chi2_0 = _ar_stat(0.0)
    ar_p_0 = float(stats.chi2.sf(ar_chi2_0, df=n_iv))
    ar_ci95 = [np.nan, np.nan]
    if compute_ar_ci:
        crit = float(stats.chi2.ppf(0.95, df=n_iv))
        b_hat = float(beta_2sls[0])
        span = max(0.25, 6.0 * float(se_ss[0]))
        grid = np.linspace(b_hat - span, b_hat + span, 201)
        accepted = [float(g) for g in grid if _ar_stat(float(g)) <= crit]
        if accepted:
            ar_ci95 = [round(min(accepted), 4), round(max(accepted), 4)]

    # --- Hansen J ---
    if n_iv > 1:
        u1 = y_perp - d_perp * beta_2sls[0]
        Zu = Z_perp * u1[:, None]
        S_j = np.zeros((G, n_iv), dtype=np.float64)
        np.add.at(S_j, cl_inv, Zu)
        W_opt = np.linalg.pinv(S_j.T @ S_j)
        Zd = Z_perp.T @ d_perp
        Zy = Z_perp.T @ y_perp
        beta_gmm = float((Zd.T @ W_opt @ Zy) / max(float(Zd.T @ W_opt @ Zd), 1e-30))
        u_gmm = y_perp - d_perp * beta_gmm
        g_j = Z_perp.T @ u_gmm
        hansen_j = float(g_j.T @ W_opt @ g_j)
        hansen_j_p = float(stats.chi2.sf(hansen_j, df=n_iv - 1))
    else:
        hansen_j = np.nan
        hansen_j_p = np.nan

    fs_names = list(iv_cols) + exog_active
    ss_names = [endog_col] + exog_active

    return {
        "nobs": n,
        "n_clusters": G,
        "k_fe": k_fe,
        "sample_key_sha256": _sample_key_hash(sub_k),
        "ols_same_sample": {
            "b": float(ols_beta[0]),
            "se": ols_se0,
            "t": ols_t0,
            "p": ols_p0,
        },
        "first_stage": {
            "params": {k: float(v) for k, v in zip(fs_names, fs_beta)},
            "se": {k: float(v) for k, v in zip(fs_names, fs_se)},
            "tstats": {k: float(v) for k, v in zip(fs_names, fs_t)},
            "pvalues": {k: float(v) for k, v in zip(fs_names, fs_p)},
        },
        "reduced_form": {
            "params": {k: float(v) for k, v in zip(fs_names, rf_beta)},
            "se": {k: float(v) for k, v in zip(fs_names, rf_se)},
            "tstats": {k: float(v) for k, v in zip(fs_names, rf_t)},
            "pvalues": {k: float(v) for k, v in zip(fs_names, rf_p)},
        },
        "second_stage": {
            "params": {k: float(v) for k, v in zip(ss_names, beta_2sls)},
            "se": {k: float(v) for k, v in zip(ss_names, se_ss)},
            "tstats": {k: float(v) for k, v in zip(ss_names, t_ss)},
            "pvalues": {k: float(v) for k, v in zip(ss_names, p_ss)},
        },
        "kp_lm_stat": kp_lm_stat,
        "kp_lm_p": kp_lm_p,
        "kp_wald_f": kp_wald_f,
        "ar_chi2_zero": ar_chi2_0,
        "ar_p_zero": ar_p_0,
        "ar_ci95": ar_ci95,
        "hansen_j": hansen_j,
        "hansen_j_p": hansen_j_p,
    }


def run_logit_ame(
    df: pd.DataFrame,
    y_col: str,
    x_cols: Sequence[str],
    fe_cols: Sequence[str] = ("CSRC_Major", "Year"),
    cluster_col: str = "Stkcd_num",
) -> Dict[str, object]:
    """Panel Logit with Industry & Year FE, firm-clustered SE, and Average Marginal Effects (AME)."""
    extra_id = [c for c in ("Stkcd", "Year") if c in df.columns]
    needed = list(dict.fromkeys([y_col, cluster_col] + list(x_cols) + list(fe_cols) + extra_id))
    sub = df[needed].dropna().copy().reset_index(drop=True)
    n_init = len(sub)

    for fc in fe_cols:
        grp_mean = sub.groupby(fc)[y_col].transform("mean")
        sub = sub[(grp_mean > 0) & (grp_mean < 1)].copy()
    sub = sub.reset_index(drop=True)

    X_num = sub[list(x_cols)].astype(float)
    active_x_cols = [c for c in x_cols if X_num[c].nunique(dropna=True) > 1]
    X_num = X_num[active_x_cols]
    dummies = [pd.get_dummies(sub[fc].astype(str), prefix=fc, drop_first=True, dtype=float) for fc in fe_cols]
    X_full = sm.add_constant(pd.concat([X_num] + dummies, axis=1), has_constant="add")
    y = sub[y_col].astype(float)

    model = sm.Logit(y, X_full)
    try:
        res = model.fit(
            method="newton", maxiter=100, disp=False,
            cov_type="cluster", cov_kwds={"groups": sub[cluster_col].to_numpy()},
        )
    except Exception:
        res = model.fit(
            method="bfgs", maxiter=300, disp=False,
            cov_type="cluster", cov_kwds={"groups": sub[cluster_col].to_numpy()},
        )

    p_hat = np.asarray(res.predict(X_full), dtype=np.float64)
    pdf = p_hat * (1.0 - p_hat)
    params = np.asarray(res.params, dtype=np.float64)
    V = np.asarray(res.cov_params(), dtype=np.float64)
    X_arr = X_full.to_numpy(dtype=np.float64)
    col_names = list(X_full.columns)

    ame_params, ame_se, ame_z, ame_p = {}, {}, {}, {}
    coef_params, coef_z, coef_p = {}, {}, {}
    for col in x_cols:
        if col not in col_names:
            ame_params[col] = ame_se[col] = ame_z[col] = ame_p[col] = np.nan
            coef_params[col] = coef_z[col] = coef_p[col] = np.nan
            continue
        j = col_names.index(col)
        b_j = params[j]
        ame = float(np.mean(pdf * b_j))
        d_pdf = (pdf * (1.0 - 2.0 * p_hat))[:, None] * X_arr
        grad = np.mean(b_j * d_pdf, axis=0)
        grad[j] += float(np.mean(pdf))
        se_ame = float(np.sqrt(max(float(grad @ V @ grad), 1e-30)))
        z_ame = ame / se_ame
        p_ame = float(2.0 * stats.norm.sf(abs(z_ame)))

        ame_params[col], ame_se[col], ame_z[col], ame_p[col] = ame, se_ame, z_ame, p_ame
        se_c = float(np.sqrt(max(V[j, j], 1e-30)))
        coef_params[col], coef_z[col], coef_p[col] = float(b_j), float(b_j / se_c), float(2.0 * stats.norm.sf(abs(b_j / se_c)))

    return {
        "nobs": int(len(sub)),
        "n_dropped_separation": int(n_init - len(sub)),
        "n_clusters": int(sub[cluster_col].nunique()),
        "n_events": int(y.sum()),
        "sample_key_sha256": _sample_key_hash(sub),
        "pseudo_r2": float(res.prsquared),
        "ame_params": ame_params,
        "ame_se": ame_se,
        "ame_z": ame_z,
        "ame_p": ame_p,
        "coef_params": coef_params,
        "coef_z": coef_z,
        "coef_p": coef_p,
    }


def run_cond_logit_fe(
    df: pd.DataFrame,
    y_col: str,
    x_cols: Sequence[str],
    group_col: str = "Stkcd_num",
    year_col: Optional[str] = "Year",
) -> Dict[str, object]:
    """Exact Chamberlain (1980) Conditional Fixed-Effects Logit (`clogit`) with group-clustered sandwich SE.

    Uses exact elementary-symmetric-polynomial recursion (stable in log-space) for small-T panels (T <= 12).
    Note (Astra P0-11): reports conditional log-odds slopes (NOT unconditional population AME).
    """
    needed = list(dict.fromkeys([y_col, group_col] + ([year_col] if year_col else []) + list(x_cols)))
    sub = df[needed].dropna().copy().reset_index(drop=True)

    # Keep only switcher groups (0 < sum(y_i) < T_i)
    g_stats = sub.groupby(group_col)[y_col].agg(["sum", "count"])
    switch_groups = g_stats[(g_stats["sum"] > 0) & (g_stats["sum"] < g_stats["count"])].index
    sub = sub[sub[group_col].isin(switch_groups)].copy().reset_index(drop=True)
    if len(sub) < 50:
        raise ValueError(f"Insufficient switcher observations ({len(sub)}) for Conditional Logit on {y_col}")

    X_base = sub[list(x_cols)].astype(float)
    active_x = [c for c in x_cols if X_base[c].nunique(dropna=True) > 1]
    X_parts = [X_base[active_x]]
    if year_col is not None and sub[year_col].nunique() > 1:
        X_parts.append(pd.get_dummies(sub[year_col].astype(int), prefix="yr", drop_first=True, dtype=float))
    X_df = pd.concat(X_parts, axis=1)
    names = list(X_df.columns)
    X_raw = X_df.to_numpy(dtype=np.float64)
    # Standardize internally for fast Newton/BFGS convergence
    sds = np.where(X_raw.std(axis=0) > 1e-8, X_raw.std(axis=0), 1.0)
    Xs = X_raw / sds
    y_all = sub[y_col].to_numpy(dtype=np.int64)

    # Pre-split per group
    groups_data: List[Tuple[np.ndarray, np.ndarray, int]] = []
    for _, idxs in sub.groupby(group_col, sort=False).indices.items():
        idx_arr = np.asarray(idxs, dtype=int)
        yg = y_all[idx_arr]
        groups_data.append((Xs[idx_arr], yg, int(yg.sum())))

    p = Xs.shape[1]

    def _logsumexp_pair(a: float, b: float) -> float:
        m = max(a, b)
        if m == -np.inf:
            return -np.inf
        return m + np.log(np.exp(a - m) + np.exp(b - m))

    def _group_ll_and_grad(Xg: np.ndarray, yg: np.ndarray, k: int, beta: np.ndarray) -> Tuple[float, np.ndarray]:
        T = Xg.shape[0]
        eta = np.clip(Xg @ beta, -25.0, 25.0)
        # Forward DP for log elementary symmetric polynomials F[t, j] = log e_j(exp(eta[:t]))
        F = np.full((T + 1, k + 1), -np.inf, dtype=np.float64)
        F[0, 0] = 0.0
        for t in range(1, T + 1):
            et = eta[t - 1]
            F[t, 0] = 0.0
            jmax = min(t, k)
            for j in range(1, jmax + 1):
                F[t, j] = _logsumexp_pair(F[t - 1, j], F[t - 1, j - 1] + et)
        log_Z = F[T, k]
        ll = float(np.dot(yg, eta) - log_Z)

        # Backward DP for exact marginal inclusion probabilities P(Y_t=1 | sum Y = k)
        B = np.full((T + 2, k + 1), -np.inf, dtype=np.float64)
        B[T + 1, 0] = 0.0
        for t in range(T, 0, -1):
            et = eta[t - 1]
            B[t, 0] = 0.0
            jmax = min(T - t + 1, k)
            for j in range(1, jmax + 1):
                B[t, j] = _logsumexp_pair(B[t + 1, j], B[t + 1, j - 1] + et)

        p_marg = np.zeros(T, dtype=np.float64)
        for t in range(1, T + 1):
            # log sum_{a+b=k-1} exp(F[t-1,a] + B[t+1,b])
            acc = -np.inf
            for a in range(0, min(t - 1, k - 1) + 1):
                b = (k - 1) - a
                if b <= T - t and np.isfinite(F[t - 1, a]) and np.isfinite(B[t + 1, b]):
                    acc = _logsumexp_pair(acc, F[t - 1, a] + B[t + 1, b])
            p_marg[t - 1] = np.exp(eta[t - 1] + acc - log_Z)

        grad = Xg.T @ (yg - p_marg)
        return ll, grad

    def _neg_ll_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        tot_ll = 0.0
        tot_g = np.zeros(p, dtype=np.float64)
        for Xg, yg, k in groups_data:
            ll_g, g_g = _group_ll_and_grad(Xg, yg, k, beta)
            tot_ll += ll_g
            tot_g += g_g
        return -tot_ll, -tot_g

    res = optimize.minimize(_neg_ll_grad, np.zeros(p), jac=True, method="BFGS", options={"maxiter": 250, "gtol": 1e-5})
    b_hat = res.x
    # Group-clustered sandwich SE via exact numeric Hessian of -loglik
    G = len(groups_data)
    S_g = np.zeros((G, p), dtype=np.float64)
    ll_final = 0.0
    for gi, (Xg, yg, k) in enumerate(groups_data):
        ll_g, g_g = _group_ll_and_grad(Xg, yg, k, b_hat)
        ll_final += ll_g
        S_g[gi] = g_g
    meat = (G / max(1, G - 1)) * (S_g.T @ S_g)

    eps_h = 1e-5
    H = np.zeros((p, p), dtype=np.float64)
    for j in range(p):
        ej = np.zeros(p)
        ej[j] = eps_h
        _, gp = _neg_ll_grad(b_hat + ej)
        _, gm = _neg_ll_grad(b_hat - ej)
        H[:, j] = (gp - gm) / (2.0 * eps_h)
    H = 0.5 * (H + H.T)
    H_inv = np.linalg.pinv(H)
    vcov = H_inv @ meat @ H_inv
    se_s = np.sqrt(np.maximum(np.diag(vcov), 1e-30))

    b_orig = b_hat / sds
    se_orig = se_s / sds
    z_orig = b_orig / se_orig
    p_orig = 2.0 * stats.norm.sf(np.abs(z_orig))

    return {
        "nobs": int(len(sub)),
        "n_switcher_firms": G,
        "n_events": int(y_all.sum()),
        "converged": bool(res.success),
        "loglik": float(ll_final),
        "params": {k: float(v) for k, v in zip(names, b_orig)},
        "se": {k: float(v) for k, v in zip(names, se_orig)},
        "zstats": {k: float(v) for k, v in zip(names, z_orig)},
        "pvalues": {k: float(v) for k, v in zip(names, p_orig)},
    }


def run_univariate_tie_corrected(
    df: pd.DataFrame,
    var: str,
    group_col: str,
    cluster_col: str = "Stkcd_num",
) -> Dict[str, float]:
    """Exact Welch t-test, firm-clustered difference test, and tie-corrected Mann-Whitney U z-test."""
    sub = df[[var, group_col, cluster_col]].dropna().copy()
    g1 = sub.loc[sub[group_col] == 1, var].to_numpy(dtype=float)
    g0 = sub.loc[sub[group_col] == 0, var].to_numpy(dtype=float)
    mean1, mean0 = float(np.mean(g1)), float(np.mean(g0))
    diff = mean1 - mean0
    t_welch, p_welch = stats.ttest_ind(g1, g0, equal_var=False)

    # Firm-clustered OLS: y = a + b * group_col
    X = np.column_stack([np.ones(len(sub)), sub[group_col].to_numpy(dtype=float)])
    y = sub[var].to_numpy(dtype=float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ b
    V_cl = _cluster_vcov(X, resid, sub[cluster_col].to_numpy(), k_fe=0)
    se_cl = float(np.sqrt(max(V_cl[1, 1], 1e-30)))
    G = int(sub[cluster_col].nunique())
    t_cl = float(b[1] / se_cl)
    p_cl = float(2.0 * stats.t.sf(abs(t_cl), df=max(1, G - 1)))

    # Exact tie-corrected Mann-Whitney U z-statistic
    u_stat, p_mwu = stats.mannwhitneyu(g1, g0, alternative="two-sided", use_continuity=True, method="asymptotic")
    n1, n0 = len(g1), len(g0)
    N = n1 + n0
    all_vals = np.concatenate([g1, g0])
    _, counts = np.unique(all_vals, return_counts=True)
    tie_term = float(np.sum(counts.astype(float) ** 3 - counts.astype(float)))
    mu_u = 0.5 * n1 * n0
    var_u = (n1 * n0 / 12.0) * ((N + 1.0) - tie_term / max(N * (N - 1.0), 1.0))
    sd_u = float(np.sqrt(max(var_u, 1e-30)))
    z_mwu_tie = float((u_stat - mu_u) / sd_u)

    return {
        "n_low": int(n0),
        "n_high": int(n1),
        "mean_low": mean0,
        "mean_high": mean1,
        "diff": diff,
        "t_welch": float(t_welch),
        "p_welch": float(p_welch),
        "t_cluster": t_cl,
        "p_cluster": p_cl,
        "med_low": float(np.median(g0)),
        "med_high": float(np.median(g1)),
        "z_mwu_tie": z_mwu_tie,
        "p_mwu_tie": float(p_mwu),
    }


def compute_entropy_balancing_weights(
    df: pd.DataFrame,
    treat_col: str,
    cov_cols: Sequence[str],
    match_variance: bool = True,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Hainmueller (2012) Entropy Balancing: reweight control units to match treated mean (and variance)."""
    sub = df[[treat_col] + list(cov_cols)].dropna().copy()
    D = sub[treat_col].to_numpy(dtype=int)
    X_raw = sub[list(cov_cols)].to_numpy(dtype=np.float64)

    mu_all = np.mean(X_raw, axis=0)
    sd_all = np.where(np.std(X_raw, axis=0) > 1e-8, np.std(X_raw, axis=0), 1.0)
    X_std = (X_raw - mu_all) / sd_all

    C_list = [X_std]
    if match_variance:
        non_bin = [j for j in range(X_raw.shape[1]) if len(np.unique(X_raw[:, j])) > 2]
        if non_bin:
            C_list.append(X_std[:, non_bin] ** 2)
    C = np.hstack(C_list)

    t_mask = D == 1
    c_mask = D == 0
    C_t = C[t_mask]
    C_c = C[c_mask]
    target = np.mean(C_t, axis=0)

    def _dual(z: np.ndarray) -> Tuple[float, np.ndarray]:
        eta = np.clip(-C_c @ z, -40.0, 40.0)
        m_eta = float(np.max(eta))
        exp_e = np.exp(eta - m_eta)
        sum_e = float(np.sum(exp_e))
        val = m_eta + np.log(sum_e / len(C_c)) + float(target @ z)
        w = exp_e / sum_e
        grad = target - (w @ C_c)
        return val, grad

    res = optimize.minimize(_dual, np.zeros(C.shape[1]), jac=True, method="BFGS", options={"maxiter": 500, "gtol": 1e-7})
    eta_opt = np.clip(-C_c @ res.x, -40.0, 40.0)
    w_c = np.exp(eta_opt - np.max(eta_opt))
    w_c = w_c * (np.sum(t_mask) / np.sum(w_c))

    weights = pd.Series(np.nan, index=df.index, dtype=float)
    w_sub = np.ones(len(sub), dtype=float)
    w_sub[c_mask] = w_c
    weights.loc[sub.index] = w_sub

    bal_rows = []
    for j, col in enumerate(cov_cols):
        vt = X_raw[t_mask, j]
        vc = X_raw[c_mask, j]
        mt = float(np.mean(vt))
        mc_pre = float(np.mean(vc))
        mc_post = float(np.average(vc, weights=w_c))
        sd_pool = float(np.sqrt(0.5 * (np.var(vt) + np.var(vc)))) or 1.0
        bal_rows.append({
            "Variable": col,
            "Treated_Mean": mt,
            "Control_Pre_Mean": mc_pre,
            "Control_EB_Mean": mc_post,
            "StdDiff_Pre_Pct": (mt - mc_pre) / sd_pool * 100.0,
            "StdDiff_EB_Pct": (mt - mc_post) / sd_pool * 100.0,
        })
    return weights, pd.DataFrame(bal_rows)


def run_psm_1to1(
    df: pd.DataFrame,
    treat_col: str,
    cov_cols: Sequence[str],
    caliper: float = 0.05,
    with_replacement: bool = False,
    seed: int = 42,
) -> Tuple[pd.Series, pd.DataFrame, Dict[str, object]]:
    """Fixed 1:1 Nearest-Neighbor Propensity Score Matching (ZERO duplicate-row inflation).

    - When `with_replacement=False` (default): greedy 1:1 matching without replacement on random order,
      returning weight=1.0 for matched treated & unique matched controls (NaN otherwise).
    - When `with_replacement=True`: matches each treated unit to nearest control within caliper and
      returns **unique** rows with frequency weight `_weight` (exact Stata `psmatch2` `[pw=_weight]`!).
    """
    needed = [treat_col] + list(cov_cols)
    sub = df[needed].dropna().copy()
    X = sub[list(cov_cols)].to_numpy(dtype=np.float64)
    mu, sd = X.mean(axis=0), np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Xs = (X - mu) / sd
    D = sub[treat_col].to_numpy(dtype=int)

    clf = LogisticRegression(max_iter=500, C=10.0, solver="lbfgs")
    clf.fit(Xs, D)
    ps = clf.predict_proba(Xs)[:, 1]
    sub["_ps"] = ps

    t_df = sub[sub[treat_col] == 1]
    c_df = sub[sub[treat_col] == 0]
    # Common support bounds
    cs_lo = max(float(t_df["_ps"].min()), float(c_df["_ps"].min()))
    cs_hi = min(float(t_df["_ps"].max()), float(c_df["_ps"].max()))
    t_cs = t_df[(t_df["_ps"] >= cs_lo) & (t_df["_ps"] <= cs_hi)]
    c_cs = c_df[(c_df["_ps"] >= cs_lo) & (c_df["_ps"] <= cs_hi)]

    weights = pd.Series(np.nan, index=df.index, dtype=float)
    matched_t_idx: List = []
    matched_c_idx: List = []

    if with_replacement:
        tree = cKDTree(c_cs[["_ps"]].to_numpy())
        dists, idxs = tree.query(t_cs[["_ps"]].to_numpy(), k=1)
        valid = dists <= caliper
        mt = t_cs.index[valid]
        mc = c_cs.index[idxs[valid]]
        matched_t_idx = list(mt)
        matched_c_idx = list(mc)
        weights.loc[mt] = 1.0
        c_counts = pd.Series(mc).value_counts()
        for ci, cnt in c_counts.items():
            weights.loc[ci] = float(cnt)
    else:
        rng = np.random.default_rng(seed)
        t_order = rng.permutation(len(t_cs))
        c_ps = c_cs["_ps"].to_numpy()
        c_idx_arr = c_cs.index.to_numpy()
        sort_c = np.argsort(c_ps)
        c_ps_sorted = c_ps[sort_c]
        c_idx_sorted = c_idx_arr[sort_c]
        used = np.zeros(len(c_ps_sorted), dtype=bool)
        t_ps = t_cs["_ps"].to_numpy()
        t_idx_arr = t_cs.index.to_numpy()

        for ti in t_order:
            p_val = t_ps[ti]
            pos = int(np.searchsorted(c_ps_sorted, p_val))
            # Expand left and right to find nearest unused control within caliper
            best_j = -1
            best_d = caliper + 1.0
            l_ptr = pos - 1
            while l_ptr >= 0 and (p_val - c_ps_sorted[l_ptr]) <= best_d:
                if not used[l_ptr]:
                    best_d = p_val - c_ps_sorted[l_ptr]
                    best_j = l_ptr
                    break
                l_ptr -= 1
            r_ptr = pos
            while r_ptr < len(c_ps_sorted) and (c_ps_sorted[r_ptr] - p_val) <= best_d:
                if not used[r_ptr]:
                    d_r = c_ps_sorted[r_ptr] - p_val
                    if d_r < best_d:
                        best_d = d_r
                        best_j = r_ptr
                    break
                r_ptr += 1
            if best_j >= 0 and best_d <= caliper:
                used[best_j] = True
                matched_t_idx.append(t_idx_arr[ti])
                matched_c_idx.append(c_idx_sorted[best_j])
        weights.loc[matched_t_idx] = 1.0
        weights.loc[matched_c_idx] = 1.0

    # Balance summary (using unique matched rows + exact frequency weights)
    w_valid = weights.dropna()
    c_w = w_valid.loc[w_valid.index.isin(c_df.index)]
    t_w = w_valid.loc[w_valid.index.isin(t_df.index)]
    bal_rows = []
    for col in cov_cols:
        vt_pre = t_df[col].to_numpy()
        vc_pre = c_df[col].to_numpy()
        vt_post = sub.loc[t_w.index, col].to_numpy()
        vc_post = sub.loc[c_w.index, col].to_numpy()
        sd_pool = float(np.sqrt(0.5 * (np.var(vt_pre) + np.var(vc_pre)))) or 1.0
        bal_rows.append({
            "Variable": col,
            "StdDiff_Pre_Pct": (np.mean(vt_pre) - np.mean(vc_pre)) / sd_pool * 100.0,
            "StdDiff_PSM_Pct": (np.average(vt_post, weights=t_w.to_numpy()) - np.average(vc_post, weights=c_w.to_numpy())) / sd_pool * 100.0,
        })

    c_w_arr = c_w.to_numpy()
    ess_c = float((c_w_arr.sum() ** 2) / max(np.sum(c_w_arr ** 2), 1e-12)) if len(c_w_arr) > 0 else 0.0
    diag = {
        "with_replacement": bool(with_replacement),
        "caliper": float(caliper),
        "caliper_scale": "probability",
        "common_support_range": [round(cs_lo, 4), round(cs_hi, 4)],
        "n_treated_matched": int(len(t_w)),
        "n_unique_controls": int(len(c_w)),
        "n_unique_total_rows": int(len(w_valid)),
        "max_control_weight": float(c_w_arr.max()) if len(c_w_arr) > 0 else 0.0,
        "ess_controls": round(ess_c, 1),
        "max_abs_smd_pre_pct": round(float(pd.DataFrame(bal_rows)["StdDiff_Pre_Pct"].abs().max()), 2),
        "max_abs_smd_post_pct": round(float(pd.DataFrame(bal_rows)["StdDiff_PSM_Pct"].abs().max()), 2),
    }
    return weights, pd.DataFrame(bal_rows), diag


def run_stacked_fully_interacted_diff(
    df: pd.DataFrame,
    group_col: str,
    y_col: str,
    x_focus: str,
    ctrl_cols: Sequence[str],
    fe_cols: Sequence[str],
    cluster_col: str = "Stkcd_num",
) -> Dict[str, object]:
    """Rigorous cross-group slope difference test on the EXACT same analysis sample (Astra P0-18):
    1. Subgroup regressions G==0 and G==1 (strictly dropping missing group_col, NEVER NaN->0!)
    2. Pooled single-interaction regression (y ~ x_focus + G + x_focus*G + ctrl | FE)
    3. Fully-interacted stacked regression (interacts every control AND every FE with G,
       clustered by original `cluster_col` across both groups so b_diff == b1 - b0 identically!).
    """
    extra_id = [c for c in ("Stkcd", "Year") if c in df.columns]
    ctrl_clean = [c for c in ctrl_cols if c != group_col and c != x_focus]
    needed = list(dict.fromkeys([y_col, group_col, x_focus, cluster_col] + ctrl_clean + list(fe_cols) + extra_id))
    sub = df[needed].dropna().copy().reset_index(drop=True)
    sub[group_col] = sub[group_col].astype(int)

    # 1. Subgroup regressions
    r0 = run_fe_ols(sub[sub[group_col] == 0], y_col, [x_focus] + ctrl_clean, fe_cols, cluster_col)
    r1 = run_fe_ols(sub[sub[group_col] == 1], y_col, [x_focus] + ctrl_clean, fe_cols, cluster_col)

    # 2. Pooled single-interaction regression on same sample
    sub["_x_int"] = sub[x_focus] * sub[group_col]
    r_pool = run_fe_ols(sub, y_col, [x_focus, group_col, "_x_int"] + ctrl_clean, fe_cols, cluster_col)

    # 3. Fully-interacted stacked model (reproduces subgroup slopes exactly with cross-group firm clustering!)
    stk = sub.copy()
    g_arr = stk[group_col].to_numpy(dtype=float)
    stacked_x = [x_focus, "_x_int"]
    for c in ctrl_clean:
        cname = f"_g_x_{c}"
        stk[cname] = stk[c].to_numpy(dtype=float) * g_arr
        stacked_x.extend([c, cname])
    stacked_fe = []
    for fc in fe_cols:
        f_g = f"_fe_{fc}_x_g"
        stk[f_g] = stk[fc].astype(str) + "__g" + stk[group_col].astype(str)
        stacked_fe.append(f_g)

    r_stack = run_fe_ols(stk, y_col, stacked_x, stacked_fe, cluster_col)

    return {
        "group_col": group_col,
        "y_col": y_col,
        "n_common": int(len(sub)),
        "r0": r0,
        "r1": r1,
        "pooled_int": {
            "nobs": int(r_pool["nobs"]),
            "b_base": float(r_pool["params"][x_focus]),
            "b_int": float(r_pool["params"]["_x_int"]),
            "se_int": float(r_pool["se"]["_x_int"]),
            "t_int": float(r_pool["tstats"]["_x_int"]),
            "p_int": float(r_pool["pvalues"]["_x_int"]),
        },
        "stacked_full_int": {
            "nobs": int(r_stack["nobs"]),
            "n_clusters": int(r_stack["n_clusters"]),
            "b_g0": float(r_stack["params"][x_focus]),
            "b_diff": float(r_stack["params"]["_x_int"]),
            "se_diff": float(r_stack["se"]["_x_int"]),
            "t_diff": float(r_stack["tstats"]["_x_int"]),
            "p_diff": float(r_stack["pvalues"]["_x_int"]),
            "ci95_diff": [
                float(r_stack["params"]["_x_int"] - 1.96 * r_stack["se"]["_x_int"]),
                float(r_stack["params"]["_x_int"] + 1.96 * r_stack["se"]["_x_int"]),
            ],
            "subgroup_raw_diff_check": float(r1["params"][x_focus] - r0["params"][x_focus]),
        },
    }


def benjamini_hochberg_adjust(pvals: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out.tolist()


def holm_bonferroni_adjust(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down family-wise adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    adj = np.maximum.accumulate(ranked * (m - np.arange(m)))
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out.tolist()


def fisher_permutation_diff_test(
    df: pd.DataFrame,
    group_col: str,
    y_col: str,
    x_focus: str,
    x_cols: Sequence[str],
    fe_cols: Sequence[str],
    cluster_col: str = "Stkcd_num",
    n_perm: int = 999,
    seed: int = 42,
) -> Tuple[float, float]:
    """Fixed firm-block Fisher permutation test (unified FW estimator for both obs & null; deprecated in favor of stacked test)."""
    needed = list(dict.fromkeys([y_col, group_col, cluster_col] + list(x_cols) + list(fe_cols)))
    sub = df[needed].dropna().copy().reset_index(drop=True)
    ids = _encode_fe_ids(sub, fe_cols)
    alg = pyhdfe.create(ids, drop_singletons=True)
    keep = np.ones(len(sub), dtype=bool)
    if getattr(alg, "_singleton_indices", None) is not None:
        keep[alg._singleton_indices] = False
    sub_k = sub.loc[keep].reset_index(drop=True)
    ids_k = _encode_fe_ids(sub_k, fe_cols)
    alg_k = pyhdfe.create(ids_k, drop_singletons=False)

    M = sub_k[[y_col] + list(x_cols)].to_numpy(dtype=np.float64)
    M_dm = alg_k.residualize(M)
    y_dm = M_dm[:, 0]
    X_dm = M_dm[:, 1:]
    focus_idx = list(x_cols).index(x_focus)
    other_idx = [i for i in range(X_dm.shape[1]) if i != focus_idx]
    Xo = X_dm[:, other_idx]
    act = np.where(np.linalg.norm(Xo, axis=0) > 1e-10)[0]
    Xo = Xo[:, act]
    y_fw = y_dm - Xo @ np.linalg.lstsq(Xo, y_dm, rcond=None)[0]
    x_fw = X_dm[:, focus_idx] - Xo @ np.linalg.lstsq(Xo, X_dm[:, focus_idx], rcond=None)[0]

    g_k = sub_k[group_col].to_numpy(dtype=int)
    m1_obs, m0_obs = (g_k == 1), (g_k == 0)
    b1_obs = float(np.dot(x_fw[m1_obs], y_fw[m1_obs]) / max(np.dot(x_fw[m1_obs], x_fw[m1_obs]), 1e-30))
    b0_obs = float(np.dot(x_fw[m0_obs], y_fw[m0_obs]) / max(np.dot(x_fw[m0_obs], x_fw[m0_obs]), 1e-30))
    obs_diff = b1_obs - b0_obs

    # Always permute whole firm trajectories to preserve panel cluster structure!
    firm_groups = [np.asarray(idxs, dtype=int) for idxs in sub_k.groupby(cluster_col, sort=False).indices.values()]
    firm_g_vecs = [g_k[idxs] for idxs in firm_groups]
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        # Swap entire firm trajectories across firms of matching length, or randomize firm-level sign
        perm_idx = rng.permutation(len(firm_groups))
        pg = np.empty_like(g_k)
        for dst_i, src_i in enumerate(perm_idx):
            dst_pos = firm_groups[dst_i]
            src_vec = firm_g_vecs[src_i]
            if len(src_vec) == len(dst_pos):
                pg[dst_pos] = src_vec
            else:
                pg[dst_pos] = int(np.round(np.mean(src_vec)))
        m1, m0 = (pg == 1), (pg == 0)
        if not m1.any() or not m0.any():
            continue
        b1 = float(np.dot(x_fw[m1], y_fw[m1]) / max(np.dot(x_fw[m1], x_fw[m1]), 1e-30))
        b0 = float(np.dot(x_fw[m0], y_fw[m0]) / max(np.dot(x_fw[m0], x_fw[m0]), 1e-30))
        if abs(b1 - b0) >= abs(obs_diff):
            exceed += 1
    p_perm = (exceed + 1) / (n_perm + 1)
    return float(obs_diff), float(p_perm)


def _escape_tex(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def _escape_rtf(s: str) -> str:
    out = []
    for ch in str(s):
        code = ord(ch)
        if ch in ("\\", "{", "}"):
            out.append("\\" + ch)
        elif code < 128:
            out.append(ch)
        else:
            u = code if code < 32768 else code - 65536
            out.append(f"\\u{u}?")
    return "".join(out)


def export_academic_table(
    df_tbl: pd.DataFrame,
    out_dir: Path,
    stem: str,
    title: str,
    note: str = "注：括号内为公司层面聚类稳健 t/z 统计量；*、**、*** 分别表示在 10%、5%、1% 水平上显著。",
) -> None:
    """Export a three-line academic table simultaneously as CSV, Markdown, LaTeX (.tex), and Word RTF (.rtf)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_tbl.to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")

    cols = list(df_tbl.columns)
    md_lines = [f"### {title}", ""]
    md_lines.append("| " + " | ".join(str(c) for c in cols) + " |")
    md_lines.append("| " + " | ".join([":---"] + [":---:" for _ in cols[1:]]) + " |")
    for _, row in df_tbl.iterrows():
        md_lines.append("| " + " | ".join(str(row[c]).replace("|", "\\|") if pd.notna(row[c]) else "" for c in cols) + " |")
    md_lines.extend(["", f"> {note}", ""])
    (out_dir / f"{stem}.md").write_text("\n".join(md_lines), encoding="utf-8")

    align = "l" + "c" * (len(cols) - 1)
    tex_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        f"\\caption{{{_escape_tex(title)}}}",
        f"\\label{{tab:{stem}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(_escape_tex(c) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df_tbl.iterrows():
        vals = [_escape_tex(row[c]) if pd.notna(row[c]) else "" for c in cols]
        tex_lines.append(" & ".join(vals) + " \\\\")
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        f"\\begin{{tablenotes}}\\footnotesize\\item {_escape_tex(note)}\\end{{tablenotes}}",
        "\\end{table}",
        "",
    ])
    (out_dir / f"{stem}.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    ncols = len(cols)
    col_w = max(1400, int(9200 / max(1, ncols)))
    cellx = [2600] + [2600 + col_w * i for i in range(1, ncols)]
    rtf_lines = [
        "{\\rtf1\\ansi\\ansicpg936\\deff0{\\fonttbl{\\f0\\fnil\\fcharset134 SimSun;}{\\f1\\fnil Times New Roman;}}",
        "\\fs21\\f0",
        f"\\pard\\qc\\b {_escape_rtf(title)}\\b0\\par",
        "\\pard\\par",
    ]
    for r_idx, row_vals in enumerate([cols] + [
        [str(row[c]) if pd.notna(row[c]) else "" for c in cols] for _, row in df_tbl.iterrows()
    ]):
        is_header = (r_idx == 0)
        is_last = (r_idx == len(df_tbl))
        row_def = "\\trowd\\trgaph108\\trqc"
        for c_i, x in enumerate(cellx):
            borders = ""
            if is_header:
                borders += "\\clbrdrt\\brdrs\\brdrw20\\clbrdrb\\brdrs\\brdrw10"
            if is_last:
                borders += "\\clbrdrb\\brdrs\\brdrw20"
            row_def += f"{borders}\\cellx{x}"
        cells = []
        for c_i, v in enumerate(row_vals):
            al = "\\ql" if c_i == 0 else "\\qc"
            txt = f"\\b {_escape_rtf(v)}\\b0" if is_header else _escape_rtf(v)
            cells.append(f"\\pard\\intbl{al} {txt}\\cell")
        rtf_lines.append(row_def + "".join(cells) + "\\row")
    rtf_lines.append(f"\\pard\\ql\\fs18 {_escape_rtf(note)}\\par}}")
    (out_dir / f"{stem}.rtf").write_text("\n".join(rtf_lines), encoding="utf-8")
