"""Reusable econometric estimation and 《审计研究》 three-line table export utilities.

Implements Stata `reghdfe` / `ivreghdfe` / `biprobit` / `ebalance` / `psmatch2` equivalents in Python:
- High-dimensional FE OLS (`pyhdfe` singleton-dropping + firm-clustered small-sample SE)
- High-dimensional FE IV-2SLS with cluster-robust KP rk Wald F, KP rk LM, and Hansen J
- Panel Logit with firm-clustered SE and Average Marginal Effects (AME)
- Poirier (1980) Partially Observable Bivariate Probit MLE with firm-clustered sandwich SE
- Hainmueller (2012) Entropy Balancing (mean + variance matching)
- 1:1 Nearest-Neighbor Propensity Score Matching (caliper = 0.05)
- Fisher Permutation Test for subgroup coefficient differences
- Multi-format academic three-line table exporter (CSV, Markdown, LaTeX, RTF)
"""
from __future__ import annotations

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
    """Firm-clustered robust variance-covariance matrix with Stata reghdfe small-sample correction."""
    n, k = X.shape
    if weights is not None:
        w = weights.reshape(-1)
        XtWX = X.T @ (X * w[:, None])
        scores = X * (w * resid)[:, None]
    else:
        XtWX = X.T @ X
        scores = X * resid[:, None]

    XtWX_inv = np.linalg.pinv(XtWX)

    # Sum scores within each cluster
    cl_codes, cl_inv = np.unique(clusters, return_inverse=True)
    G = len(cl_codes)
    S = np.zeros((G, k), dtype=np.float64)
    np.add.at(S, cl_inv, scores)
    meat = S.T @ S

    # Stata reghdfe small-sample adjustment: (G / (G - 1)) * ((N - 1) / (N - k_fe - k))
    denom_dof = max(1, n - k_fe - k)
    scale = (G / max(1, G - 1)) * ((n - 1) / denom_dof)
    return scale * (XtWX_inv @ meat @ XtWX_inv)


def run_fe_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: Sequence[str],
    fe_cols: Sequence[str],
    cluster_col: str = "Stkcd_num",
    weight_col: Optional[str] = None,
) -> Dict[str, object]:
    """High-dimensional FE OLS / WLS matching Stata `reghdfe y x, absorb(fe) vce(cluster firm)`."""
    needed = list(dict.fromkeys([y_col, cluster_col] + list(x_cols) + list(fe_cols) + ([weight_col] if weight_col else [])))
    sub = df[needed].dropna().copy()
    if len(sub) < len(x_cols) + 10:
        raise ValueError(f"Insufficient observations ({len(sub)}) for {y_col}")

    ids = _encode_fe_ids(sub, fe_cols)
    weights = sub[weight_col].to_numpy(dtype=np.float64) if weight_col else None

    alg = pyhdfe.create(ids, drop_singletons=True)
    # Identify retained rows after singleton dropping
    keep_mask = np.ones(len(sub), dtype=bool)
    if getattr(alg, "_singleton_indices", None) is not None:
        keep_mask[alg._singleton_indices] = False

    sub_k = sub.loc[keep_mask].reset_index(drop=True)
    ids_k = _encode_fe_ids(sub_k, fe_cols)
    alg_k = pyhdfe.create(ids_k, drop_singletons=False)

    y_raw = sub_k[y_col].to_numpy(dtype=np.float64).reshape(-1, 1)
    X_raw = sub_k[list(x_cols)].to_numpy(dtype=np.float64)
    cl_arr = sub_k[cluster_col].to_numpy()
    w_k = sub_k[weight_col].to_numpy(dtype=np.float64) if weight_col else None

    # Drop zero-variance columns before demeaning
    M = np.hstack([y_raw, X_raw])
    if w_k is not None:
        M_dm = alg_k.residualize(M, weights=w_k.reshape(-1, 1))
    else:
        M_dm = alg_k.residualize(M)

    y_dm = M_dm[:, 0]
    X_dm = M_dm[:, 1:]

    # Detect collinear/absorbed columns (norm ~ 0 after demeaning)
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
    # Absorbed FE degrees of freedom (approximate exact: sum(unique levels) - (len(fe_cols) - 1))
    k_fe = int(alg_k.degrees)

    vcov = _cluster_vcov(Xa, resid, cl_arr, k_fe=k_fe, weights=w_k)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-30))
    G = int(len(np.unique(cl_arr)))
    tstats = beta / se
    pvals = 2.0 * stats.t.sf(np.abs(tstats), df=max(1, G - 1))

    # Overall R2 and Within R2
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
        "k_fe": k_fe,
        "r2": float(r2_total),
        "adj_r2": float(adj_r2),
        "r2_within": float(r2_within),
        "params": params_dict,
        "se": se_dict,
        "tstats": t_dict,
        "pvalues": p_dict,
    }


def run_fe_iv2sls(
    df: pd.DataFrame,
    y_col: str,
    endog_col: str,
    iv_cols: Sequence[str],
    exog_cols: Sequence[str],
    fe_cols: Sequence[str],
    cluster_col: str = "Stkcd_num",
) -> Dict[str, object]:
    """High-dimensional FE IV-2SLS matching Stata `ivreghdfe y exog (endog = ivs), absorb(fe) cluster(firm)`.

    Reports first-stage cluster-robust estimates, Kleibergen-Paap rk LM statistic,
    Kleibergen-Paap rk Wald F statistic, and Hansen J overidentification test.
    """
    needed = list(dict.fromkeys([y_col, endog_col, cluster_col] + list(iv_cols) + list(exog_cols) + list(fe_cols)))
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

    # Filter active exogenous controls
    w_norms = np.linalg.norm(W_raw, axis=0)
    w_act = np.where(w_norms > 1e-10)[0]
    W = W_raw[:, w_act]
    exog_active = [exog_cols[i] for i in w_act]

    # --- First stage: d ~ Z_excl + W ---
    Z_full = np.hstack([Z_excl, W])
    fs_beta, _, _, _ = np.linalg.lstsq(Z_full, d, rcond=None)
    fs_resid = d - Z_full @ fs_beta
    k_fs = Z_full.shape[1]
    fs_vcov = _cluster_vcov(Z_full, fs_resid, cl_arr, k_fe=k_fe)
    fs_se = np.sqrt(np.maximum(np.diag(fs_vcov), 1e-30))
    fs_t = fs_beta / fs_se
    fs_p = 2.0 * stats.t.sf(np.abs(fs_t), df=max(1, G - 1))

    # KP rk Wald F (for single endogenous variable = cluster-robust Wald F on excluded instruments)
    pi_z = fs_beta[:n_iv]
    V_z = fs_vcov[:n_iv, :n_iv]
    kp_wald_f = float((pi_z.T @ np.linalg.pinv(V_z) @ pi_z) / n_iv)

    # KP rk LM underidentification statistic (cluster-robust LM test of Z_excl orthogonalized wrt W)
    # Partial out W from d and Z_excl
    d_perp = d - W @ np.linalg.lstsq(W, d, rcond=None)[0]
    Z_perp = Z_excl - W @ np.linalg.lstsq(W, Z_excl, rcond=None)[0]
    g_lm = Z_perp * d_perp[:, None]
    S_lm = np.zeros((G, n_iv), dtype=np.float64)
    np.add.at(S_lm, cl_inv, g_lm)
    g_sum = np.sum(g_lm, axis=0)
    Omega_lm = S_lm.T @ S_lm
    kp_lm_stat = float(g_sum.T @ np.linalg.pinv(Omega_lm) @ g_sum)
    kp_lm_p = float(stats.chi2.sf(kp_lm_stat, df=n_iv))

    # --- Second stage: 2SLS (X = [d, W], Z = [Z_excl, W]) ---
    X = np.hstack([d.reshape(-1, 1), W])
    # Projection P_Z X = Z (Z'Z)^-1 Z' X
    Pz_X = Z_full @ np.linalg.lstsq(Z_full, X, rcond=None)[0]
    beta_2sls, _, _, _ = np.linalg.lstsq(Pz_X, y, rcond=None)
    u_2sls = y - X @ beta_2sls

    # Cluster-robust 2SLS variance: (X' Pz X)^-1 (Pz_X' Omega Pz_X) (X' Pz X)^-1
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

    # Hansen J overidentification test (valid when n_iv > 1)
    # Using exact 2-step cluster-robust GMM / orthogonalized excluded instruments
    if n_iv > 1:
        # Partial out W from y, d, Z_excl -> 2-step GMM J-stat
        y_perp = y - W @ np.linalg.lstsq(W, y, rcond=None)[0]
        # 1st-step residuals using 2SLS beta on d_perp
        u1 = y_perp - d_perp * beta_2sls[0]
        # Cluster-robust moment covariance S_hat = sum_g (Z_g' u_g)(Z_g' u_g)'
        Zu = Z_perp * u1[:, None]
        S_j = np.zeros((G, n_iv), dtype=np.float64)
        np.add.at(S_j, cl_inv, Zu)
        W_opt = np.linalg.pinv(S_j.T @ S_j)
        # 2-step efficient GMM beta on d_perp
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
        "first_stage": {
            "params": {k: float(v) for k, v in zip(fs_names, fs_beta)},
            "se": {k: float(v) for k, v in zip(fs_names, fs_se)},
            "tstats": {k: float(v) for k, v in zip(fs_names, fs_t)},
            "pvalues": {k: float(v) for k, v in zip(fs_names, fs_p)},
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
    needed = list(dict.fromkeys([y_col, cluster_col] + list(x_cols) + list(fe_cols)))
    sub = df[needed].dropna().copy().reset_index(drop=True)

    # Drop FE categories with zero outcome variation (perfect separation)
    for fc in fe_cols:
        grp_mean = sub.groupby(fc)[y_col].transform("mean")
        sub = sub[(grp_mean > 0) & (grp_mean < 1)].copy()
    sub = sub.reset_index(drop=True)

    X_num = sub[list(x_cols)].astype(float)
    active_x_cols = [c for c in x_cols if X_num[c].nunique(dropna=True) > 1]
    X_num = X_num[active_x_cols]
    dummies = []
    for fc in fe_cols:
        d = pd.get_dummies(sub[fc].astype(str), prefix=fc, drop_first=True, dtype=float)
        dummies.append(d)
    X_full = sm.add_constant(pd.concat([X_num] + dummies, axis=1), has_constant="add")
    y = sub[y_col].astype(float)

    model = sm.Logit(y, X_full)
    try:
        res = model.fit(
            method="newton",
            maxiter=100,
            disp=False,
            cov_type="cluster",
            cov_kwds={"groups": sub[cluster_col].to_numpy()},
        )
    except Exception:
        res = model.fit(
            method="bfgs",
            maxiter=300,
            disp=False,
            cov_type="cluster",
            cov_kwds={"groups": sub[cluster_col].to_numpy()},
        )

    # Compute AME and clustered SE via delta method for each x in x_cols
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
        # AME = mean(pdf * b_j)
        ame = float(np.mean(pdf * b_j))
        # Gradient of AME w.r.t. full parameter vector beta:
        # d(pdf * b_j)/dbeta = b_j * pdf*(1 - 2*p_hat) * X_i + e_j * pdf
        d_pdf = (pdf * (1.0 - 2.0 * p_hat))[:, None] * X_arr
        grad = np.mean(b_j * d_pdf, axis=0)
        grad[j] += float(np.mean(pdf))
        se_ame = float(np.sqrt(max(float(grad @ V @ grad), 1e-30)))
        z_ame = ame / se_ame
        p_ame = float(2.0 * stats.norm.sf(abs(z_ame)))

        ame_params[col] = ame
        ame_se[col] = se_ame
        ame_z[col] = z_ame
        ame_p[col] = p_ame

        se_c = float(np.sqrt(max(V[j, j], 1e-30)))
        coef_params[col] = float(b_j)
        coef_z[col] = float(b_j / se_c)
        coef_p[col] = float(2.0 * stats.norm.sf(abs(b_j / se_c)))

    return {
        "nobs": int(len(sub)),
        "n_clusters": int(sub[cluster_col].nunique()),
        "pseudo_r2": float(res.prsquared),
        "ame_params": ame_params,
        "ame_se": ame_se,
        "ame_z": ame_z,
        "ame_p": ame_p,
        "coef_params": coef_params,
        "coef_z": coef_z,
        "coef_p": coef_p,
    }


def _bvn_cdf(a: np.ndarray, b: np.ndarray, rho: float) -> np.ndarray:
    """Fast, vectorized Bivariate Standard Normal CDF Phi_2(a, b; rho) via Gauss-Legendre quadrature.

    Uses exact identity:
      Phi_2(a, b; rho) = Phi(a)*Phi(b) + int_0^rho phi_2(a, b; r) dr
    with 20-point Gauss-Legendre quadrature (accurate to < 1e-11 for |rho| <= 0.99).
    """
    nodes, weights = np.polynomial.legendre.leggauss(20)
    base = stats.norm.cdf(a) * stats.norm.cdf(b)
    if abs(rho) < 1e-12:
        return np.clip(base, 1e-12, 1.0 - 1e-12)
    # Transform nodes from [-1, 1] to [0, rho]
    r = 0.5 * rho * (nodes + 1.0)  # [20]
    w = 0.5 * rho * weights  # [20]
    # Broadcast a, b [N, 1] with r [1, 20]
    a2 = (a * a)[:, None]
    b2 = (b * b)[:, None]
    ab = (a * b)[:, None]
    one_m_r2 = 1.0 - r * r
    exponent = -(a2 - 2.0 * r[None, :] * ab + b2) / (2.0 * one_m_r2[None, :])
    integrand = np.exp(exponent) / (2.0 * np.pi * np.sqrt(one_m_r2[None, :]))
    val = base + integrand @ w
    return np.clip(val, 1e-12, 1.0 - 1e-12)


def run_poirier_biprobit(
    df: pd.DataFrame,
    y_col: str,
    x1_cols: Sequence[str],
    x2_cols: Sequence[str],
    cluster_col: str = "Stkcd_num",
    add_year_fe: bool = True,
) -> Dict[str, object]:
    """Poirier (1980) Partially Observable Bivariate Probit MLE with firm-clustered sandwich SE.

    Latent equations:
      Z_1* = X_1 beta_1 + e_1   (Audit Failure Occurrence / Misstatement Equation)
      Z_2* = X_2 beta_2 + e_2   (Regulatory Detection & Exposure Equation)
    Observed outcome:
      Y = 1{Z_1* > 0} * 1{Z_2* > 0},  (e_1, e_2) ~ BVN(0, 0, 1, 1, rho).
    """
    needed = list(dict.fromkeys([y_col, cluster_col, "Year"] + list(x1_cols) + list(x2_cols)))
    sub = df[needed].dropna().copy().reset_index(drop=True)

    # Standardize continuous regressors internally for rock-solid MLE convergence, then map back
    def _build_design(cols: Sequence[str]) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:
        mats, names, mus, sds = [np.ones((len(sub), 1))], ["const"], [0.0], [1.0]
        for c in cols:
            v = sub[c].to_numpy(dtype=np.float64)
            u = np.unique(v)
            if len(u) <= 2:
                mats.append(v.reshape(-1, 1))
                names.append(c)
                mus.append(0.0)
                sds.append(1.0)
            else:
                mu, sd = float(np.mean(v)), float(np.std(v))
                sd = sd if sd > 1e-8 else 1.0
                mats.append(((v - mu) / sd).reshape(-1, 1))
                names.append(c)
                mus.append(mu)
                sds.append(sd)
        if add_year_fe:
            yd = pd.get_dummies(sub["Year"].astype(int), prefix="yr", drop_first=True, dtype=float)
            for yc in yd.columns:
                mats.append(yd[yc].to_numpy(dtype=np.float64).reshape(-1, 1))
                names.append(yc)
                mus.append(0.0)
                sds.append(1.0)
        return np.hstack(mats), names, np.array(mus), np.array(sds)

    X1, names1, mu1, sd1 = _build_design(x1_cols)
    X2, names2, mu2, sd2 = _build_design(x2_cols)
    y = sub[y_col].to_numpy(dtype=np.float64)
    k1, k2 = X1.shape[1], X2.shape[1]

    # Warm-start from univariate Probits
    try:
        b1_init = sm.Probit(y, X1).fit(disp=False, maxiter=100).params
    except Exception:
        b1_init = np.zeros(k1)
    try:
        b2_init = sm.Probit(y, X2).fit(disp=False, maxiter=100).params
    except Exception:
        b2_init = np.zeros(k2)
    # Shift intercepts slightly upward since P(Y=1) = P(Z1>0, Z2>0) < P(Z1>0)
    b1_init = np.asarray(b1_init, dtype=np.float64).copy()
    b2_init = np.asarray(b2_init, dtype=np.float64).copy()
    b1_init[0] += 0.4
    b2_init[0] += 0.4
    theta0 = np.concatenate([b1_init, b2_init, [0.1]])

    def _ll_and_scores(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        b1 = theta[:k1]
        b2 = theta[k1 : k1 + k2]
        atanh_rho = float(np.clip(theta[-1], -2.2, 2.2))
        rho = float(np.tanh(atanh_rho))
        s_rho = float(np.sqrt(max(1.0 - rho * rho, 1e-12)))

        eta1 = np.clip(X1 @ b1, -8.0, 8.0)
        eta2 = np.clip(X2 @ b2, -8.0, 8.0)
        p11 = _bvn_cdf(eta1, eta2, rho)
        ll = y * np.log(p11) + (1.0 - y) * np.log(1.0 - p11)

        # Exact analytic derivatives of Phi_2(eta1, eta2; rho)
        dp_deta1 = stats.norm.pdf(eta1) * stats.norm.cdf((eta2 - rho * eta1) / s_rho)
        dp_deta2 = stats.norm.pdf(eta2) * stats.norm.cdf((eta1 - rho * eta2) / s_rho)
        dp_drho = np.exp(-(eta1 * eta1 - 2.0 * rho * eta1 * eta2 + eta2 * eta2) / (2.0 * s_rho * s_rho)) / (2.0 * np.pi * s_rho)
        dp_datanh = dp_drho * (1.0 - rho * rho)

        dll_dp = (y / p11) - ((1.0 - y) / (1.0 - p11))
        s1 = (dll_dp * dp_deta1)[:, None] * X1
        s2 = (dll_dp * dp_deta2)[:, None] * X2
        sr = (dll_dp * dp_datanh)[:, None]
        scores_mat = np.hstack([s1, s2, sr])
        return ll, scores_mat

    def _neg_ll_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        ll, scores_mat = _ll_and_scores(theta)
        return float(-np.sum(ll)), -np.sum(scores_mat, axis=0)

    res = optimize.minimize(
        _neg_ll_and_grad,
        theta0,
        jac=True,
        method="BFGS",
        options={"maxiter": 300, "gtol": 1e-4},
    )
    theta_hat = res.x
    p_dim = len(theta_hat)
    ll0, scores = _ll_and_scores(theta_hat)

    # Outer product of cluster scores & exact central-difference Hessian of -loglik at MLE
    scores_clean = np.clip(np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    cl_arr = sub[cluster_col].to_numpy()
    cl_codes, cl_inv = np.unique(cl_arr, return_inverse=True)
    G = len(cl_codes)
    S_cl = np.zeros((G, p_dim), dtype=np.float64)
    np.add.at(S_cl, cl_inv, scores_clean)
    meat = (G / max(1, G - 1)) * (S_cl.T @ S_cl)

    # Exact central-difference Hessian of -loglik from exact analytic gradient (O(h^2), avoids BFGS secant noise)
    eps_h = 1e-5
    H_num = np.zeros((p_dim, p_dim), dtype=np.float64)
    for j in range(p_dim):
        ej = np.zeros(p_dim, dtype=np.float64)
        ej[j] = eps_h
        _, gp = _neg_ll_and_grad(theta_hat + ej)
        _, gm = _neg_ll_and_grad(theta_hat - ej)
        H_num[:, j] = (gp - gm) / (2.0 * eps_h)
    H_num = 0.5 * (H_num + H_num.T)

    H_inv = None
    hess_source = "bhhh_fallback"
    if np.all(np.isfinite(H_num)):
        try:
            min_eig = float(np.min(np.linalg.eigvalsh(H_num)))
            if np.isfinite(min_eig) and min_eig > 1e-6:
                cand = np.linalg.inv(H_num)
                if np.all(np.isfinite(cand)):
                    H_inv = cand
                    hess_source = "exact_numeric"
        except np.linalg.LinAlgError:
            H_inv = None
    if H_inv is None:
        # Fallback to ridge-stabilized BHHH information matrix if log-likelihood is locally flat or ill-conditioned
        bhhh = scores_clean.T @ scores_clean
        reg = max(1e-4, 1e-6 * float(np.trace(bhhh)) / max(1, p_dim))
        try:
            H_inv = np.linalg.solve(bhhh + reg * np.eye(p_dim), np.eye(p_dim))
        except np.linalg.LinAlgError:
            H_inv = np.diag(1.0 / np.maximum(np.diag(bhhh), 1e-4))
    vcov = H_inv @ meat @ H_inv
    se_std = np.sqrt(np.maximum(np.diag(vcov), 1e-30))

    # Map standardized slopes back to original variable scale
    b1_orig = theta_hat[:k1] / sd1
    se1_orig = se_std[:k1] / sd1
    z1 = b1_orig / se1_orig
    p1 = 2.0 * stats.norm.sf(np.abs(z1))

    b2_orig = theta_hat[k1 : k1 + k2] / sd2
    se2_orig = se_std[k1 : k1 + k2] / sd2
    z2 = b2_orig / se2_orig
    p2 = 2.0 * stats.norm.sf(np.abs(z2))

    rho_hat = float(np.tanh(np.clip(theta_hat[-1], -2.2, 2.2)))
    se_rho = float((1.0 - rho_hat ** 2) * se_std[-1])
    z_rho = rho_hat / max(se_rho, 1e-12)
    p_rho = float(2.0 * stats.norm.sf(abs(z_rho)))

    return {
        "nobs": int(len(sub)),
        "n_clusters": G,
        "converged": bool(res.success),
        "hess_source": hess_source,
        "loglik": float(np.sum(ll0)),
        "rho": rho_hat,
        "rho_z": float(z_rho),
        "rho_p": p_rho,
        "eq1_occurrence": {
            "params": {k: float(v) for k, v in zip(names1, b1_orig)},
            "se": {k: float(v) for k, v in zip(names1, se1_orig)},
            "zstats": {k: float(v) for k, v in zip(names1, z1)},
            "pvalues": {k: float(v) for k, v in zip(names1, p1)},
        },
        "eq2_detection": {
            "params": {k: float(v) for k, v in zip(names2, b2_orig)},
            "se": {k: float(v) for k, v in zip(names2, se2_orig)},
            "zstats": {k: float(v) for k, v in zip(names2, z2)},
            "pvalues": {k: float(v) for k, v in zip(names2, p2)},
        },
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

    # Standardize covariates for numerical stability
    mu_all = np.mean(X_raw, axis=0)
    sd_all = np.where(np.std(X_raw, axis=0) > 1e-8, np.std(X_raw, axis=0), 1.0)
    X_std = (X_raw - mu_all) / sd_all

    # Build moment matrix C: first moments + optional second moments (for non-binary cols)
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

    # Dual convex minimization: min_Z log(mean(exp(-C_c @ Z))) + target @ Z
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
    w_c = w_c / np.mean(w_c)  # normalize control weights to mean 1 (same total mass as control N)
    # Scale control weights so sum(w_c) == sum(t_mask) (standard ebalance convention)
    w_c = w_c * (np.sum(t_mask) / np.sum(w_c))

    weights = pd.Series(np.nan, index=df.index, dtype=float)
    w_sub = np.ones(len(sub), dtype=float)
    w_sub[c_mask] = w_c
    weights.loc[sub.index] = w_sub

    # Balance summary table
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
) -> Tuple[pd.Index, pd.DataFrame]:
    """1:1 Nearest-Neighbor Propensity Score Matching with caliper (with replacement / common support)."""
    sub = df[[treat_col] + list(cov_cols)].dropna().copy()
    X = sub[list(cov_cols)].to_numpy(dtype=np.float64)
    mu, sd = X.mean(axis=0), np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Xs = (X - mu) / sd
    D = sub[treat_col].to_numpy(dtype=int)

    clf = LogisticRegression(max_iter=500, C=10.0)
    clf.fit(Xs, D)
    ps = clf.predict_proba(Xs)[:, 1]
    sub["_ps"] = ps

    t_df = sub[sub[treat_col] == 1]
    c_df = sub[sub[treat_col] == 0]

    tree = cKDTree(c_df[["_ps"]].to_numpy())
    dists, idxs = tree.query(t_df[["_ps"]].to_numpy(), k=1)
    valid = dists <= caliper

    matched_t_idx = t_df.index[valid]
    matched_c_idx = c_df.index[idxs[valid]]
    matched_indices = matched_t_idx.append(matched_c_idx)

    # Balance summary
    bal_rows = []
    for col in cov_cols:
        vt_pre = t_df[col].to_numpy()
        vc_pre = c_df[col].to_numpy()
        vt_post = sub.loc[matched_t_idx, col].to_numpy()
        vc_post = sub.loc[matched_c_idx, col].to_numpy()
        sd_pool = float(np.sqrt(0.5 * (np.var(vt_pre) + np.var(vc_pre)))) or 1.0
        bal_rows.append({
            "Variable": col,
            "StdDiff_Pre_Pct": (np.mean(vt_pre) - np.mean(vc_pre)) / sd_pool * 100.0,
            "StdDiff_PSM_Pct": (np.mean(vt_post) - np.mean(vc_post)) / sd_pool * 100.0,
        })
    return matched_indices, pd.DataFrame(bal_rows)


def fisher_permutation_diff_test(
    df: pd.DataFrame,
    group_col: str,
    y_col: str,
    x_focus: str,
    x_cols: Sequence[str],
    fe_cols: Sequence[str],
    cluster_col: str = "Stkcd_num",
    n_perm: int = 300,
    seed: int = 42,
) -> Tuple[float, float]:
    """Fisher permutation test (b_high - b_low) across two groups with fast pre-demeaned Frisch-Waugh projection."""
    needed = list(dict.fromkeys([y_col, group_col, cluster_col] + list(x_cols) + list(fe_cols)))
    sub = df[needed].dropna().copy().reset_index(drop=True)
    g = sub[group_col].to_numpy(dtype=int)

    # Observed difference using exact run_fe_ols in each subgroup
    r1 = run_fe_ols(sub[g == 1], y_col, x_cols, fe_cols, cluster_col)
    r0 = run_fe_ols(sub[g == 0], y_col, x_cols, fe_cols, cluster_col)
    obs_diff = r1["params"][x_focus] - r0["params"][x_focus]

    # Fast demeaned Frisch-Waugh residualization for permutation null distribution
    # (Permuting firm-level group assignment preserves panel cluster structure!)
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
    X_other = X_dm[:, other_idx]
    # Keep active controls
    act = np.where(np.linalg.norm(X_other, axis=0) > 1e-10)[0]
    Xo = X_other[:, act]
    # Partial out Xo from y_dm and x_focus
    y_fw = y_dm - Xo @ np.linalg.lstsq(Xo, y_dm, rcond=None)[0]
    x_fw = X_dm[:, focus_idx] - Xo @ np.linalg.lstsq(Xo, X_dm[:, focus_idx], rcond=None)[0]

    # Permute group labels:
    # - For predominantly firm-level indicators (within-firm mismatch < 5%, e.g. Big4),
    #   permute firm-level modal labels to preserve firm-cluster structure.
    # - For time-varying indicators (e.g. Loss, High_Analyst, High_Enforce, Auditor_IndSpec),
    #   collapsing to firm mode severely shrinks the g==1 subgroup (e.g. halving Loss==1);
    #   instead permute g_k within each Year stratum (if Year present, else globally) so exact
    #   subgroup sample sizes N1 and N0 are preserved in every draw (matching Stata `bdiff`).
    firms, firm_inv = np.unique(sub_k[cluster_col].to_numpy(), return_inverse=True)
    g_k = sub_k[group_col].to_numpy(dtype=int)
    firm_g = np.array([int(np.round(np.mean(g_k[firm_inv == f]))) for f in range(len(firms))])
    within_mismatch = float(np.mean(g_k != firm_g[firm_inv]))
    use_firm_block = (within_mismatch < 0.05) and (0 < int(firm_g.sum()) < len(firm_g))
    year_strata: Optional[List[np.ndarray]] = None
    if not use_firm_block and "Year" in sub_k.columns:
        yr_vals = sub_k["Year"].to_numpy()
        year_strata = [np.where(yr_vals == y)[0] for y in np.unique(yr_vals)]

    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        if use_firm_block:
            perm_fg = rng.permutation(firm_g)
            pg = perm_fg[firm_inv]
        elif year_strata is not None:
            pg = g_k.copy()
            for idx_y in year_strata:
                pg[idx_y] = rng.permutation(g_k[idx_y])
        else:
            pg = rng.permutation(g_k)
        m1 = pg == 1
        m0 = pg == 0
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
            # Signed 16-bit unicode escape for RTF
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

    # 1. CSV (UTF-8 with BOM for seamless Excel Chinese rendering)
    df_tbl.to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")

    # 2. Markdown
    cols = list(df_tbl.columns)
    md_lines = [f"### {title}", ""]
    md_lines.append("| " + " | ".join(str(c) for c in cols) + " |")
    md_lines.append("| " + " | ".join([":---"] + [":---:" for _ in cols[1:]]) + " |")
    for _, row in df_tbl.iterrows():
        md_lines.append("| " + " | ".join(str(row[c]).replace("|", "\\|") if pd.notna(row[c]) else "" for c in cols) + " |")
    md_lines.extend(["", f"> {note}", ""])
    (out_dir / f"{stem}.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 3. LaTeX (booktabs three-line table)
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

    # 4. RTF (Word-ready 《审计研究》 three-line table)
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
