"""Fair Out-of-Time baselines for Track E (`E1: DeBoil-EDL`).

Includes:
- `LogisticBaseline`: L2-regularized logistic regression on 38-d tabular features
  (uses scikit-learn if installed, otherwise falls back cleanly to SciPy L-BFGS-B).
- `XGBoostBaseline`: XGBoost classifier on 38-d tabular features (`Bao et al., 2020`-style).
- `XGBoostPlatt`: `XGBoostBaseline` + 2-parameter monotonic Platt calibration fitted
  strictly on 2022 Val (exact rank preservation, fair ECE comparison).
- `LightGBMBaseline`: LightGBM classifier on 38-d tabular features.
- `TextOnlyMLPBaseline`: Lightweight PyTorch MLP on masked mean-pooled `e_mda`,
  `e_kam_spec`, and `(rho_self_mean, rho_peer_mean)`.
- `ConcatMLP`: Multimodal residual MLP concatenating 38-d tabular (`x_fin + x_gov`)
  and 2,050-d pooled text features (paired with 2022 Val Platt calibration).
- `CrossAttnMM`: HAN / Cross-Attention multimodal baseline (`Craja et al., 2020` /
  `Wang et al., 2023` paradigm) using standard row-sum-to-1 Softmax MD&A-to-KAM
  cross-attention (no Null-Sink, no Yager fusion, safe zero-vector fallback for `L_k=0`).
- `UMARStyleDempster`: UMAR-style independent 3-view evidential baseline (`Wang et al.,
  2026` paradigm) with three independently trained Dirichlet view networks (`text`,
  `fin`, `gov`) statically combined via classical Dempster's rule (dividing by `1 - K`)
  at inference time, exposing fused uncertainty `u_demp` for conflict-collapse contrast.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def probs_to_logits_np(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Strictly monotonic probability-to-logit conversion in float64."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def dempster_fuse_np(
    b0_list: Sequence[np.ndarray],
    b1_list: Sequence[np.ndarray],
    u_list: Sequence[np.ndarray],
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy synchronous classical Dempster's rule (dividing by `1 - K`) with NaN safety.

    Computes the exact permutation-invariant V-view Dempster combination over binary
    Subjective Logic opinions `(b0, b1, u)`:
        m_raw(0) = prod_v (b0_v + u_v) - prod_v u_v
        m_raw(1) = prod_v (b1_v + u_v) - prod_v u_v
        m_raw(u) = prod_v u_v
        K_total  = 1 - [m_raw(0) + m_raw(1) + m_raw(u)]
    and renormalizes by `1 - K_total`. Under total conflict (`1 - K_total < eps`),
    falls back cleanly to finite mass-conserving `(0, 0, 1)` without NaNs.
    """
    if not (len(b0_list) == len(b1_list) == len(u_list)) or len(b0_list) == 0:
        raise ValueError("Expected non-empty equal-length view belief lists.")

    first = np.asarray(b0_list[0], dtype=np.float64)
    prod_b0_u = np.ones_like(first, dtype=np.float64)
    prod_b1_u = np.ones_like(first, dtype=np.float64)
    prod_u = np.ones_like(first, dtype=np.float64)

    for b0_raw, b1_raw, u_raw in zip(b0_list, b1_list, u_list):
        b0_f = np.asarray(b0_raw, dtype=np.float64)
        b1_f = np.asarray(b1_raw, dtype=np.float64)
        u_f = np.asarray(u_raw, dtype=np.float64)
        prod_b0_u = prod_b0_u * (b0_f + u_f)
        prod_b1_u = prod_b1_u * (b1_f + u_f)
        prod_u = prod_u * u_f

    m0 = np.clip(prod_b0_u - prod_u, 0.0, 1.0)
    m1 = np.clip(prod_b1_u - prod_u, 0.0, 1.0)
    mu = np.clip(prod_u, 0.0, 1.0)
    non_conflict = m0 + m1 + mu
    k_total = np.clip(1.0 - non_conflict, 0.0, 1.0)

    denom = np.maximum(non_conflict, eps)
    total_conflict = non_conflict < eps
    b0_cur = np.where(total_conflict, 0.0, m0 / denom)
    b1_cur = np.where(total_conflict, 0.0, m1 / denom)
    u_cur = np.where(total_conflict, 1.0, mu / denom)

    total = np.maximum(b0_cur + b1_cur + u_cur, eps)
    b0_cur = np.clip(b0_cur / total, 0.0, 1.0)
    b1_cur = np.clip(b1_cur / total, 0.0, 1.0)
    b_sum = b0_cur + b1_cur
    over = b_sum > 1.0
    if np.any(over):
        b0_cur = np.where(over, b0_cur / np.maximum(b_sum, eps), b0_cur)
        b1_cur = np.where(over, b1_cur / np.maximum(b_sum, eps), b1_cur)
    u_cur = np.clip(1.0 - b0_cur - b1_cur, 0.0, 1.0)
    return b0_cur, b1_cur, u_cur, k_total


class LogisticBaseline:
    """Class-balanced L2 logistic regression on `(x_fin, x_gov)` tabular features."""

    def __init__(self, c: float = 0.5, max_iter: int = 200, seed: int = 42) -> None:
        self.c = float(c)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self._w: Optional[np.ndarray] = None
        self._b: float = 0.0
        self._sk_model = None

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "LogisticBaseline":
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64).reshape(-1)
        try:
            from sklearn.linear_model import LogisticRegression

            clf = LogisticRegression(
                C=self.c,
                class_weight="balanced",
                max_iter=self.max_iter,
                random_state=self.seed,
            )
            clf.fit(x, y)
            self._sk_model = clf
            return self
        except ImportError:
            pass

        # Pure-SciPy class-balanced L2 logistic regression fallback
        n, d = x.shape
        n_pos = max(float(y.sum()), 1.0)
        n_neg = max(float(n) - n_pos, 1.0)
        w_pos = float(n) / (2.0 * n_pos)
        w_neg = float(n) / (2.0 * n_neg)
        sw = np.where(y > 0.5, w_pos, w_neg)
        reg = 1.0 / max(self.c, 1e-6)

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            z = x @ w + b
            p = _sigmoid_np(z)
            # Stable softplus BCE
            bce = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
            loss = float(np.mean(sw * bce) + 0.5 * (reg / n) * np.dot(w, w))
            diff = sw * (p - y) / float(n)
            grad_w = x.T @ diff + (reg / n) * w
            grad_b = float(diff.sum())
            grad = np.concatenate([grad_w, np.array([grad_b], dtype=np.float64)])
            return loss, grad

        x0 = np.zeros(d + 1, dtype=np.float64)
        res = minimize(
            loss_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        self._w = res.x[:-1]
        self._b = float(res.x[-1])
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self._sk_model is not None:
            return self._sk_model.predict_proba(x_arr)[:, 1].astype(np.float64)
        if self._w is None:
            raise RuntimeError("LogisticBaseline must be fitted before predict_proba.")
        return _sigmoid_np(x_arr @ self._w + self._b).astype(np.float64)


class XGBoostBaseline:
    """XGBoost tabular baseline (`Bao et al., 2020`-style 28 fin + 10 gov features)."""

    def __init__(self, seed: int = 42, n_estimators: int = 400, max_depth: int = 4) -> None:
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.model = None

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "XGBoostBaseline":
        import xgboost as xgb

        n_pos = max(float(np.sum(y_train)), 1.0)
        n_neg = max(float(len(y_train)) - n_pos, 1.0)
        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=n_neg / n_pos,
            eval_metric="aucpr",
            random_state=self.seed,
            n_jobs=-1,
            tree_method="hist",
            early_stopping_rounds=40 if x_val is not None else None,
        )
        fit_kwargs = {}
        if x_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(x_val, y_val)]
            fit_kwargs["verbose"] = False
        self.model.fit(x_train, y_train, **fit_kwargs)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoostBaseline must be fitted before predict_proba.")
        return self.model.predict_proba(x)[:, 1].astype(np.float64)


class XGBoostPlatt:
    """`XGBoostBaseline` + 2-parameter monotonic Platt calibration fitted strictly on Val.

    Reuses `fit_platt_calibration` / `apply_platt_calibration` from `src.models.train_e1`.
    Preserves the exact sample ranking of `XGBoostBaseline` (AUROC / PR-AUC / Top-k%)
    while dramatically lowering Expected Calibration Error (ECE) for fair calibration
    comparisons against evidential and neural models.
    """

    def __init__(
        self,
        seed: int = 42,
        n_estimators: int = 400,
        max_depth: int = 4,
        base_model: Optional[Any] = None,
    ) -> None:
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.base = base_model
        self.cal_scale: float = 1.0
        self.cal_bias: float = 0.0
        self._is_calibrated: bool = False

    def calibrate(self, x_val: np.ndarray, y_val: np.ndarray) -> "XGBoostPlatt":
        """Fit 2-parameter monotonic Platt calibration strictly on validation data."""
        if self.base is None:
            raise RuntimeError("Base estimator must be fitted before Platt calibration.")
        from src.models.train_e1 import fit_platt_calibration

        val_logits = self.predict_logits(x_val)
        self.cal_scale, self.cal_bias = fit_platt_calibration(val_logits, y_val)
        self._is_calibrated = True
        return self

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "XGBoostPlatt":
        if x_val is None or y_val is None:
            raise ValueError(
                "XGBoostPlatt requires `(x_val, y_val)` to fit leak-free validation Platt calibration."
            )
        if self.base is None:
            self.base = XGBoostBaseline(
                seed=self.seed,
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
            )
            self.base.fit(x_train, y_train, x_val=x_val, y_val=y_val)
        else:
            # Support custom/injected base models (e.g., unit-test mocks or pre-configured estimators)
            if hasattr(self.base, "fit"):
                try:
                    self.base.fit(x_train, y_train, x_val=x_val, y_val=y_val)
                except TypeError:
                    self.base.fit(x_train, y_train)
        return self.calibrate(x_val, y_val)

    def predict_raw_proba(self, x: np.ndarray) -> np.ndarray:
        if self.base is None:
            raise RuntimeError("XGBoostPlatt must be fitted before prediction.")
        raw = np.asarray(self.base.predict_proba(x), dtype=np.float64)
        if raw.ndim == 2 and raw.shape[1] == 2:
            raw = raw[:, 1]
        return raw.reshape(-1)

    def predict_logits(self, x: np.ndarray) -> np.ndarray:
        return probs_to_logits_np(self.predict_raw_proba(x))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not self._is_calibrated:
            raise RuntimeError("XGBoostPlatt must be calibrated on Val before predict_proba.")
        from src.models.train_e1 import apply_platt_calibration

        return apply_platt_calibration(
            self.predict_logits(x), self.cal_scale, self.cal_bias
        )


class LightGBMBaseline:
    """LightGBM tabular baseline on 28 fin + 10 gov features."""

    def __init__(self, seed: int = 42, n_estimators: int = 400, num_leaves: int = 31) -> None:
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.num_leaves = int(num_leaves)
        self.model = None

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "LightGBMBaseline":
        import lightgbm as lgb

        n_pos = max(float(np.sum(y_train)), 1.0)
        n_neg = max(float(len(y_train)) - n_pos, 1.0)
        self.model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=n_neg / n_pos,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        callbacks = []
        eval_set = None
        if x_val is not None and y_val is not None:
            eval_set = [(x_val, y_val)]
            callbacks.append(lgb.early_stopping(stopping_rounds=40, verbose=False))
        self.model.fit(
            x_train,
            y_train,
            eval_set=eval_set,
            callbacks=callbacks if callbacks else None,
        )
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LightGBMBaseline must be fitted before predict_proba.")
        return self.model.predict_proba(x)[:, 1].astype(np.float64)


def pool_text_features_np(
    e_mda: np.ndarray,
    mda_mask: np.ndarray,
    e_kam_spec: np.ndarray,
    kam_mask: np.ndarray,
    rho_self_mean: np.ndarray,
    rho_peer_mean: np.ndarray,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Compute masked mean-pooled `[mda_mean, kam_mean, rho_self_mean, rho_peer_mean]`.

    Processed in chunks to avoid allocating full float32 copies of `(N, 32, 1024)`
    tensors (keeps peak CPU RAM under ~100 MB on standard 12 GB Colab runtimes).
    """
    n = e_mda.shape[0]
    d = e_mda.shape[2]
    out = np.empty((n, d * 2 + 2), dtype=np.float32)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)

        m_mask_bool = mda_mask[start:end].astype(bool)
        m_den = np.maximum(m_mask_bool.sum(axis=1, keepdims=True).astype(np.float32), 1.0)
        m_chunk = e_mda[start:end].astype(np.float32, copy=False)
        m_masked = np.where(m_mask_bool[:, :, None], m_chunk, np.float32(0.0))
        out[start:end, :d] = m_masked.sum(axis=1) / m_den

        k_mask_bool = kam_mask[start:end].astype(bool)
        k_den = np.maximum(k_mask_bool.sum(axis=1, keepdims=True).astype(np.float32), 1.0)
        k_chunk = e_kam_spec[start:end].astype(np.float32, copy=False)
        k_masked = np.where(k_mask_bool[:, :, None], k_chunk, np.float32(0.0))
        out[start:end, d : 2 * d] = k_masked.sum(axis=1) / k_den

        out[start:end, 2 * d] = rho_self_mean[start:end].astype(np.float32, copy=False)
        out[start:end, 2 * d + 1] = rho_peer_mean[start:end].astype(np.float32, copy=False)

    return out


if _HAS_TORCH:
    from src.models.deboil_edl import _dirichlet_kl_div, evidence_to_opinion

    def _disable_autocast(device: torch.device):
        """Return a context manager that forces FP32 inside AMP blocks (prevents FP16 matmul overflow)."""
        dtype_dev = device.type if device.type in ("cuda", "cpu", "mps") else "cpu"
        return torch.amp.autocast(device_type=dtype_dev, enabled=False)

    def dempster_fuse_exact(
        b0_list: Sequence[torch.Tensor],
        b1_list: Sequence[torch.Tensor],
        u_list: Sequence[torch.Tensor],
        eps: float = 1e-6,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact permutation-invariant V-view classical Dempster's rule in float32.

        Computes total multi-view conflict `K_total = 1 - [prod(b0+u) + prod(b1+u) - prod(u)]`
        (matching `symmetric_yager_fuse`'s exact conflict scale) and renormalizes by `1 - K_total`,
        with a NaN-safe `(0, 0, 1)` fallback whenever `1 - K_total < eps`.
        """
        if not (len(b0_list) == len(b1_list) == len(u_list)) or len(b0_list) == 0:
            raise ValueError("Expected non-empty equal-length view belief lists.")

        with _disable_autocast(b0_list[0].device):
            prod_b0_u = torch.ones_like(b0_list[0], dtype=torch.float32)
            prod_b1_u = torch.ones_like(b1_list[0], dtype=torch.float32)
            prod_u = torch.ones_like(u_list[0], dtype=torch.float32)

            for b0, b1, u in zip(b0_list, b1_list, u_list):
                b0_f = b0.float()
                b1_f = b1.float()
                u_f = u.float()
                prod_b0_u = prod_b0_u * (b0_f + u_f)
                prod_b1_u = prod_b1_u * (b1_f + u_f)
                prod_u = prod_u * u_f

            m0 = (prod_b0_u - prod_u).clamp(min=0.0, max=1.0)
            m1 = (prod_b1_u - prod_u).clamp(min=0.0, max=1.0)
            mu = prod_u.clamp(min=0.0, max=1.0)
            non_conflict = m0 + m1 + mu
            k_total = (1.0 - non_conflict).clamp(min=0.0, max=1.0)

            denom = non_conflict.clamp(min=eps)
            total_conflict = non_conflict < eps
            b0_cur = torch.where(total_conflict, torch.zeros_like(m0), m0 / denom)
            b1_cur = torch.where(total_conflict, torch.zeros_like(m1), m1 / denom)
            u_cur = torch.where(total_conflict, torch.ones_like(mu), mu / denom)

            total = (b0_cur + b1_cur + u_cur).clamp(min=eps)
            b0_cur = (b0_cur / total).clamp(min=0.0, max=1.0)
            b1_cur = (b1_cur / total).clamp(min=0.0, max=1.0)
            b_sum = b0_cur + b1_cur
            over = b_sum > 1.0
            b0_cur = torch.where(over, b0_cur / b_sum.clamp(min=eps), b0_cur)
            b1_cur = torch.where(over, b1_cur / b_sum.clamp(min=eps), b1_cur)
            u_cur = (1.0 - b0_cur - b1_cur).clamp(min=0.0, max=1.0)
            return b0_cur, b1_cur, u_cur, k_total

    def _safe_match_dtype(x: torch.Tensor, ref_weight: torch.Tensor) -> torch.Tensor:
        # CPU nn.Linear never supports float16 (neither under bf16 autocast nor FP32).
        if x.device.type == "cpu" and x.dtype == torch.float16:
            return x.float()
        try:
            in_amp = torch.is_autocast_enabled(x.device.type)
        except TypeError:
            if x.device.type == "cpu":
                in_amp = bool(
                    hasattr(torch, "is_autocast_cpu_enabled") and torch.is_autocast_cpu_enabled()
                )
            else:
                in_amp = bool(torch.is_autocast_enabled())
        if in_amp:
            # Under autocast, float32 inputs are safely cast by PyTorch to the active AMP dtype
            # (fp16 on CUDA/MPS, bf16 on CPU/CUDA-bf16), preventing fp16-vs-bf16 mismatches.
            if x.dtype in (torch.float16, torch.bfloat16) and ref_weight.dtype == torch.float32:
                return x.float()
            return x
        return x.to(dtype=ref_weight.dtype)

    def pool_text_features_torch(
        e_mda: torch.Tensor,
        mda_mask: torch.Tensor,
        e_kam_spec: torch.Tensor,
        kam_mask: torch.Tensor,
        rho_self_mean: torch.Tensor,
        rho_peer_mean: torch.Tensor,
    ) -> torch.Tensor:
        """PyTorch masked mean-pooling `[mda_mean, kam_mean, rho_self, rho_peer]` (`[B, 2*D+2]`).

        Computed strictly in float32 using `torch.where` so padded slots (including NaN
        padding) and `L_k == 0` / `L_m == 0` rows produce clean zeros with zero NaN.
        """
        m_mask_bool = mda_mask.bool()
        m_den = m_mask_bool.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        m_clean = torch.where(m_mask_bool.unsqueeze(-1), e_mda.float(), torch.zeros((), dtype=torch.float32, device=e_mda.device))
        mda_mean = m_clean.sum(dim=1) / m_den

        k_mask_bool = kam_mask.bool()
        k_den = k_mask_bool.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        k_clean = torch.where(k_mask_bool.unsqueeze(-1), e_kam_spec.float(), torch.zeros((), dtype=torch.float32, device=e_kam_spec.device))
        kam_mean = k_clean.sum(dim=1) / k_den

        return torch.cat(
            [
                mda_mean,
                kam_mean,
                rho_self_mean.float().reshape(-1, 1),
                rho_peer_mean.float().reshape(-1, 1),
            ],
            dim=-1,
        )

    class TextOnlyMLPBaseline(nn.Module):
        """Simple MLP over mean-pooled `(e_mda, e_kam_spec, rho_self, rho_peer)`."""

        def __init__(self, in_dim: int = 2050, hidden_dim: int = 256, dropout: float = 0.25) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)

    class _ResidualMLPBlock(nn.Module):
        """Pre-norm residual MLP block for lightweight tabular/multimodal baselines."""

        def __init__(self, dim: int, dropout: float = 0.30) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.block(x)

    class ConcatMLP(nn.Module):
        """Multimodal Concat-MLP concatenating 38-d tabular + 2,050-d pooled text features.

        Outputs raw binary logits `[B]` in float32 (calibrated downstream via 2022 Val Platt).
        """

        def __init__(
            self,
            tab_dim: int = 38,
            txt_dim: int = 2050,
            hidden_dim: int = 256,
            num_res_blocks: int = 2,
            dropout: float = 0.30,
        ) -> None:
            super().__init__()
            self.tab_dim = int(tab_dim)
            self.txt_dim = int(txt_dim)
            in_dim = self.tab_dim + self.txt_dim
            self.in_linear = nn.Linear(in_dim, hidden_dim)
            self.in_norm = nn.LayerNorm(hidden_dim)
            self.in_act = nn.GELU()
            self.in_drop = nn.Dropout(dropout)
            self.res_blocks = nn.ModuleList(
                [_ResidualMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_res_blocks)]
            )
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.8),
                nn.Linear(hidden_dim // 2, 1),
            )

        def count_parameters(self, trainable_only: bool = True) -> int:
            if trainable_only:
                return sum(p.numel() for p in self.parameters() if p.requires_grad)
            return sum(p.numel() for p in self.parameters())

        def forward(
            self,
            x_tab: torch.Tensor,
            x_txt: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if x_txt is not None:
                x = torch.cat([x_tab.float(), x_txt.float()], dim=-1)
            else:
                x = x_tab
            x = _safe_match_dtype(x, self.in_linear.weight)
            h = self.in_drop(self.in_act(self.in_norm(self.in_linear(x))))
            for blk in self.res_blocks:
                h = blk(h)
            return self.head(h).squeeze(-1).float()

        def forward_from_raw(
            self,
            e_mda: torch.Tensor,
            mda_mask: torch.Tensor,
            e_kam_spec: torch.Tensor,
            kam_mask: torch.Tensor,
            rho_self_mean: torch.Tensor,
            rho_peer_mean: torch.Tensor,
            x_fin: torch.Tensor,
            x_gov: torch.Tensor,
        ) -> torch.Tensor:
            x_tab = torch.cat([x_fin.float(), x_gov.float()], dim=-1)
            x_txt = pool_text_features_torch(
                e_mda, mda_mask, e_kam_spec, kam_mask, rho_self_mean, rho_peer_mean
            )
            return self.forward(x_tab, x_txt)

    class CrossAttnMM(nn.Module):
        """HAN / Cross-Attention Multimodal baseline (`Craja et al., 2020` / `Wang et al., 2023`).

        Uses standard row-sum-to-1 Softmax MD&A-to-KAM cross-document attention
        (NO Null-Sink escape token, NO Yager evidential fusion). Rows with `L_k == 0`
        (zero KAM items) safely fall back to a zero cross-attention context vector
        with strictly finite forward/backward passes under FP16/BF16/FP32.
        """

        def __init__(
            self,
            emb_dim: int = 1024,
            hidden_dim: int = 256,
            num_heads: int = 4,
            fin_dim: int = 28,
            gov_dim: int = 10,
            tab_hidden_dim: int = 128,
            text_dropout: float = 0.35,
            tab_dropout: float = 0.20,
        ) -> None:
            super().__init__()
            assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
            self.emb_dim = int(emb_dim)
            self.hidden_dim = int(hidden_dim)
            self.num_heads = int(num_heads)
            self.head_dim = self.hidden_dim // self.num_heads
            self.scale = 1.0 / math.sqrt(self.head_dim)

            # Text segment projections
            self.in_drop = nn.Dropout(min(0.2, text_dropout * 0.5))
            self.mda_proj = nn.Linear(emb_dim, hidden_dim)
            self.mda_norm = nn.LayerNorm(hidden_dim)
            self.kam_proj = nn.Linear(emb_dim, hidden_dim)
            self.kam_norm = nn.LayerNorm(hidden_dim)
            self.proj_act = nn.GELU()
            self.proj_drop = nn.Dropout(text_dropout)

            # Standard multi-head Softmax cross-attention (MD&A queries -> KAM keys/values)
            self.w_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.w_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.w_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.w_o = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.attn_drop = nn.Dropout(text_dropout)
            self.attn_norm = nn.LayerNorm(hidden_dim)

            self.ffn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(text_dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Dropout(text_dropout),
            )
            self.ffn_norm = nn.LayerNorm(hidden_dim)

            # HAN-style segment attention pooling over MD&A segments
            self.attn_pool = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1),
            )

            # Tabular branch (standard MLP over 38-d financial + governance features)
            self.tab_encoder = nn.Sequential(
                nn.Linear(fin_dim + gov_dim, tab_hidden_dim),
                nn.LayerNorm(tab_hidden_dim),
                nn.GELU(),
                nn.Dropout(tab_dropout),
                nn.Linear(tab_hidden_dim, tab_hidden_dim),
                nn.LayerNorm(tab_hidden_dim),
                nn.GELU(),
                nn.Dropout(tab_dropout),
            )

            # Concatenation fusion classifier
            fuse_dim = hidden_dim + tab_hidden_dim
            self.classifier = nn.Sequential(
                nn.LayerNorm(fuse_dim),
                nn.Linear(fuse_dim, 192),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(192, 1),
            )

        def count_parameters(self, trainable_only: bool = True) -> int:
            if trainable_only:
                return sum(p.numel() for p in self.parameters() if p.requires_grad)
            return sum(p.numel() for p in self.parameters())

        def parameter_groups(self, base_lr: float, weight_decay: float = 1e-2) -> list[dict]:
            text_params, other_params = [], []
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if any(
                    k in name
                    for k in ("mda_proj", "kam_proj", "w_q", "w_k", "w_v", "w_o", "ffn", "attn_pool")
                ):
                    text_params.append(param)
                else:
                    other_params.append(param)
            groups = []
            if text_params:
                groups.append(
                    {
                        "params": text_params,
                        "lr": base_lr * 0.5,
                        "weight_decay": max(weight_decay * 3.0, 3e-2),
                    }
                )
            if other_params:
                groups.append({"params": other_params, "lr": base_lr, "weight_decay": weight_decay})
            return groups

        def forward(
            self,
            e_mda: torch.Tensor,
            mda_mask: torch.Tensor,
            e_kam_spec: torch.Tensor,
            kam_mask: torch.Tensor,
            x_fin: torch.Tensor,
            x_gov: torch.Tensor,
            return_details: bool = False,
        ) -> Any:
            bsz, l_m, _ = e_mda.shape
            l_k = e_kam_spec.shape[1]
            h_cnt = self.num_heads
            h_dim = self.head_dim

            kam_mask_bool = kam_mask.bool()
            mda_mask_bool = mda_mask.bool()

            if l_m == 0:
                has_kam = (
                    kam_mask_bool.any(dim=1)
                    if l_k > 0
                    else torch.zeros((bsz,), dtype=torch.bool, device=e_mda.device)
                )
                attn = torch.zeros((bsz, h_cnt, 0, l_k), dtype=torch.float32, device=e_mda.device)
                ctx = torch.zeros((bsz, 0, self.hidden_dim), dtype=torch.float32, device=e_mda.device)
                pool_w = torch.zeros((bsz, 0), dtype=torch.float32, device=e_mda.device)
                z_txt = torch.zeros((bsz, self.hidden_dim), dtype=torch.float32, device=e_mda.device)
            else:
                e_mda_in = _safe_match_dtype(e_mda, self.mda_proj.weight)
                e_mda_in = torch.where(mda_mask_bool.unsqueeze(-1), e_mda_in, torch.zeros_like(e_mda_in))
                h_mda = self.proj_drop(self.proj_act(self.mda_norm(self.mda_proj(self.in_drop(e_mda_in)))))

                if l_k == 0:
                    has_kam = torch.zeros((bsz,), dtype=torch.bool, device=e_mda.device)
                    attn = torch.zeros((bsz, h_cnt, l_m, 0), dtype=torch.float32, device=e_mda.device)
                    ctx = torch.zeros_like(h_mda)
                else:
                    e_kam_in = _safe_match_dtype(e_kam_spec, self.kam_proj.weight)
                    e_kam_in = torch.where(kam_mask_bool.unsqueeze(-1), e_kam_in, torch.zeros_like(e_kam_in))
                    h_kam = self.proj_drop(self.proj_act(self.kam_norm(self.kam_proj(self.in_drop(e_kam_in)))))

                    q = self.w_q(h_mda).view(bsz, l_m, h_cnt, h_dim).transpose(1, 2)  # [B, H, L_m, Dh]
                    k = self.w_k(h_kam).view(bsz, l_k, h_cnt, h_dim).transpose(1, 2)  # [B, H, L_k, Dh]
                    v = self.w_v(h_kam).view(bsz, l_k, h_cnt, h_dim).transpose(1, 2)  # [B, H, L_k, Dh]
                    has_kam = kam_mask_bool.any(dim=1)  # [B]

                    # Standard row-sum-to-1 Softmax cross-attention strictly in FP32 (autocast disabled
                    # so `matmul` never downcasts to FP16 and overflows `-1e9` in `masked_fill`)
                    with _disable_autocast(e_mda.device):
                        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
                        safe_scores = scores.float().masked_fill(~kam_mask_bool[:, None, None, :], -1e9)
                        attn = torch.softmax(safe_scores, dim=-1)
                        attn = attn * kam_mask_bool[:, None, None, :].float()
                        attn = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                        attn = torch.where(
                            has_kam[:, None, None, None],
                            attn,
                            torch.zeros_like(attn),
                        )
                        ctx_heads = torch.matmul(attn, v.float())  # [B, H, L_m, Dh]; strictly 0 when L_k == 0
                        ctx_flat = ctx_heads.transpose(1, 2).contiguous().view(bsz, l_m, self.hidden_dim)
                    ctx_flat = _safe_match_dtype(ctx_flat, self.w_o.weight)
                    ctx = self.w_o(ctx_flat)  # bias=False => identically zero vector when L_k == 0

                h_seq = self.attn_norm(h_mda + self.attn_drop(ctx))
                h_seq = self.ffn_norm(h_seq + self.ffn(h_seq))

                # HAN-style masked attention pooling over MD&A segments strictly in FP32 (safe when L_m == 0)
                pool_raw = self.attn_pool(h_seq).squeeze(-1)
                with _disable_autocast(e_mda.device):
                    pool_scores = pool_raw.float()
                    has_mda = mda_mask_bool.any(dim=1)
                    pool_scores = pool_scores.masked_fill(~mda_mask_bool, -1e9)
                    pool_w = torch.softmax(pool_scores, dim=-1) * mda_mask_bool.float()
                    pool_w = pool_w / pool_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    pool_w = torch.where(has_mda.unsqueeze(1), pool_w, torch.zeros_like(pool_w))
                    z_txt = torch.bmm(pool_w.unsqueeze(1), h_seq.float()).squeeze(1)

            x_tab = torch.cat([x_fin.float(), x_gov.float()], dim=-1)
            x_tab = _safe_match_dtype(x_tab, self.tab_encoder[0].weight)
            z_tab = self.tab_encoder(x_tab)

            z_fuse = torch.cat([z_txt.to(z_tab.dtype), z_tab], dim=-1)
            logit = self.classifier(z_fuse).squeeze(-1).float()

            if return_details:
                return logit, {
                    "attn_weights": attn,
                    "ctx": ctx.float(),
                    "has_kam": has_kam,
                    "pool_weights": pool_w,
                }
            return logit

    class EvidentialViewNet(nn.Module):
        """Independent single-view network outputting Dirichlet subjective-logic opinions."""

        def __init__(
            self,
            in_dim: int,
            hidden_dim: int = 128,
            dropout: float = 0.25,
            max_evidence: float = 25.0,
        ) -> None:
            super().__init__()
            self.in_dim = int(in_dim)
            self.max_evidence = float(max_evidence)
            self.in_linear = nn.Linear(in_dim, hidden_dim)
            self.net = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 2),
            )

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            x_in = _safe_match_dtype(x, self.in_linear.weight)
            logits = self.net(self.in_linear(x_in)).float()
            alpha, b0, b1, u = evidence_to_opinion(
                logits, reliability=None, max_evidence=self.max_evidence
            )
            prob = (b1 + 0.5 * u).clamp(min=1e-6, max=1.0 - 1e-6)
            return {
                "raw_logits": logits,
                "alpha": alpha,
                "b0": b0,
                "b1": b1,
                "u": u,
                "prob": prob,
            }

    class EvidentialViewLoss(nn.Module):
        """Standard Dirichlet Bayes Risk + annealed KL loss for independent single-view EDL."""

        def __init__(
            self,
            pos_weight: float = 1.5,
            kl_lambda: float = 0.05,
            kl_anneal_epochs: int = 8,
        ) -> None:
            super().__init__()
            self.pos_weight = float(pos_weight)
            self.kl_lambda = float(kl_lambda)
            self.kl_anneal_epochs = max(1, int(kl_anneal_epochs))

        def forward(
            self,
            alpha: torch.Tensor,
            y_true: torch.Tensor,
            epoch: int = 1,
        ) -> torch.Tensor:
            y = y_true.float().clamp(0.0, 1.0)
            y_oh = torch.stack([1.0 - y, y], dim=-1)
            alpha_f = alpha.float().clamp(min=1.0)
            strength = alpha_f.sum(dim=-1, keepdim=True)
            p_view = alpha_f / strength
            err = (y_oh - p_view) ** 2
            var = (p_view * (1.0 - p_view)) / (strength + 1.0)

            sample_w = torch.where(y > 0.5, self.pos_weight, 1.0)
            bayes_risk = ((err + var).sum(dim=-1) * sample_w).mean()

            alpha_tilde = y_oh + (1.0 - y_oh) * alpha_f
            kl = (_dirichlet_kl_div(alpha_tilde) * sample_w).mean()
            anneal = min(1.0, float(epoch) / float(self.kl_anneal_epochs))
            return bayes_risk + self.kl_lambda * anneal * kl

    class UMARStyleDempster(nn.Module):
        """UMAR-Style Independent 3-View Dempster baseline (`Wang et al., 2026` paradigm).

        Maintains three strictly independent view networks (`text_view`, `fin_view`,
        `gov_view`) trained separately with `EvidentialViewLoss`, then combines their
        Dirichlet opinions statically at inference via classical Dempster's rule
        (dividing by `1 - K`). Exposes `u_demp` and `k_demp` to empirically verify
        uncertainty collapse under high inter-view conflict relative to Symmetric Yager.
        """

        def __init__(
            self,
            txt_dim: int = 2050,
            fin_dim: int = 28,
            gov_dim: int = 10,
            txt_hidden_dim: int = 256,
            fin_hidden_dim: int = 128,
            gov_hidden_dim: int = 64,
            txt_dropout: float = 0.30,
            tab_dropout: float = 0.20,
            eps: float = 1e-6,
        ) -> None:
            super().__init__()
            self.eps = float(eps)
            self.text_view = EvidentialViewNet(txt_dim, hidden_dim=txt_hidden_dim, dropout=txt_dropout)
            self.fin_view = EvidentialViewNet(fin_dim, hidden_dim=fin_hidden_dim, dropout=tab_dropout)
            self.gov_view = EvidentialViewNet(gov_dim, hidden_dim=gov_hidden_dim, dropout=tab_dropout)

        def get_view_module(self, name: str) -> EvidentialViewNet:
            mapping = {
                "text": self.text_view,
                "fin": self.fin_view,
                "gov": self.gov_view,
            }
            if name not in mapping:
                raise ValueError(f"Unknown view '{name}'. Expected one of {tuple(mapping.keys())}.")
            return mapping[name]

        def count_parameters(self, trainable_only: bool = True) -> int:
            if trainable_only:
                return sum(p.numel() for p in self.parameters() if p.requires_grad)
            return sum(p.numel() for p in self.parameters())

        def forward(
            self,
            x_txt: torch.Tensor,
            x_fin: torch.Tensor,
            x_gov: torch.Tensor,
        ) -> Dict[str, Any]:
            op_txt = self.text_view(x_txt)
            op_fin = self.fin_view(x_fin)
            op_gov = self.gov_view(x_gov)

            b0_demp, b1_demp, u_demp, k_demp = dempster_fuse_exact(
                [op_txt["b0"], op_fin["b0"], op_gov["b0"]],
                [op_txt["b1"], op_fin["b1"], op_gov["b1"]],
                [op_txt["u"], op_fin["u"], op_gov["u"]],
                eps=self.eps,
            )
            prob = (b1_demp + 0.5 * u_demp).clamp(min=self.eps, max=1.0 - self.eps)
            logit = torch.logit(prob, eps=self.eps)

            return {
                "prob": prob,
                "logit": logit,
                "b0_demp": b0_demp,
                "b1_demp": b1_demp,
                "u_demp": u_demp,
                "k_demp": k_demp,
                "view_opinions": {
                    "text": op_txt,
                    "fin": op_fin,
                    "gov": op_gov,
                },
            }

        def forward_from_raw(
            self,
            e_mda: torch.Tensor,
            mda_mask: torch.Tensor,
            e_kam_spec: torch.Tensor,
            kam_mask: torch.Tensor,
            rho_self_mean: torch.Tensor,
            rho_peer_mean: torch.Tensor,
            x_fin: torch.Tensor,
            x_gov: torch.Tensor,
        ) -> Dict[str, Any]:
            x_txt = pool_text_features_torch(
                e_mda, mda_mask, e_kam_spec, kam_mask, rho_self_mean, rho_peer_mean
            )
            return self.forward(x_txt, x_fin, x_gov)
