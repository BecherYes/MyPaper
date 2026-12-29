"""Fair Out-of-Time baselines for Track E (`E1: DeBoil-EDL`).

Includes:
- `LogisticBaseline`: L2-regularized logistic regression on 38-d tabular features
  (uses scikit-learn if installed, otherwise falls back cleanly to SciPy L-BFGS-B).
- `XGBoostBaseline`: XGBoost classifier on 38-d tabular features (`Bao et al., 2020`-style).
- `LightGBMBaseline`: LightGBM classifier on 38-d tabular features.
- `TextOnlyMLPBaseline`: Lightweight PyTorch MLP on masked mean-pooled `e_mda`,
  `e_kam_spec`, and `(rho_self_mean, rho_peer_mean)`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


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

        m_mask = mda_mask[start:end].astype(np.float32)
        m_den = np.maximum(m_mask.sum(axis=1, keepdims=True), 1.0)
        m_chunk = e_mda[start:end].astype(np.float32, copy=False)
        out[start:end, :d] = (m_chunk * m_mask[:, :, None]).sum(axis=1) / m_den

        k_mask = kam_mask[start:end].astype(np.float32)
        k_den = np.maximum(k_mask.sum(axis=1, keepdims=True), 1.0)
        k_chunk = e_kam_spec[start:end].astype(np.float32, copy=False)
        out[start:end, d : 2 * d] = (k_chunk * k_mask[:, :, None]).sum(axis=1) / k_den

        out[start:end, 2 * d] = rho_self_mean[start:end].astype(np.float32, copy=False)
        out[start:end, 2 * d + 1] = rho_peer_mean[start:end].astype(np.float32, copy=False)

    return out


if _HAS_TORCH:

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
