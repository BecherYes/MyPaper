"""Training & evaluation CLI entrypoint for Track E (`E1: DeBoil-EDL`).

Features:
- Strict Out-of-Time temporal split (2018-2021 Train / 2022 Val / 2023-2024 Test).
- Physical removal of the train-only CRID 6-class auxiliary head (`strip_aux_head()`)
  before Val/Test evaluation and inference.
- `--device auto|mps|cuda|cpu`, `--amp` (`fp16` on CUDA / `bf16` fallback), `--seed`,
  `--ablation`, `--run-baselines`, `--smoke-test`, `--use-refit-2024-labels`.
- Exports CSV / JSON / Markdown metrics tables to `results/tables/`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

# Ensure repository root is on sys.path when invoked as `python src/models/train_e1.py`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.metrics import (
    average_precision_score_np,
    compute_all_metrics,
    export_results_table,
    find_best_f1_threshold,
    triage_quadrant_summary,
)
from src.models.baselines import (
    LightGBMBaseline,
    LogisticBaseline,
    XGBoostBaseline,
    pool_text_features_np,
)
from src.models.data_loader import (
    E1Dataset,
    get_partition_indices,
    get_target_array,
    load_shared_bundle,
    verify_data_contract,
)
try:
    import torch
    from torch.utils.data import DataLoader
    from src.models.deboil_edl import ABLATION_CHOICES, DeBoilEDL, DeBoilEDLConfig, DeBoilEDLLoss
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    DeBoilEDL = None  # type: ignore[assignment]
    DeBoilEDLConfig = None  # type: ignore[assignment]
    DeBoilEDLLoss = None  # type: ignore[assignment]
    ABLATION_CHOICES = (
        "full",
        "wo_null_sink",
        "wo_symmetric_yager",
        "wo_directional_conflict_gate",
        "wo_cross_modal_synergy",
        "wo_adaptive_gate",
        "wo_crid_aux_head",
        "text_only",
        "tabular_only",
        "wo_self_decouple",
        "wo_peer_decouple",
        "wo_eb_shrinkage",
        "wo_mean_centering",
    )
    _HAS_TORCH = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if _HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> "torch.device":
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def _get_autocast_context(device: "torch.device", use_amp: bool):
    if not use_amp:
        return torch.amp.autocast(device_type="cpu", enabled=False)
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    if device.type == "mps":
        # Safe fp16 autocast on Apple Silicon MPS
        return torch.amp.autocast(device_type="mps", dtype=torch.float16, enabled=True)
    return torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True)


def _memory_stats_mb(device: "torch.device") -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return float(torch.mps.current_allocated_memory() / (1024 ** 2))
    return 0.0


def _no_grad_if_torch(fn):
    return torch.no_grad()(fn) if _HAS_TORCH else fn


@_no_grad_if_torch
def predict_model(
    model: DeBoilEDL,
    loader: "DataLoader",
    device: "torch.device",
    use_amp: bool,
) -> Dict[str, np.ndarray]:
    """Run inference on Val/Test using an eval-mode copy with aux head stripped."""
    model.eval()
    probs, logits, us, ks, c_vecs = [], [], [], [], []
    logit_evs, logit_corrobs, alpha_evs = [], [], []
    ys = []
    for batch in loader:
        e_mda = batch["e_mda"].to(device, non_blocking=True)
        mda_mask = batch["mda_mask"].to(device, non_blocking=True)
        e_kam_spec = batch["e_kam_spec"].to(device, non_blocking=True)
        kam_mask = batch["kam_mask"].to(device, non_blocking=True)
        rho_self_mean = batch["rho_self_mean"].to(device, non_blocking=True)
        rho_peer_mean = batch["rho_peer_mean"].to(device, non_blocking=True)
        x_fin = batch["x_fin"].to(device, non_blocking=True)
        x_gov = batch["x_gov"].to(device, non_blocking=True)

        with _get_autocast_context(device, use_amp):
            keep_fp16 = bool(use_amp and device.type in ("cuda", "mps"))
            out = model(
                e_mda=e_mda if keep_fp16 else e_mda.float(),
                mda_mask=mda_mask,
                e_kam_spec=e_kam_spec if keep_fp16 else e_kam_spec.float(),
                kam_mask=kam_mask,
                rho_self_mean=rho_self_mean,
                rho_peer_mean=rho_peer_mean,
                x_fin=x_fin,
                x_gov=x_gov,
                return_aux=False,
            )

        probs.append(out["prob"].detach().cpu().numpy())  # type: ignore[union-attr]
        logits.append(out["logit"].detach().cpu().numpy())  # type: ignore[union-attr]
        us.append(out["u_fused"].detach().cpu().numpy())  # type: ignore[union-attr]
        ks.append(out["k_total"].detach().cpu().numpy())  # type: ignore[union-attr]
        c_vecs.append(out["conflict_vec"].detach().cpu().numpy())  # type: ignore[union-attr]
        if out.get("logit_ev") is not None:
            logit_evs.append(out["logit_ev"].detach().cpu().numpy())  # type: ignore[union-attr]
        if out.get("logit_corrob") is not None:
            logit_corrobs.append(out["logit_corrob"].detach().cpu().numpy())  # type: ignore[union-attr]
        if out.get("alpha_ev") is not None:
            alpha_evs.append(out["alpha_ev"].detach().cpu().numpy())  # type: ignore[union-attr]
        ys.append(batch["y"].numpy())

    res: Dict[str, np.ndarray] = {
        "y_true": np.concatenate(ys, axis=0),
        "prob": np.concatenate(probs, axis=0),
        "logit": np.concatenate(logits, axis=0),
        "u_fused": np.concatenate(us, axis=0),
        "k_total": np.concatenate(ks, axis=0),
        "conflict_vec": np.concatenate(c_vecs, axis=0),
    }
    if logit_evs:
        res["logit_ev"] = np.concatenate(logit_evs, axis=0)
    if logit_corrobs:
        res["logit_corrob"] = np.concatenate(logit_corrobs, axis=0)
    if alpha_evs:
        res["alpha_ev"] = np.concatenate(alpha_evs, axis=0)
    return res


def fit_platt_calibration(val_logits: np.ndarray, val_y: np.ndarray) -> Tuple[float, float]:
    """Fit monotonic temperature+bias calibration strictly on Val logits (a > 0)."""
    z = np.asarray(val_logits, dtype=np.float64).reshape(-1)
    y = np.asarray(val_y, dtype=np.float64).reshape(-1)

    def nll(params: np.ndarray) -> float:
        a = np.exp(np.clip(params[0], -4.0, 4.0))
        b = params[1]
        s = np.clip(a * z + b, -30.0, 30.0)
        loss = np.maximum(s, 0.0) - s * y + np.log1p(np.exp(-np.abs(s)))
        return float(np.mean(loss) + 1e-4 * (params[0] ** 2))

    res = minimize(nll, np.array([0.0, 0.0], dtype=np.float64), method="BFGS")
    scale = float(np.exp(np.clip(res.x[0], -4.0, 4.0)))
    bias = float(res.x[1])
    return scale, bias


def apply_platt_calibration(logits: np.ndarray, scale: float, bias: float) -> np.ndarray:
    s = np.clip(scale * np.asarray(logits, dtype=np.float64) + bias, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-s))).astype(np.float64)


def _raw_logit_pr_auc(y_true: np.ndarray, logits: np.ndarray) -> float:
    """Compute exact scale-invariant PR-AUC directly on raw logits without sigmoid clipping.

    Uses tie-preserving rank normalization into `(0, 1)` so extreme or drifted logits
    (e.g. `|logit| > 30`) never saturate or collapse top-k ties during diagnostics.
    """
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if y.shape != z.shape:
        raise ValueError(f"Shape mismatch: y_true={y.shape}, logits={z.shape}")
    if len(y) == 0 or float(y.sum()) <= 0.0:
        return 0.0
    finite = np.isfinite(z)
    if not finite.any():
        scores = np.full(len(z), 0.5, dtype=np.float64)
    else:
        z_fin = z[finite]
        lo = float(np.min(z_fin))
        hi = float(np.max(z_fin))
        span = max(hi - lo, 1.0)
        z_clean = np.where(
            np.isnan(z),
            0.5 * (lo + hi),
            np.where(np.isposinf(z), hi + span, np.where(np.isneginf(z), lo - span, z)),
        )
        scores = rankdata(z_clean, method="average") / float(len(z_clean) + 1)
    return float(average_precision_score_np(y, scores))


def compute_dual_path_diagnostics(pred: Dict[str, np.ndarray]) -> Dict[str, Optional[float]]:
    """Compute v5 dual-path gate (`alpha_ev`) and per-path logit scale / standalone PR-AUC diagnostics."""
    y_true = np.asarray(pred["y_true"], dtype=np.float64).reshape(-1)
    diag: Dict[str, Optional[float]] = {
        "alpha_ev_mean": None,
        "alpha_ev_std": None,
        "alpha_ev_min": None,
        "alpha_ev_max": None,
        "logit_ev_std": None,
        "logit_ev_pr_auc": None,
        "logit_corrob_std": None,
        "logit_corrob_pr_auc": None,
    }
    if pred.get("alpha_ev") is not None and len(pred["alpha_ev"]) > 0:
        a = np.asarray(pred["alpha_ev"], dtype=np.float64).reshape(-1)
        diag["alpha_ev_mean"] = float(np.mean(a))
        diag["alpha_ev_std"] = float(np.std(a))
        diag["alpha_ev_min"] = float(np.min(a))
        diag["alpha_ev_max"] = float(np.max(a))

    if pred.get("logit_ev") is not None and len(pred["logit_ev"]) > 0:
        l_ev = np.asarray(pred["logit_ev"], dtype=np.float64).reshape(-1)
        diag["logit_ev_std"] = float(np.std(l_ev))
        diag["logit_ev_pr_auc"] = _raw_logit_pr_auc(y_true, l_ev)

    if pred.get("logit_corrob") is not None and len(pred["logit_corrob"]) > 0:
        l_co = np.asarray(pred["logit_corrob"], dtype=np.float64).reshape(-1)
        diag["logit_corrob_std"] = float(np.std(l_co))
        diag["logit_corrob_pr_auc"] = _raw_logit_pr_auc(y_true, l_co)

    return diag


def _format_dual_path_diag(split_name: str, diag: Dict[str, Optional[float]]) -> str:
    ev_std = diag["logit_ev_std"]
    ev_ap = diag["logit_ev_pr_auc"]
    ev_str = (
        f"std={ev_std:.4f} PR-AUC={ev_ap:.4f}"
        if ev_std is not None and ev_ap is not None
        else "N/A"
    )
    if (
        diag["alpha_ev_mean"] is not None
        and diag["alpha_ev_std"] is not None
        and diag["alpha_ev_min"] is not None
        and diag["alpha_ev_max"] is not None
        and diag["logit_corrob_std"] is not None
        and diag["logit_corrob_pr_auc"] is not None
    ):
        return (
            f"[DIAG {split_name}] alpha_ev: mean={diag['alpha_ev_mean']:.4f} "
            f"std={diag['alpha_ev_std']:.4f} min={diag['alpha_ev_min']:.4f} "
            f"max={diag['alpha_ev_max']:.4f} | "
            f"logit_ev: {ev_str} | "
            f"logit_corrob: std={diag['logit_corrob_std']:.4f} "
            f"PR-AUC={diag['logit_corrob_pr_auc']:.4f}"
        )
    return f"[DIAG {split_name}] alpha_ev=N/A (Path B disabled) | logit_ev: {ev_str}"


def run_tabular_baselines(
    bundle: Dict[str, Any],
    part_idx: Dict[str, np.ndarray],
    seed: int,
    use_refit_2024_labels: bool = False,
) -> List[Dict[str, Any]]:
    x_all = np.concatenate(
        [np.asarray(bundle["x_fin"], dtype=np.float32), np.asarray(bundle["x_gov"], dtype=np.float32)],
        axis=1,
    )
    y_tr = get_target_array(bundle, "train", use_refit_2024_labels=use_refit_2024_labels)
    y_va = get_target_array(bundle, "val")
    y_te = get_target_array(bundle, "test")

    x_tr, yt_tr = x_all[part_idx["train"]], y_tr[part_idx["train"]]
    x_va, yt_va = x_all[part_idx["val"]], y_va[part_idx["val"]]
    x_te, yt_te = x_all[part_idx["test"]], y_te[part_idx["test"]]

    results: List[Dict[str, Any]] = []

    # 1. Logistic Regression (always available via SciPy fallback)
    t0 = time.perf_counter()
    lr_clf = LogisticBaseline(seed=seed).fit(x_tr, yt_tr)
    p_va = lr_clf.predict_proba(x_va)
    p_te = lr_clf.predict_proba(x_te)
    th = find_best_f1_threshold(yt_va, p_va)
    elapsed = time.perf_counter() - t0
    m_te = compute_all_metrics(yt_te, p_te, threshold=th)
    results.append({"model": "Logistic", "ablation": "tabular_38d", "seed": seed, "split": "test", "elapsed_s": elapsed, **m_te})

    # 2. XGBoost (optional)
    try:
        t0 = time.perf_counter()
        xgb_clf = XGBoostBaseline(seed=seed).fit(x_tr, yt_tr, x_val=x_va, y_val=yt_va)
        p_va = xgb_clf.predict_proba(x_va)
        p_te = xgb_clf.predict_proba(x_te)
        th = find_best_f1_threshold(yt_va, p_va)
        elapsed = time.perf_counter() - t0
        m_te = compute_all_metrics(yt_te, p_te, threshold=th)
        results.append({"model": "XGBoost", "ablation": "tabular_38d", "seed": seed, "split": "test", "elapsed_s": elapsed, **m_te})
    except ImportError:
        print("[SKIP] xgboost not installed; skipping XGBoost baseline.")

    # 3. LightGBM (optional)
    try:
        t0 = time.perf_counter()
        lgb_clf = LightGBMBaseline(seed=seed).fit(x_tr, yt_tr, x_val=x_va, y_val=yt_va)
        p_va = lgb_clf.predict_proba(x_va)
        p_te = lgb_clf.predict_proba(x_te)
        th = find_best_f1_threshold(yt_va, p_va)
        elapsed = time.perf_counter() - t0
        m_te = compute_all_metrics(yt_te, p_te, threshold=th)
        results.append({"model": "LightGBM", "ablation": "tabular_38d", "seed": seed, "split": "test", "elapsed_s": elapsed, **m_te})
    except ImportError:
        print("[SKIP] lightgbm not installed; skipping LightGBM baseline.")

    # 4. Text-Only Logistic on pooled BGE-M3 embeddings (optional fast diagnostic)
    if _HAS_TORCH:
        from src.models.baselines import TextOnlyMLPBaseline

        t0 = time.perf_counter()
        x_txt = pool_text_features_np(
            np.asarray(bundle["e_mda"]),
            np.asarray(bundle["mda_mask"]),
            np.asarray(bundle["e_kam_spec"]),
            np.asarray(bundle["kam_mask"]),
            np.asarray(bundle["rho_self_mean"]),
            np.asarray(bundle["rho_peer_mean"]),
        )
        set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mlp = TextOnlyMLPBaseline(in_dim=x_txt.shape[1]).to(device)
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
        n_pos = max(float(yt_tr.sum()), 1.0)
        pw = torch.tensor([(len(yt_tr) - n_pos) / n_pos], device=device)
        crit = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        xt_tr = torch.from_numpy(x_txt[part_idx["train"]])
        yt_tr_t = torch.from_numpy(yt_tr)
        xt_va = torch.from_numpy(x_txt[part_idx["val"]]).to(device)
        xt_te = torch.from_numpy(x_txt[part_idx["test"]]).to(device)
        mlp.train()
        for _ in range(5):
            perm = torch.randperm(len(xt_tr))
            for s in range(0, len(xt_tr), 256):
                bi = perm[s : s + 256]
                opt.zero_grad()
                loss = crit(mlp(xt_tr[bi].to(device)), yt_tr_t[bi].to(device))
                loss.backward()
                opt.step()
        mlp.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(mlp(xt_va)).cpu().numpy()
            p_te = torch.sigmoid(mlp(xt_te)).cpu().numpy()
        th = find_best_f1_threshold(yt_va, p_va)
        elapsed = time.perf_counter() - t0
        m_te = compute_all_metrics(yt_te, p_te, threshold=th)
        results.append({"model": "TextOnlyMLP", "ablation": "text_pooled_2050d", "seed": seed, "split": "test", "elapsed_s": elapsed, **m_te})

    return results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & evaluate E1 DeBoil-EDL.")
    p.add_argument("--data-path", type=str, default="data/embeddings/shared_bge_m3_2017_2024.pt")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--amp", action="store_true", help="Enable mixed precision (fp16 CUDA/MPS, bf16 CPU).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--kl-lambda", type=float, default=0.05)
    p.add_argument("--aux-gamma", type=float, default=0.20)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--ablation", type=str, default="full", choices=list(ABLATION_CHOICES))
    p.add_argument("--use-refit-2024-labels", action="store_true")
    p.add_argument("--pos-weight", type=float, default=1.5, help="Positive class weight in BCE/EDL loss (mild to preserve calibration).")
    p.add_argument("--edl-weight", type=float, default=0.30, help="Weight on per-view Dirichlet Bayes risk (Path A).")
    p.add_argument("--rank-weight", type=float, default=0.25, help="Weight on pairwise top-push ranking loss (Path A).")
    p.add_argument("--top-k-avg", type=int, default=3, help="Average weights of top-k Val PR-AUC epochs (1 disables averaging).")
    p.add_argument("--no-val-calibrate", action="store_true", help="Disable Val-only Platt temperature calibration.")
    p.add_argument("--run-baselines", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="Run fast 2-epoch smoke test on a subset.")
    p.add_argument("--out-dir", type=str, default="results/tables")
    p.add_argument("--save-ckpt", type=str, default="")
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)

    print(f"[INFO] Loading bundle: {args.data_path}")
    bundle = load_shared_bundle(args.data_path)
    contract = verify_data_contract(bundle)
    print(f"[INFO] Contract verified: {json.dumps(contract, ensure_ascii=False)}")

    part_idx = get_partition_indices(bundle)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    if args.run_baselines:
        rows.extend(
            run_tabular_baselines(
                bundle, part_idx, seed=args.seed, use_refit_2024_labels=args.use_refit_2024_labels
            )
        )
        gc.collect()

    if not _HAS_TORCH:
        print("[WARN] PyTorch not installed in this Python environment; skipping neural training.")
        if rows:
            tag = f"e1_baselines_seed{args.seed}"
            export_results_table(
                rows,
                out_csv=out_dir / f"{tag}.csv",
                out_json=out_dir / f"{tag}.json",
                out_md=out_dir / f"{tag}.md",
            )
            print(f"[INFO] Exported baseline results to {out_dir / tag}.csv")
        return 0

    device = resolve_device(args.device)
    print(f"[INFO] Using device={device}, amp={args.amp}, ablation={args.ablation}, seed={args.seed}")

    tr_idx = part_idx["train"]
    va_idx = part_idx["val"]
    te_idx = part_idx["test"]
    if args.smoke_test:
        rng = np.random.RandomState(args.seed)
        tr_idx = np.sort(rng.choice(tr_idx, size=min(1024, len(tr_idx)), replace=False))
        va_idx = np.sort(rng.choice(va_idx, size=min(512, len(va_idx)), replace=False))
        te_idx = np.sort(rng.choice(te_idx, size=min(512, len(te_idx)), replace=False))
        args.epochs = min(args.epochs, 2)

    y_tr_all = get_target_array(bundle, "train", use_refit_2024_labels=args.use_refit_2024_labels)
    y_va_all = get_target_array(bundle, "val")
    y_te_all = get_target_array(bundle, "test")

    # Isolate RNG strictly before DeBoil-EDL model init & DataLoader shuffling so
    # `--run-baselines` NEVER perturbs DeBoil-EDL reproducibility across ablations.
    set_seed(args.seed)

    ds_train = E1Dataset(bundle, tr_idx, y_tr_all, include_aux=True)
    ds_val = E1Dataset(bundle, va_idx, y_va_all, include_aux=False)
    ds_test = E1Dataset(bundle, te_idx, y_te_all, include_aux=False)

    dl_train = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    dl_test = DataLoader(
        ds_test,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    train_base_rate = float(np.clip(y_tr_all[tr_idx].mean(), 1e-3, 1.0 - 1e-3))
    cfg = DeBoilEDLConfig(
        ablation=args.ablation,
        dropout=args.dropout,
        base_rate=train_base_rate,
    )
    model = DeBoilEDL(cfg).to(device)
    n_params = model.count_parameters(trainable_only=True)
    print(
        f"[INFO] DeBoil-EDL v5 trainable parameters: {n_params:,} "
        f"(has_aux_head={model.has_aux_head}, base_rate={train_base_rate:.4f})"
    )

    criterion = DeBoilEDLLoss(
        pos_weight=args.pos_weight,
        edl_weight=args.edl_weight,
        rank_weight=args.rank_weight,
        kl_lambda=args.kl_lambda,
        kl_anneal_epochs=max(1, min(8, args.epochs)),
        aux_gamma=args.aux_gamma if cfg.use_crid_aux_head else 0.0,
    )
    optimizer = torch.optim.AdamW(
        model.parameter_groups(base_lr=args.lr, weight_decay=args.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    best_val_pr_auc = -1.0
    top_k_states: List[Tuple[float, Dict[str, Any]]] = []
    best_threshold = 0.5
    bad_epochs = 0
    epoch_times: List[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in dl_train:
            e_mda = batch["e_mda"].to(device, non_blocking=True)
            mda_mask = batch["mda_mask"].to(device, non_blocking=True)
            e_kam_spec = batch["e_kam_spec"].to(device, non_blocking=True)
            kam_mask = batch["kam_mask"].to(device, non_blocking=True)
            rho_self_mean = batch["rho_self_mean"].to(device, non_blocking=True)
            rho_peer_mean = batch["rho_peer_mean"].to(device, non_blocking=True)
            x_fin = batch["x_fin"].to(device, non_blocking=True)
            x_gov = batch["x_gov"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            y_inq_aux = batch["y_inq_aux"].to(device, non_blocking=True)
            inq_aux_mask = batch["inq_aux_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with _get_autocast_context(device, args.amp):
                keep_fp16 = bool(args.amp and device.type in ("cuda", "mps"))
                out = model(
                    e_mda=e_mda if keep_fp16 else e_mda.float(),
                    mda_mask=mda_mask,
                    e_kam_spec=e_kam_spec if keep_fp16 else e_kam_spec.float(),
                    kam_mask=kam_mask,
                    rho_self_mean=rho_self_mean,
                    rho_peer_mean=rho_peer_mean,
                    x_fin=x_fin,
                    x_gov=x_gov,
                    return_aux=True,
                )
                losses = criterion(
                    out,
                    y_true=y,
                    epoch=epoch,
                    y_inq_aux=y_inq_aux,
                    inq_aux_mask=inq_aux_mask,
                )
                loss = losses["total"]

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            running_loss += float(loss.detach().cpu().item())
            n_batches += 1

        scheduler.step()
        ep_time = time.perf_counter() - t0
        epoch_times.append(ep_time)

        val_pred = predict_model(model, dl_val, device=device, use_amp=args.amp)
        if not np.isfinite(val_pred["prob"]).all() or not np.isfinite(val_pred["logit"]).all():
            print(f"[WARN] Epoch {epoch:02d} produced non-finite Val predictions; skipping checkpoint update.")
            bad_epochs += 1
            continue
        val_th = find_best_f1_threshold(val_pred["y_true"], val_pred["prob"])
        val_m = compute_all_metrics(val_pred["y_true"], val_pred["prob"], threshold=val_th)
        avg_loss = running_loss / max(1, n_batches)

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] loss={avg_loss:.4f} | "
            f"val_PR-AUC={val_m['pr_auc']:.4f} val_AUROC={val_m['auroc']:.4f} "
            f"val_ECE={val_m['ece']:.4f} | time={ep_time:.2f}s | mem={_memory_stats_mb(device):.1f}MB"
        )

        # Maintain top-k Val PR-AUC checkpoints on CPU for weight averaging
        k_keep = max(1, int(args.top_k_avg))
        if len(top_k_states) < k_keep or val_m["pr_auc"] > top_k_states[-1][0]:
            cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_k_states.append((float(val_m["pr_auc"]), cpu_state))
            top_k_states.sort(key=lambda item: item[0], reverse=True)
            top_k_states = top_k_states[:k_keep]

        if val_m["pr_auc"] > best_val_pr_auc:
            best_val_pr_auc = val_m["pr_auc"]
            best_threshold = val_th
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience and not args.smoke_test:
                print(f"[INFO] Early stopping triggered at epoch {epoch}.")
                break

    if top_k_states:
        if len(top_k_states) == 1:
            model.load_state_dict(top_k_states[0][1])
        else:
            avg_state: Dict[str, Any] = {}
            keys = list(top_k_states[0][1].keys())
            for k in keys:
                t0 = top_k_states[0][1][k]
                if t0.is_floating_point():
                    avg_state[k] = sum(st[k].float() for _, st in top_k_states) / float(len(top_k_states))
                    avg_state[k] = avg_state[k].to(t0.dtype)
                else:
                    avg_state[k] = t0
            model.load_state_dict(avg_state)
            print(f"[INFO] Loaded top-{len(top_k_states)} Val PR-AUC averaged checkpoint.")

    # Physically strip train-only CRID auxiliary head BEFORE final Val/Test inference
    model.strip_aux_head()
    assert not model.has_aux_head, "Aux head must be physically removed before inference!"

    val_pred = predict_model(model, dl_val, device=device, use_amp=args.amp)
    test_pred = predict_model(model, dl_test, device=device, use_amp=args.amp)

    # Val-only monotonic temperature + bias calibration (zero test leakage; preserves ranking)
    if args.no_val_calibrate:
        cal_scale, cal_bias = 1.0, 0.0
        val_prob_cal = val_pred["prob"]
        test_prob_cal = test_pred["prob"]
    else:
        cal_scale, cal_bias = fit_platt_calibration(val_pred["logit"], val_pred["y_true"])
        val_prob_cal = apply_platt_calibration(val_pred["logit"], cal_scale, cal_bias)
        test_prob_cal = apply_platt_calibration(test_pred["logit"], cal_scale, cal_bias)

    best_threshold = find_best_f1_threshold(val_pred["y_true"], val_prob_cal)
    val_metrics = compute_all_metrics(val_pred["y_true"], val_prob_cal, threshold=best_threshold)
    test_metrics = compute_all_metrics(test_pred["y_true"], test_prob_cal, threshold=best_threshold)
    val_diag = compute_dual_path_diagnostics(val_pred)
    test_diag = compute_dual_path_diagnostics(test_pred)
    triage = triage_quadrant_summary(
        test_pred["y_true"],
        test_pred["u_fused"],
        np.abs(test_pred["conflict_vec"]).sum(axis=1),
    )

    if args.save_ckpt:
        ckpt_path = Path(args.save_ckpt)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": cfg.__dict__,
                "state_dict": model.state_dict(),
                "threshold": best_threshold,
                "cal_scale": cal_scale,
                "cal_bias": cal_bias,
                "seed": args.seed,
            },
            ckpt_path,
        )

    mean_ep_s = float(np.mean(epoch_times)) if epoch_times else 0.0
    rows.append(
        {
            "model": "DeBoil-EDL",
            "ablation": args.ablation,
            "seed": args.seed,
            "split": "val",
            "params": n_params,
            "elapsed_s": mean_ep_s,
            **val_metrics,
            **val_diag,
        }
    )
    rows.append(
        {
            "model": "DeBoil-EDL",
            "ablation": args.ablation,
            "seed": args.seed,
            "split": "test",
            "params": n_params,
            "elapsed_s": mean_ep_s,
            **test_metrics,
            **test_diag,
        }
    )

    tag = f"e1_{args.ablation}_seed{args.seed}" + ("_smoke" if args.smoke_test else "")
    export_results_table(
        rows,
        out_csv=out_dir / f"{tag}.csv",
        out_json=out_dir / f"{tag}.json",
        out_md=out_dir / f"{tag}.md",
    )
    triage_path = out_dir / f"{tag}_triage.json"
    triage_path.write_text(json.dumps(triage, indent=2, ensure_ascii=False), encoding="utf-8")
    diag_path = out_dir / f"{tag}_diag.json"
    diag_path.write_text(
        json.dumps(
            {
                "ablation": args.ablation,
                "seed": args.seed,
                "val": val_diag,
                "test": test_diag,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"[DONE] Saved metrics -> {out_dir / tag}.csv")
    print(_format_dual_path_diag("VAL", val_diag))
    print(_format_dual_path_diag("TEST", test_diag))
    print(f"[TEST] PR-AUC={test_metrics['pr_auc']:.4f} | AUROC={test_metrics['auroc']:.4f} | "
          f"R@5%={test_metrics['recall_at_5pct']:.4f} | R@10%={test_metrics['recall_at_10pct']:.4f} | "
          f"P@100={test_metrics['precision_at_100']:.4f} | NDCG@100={test_metrics['ndcg_at_100']:.4f} | "
          f"F1={test_metrics['f1']:.4f} | G-Mean={test_metrics['g_mean']:.4f} | "
          f"ECE={test_metrics['ece']:.4f} | CS@10:1={test_metrics['cost_saving_10_1']:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
