"""Incremental 5-seed training & evaluation runner for the 4 extra ESWA fair baselines.

Trains ONLY the 4 newly added fair baselines without touching or overwriting any
archived `DeBoil-EDL` checkpoints (`checkpoints_v3/`), main CSVs (`e1_full_seed*.csv`),
or 10-group ablation tables (`e1_*_seed42.csv`):
  1. `XGBoostPlatt`      — `XGBoostBaseline` + 2022 Val 2-param monotonic Platt calibration
  2. `ConcatMLP`         — Multimodal residual MLP (38-d tabular + 2,050-d pooled text) + Val Platt
  3. `CrossAttnMM`       — Standard Softmax MD&A-to-KAM cross-attention (no Null-Sink, safe `L_k=0`) + Val Platt
  4. `UMARStyleDempster` — 3 independently trained Dirichlet view nets + static Dempster fusion + Val Platt

Strict compliance with `AGENTS.md`:
- Zero re-encoding: reuses frozen `data/embeddings/shared_bge_m3_2017_2024.pt`.
- Strict Out-of-Time split (2018-2021 Train / 2022 Val / 2023-2024 Test) & May 1 label cutoffs.
- Supports `--skip-completed` resumability and FP16/BF16/CPU NaN-safe execution.
- Exports per-seed:
    - `e1_extra_baselines_seed{seed}.{csv,json,md}`
    - `extra_baselines_preds_seed{seed}.npz` (Val/Test calibrated probs, logits, thresholds, and `u_demp`/`k_demp`)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.metrics import (
    average_precision_score_np,
    compute_all_metrics,
    export_results_table,
    find_best_f1_threshold,
)
from src.models.baselines import XGBoostPlatt, pool_text_features_np
from src.models.data_loader import (
    E1Dataset,
    _to_numpy,
    get_partition_indices,
    get_target_array,
    load_shared_bundle,
    verify_data_contract,
)
from src.models.train_e1 import (
    apply_platt_calibration,
    fit_platt_calibration,
    set_seed,
)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from src.models.baselines import (
        ConcatMLP,
        CrossAttnMM,
        EvidentialViewLoss,
        EvidentialViewNet,
        UMARStyleDempster,
    )
    from src.models.train_e1 import _get_autocast_context, resolve_device
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    TensorDataset = None  # type: ignore[assignment]
    ConcatMLP = None  # type: ignore[assignment]
    CrossAttnMM = None  # type: ignore[assignment]
    EvidentialViewLoss = None  # type: ignore[assignment]
    EvidentialViewNet = None  # type: ignore[assignment]
    UMARStyleDempster = None  # type: ignore[assignment]
    _get_autocast_context = None  # type: ignore[assignment]
    resolve_device = None  # type: ignore[assignment]
    _HAS_TORCH = False


EXTRA_BASELINE_MODELS: Tuple[str, ...] = (
    "XGBoostPlatt",
    "ConcatMLP",
    "CrossAttnMM",
    "UMARStyleDempster",
)


def _assert_finite_probs(name: str, probs: np.ndarray) -> None:
    arr = np.asarray(probs, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise RuntimeError(f"Non-finite probabilities detected for {name}!")
    if (arr < -1e-6).any() or (arr > 1.0 + 1e-6).any():
        raise RuntimeError(f"Probabilities out of [0, 1] range for {name}: [{arr.min()}, {arr.max()}]")


def _load_top_k_avg_state(
    model: "nn.Module",
    top_k_states: List[Tuple[float, Dict[str, Any]]],
) -> None:
    if not top_k_states:
        return
    if len(top_k_states) == 1:
        model.load_state_dict(top_k_states[0][1])
        return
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


def _update_top_k_states(
    top_k_states: List[Tuple[float, Dict[str, Any]]],
    score: float,
    model: "nn.Module",
    k_keep: int,
) -> List[Tuple[float, Dict[str, Any]]]:
    k_keep = max(1, int(k_keep))
    if len(top_k_states) < k_keep or score > top_k_states[-1][0]:
        cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        top_k_states.append((float(score), cpu_state))
        top_k_states.sort(key=lambda item: item[0], reverse=True)
        top_k_states = top_k_states[:k_keep]
    return top_k_states


def _predict_concat_mlp_logits(
    model: "ConcatMLP",
    x_tab: np.ndarray,
    x_txt: np.ndarray,
    device: "torch.device",
    use_amp: bool,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    logits_all: List[np.ndarray] = []
    n = len(x_tab)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            bt = torch.from_numpy(x_tab[start:end]).to(device, non_blocking=True)
            bx = torch.from_numpy(x_txt[start:end]).to(device, non_blocking=True)
            with _get_autocast_context(device, use_amp):
                out = model(bt, bx)
            logits_all.append(out.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(logits_all, axis=0)


def train_and_eval_concat_mlp(
    x_tab_tr: np.ndarray,
    x_txt_tr: np.ndarray,
    y_tr: np.ndarray,
    x_tab_va: np.ndarray,
    x_txt_va: np.ndarray,
    y_va: np.ndarray,
    x_tab_te: np.ndarray,
    x_txt_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
    device: "torch.device",
    use_amp: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    pos_weight: float,
    top_k_avg: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.perf_counter()

    model = ConcatMLP(
        tab_dim=x_tab_tr.shape[1],
        txt_dim=x_txt_tr.shape[1],
        hidden_dim=256,
        num_res_blocks=2,
        dropout=0.30,
    ).to(device)
    n_params = model.count_parameters(trainable_only=True)

    ds_tr = TensorDataset(
        torch.from_numpy(x_tab_tr),
        torch.from_numpy(x_txt_tr),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    dl_tr = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    best_val_ap = -1.0
    bad_epochs = 0
    top_k_states: List[Tuple[float, Dict[str, Any]]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        for bt, bx, by in dl_tr:
            bt = bt.to(device, non_blocking=True)
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with _get_autocast_context(device, use_amp):
                logits = model(bt, bx)
                loss = crit(logits.float(), by.float())

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()

        sched.step()
        val_logits = _predict_concat_mlp_logits(model, x_tab_va, x_txt_va, device, use_amp)
        if not np.isfinite(val_logits).all():
            bad_epochs += 1
            continue
        val_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0)))
        val_ap = average_precision_score_np(y_va, val_prob_raw)
        top_k_states = _update_top_k_states(top_k_states, val_ap, model, top_k_avg)
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience and not smoke_test:
                break

    _load_top_k_avg_state(model, top_k_states)
    val_logits = _predict_concat_mlp_logits(model, x_tab_va, x_txt_va, device, use_amp)
    test_logits = _predict_concat_mlp_logits(model, x_tab_te, x_txt_te, device, use_amp)

    cal_scale, cal_bias = fit_platt_calibration(val_logits, y_va)
    val_prob = apply_platt_calibration(val_logits, cal_scale, cal_bias)
    test_prob = apply_platt_calibration(test_logits, cal_scale, cal_bias)
    _assert_finite_probs("ConcatMLP.val", val_prob)
    _assert_finite_probs("ConcatMLP.test", test_prob)

    th = find_best_f1_threshold(y_va, val_prob)
    elapsed = time.perf_counter() - t0

    return {
        "params": n_params,
        "elapsed_s": elapsed,
        "cal_scale": cal_scale,
        "cal_bias": cal_bias,
        "threshold": th,
        "val_logits": val_logits,
        "test_logits": test_logits,
        "val_prob": val_prob,
        "test_prob": test_prob,
        "val_metrics": compute_all_metrics(y_va, val_prob, threshold=th),
        "test_metrics": compute_all_metrics(y_te, test_prob, threshold=th),
    }


def _predict_cross_attn_logits(
    model: "CrossAttnMM",
    loader: "DataLoader",
    device: "torch.device",
    use_amp: bool,
) -> np.ndarray:
    model.eval()
    logits_all: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            e_mda = batch["e_mda"].to(device, non_blocking=True)
            mda_mask = batch["mda_mask"].to(device, non_blocking=True)
            e_kam_spec = batch["e_kam_spec"].to(device, non_blocking=True)
            kam_mask = batch["kam_mask"].to(device, non_blocking=True)
            x_fin = batch["x_fin"].to(device, non_blocking=True)
            x_gov = batch["x_gov"].to(device, non_blocking=True)
            with _get_autocast_context(device, use_amp):
                keep_fp16 = bool(use_amp and device.type in ("cuda", "mps"))
                out = model(
                    e_mda=e_mda if keep_fp16 else e_mda.float(),
                    mda_mask=mda_mask,
                    e_kam_spec=e_kam_spec if keep_fp16 else e_kam_spec.float(),
                    kam_mask=kam_mask,
                    x_fin=x_fin,
                    x_gov=x_gov,
                )
            logits_all.append(out.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(logits_all, axis=0)


def train_and_eval_cross_attn_mm(
    bundle: Dict[str, Any],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    y_tr_all: np.ndarray,
    y_va_all: np.ndarray,
    y_te_all: np.ndarray,
    seed: int,
    device: "torch.device",
    use_amp: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    pos_weight: float,
    top_k_avg: int,
    num_workers: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.perf_counter()

    ds_tr = E1Dataset(bundle, tr_idx, y_tr_all, include_aux=False)
    ds_va = E1Dataset(bundle, va_idx, y_va_all, include_aux=False)
    ds_te = E1Dataset(bundle, te_idx, y_te_all, include_aux=False)

    dl_tr = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    dl_va = DataLoader(
        ds_va,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    dl_te = DataLoader(
        ds_te,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = CrossAttnMM(
        emb_dim=1024,
        hidden_dim=256,
        num_heads=4,
        fin_dim=28,
        gov_dim=10,
        tab_hidden_dim=128,
        text_dropout=0.35,
        tab_dropout=0.20,
    ).to(device)
    n_params = model.count_parameters(trainable_only=True)

    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameter_groups(base_lr=lr, weight_decay=weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    y_va = y_va_all[va_idx]
    y_te = y_te_all[te_idx]

    best_val_ap = -1.0
    bad_epochs = 0
    top_k_states: List[Tuple[float, Dict[str, Any]]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in dl_tr:
            e_mda = batch["e_mda"].to(device, non_blocking=True)
            mda_mask = batch["mda_mask"].to(device, non_blocking=True)
            e_kam_spec = batch["e_kam_spec"].to(device, non_blocking=True)
            kam_mask = batch["kam_mask"].to(device, non_blocking=True)
            x_fin = batch["x_fin"].to(device, non_blocking=True)
            x_gov = batch["x_gov"].to(device, non_blocking=True)
            by = batch["y"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with _get_autocast_context(device, use_amp):
                keep_fp16 = bool(use_amp and device.type in ("cuda", "mps"))
                logits = model(
                    e_mda=e_mda if keep_fp16 else e_mda.float(),
                    mda_mask=mda_mask,
                    e_kam_spec=e_kam_spec if keep_fp16 else e_kam_spec.float(),
                    kam_mask=kam_mask,
                    x_fin=x_fin,
                    x_gov=x_gov,
                )
                loss = crit(logits.float(), by.float())

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()

        sched.step()
        val_logits = _predict_cross_attn_logits(model, dl_va, device, use_amp)
        if not np.isfinite(val_logits).all():
            bad_epochs += 1
            continue
        val_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0)))
        val_ap = average_precision_score_np(y_va, val_prob_raw)
        top_k_states = _update_top_k_states(top_k_states, val_ap, model, top_k_avg)
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience and not smoke_test:
                break

    _load_top_k_avg_state(model, top_k_states)
    val_logits = _predict_cross_attn_logits(model, dl_va, device, use_amp)
    test_logits = _predict_cross_attn_logits(model, dl_te, device, use_amp)

    cal_scale, cal_bias = fit_platt_calibration(val_logits, y_va)
    val_prob = apply_platt_calibration(val_logits, cal_scale, cal_bias)
    test_prob = apply_platt_calibration(test_logits, cal_scale, cal_bias)
    _assert_finite_probs("CrossAttnMM.val", val_prob)
    _assert_finite_probs("CrossAttnMM.test", test_prob)

    th = find_best_f1_threshold(y_va, val_prob)
    elapsed = time.perf_counter() - t0

    return {
        "params": n_params,
        "elapsed_s": elapsed,
        "cal_scale": cal_scale,
        "cal_bias": cal_bias,
        "threshold": th,
        "val_logits": val_logits,
        "test_logits": test_logits,
        "val_prob": val_prob,
        "test_prob": test_prob,
        "val_metrics": compute_all_metrics(y_va, val_prob, threshold=th),
        "test_metrics": compute_all_metrics(y_te, test_prob, threshold=th),
    }


def _train_single_evidential_view(
    view_net: "EvidentialViewNet",
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    device: "torch.device",
    use_amp: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    pos_weight: float,
    kl_lambda: float,
    top_k_avg: int,
    smoke_test: bool,
) -> None:
    """Strictly independent single-view Dirichlet EDL training loop."""
    ds_tr = TensorDataset(
        torch.from_numpy(x_tr.astype(np.float32, copy=False)),
        torch.from_numpy(y_tr.astype(np.float32, copy=False)),
    )
    dl_tr = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    crit = EvidentialViewLoss(
        pos_weight=pos_weight,
        kl_lambda=kl_lambda,
        kl_anneal_epochs=max(1, min(8, epochs)),
    )
    opt = torch.optim.AdamW(view_net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    best_val_ap = -1.0
    bad_epochs = 0
    top_k_states: List[Tuple[float, Dict[str, Any]]] = []

    for epoch in range(1, epochs + 1):
        view_net.train()
        for bx, by in dl_tr:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with _get_autocast_context(device, use_amp):
                op = view_net(bx)
                loss = crit(op["alpha"], by, epoch=epoch)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(view_net.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(view_net.parameters(), max_norm=1.0)
                opt.step()

        sched.step()
        view_net.eval()
        val_probs: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x_va), 512):
                end = min(start + 512, len(x_va))
                bx = torch.from_numpy(x_va[start:end].astype(np.float32, copy=False)).to(device)
                with _get_autocast_context(device, use_amp):
                    op = view_net(bx)
                val_probs.append(op["prob"].detach().cpu().numpy().astype(np.float64))
        vp = np.concatenate(val_probs, axis=0)
        if not np.isfinite(vp).all():
            bad_epochs += 1
            continue
        val_ap = average_precision_score_np(y_va, vp)
        top_k_states = _update_top_k_states(top_k_states, val_ap, view_net, top_k_avg)
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience and not smoke_test:
                break

    _load_top_k_avg_state(view_net, top_k_states)


def _predict_umar_dempster(
    model: "UMARStyleDempster",
    x_txt: np.ndarray,
    x_fin: np.ndarray,
    x_gov: np.ndarray,
    device: "torch.device",
    use_amp: bool,
    batch_size: int = 512,
) -> Dict[str, Any]:
    model.eval()
    logits_l, probs_l, b0_l, b1_l, u_l, k_l = [], [], [], [], [], []
    vb1: Dict[str, List[np.ndarray]] = {"text": [], "fin": [], "gov": []}
    vu: Dict[str, List[np.ndarray]] = {"text": [], "fin": [], "gov": []}

    n = len(x_fin)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            bt = torch.from_numpy(x_txt[start:end]).to(device, non_blocking=True)
            bf = torch.from_numpy(x_fin[start:end]).to(device, non_blocking=True)
            bg = torch.from_numpy(x_gov[start:end]).to(device, non_blocking=True)
            with _get_autocast_context(device, use_amp):
                out = model(bt, bf, bg)
            logits_l.append(out["logit"].detach().cpu().numpy().astype(np.float64))
            probs_l.append(out["prob"].detach().cpu().numpy().astype(np.float64))
            b0_l.append(out["b0_demp"].detach().cpu().numpy().astype(np.float64))
            b1_l.append(out["b1_demp"].detach().cpu().numpy().astype(np.float64))
            u_l.append(out["u_demp"].detach().cpu().numpy().astype(np.float64))
            k_l.append(out["k_demp"].detach().cpu().numpy().astype(np.float64))
            for v in ("text", "fin", "gov"):
                vb1[v].append(out["view_opinions"][v]["b1"].detach().cpu().numpy().astype(np.float64))
                vu[v].append(out["view_opinions"][v]["u"].detach().cpu().numpy().astype(np.float64))

    return {
        "logit": np.concatenate(logits_l, axis=0),
        "prob_raw": np.concatenate(probs_l, axis=0),
        "b0_demp": np.concatenate(b0_l, axis=0),
        "b1_demp": np.concatenate(b1_l, axis=0),
        "u_demp": np.concatenate(u_l, axis=0),
        "k_demp": np.concatenate(k_l, axis=0),
        "view_b1": {v: np.concatenate(lst, axis=0) for v, lst in vb1.items()},
        "view_u": {v: np.concatenate(lst, axis=0) for v, lst in vu.items()},
    }


def train_and_eval_umar_dempster(
    x_txt_tr: np.ndarray,
    x_fin_tr: np.ndarray,
    x_gov_tr: np.ndarray,
    y_tr: np.ndarray,
    x_txt_va: np.ndarray,
    x_fin_va: np.ndarray,
    x_gov_va: np.ndarray,
    y_va: np.ndarray,
    x_txt_te: np.ndarray,
    x_fin_te: np.ndarray,
    x_gov_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
    device: "torch.device",
    use_amp: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    pos_weight: float,
    kl_lambda: float,
    top_k_avg: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.perf_counter()

    model = UMARStyleDempster(
        txt_dim=x_txt_tr.shape[1],
        fin_dim=x_fin_tr.shape[1],
        gov_dim=x_gov_tr.shape[1],
        txt_hidden_dim=256,
        fin_hidden_dim=128,
        gov_hidden_dim=64,
        txt_dropout=0.30,
        tab_dropout=0.20,
    ).to(device)
    n_params = model.count_parameters(trainable_only=True)

    # Strictly independent training of each of the 3 views
    set_seed(seed * 10 + 1)
    _train_single_evidential_view(
        model.text_view,
        x_txt_tr,
        y_tr,
        x_txt_va,
        y_va,
        device=device,
        use_amp=use_amp,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr * 0.5,
        weight_decay=max(weight_decay * 3.0, 3e-2),
        patience=patience,
        pos_weight=pos_weight,
        kl_lambda=kl_lambda,
        top_k_avg=top_k_avg,
        smoke_test=smoke_test,
    )

    set_seed(seed * 10 + 2)
    _train_single_evidential_view(
        model.fin_view,
        x_fin_tr,
        y_tr,
        x_fin_va,
        y_va,
        device=device,
        use_amp=use_amp,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        pos_weight=pos_weight,
        kl_lambda=kl_lambda,
        top_k_avg=top_k_avg,
        smoke_test=smoke_test,
    )

    set_seed(seed * 10 + 3)
    _train_single_evidential_view(
        model.gov_view,
        x_gov_tr,
        y_tr,
        x_gov_va,
        y_va,
        device=device,
        use_amp=use_amp,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        pos_weight=pos_weight,
        kl_lambda=kl_lambda,
        top_k_avg=top_k_avg,
        smoke_test=smoke_test,
    )

    # Static inference-time classical Dempster combination + 2022 Val Platt calibration
    val_out = _predict_umar_dempster(model, x_txt_va, x_fin_va, x_gov_va, device, use_amp)
    test_out = _predict_umar_dempster(model, x_txt_te, x_fin_te, x_gov_te, device, use_amp)

    cal_scale, cal_bias = fit_platt_calibration(val_out["logit"], y_va)
    val_prob = apply_platt_calibration(val_out["logit"], cal_scale, cal_bias)
    test_prob = apply_platt_calibration(test_out["logit"], cal_scale, cal_bias)
    _assert_finite_probs("UMARStyleDempster.val", val_prob)
    _assert_finite_probs("UMARStyleDempster.test", test_prob)
    _assert_finite_probs("UMARStyleDempster.u_demp.test", test_out["u_demp"])

    th = find_best_f1_threshold(y_va, val_prob)
    elapsed = time.perf_counter() - t0

    return {
        "params": n_params,
        "elapsed_s": elapsed,
        "cal_scale": cal_scale,
        "cal_bias": cal_bias,
        "threshold": th,
        "val_logits": val_out["logit"],
        "test_logits": test_out["logit"],
        "val_prob": val_prob,
        "test_prob": test_prob,
        "val_u_demp": val_out["u_demp"],
        "test_u_demp": test_out["u_demp"],
        "val_k_demp": val_out["k_demp"],
        "test_k_demp": test_out["k_demp"],
        "test_b0_demp": test_out["b0_demp"],
        "test_b1_demp": test_out["b1_demp"],
        "test_view_b1": test_out["view_b1"],
        "test_view_u": test_out["view_u"],
        "val_metrics": compute_all_metrics(y_va, val_prob, threshold=th),
        "test_metrics": compute_all_metrics(y_te, test_prob, threshold=th),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Incremental 5-seed runner for the 4 extra ESWA fair baselines."
    )
    p.add_argument("--data-path", type=str, default="data/embeddings/shared_bge_m3_2017_2024.pt")
    p.add_argument("--out-dir", type=str, default="results/tables")
    p.add_argument(
        "--pred-dir",
        type=str,
        default="",
        help="Optional directory for `extra_baselines_preds_seed{seed}.npz` (defaults to `--out-dir`).",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--amp", action="store_true", help="Enable mixed precision (fp16 CUDA/MPS, bf16 CPU).")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--pos-weight", type=float, default=1.5)
    p.add_argument("--kl-lambda", type=float, default=0.05)
    p.add_argument("--top-k-avg", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--use-refit-2024-labels", action="store_true")
    p.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=list(EXTRA_BASELINE_MODELS),
        choices=list(EXTRA_BASELINE_MODELS),
    )
    p.add_argument("--skip-completed", action="store_true", help="Skip seeds whose CSV & NPZ already exist.")
    p.add_argument("--smoke-test", action="store_true", help="Run fast 2-epoch subset smoke test.")
    return p.parse_args(argv)


def _seed_is_complete(
    csv_path: Path,
    npz_path: Path,
    required_models: Sequence[str],
) -> bool:
    """Return True iff every requested model exists in BOTH the seed CSV and NPZ cache."""
    if not (csv_path.exists() and npz_path.exists()):
        return False
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            csv_models = {
                r.get("model", "")
                for r in csv.DictReader(f)
                if r.get("split") == "test" and r.get("model")
            }
        with np.load(npz_path, allow_pickle=False) as z:
            npz_files = set(z.files)
    except Exception:
        return False

    for m in required_models:
        if m not in csv_models or f"test_prob_{m}" not in npz_files:
            return False
        if m == "UMARStyleDempster" and "test_u_demp" not in npz_files:
            return False
    return True


def _merge_existing_seed_outputs(
    csv_path: Path,
    npz_path: Path,
    new_rows: List[Dict[str, Any]],
    new_payload: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Preserve already-completed models in an existing seed CSV/NPZ when running a subset."""
    new_models = {str(r["model"]) for r in new_rows if "model" in r}
    merged_rows: List[Dict[str, Any]] = []
    if csv_path.exists():
        try:
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    if r.get("model") in new_models:
                        continue
                    parsed: Dict[str, Any] = {}
                    for k, v in r.items():
                        if v == "":
                            continue
                        if k in ("model", "ablation", "split"):
                            parsed[k] = v
                        elif k in ("seed", "params"):
                            try:
                                parsed[k] = int(float(v))
                            except ValueError:
                                parsed[k] = v
                        else:
                            try:
                                parsed[k] = float(v)
                            except ValueError:
                                parsed[k] = v
                    merged_rows.append(parsed)
        except Exception:
            merged_rows = []
    merged_rows.extend(new_rows)

    merged_payload: Dict[str, Any] = {}
    if npz_path.exists():
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                old_idx = z["test_row_idx"] if "test_row_idx" in z.files else None
                if old_idx is not None and np.array_equal(
                    np.asarray(old_idx, dtype=np.int64),
                    np.asarray(new_payload["test_row_idx"], dtype=np.int64),
                ):
                    for k in z.files:
                        merged_payload[k] = z[k]
        except Exception:
            merged_payload = {}
    merged_payload.update(new_payload)
    return merged_rows, merged_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    pred_dir = Path(args.pred_dir) if args.pred_dir else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    suffix = "_smoke" if args.smoke_test else ""
    pending_seeds: List[int] = []
    for s in args.seeds:
        csv_path = out_dir / f"e1_extra_baselines_seed{s}{suffix}.csv"
        npz_path = pred_dir / f"extra_baselines_preds_seed{s}{suffix}.npz"
        if args.skip_completed and _seed_is_complete(csv_path, npz_path, args.models):
            print(f"[SKIP] Seed {s} already completed for {args.models}: {csv_path.name} & {npz_path.name}")
            continue
        pending_seeds.append(s)

    if not pending_seeds:
        print("[INFO] All requested seeds already completed. Nothing to run.")
        return 0

    print(f"[INFO] Loading shared bundle: {args.data_path}")
    bundle = load_shared_bundle(args.data_path)
    contract = verify_data_contract(bundle)
    print(f"[INFO] Data contract verified: {json.dumps(contract, ensure_ascii=False)}")

    part_idx = get_partition_indices(bundle)
    y_tr_all = get_target_array(bundle, "train", use_refit_2024_labels=args.use_refit_2024_labels)
    y_va_all = get_target_array(bundle, "val")
    y_te_all = get_target_array(bundle, "test")

    x_fin_all = _to_numpy(bundle["x_fin"]).astype(np.float32, copy=False)
    x_gov_all = _to_numpy(bundle["x_gov"]).astype(np.float32, copy=False)
    x_tab_all = np.concatenate([x_fin_all, x_gov_all], axis=1)

    need_pooled_txt = any(m in args.models for m in ("ConcatMLP", "UMARStyleDempster"))
    x_txt_all: Optional[np.ndarray] = None
    if need_pooled_txt:
        print("[INFO] Precomputing masked mean-pooled text features (2,050-d) once across seeds...")
        x_txt_all = pool_text_features_np(
            _to_numpy(bundle["e_mda"]),
            _to_numpy(bundle["mda_mask"]),
            _to_numpy(bundle["e_kam_spec"]),
            _to_numpy(bundle["kam_mask"]),
            _to_numpy(bundle["rho_self_mean"]),
            _to_numpy(bundle["rho_peer_mean"]),
        )

    device = resolve_device(args.device) if _HAS_TORCH else None
    print(f"[INFO] Device={device}, amp={args.amp}, models={args.models}, seeds={pending_seeds}")

    for seed in pending_seeds:
        print(f"\n==================== Extra Baselines | Seed {seed} ====================")
        tr_idx = part_idx["train"]
        va_idx = part_idx["val"]
        te_idx = part_idx["test"]
        epochs = args.epochs
        if args.smoke_test:
            rng = np.random.RandomState(seed)
            tr_idx = np.sort(rng.choice(tr_idx, size=min(1024, len(tr_idx)), replace=False))
            va_idx = np.sort(rng.choice(va_idx, size=min(512, len(va_idx)), replace=False))
            te_idx = np.sort(rng.choice(te_idx, size=min(512, len(te_idx)), replace=False))
            epochs = min(epochs, 2)

        y_tr = y_tr_all[tr_idx]
        y_va = y_va_all[va_idx]
        y_te = y_te_all[te_idx]

        x_tab_tr, x_tab_va, x_tab_te = x_tab_all[tr_idx], x_tab_all[va_idx], x_tab_all[te_idx]
        x_fin_tr, x_fin_va, x_fin_te = x_fin_all[tr_idx], x_fin_all[va_idx], x_fin_all[te_idx]
        x_gov_tr, x_gov_va, x_gov_te = x_gov_all[tr_idx], x_gov_all[va_idx], x_gov_all[te_idx]

        rows: List[Dict[str, Any]] = []
        pred_payload: Dict[str, Any] = {
            "seed": np.int64(seed),
            "val_row_idx": va_idx.astype(np.int64),
            "test_row_idx": te_idx.astype(np.int64),
            "y_val": y_va.astype(np.float32),
            "y_test": y_te.astype(np.float32),
        }

        # 1. XGBoostPlatt
        if "XGBoostPlatt" in args.models:
            try:
                set_seed(seed)
                t0 = time.perf_counter()
                xgb_platt = XGBoostPlatt(seed=seed).fit(x_tab_tr, y_tr, x_val=x_tab_va, y_val=y_va)
                val_prob = xgb_platt.predict_proba(x_tab_va)
                test_prob = xgb_platt.predict_proba(x_tab_te)
                val_prob_raw = xgb_platt.predict_raw_proba(x_tab_va)
                test_prob_raw = xgb_platt.predict_raw_proba(x_tab_te)
                val_logits = xgb_platt.predict_logits(x_tab_va)
                test_logits = xgb_platt.predict_logits(x_tab_te)
                _assert_finite_probs("XGBoostPlatt.val", val_prob)
                _assert_finite_probs("XGBoostPlatt.test", test_prob)
                th = find_best_f1_threshold(y_va, val_prob)
                elapsed = time.perf_counter() - t0

                m_va = compute_all_metrics(y_va, val_prob, threshold=th)
                m_te = compute_all_metrics(y_te, test_prob, threshold=th)
                for split_name, metrics in (("val", m_va), ("test", m_te)):
                    rows.append(
                        {
                            "model": "XGBoostPlatt",
                            "ablation": "tabular_38d_platt",
                            "seed": seed,
                            "split": split_name,
                            "params": 0,
                            "elapsed_s": elapsed,
                            "cal_scale": xgb_platt.cal_scale,
                            "cal_bias": xgb_platt.cal_bias,
                            **metrics,
                        }
                    )
                pred_payload["val_prob_XGBoostPlatt"] = val_prob.astype(np.float32)
                pred_payload["test_prob_XGBoostPlatt"] = test_prob.astype(np.float32)
                pred_payload["val_prob_raw_XGBoostPlatt"] = val_prob_raw.astype(np.float32)
                pred_payload["test_prob_raw_XGBoostPlatt"] = test_prob_raw.astype(np.float32)
                pred_payload["val_logit_XGBoostPlatt"] = val_logits.astype(np.float32)
                pred_payload["test_logit_XGBoostPlatt"] = test_logits.astype(np.float32)
                pred_payload["threshold_XGBoostPlatt"] = np.float64(th)
                pred_payload["cal_scale_XGBoostPlatt"] = np.float64(xgb_platt.cal_scale)
                pred_payload["cal_bias_XGBoostPlatt"] = np.float64(xgb_platt.cal_bias)
                print(
                    f"[XGBoostPlatt | seed={seed}] TEST PR-AUC={m_te['pr_auc']:.4f} | "
                    f"AUROC={m_te['auroc']:.4f} | ECE={m_te['ece']:.4f} | "
                    f"R@10%={m_te['recall_at_10pct']:.4f} | time={elapsed:.1f}s"
                )
            except ImportError as exc:
                print(f"[SKIP] XGBoostPlatt skipped (xgboost missing): {exc}")

        # 2. ConcatMLP
        if "ConcatMLP" in args.models:
            if not _HAS_TORCH:
                print("[SKIP] ConcatMLP skipped (PyTorch not installed).")
            else:
                assert x_txt_all is not None and device is not None
                res = train_and_eval_concat_mlp(
                    x_tab_tr=x_tab_tr,
                    x_txt_tr=x_txt_all[tr_idx],
                    y_tr=y_tr,
                    x_tab_va=x_tab_va,
                    x_txt_va=x_txt_all[va_idx],
                    y_va=y_va,
                    x_tab_te=x_tab_te,
                    x_txt_te=x_txt_all[te_idx],
                    y_te=y_te,
                    seed=seed,
                    device=device,
                    use_amp=args.amp,
                    epochs=epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    patience=args.patience,
                    pos_weight=args.pos_weight,
                    top_k_avg=args.top_k_avg,
                    smoke_test=args.smoke_test,
                )
                for split_name, metrics in (("val", res["val_metrics"]), ("test", res["test_metrics"])):
                    rows.append(
                        {
                            "model": "ConcatMLP",
                            "ablation": "multimodal_concat_2088d",
                            "seed": seed,
                            "split": split_name,
                            "params": res["params"],
                            "elapsed_s": res["elapsed_s"],
                            "cal_scale": res["cal_scale"],
                            "cal_bias": res["cal_bias"],
                            **metrics,
                        }
                    )
                pred_payload["val_prob_ConcatMLP"] = res["val_prob"].astype(np.float32)
                pred_payload["test_prob_ConcatMLP"] = res["test_prob"].astype(np.float32)
                pred_payload["val_logit_ConcatMLP"] = res["val_logits"].astype(np.float32)
                pred_payload["test_logit_ConcatMLP"] = res["test_logits"].astype(np.float32)
                pred_payload["threshold_ConcatMLP"] = np.float64(res["threshold"])
                pred_payload["cal_scale_ConcatMLP"] = np.float64(res["cal_scale"])
                pred_payload["cal_bias_ConcatMLP"] = np.float64(res["cal_bias"])
                m_te = res["test_metrics"]
                print(
                    f"[ConcatMLP | seed={seed}] TEST PR-AUC={m_te['pr_auc']:.4f} | "
                    f"AUROC={m_te['auroc']:.4f} | ECE={m_te['ece']:.4f} | "
                    f"R@10%={m_te['recall_at_10pct']:.4f} | time={res['elapsed_s']:.1f}s"
                )

        # 3. CrossAttnMM
        if "CrossAttnMM" in args.models:
            if not _HAS_TORCH:
                print("[SKIP] CrossAttnMM skipped (PyTorch not installed).")
            else:
                assert device is not None
                res = train_and_eval_cross_attn_mm(
                    bundle=bundle,
                    tr_idx=tr_idx,
                    va_idx=va_idx,
                    te_idx=te_idx,
                    y_tr_all=y_tr_all,
                    y_va_all=y_va_all,
                    y_te_all=y_te_all,
                    seed=seed,
                    device=device,
                    use_amp=args.amp,
                    epochs=epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    patience=args.patience,
                    pos_weight=args.pos_weight,
                    top_k_avg=args.top_k_avg,
                    num_workers=args.num_workers,
                    smoke_test=args.smoke_test,
                )
                for split_name, metrics in (("val", res["val_metrics"]), ("test", res["test_metrics"])):
                    rows.append(
                        {
                            "model": "CrossAttnMM",
                            "ablation": "han_softmax_cross_attn",
                            "seed": seed,
                            "split": split_name,
                            "params": res["params"],
                            "elapsed_s": res["elapsed_s"],
                            "cal_scale": res["cal_scale"],
                            "cal_bias": res["cal_bias"],
                            **metrics,
                        }
                    )
                pred_payload["val_prob_CrossAttnMM"] = res["val_prob"].astype(np.float32)
                pred_payload["test_prob_CrossAttnMM"] = res["test_prob"].astype(np.float32)
                pred_payload["val_logit_CrossAttnMM"] = res["val_logits"].astype(np.float32)
                pred_payload["test_logit_CrossAttnMM"] = res["test_logits"].astype(np.float32)
                pred_payload["threshold_CrossAttnMM"] = np.float64(res["threshold"])
                pred_payload["cal_scale_CrossAttnMM"] = np.float64(res["cal_scale"])
                pred_payload["cal_bias_CrossAttnMM"] = np.float64(res["cal_bias"])
                m_te = res["test_metrics"]
                print(
                    f"[CrossAttnMM | seed={seed}] TEST PR-AUC={m_te['pr_auc']:.4f} | "
                    f"AUROC={m_te['auroc']:.4f} | ECE={m_te['ece']:.4f} | "
                    f"R@10%={m_te['recall_at_10pct']:.4f} | time={res['elapsed_s']:.1f}s"
                )

        # 4. UMARStyleDempster
        if "UMARStyleDempster" in args.models:
            if not _HAS_TORCH:
                print("[SKIP] UMARStyleDempster skipped (PyTorch not installed).")
            else:
                assert x_txt_all is not None and device is not None
                res = train_and_eval_umar_dempster(
                    x_txt_tr=x_txt_all[tr_idx],
                    x_fin_tr=x_fin_tr,
                    x_gov_tr=x_gov_tr,
                    y_tr=y_tr,
                    x_txt_va=x_txt_all[va_idx],
                    x_fin_va=x_fin_va,
                    x_gov_va=x_gov_va,
                    y_va=y_va,
                    x_txt_te=x_txt_all[te_idx],
                    x_fin_te=x_fin_te,
                    x_gov_te=x_gov_te,
                    y_te=y_te,
                    seed=seed,
                    device=device,
                    use_amp=args.amp,
                    epochs=epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    patience=args.patience,
                    pos_weight=args.pos_weight,
                    kl_lambda=args.kl_lambda,
                    top_k_avg=args.top_k_avg,
                    smoke_test=args.smoke_test,
                )
                for split_name, metrics in (("val", res["val_metrics"]), ("test", res["test_metrics"])):
                    rows.append(
                        {
                            "model": "UMARStyleDempster",
                            "ablation": "independent_3view_dempster",
                            "seed": seed,
                            "split": split_name,
                            "params": res["params"],
                            "elapsed_s": res["elapsed_s"],
                            "cal_scale": res["cal_scale"],
                            "cal_bias": res["cal_bias"],
                            "mean_u_demp": float(
                                res["val_u_demp"].mean() if split_name == "val" else res["test_u_demp"].mean()
                            ),
                            "mean_k_demp": float(
                                res["val_k_demp"].mean() if split_name == "val" else res["test_k_demp"].mean()
                            ),
                            **metrics,
                        }
                    )
                pred_payload["val_prob_UMARStyleDempster"] = res["val_prob"].astype(np.float32)
                pred_payload["test_prob_UMARStyleDempster"] = res["test_prob"].astype(np.float32)
                pred_payload["val_logit_UMARStyleDempster"] = res["val_logits"].astype(np.float32)
                pred_payload["test_logit_UMARStyleDempster"] = res["test_logits"].astype(np.float32)
                pred_payload["threshold_UMARStyleDempster"] = np.float64(res["threshold"])
                pred_payload["cal_scale_UMARStyleDempster"] = np.float64(res["cal_scale"])
                pred_payload["cal_bias_UMARStyleDempster"] = np.float64(res["cal_bias"])
                pred_payload["val_u_demp"] = res["val_u_demp"].astype(np.float32)
                pred_payload["test_u_demp"] = res["test_u_demp"].astype(np.float32)
                pred_payload["val_k_demp"] = res["val_k_demp"].astype(np.float32)
                pred_payload["test_k_demp"] = res["test_k_demp"].astype(np.float32)
                pred_payload["test_b0_demp"] = res["test_b0_demp"].astype(np.float32)
                pred_payload["test_b1_demp"] = res["test_b1_demp"].astype(np.float32)
                for v in ("text", "fin", "gov"):
                    pred_payload[f"test_view_b1_{v}"] = res["test_view_b1"][v].astype(np.float32)
                    pred_payload[f"test_view_u_{v}"] = res["test_view_u"][v].astype(np.float32)
                m_te = res["test_metrics"]
                print(
                    f"[UMARStyleDempster | seed={seed}] TEST PR-AUC={m_te['pr_auc']:.4f} | "
                    f"AUROC={m_te['auroc']:.4f} | ECE={m_te['ece']:.4f} | "
                    f"R@10%={m_te['recall_at_10pct']:.4f} | mean_u_demp={res['test_u_demp'].mean():.4f} | "
                    f"time={res['elapsed_s']:.1f}s"
                )

        if rows:
            tag = f"e1_extra_baselines_seed{seed}{suffix}"
            csv_path = out_dir / f"{tag}.csv"
            npz_path = pred_dir / f"extra_baselines_preds_seed{seed}{suffix}.npz"
            rows_to_save, payload_to_save = _merge_existing_seed_outputs(
                csv_path, npz_path, rows, pred_payload
            )
            export_results_table(
                rows_to_save,
                out_csv=csv_path,
                out_json=out_dir / f"{tag}.json",
                out_md=out_dir / f"{tag}.md",
            )
            np.savez_compressed(npz_path, **payload_to_save)
            print(f"[DONE] Exported {csv_path} & {npz_path}")

        gc.collect()
        if _HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
