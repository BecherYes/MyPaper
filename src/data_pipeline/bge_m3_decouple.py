"""Offline BGE-M3 Semantic Encoding, Empirical Bayes Shrinkage & Non-Negative Cone Orthogonal Decoupling.

Serves BOTH tracks from a single pass over segmented MD&A and KAM texts:
1. Track E (`E1: DeBoil-EDL`):
   - FP16 `BAAI/bge-m3` batch encoding with 1,000-firm atomic Google Drive checkpoint/resume.
   - Anisotropy removal via global mean `mu_train` fitted STRICTLY on 2018-2021 Train.
   - Strict `t-1` full-year Two-Stage Empirical Bayes hierarchical shrinkage peer template anchors
     (`m1=5.0, m2=5.0, eta=0.6`, zero division-by-zero, zero same-year disclosure-date bias).
   - Non-negative cone 2nd-order Gram-Schmidt orthogonal projection (`e_self + e_peer + e_spec`)
     with exact Pythagorean energy conservation `rho_self + rho_peer + ||e_spec||_2^2 == 1`.
   - Exports `shared_bge_m3_2017_2024.pt` tensor bundle for RTX 3050 model training.
2. Track C (`C1-1: 言审背离与审计失败`):
   - Deterministic `RawDiv` & industry-year standardized `Div_MK` (Leave-One-Firm-Out EB anchor
     over 2017-2024 + `Div_MK_lagpeer` strict `t-1` anchor over 2018-2024).
   - Populates supply-side Dual IVs (`IV1_CPAPeerDiv`, `IV2_ProvFirmPeerDiv`) & exports Stata 15+
     UTF-8 `panel_c1_div_mk.dta` (`version=118`) and `panel_c1_div_mk.parquet`.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.data_pipeline import compute_supply_side_ivs_and_spillover
from src.data_pipeline.constants import (
    BGE_M3_DIM,
    CRID_TOPIC_COLS_6,
    FIN_FEATURE_COLS_28,
    GOV_FEATURE_COLS_10,
    MAX_KAM_ITEMS,
    MAX_MDA_SEGMENTS,
)
from src.data_pipeline.io_utils import TemporalLeakageError, winsorize_panel_series

EPS: float = 1e-12

STATA_VARIABLE_LABELS_C1: Dict[str, str] = {
    "Stkcd": "证券代码(6位)",
    "Stkcd_num": "个体面板数值ID(供xtset)",
    "Year": "会计年度",
    "CSRC_Ind": "证监会行业代码(制造业二级/其他一级)",
    "CSRC_Major": "证监会行业门类(1位字母)",
    "Province": "注册地所属省份",
    "AuditFirmNorm": "会计师事务所规范简称",
    "RawDiv": "原始加权言审背离度[0,1]",
    "Div_MK": "行业-年度标准化言审背离度(LOO经验贝叶斯去模板)",
    "Div_MK_lagpeer": "言审背离度(t-1滞后同群锚点稳健性口径)",
    "Rho_Self_Mean": "KAM跨期自我复制能量占比均值",
    "Rho_Peer_Mean": "KAM同群事务所行业模板能量占比均值",
    "Spec_Energy_Mean": "KAM特质性审计应对能量占比均值",
    "CleanOpinion": "当期是否标准无保留意见(1=是)",
    "Fail_Restate": "清洁意见下事后实质性差错重述(审计失败主指标1)",
    "Fail_Viol": "清洁意见下事后财报违规处罚(审计失败主指标2)",
    "AuditFail": "清洁意见下综合审计失败(重述或违规处罚)",
    "Fail_Restate_AllOp": "全样本事后实质性差错重述(表5稳健性)",
    "Fail_Viol_AllOp": "全样本事后财报违规处罚(表5稳健性)",
    "Abs_DA": "修正Jones模型操控性应计利润绝对值|DA|",
    "DA_MJones": "修正Jones模型有向操控性应计利润DA",
    "Restate_ProfitDown_Mag": "财务重述调减净利润对数幅度",
    "AbTone_MDA": "MD&A异常语调操纵残差(王海林等,2026)",
    "Tone_MDA": "MD&A净正面语调",
    "TFIDF_Sim": "传统MD&A-KAM词频TF-IDF余弦相似度",
    "KAM_Num": "关键审计事项披露条数",
    "KAM_Len": "关键审计事项总字数自然对数",
    "KAM_ProcVerb_Density": "KAM审计应对实质核查程序动词密度(每千字)",
    "Size": "公司规模Ln(总资产)",
    "Lev": "资产负债率",
    "ROA": "总资产净利润率",
    "Loss": "当期是否亏损",
    "Growth": "营业收入增长率",
    "InvRec": "存货与应收款项占总资产比",
    "CashRatio": "货币资金占总资产比",
    "OCF": "经营活动现金流净额占总资产比",
    "Top1": "第一大股东持股比例",
    "Indep": "独立董事比例",
    "Dual": "董事长与总经理两职合一",
    "Big4": "是否国际四大会计师事务所",
    "Top8_Auditor": "是否国际四大或国内八大事务所",
    "Auditor_IndSpec": "审计师行业专长(行业市场份额>=10%)",
    "Tenure": "签字注册会计师最长连续任期Ln(1+年数)",
    "Switch": "当期是否变更会计师事务所",
    "LnFee": "境内审计费用自然对数",
    "IC_Weakness": "内部控制是否存在重大缺陷",
    "ClientImp": "客户经济重要性(占事务所当年审计收费比重)",
    "AuditLag": "审计报告时滞(日历天数)",
    "AbLag": "行业-年度去均值异常审计报告时滞",
    "InstHold": "机构投资者持股比例",
    "AnalystCov": "分析师跟踪人数Ln(1+人数)",
    "IV1_CPAPeerDiv": "工具变量1:同签字CPA同年非同大类行业其他客户平均Div_MK",
    "IV2_ProvFirmPeerDiv": "工具变量2:同事务所同省同年非同行非本CPA客户平均Div_MK",
    "Peer_Size": "同签字CPA非同行客户平均规模",
    "Peer_Lev": "同签字CPA非同行客户平均资产负债率",
    "Peer_Loss": "同签字CPA非同行客户平均亏损率",
    "MandatoryRot_Event": "未换所下签字师连续满5年法定强制轮换当年冲击",
    "MandatoryRot_Post": "法定5年强制轮换多期DID处理后指示变量",
    "Spillover_PeerInq_Lag1": "同签字CPA非同行客户t-1期收年报问询函监管溢出冲击",
    "Prov_Enforce_Intensity": "注册地省级证监局辖区前3年违规稽查处罚强度",
    "Media_Neg_Count": "年度财经媒体负面新闻报道对数篇数",
    "Inq_Curr_Flag": "年报披露后是否收到交易所当期年报问询函(表2外部效度)",
    "Inq_Curr_QCount": "当期年报问询函问题总数(表2外部效度)",
}


def l2_normalize_rows(mat: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Row-wise L2 normalization in float64/float32 without division by zero."""
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, eps)


class DeterministicMockBGEM3Encoder:
    """Fast CPU synthetic 1024-d encoder mimicking narrow-cone anisotropy + semantic token overlap.

    Used ONLY when `--mock-encoder` is explicitly passed in local unit/smoke tests.
    """

    def __init__(self, dim: int = BGE_M3_DIM, seed: int = 2026) -> None:
        self.dim = dim
        rng = np.random.default_rng(seed)
        # Shared narrow anisotropic cone direction (mimics real PLM embedding cone before centering!)
        cone = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
        self.anisotropic_cone = cone / float(np.linalg.norm(cone))

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for idx, txt in enumerate(texts):
            s = str(txt or "")
            vec = 2.2 * self.anisotropic_cone.copy()
            # Deterministic character 2-gram feature hashing so shared domain semantics align!
            clean = "".join(ch for ch in s if not ch.isspace())
            grams = [clean[i : i + 2] for i in range(max(0, len(clean) - 1))] or ["EMPTY"]
            for g in grams[:256]:
                digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                slot = h % self.dim
                sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
                vec[slot] += sign * 0.25
            norm = float(np.linalg.norm(vec))
            out[idx] = vec / max(norm, 1e-8)
        return out


def detect_optimal_batch_size(device: str) -> int:
    """Auto-select a safe FP16 batch size for BGE-M3 (~1.2GB weights) based on device & VRAM."""
    if device == "cuda":
        import torch

        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 20.0:
            return 128  # L4 / A100 / 3090
        if vram_gb >= 12.0:
            return 64   # Colab free T4 (15GB)
        if vram_gb >= 6.0:
            return 32   # RTX 3050 8GB / 3060
        return 16       # RTX 3050 4GB
    if device == "mps":
        return 32       # Apple Silicon unified memory
    return 16           # CPU fallback


class HuggingFaceBGEM3Encoder:
    """Adaptive FP16 `BAAI/bge-m3` encoder for Colab T4/L4, local RTX 3050, or Mac MPS."""

    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-m3",
        batch_size: Optional[int] = None,
        max_length: int = 512,
        device: Optional[str] = None,
        use_fp16: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.batch_size = int(batch_size) if batch_size is not None else detect_optimal_batch_size(device)
        self.max_length = int(max_length)
        self.use_fp16 = bool(use_fp16 and device in {"cuda", "mps"})

        dtype = torch.float16 if self.use_fp16 else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        try:
            self.model = AutoModel.from_pretrained(
                model_name_or_path, torch_dtype=dtype, attn_implementation="sdpa"
            )
        except (TypeError, ValueError):
            self.model = AutoModel.from_pretrained(model_name_or_path, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        n = len(texts)
        if n == 0:
            return np.zeros((0, BGE_M3_DIM), dtype=np.float32)

        # Length-sorted dynamic batching minimizes padding waste on Colab L4
        order = sorted(range(n), key=lambda i: len(str(texts[i] or "")))
        sorted_texts = [str(texts[i] or " ") for i in order]
        out_sorted = np.zeros((n, BGE_M3_DIM), dtype=np.float32)

        with torch.inference_mode():
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                batch_txt = sorted_texts[start:end]
                enc = self.tokenizer(
                    batch_txt,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                if self.use_fp16 and self.device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outputs = self.model(**enc)
                else:
                    outputs = self.model(**enc)
                # BGE-M3 dense representation uses CLS token (`[:, 0]`) L2-normalized
                cls_emb = outputs.last_hidden_state[:, 0].float()
                cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
                out_sorted[start:end] = cls_emb.cpu().numpy()

        out = np.zeros_like(out_sorted)
        for sorted_pos, orig_idx in enumerate(order):
            out[orig_idx] = out_sorted[sorted_pos]
        return out


def encode_with_firm_checkpoints(
    mda_segments_df: pd.DataFrame,
    kam_items_df: pd.DataFrame,
    checkpoint_dir: Union[str, Path],
    encoder_fn: Callable[[Sequence[str]], np.ndarray],
    checkpoint_every_firms: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Encode all MD&A segments and KAM items with atomic per-1,000-firms checkpoint/resume."""
    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    manifest_file = ckpt_path / "checkpoint_manifest.json"

    all_firms = sorted(
        set(mda_segments_df["Stkcd"].astype(str).unique())
        | set(kam_items_df["Stkcd"].astype(str).unique())
    )
    total_firms = len(all_firms)
    chunk_size = max(1, int(checkpoint_every_firms))

    mda_embs = np.zeros((len(mda_segments_df), BGE_M3_DIM), dtype=np.float32)
    kam_embs = np.zeros((len(kam_items_df), BGE_M3_DIM), dtype=np.float32)

    mda_idx_by_stk: Dict[str, np.ndarray] = {
        str(stk): grp.index.to_numpy(dtype=np.int64)
        for stk, grp in mda_segments_df.groupby("Stkcd", sort=False)
    }
    kam_idx_by_stk: Dict[str, np.ndarray] = {
        str(stk): grp.index.to_numpy(dtype=np.int64)
        for stk, grp in kam_items_df.groupby("Stkcd", sort=False)
    } if not kam_items_df.empty else {}

    resumed_chunks = 0
    computed_chunks = 0
    n_chunks = (total_firms + chunk_size - 1) // chunk_size

    for chunk_id in range(n_chunks):
        f_start = chunk_id * chunk_size
        f_end = min(f_start + chunk_size, total_firms)
        chunk_firms = all_firms[f_start:f_end]
        chunk_hash = hashlib.sha1("|".join(chunk_firms).encode("utf-8")).hexdigest()[:12]
        chunk_file = ckpt_path / f"bge_m3_chunk_{chunk_id:04d}_{chunk_hash}.npz"

        m_idx_list = [mda_idx_by_stk[s] for s in chunk_firms if s in mda_idx_by_stk]
        k_idx_list = [kam_idx_by_stk[s] for s in chunk_firms if s in kam_idx_by_stk]
        m_indices = np.concatenate(m_idx_list) if m_idx_list else np.empty((0,), dtype=np.int64)
        k_indices = np.concatenate(k_idx_list) if k_idx_list else np.empty((0,), dtype=np.int64)

        if chunk_file.exists():
            cached = np.load(chunk_file)
            if len(cached["m_indices"]) == len(m_indices) and len(cached["k_indices"]) == len(k_indices):
                if len(m_indices) > 0:
                    mda_embs[cached["m_indices"]] = cached["m_emb"].astype(np.float32)
                if len(k_indices) > 0:
                    kam_embs[cached["k_indices"]] = cached["k_emb"].astype(np.float32)
                resumed_chunks += 1
                continue

        m_texts = mda_segments_df.loc[m_indices, "seg_text"].astype(str).tolist() if len(m_indices) > 0 else []
        k_texts = kam_items_df.loc[k_indices, "kam_text"].astype(str).tolist() if len(k_indices) > 0 else []

        m_vec = encoder_fn(m_texts) if m_texts else np.zeros((0, BGE_M3_DIM), dtype=np.float32)
        k_vec = encoder_fn(k_texts) if k_texts else np.zeros((0, BGE_M3_DIM), dtype=np.float32)

        if len(m_indices) > 0:
            mda_embs[m_indices] = m_vec
        if len(k_indices) > 0:
            kam_embs[k_indices] = k_vec

        # Atomic save (`tmp -> os.replace`) without slow zlib compression on float16 arrays
        tmp_file = ckpt_path / f".tmp_chunk_{chunk_id:04d}.npz"
        np.savez(
            tmp_file,
            m_indices=m_indices,
            m_emb=m_vec.astype(np.float16),
            k_indices=k_indices,
            k_emb=k_vec.astype(np.float16),
        )
        os.replace(tmp_file, chunk_file)
        computed_chunks += 1

        manifest = {
            "total_firms": total_firms,
            "checkpoint_every_firms": chunk_size,
            "completed_chunks": chunk_id + 1,
            "total_chunks": n_chunks,
            "resumed_chunks": resumed_chunks,
            "computed_chunks": computed_chunks,
        }
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    stats = {
        "total_firms": total_firms,
        "total_chunks": n_chunks,
        "resumed_chunks": resumed_chunks,
        "computed_chunks": computed_chunks,
    }
    return mda_embs, kam_embs, stats


def load_precomputed_raw_embeddings(
    raw_dir: Union[str, Path],
    expected_n_mda: int,
    expected_n_kam: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Load precomputed FP16/FP32 raw BGE-M3 embeddings (`raw_mda_embs.npy`, `raw_kam_embs.npy`)."""
    rdir = Path(raw_dir)
    mda_path = rdir / "raw_mda_embs.npy"
    kam_path = rdir / "raw_kam_embs.npy"
    if not mda_path.exists() or not kam_path.exists():
        raise FileNotFoundError(
            f"Precomputed raw embeddings not found in {rdir} "
            f"(expected raw_mda_embs.npy and raw_kam_embs.npy)."
        )

    mda_embs = np.load(mda_path).astype(np.float32, copy=False)
    kam_embs = np.load(kam_path).astype(np.float32, copy=False)

    if mda_embs.shape != (expected_n_mda, BGE_M3_DIM):
        raise ValueError(
            f"raw_mda_embs.npy shape mismatch: got {mda_embs.shape}, expected {(expected_n_mda, BGE_M3_DIM)}"
        )
    if kam_embs.shape != (expected_n_kam, BGE_M3_DIM):
        raise ValueError(
            f"raw_kam_embs.npy shape mismatch: got {kam_embs.shape}, expected {(expected_n_kam, BGE_M3_DIM)}"
        )

    stats = {
        "source": "precomputed_raw_npy",
        "raw_dir": str(rdir),
        "n_mda": int(expected_n_mda),
        "n_kam": int(expected_n_kam),
    }
    return mda_embs, kam_embs, stats


def fit_train_only_global_mean(
    mda_segments_df: pd.DataFrame,
    mda_raw_embs: np.ndarray,
    kam_items_df: pd.DataFrame,
    kam_raw_embs: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Fit global anisotropy center `mu_train` STRICTLY on `partition == 'train'` (2018-2021)."""
    m_train_mask = (mda_segments_df["partition"] == "train").to_numpy()
    k_train_mask = (kam_items_df["partition"] == "train").to_numpy() if len(kam_items_df) > 0 else np.zeros((0,), dtype=bool)

    if not m_train_mask.any():
        raise TemporalLeakageError("No `train` partition MD&A embeddings found to fit `mu_train`!")

    # Guard against accidental year >= 2022 inside `train`
    train_years_m = set(mda_segments_df.loc[m_train_mask, "Year"].astype(int).unique())
    train_years_k = set(kam_items_df.loc[k_train_mask, "Year"].astype(int).unique()) if k_train_mask.any() else set()
    used_years = sorted(train_years_m | train_years_k)
    if any(y < 2018 or y > 2021 for y in used_years):
        raise TemporalLeakageError(
            f"LOOK-AHEAD LEAKAGE BLOCKED: `mu_train` received years outside 2018-2021: {used_years}!"
        )

    pieces = [mda_raw_embs[m_train_mask].astype(np.float64)]
    if k_train_mask.any():
        pieces.append(kam_raw_embs[k_train_mask].astype(np.float64))
    combined_train = np.vstack(pieces)
    mu_train = combined_train.mean(axis=0).astype(np.float32)

    meta = {
        "fitted_years": used_years,
        "n_train_mda_segs": int(m_train_mask.sum()),
        "n_train_kam_items": int(k_train_mask.sum()),
        "mu_train_l2_norm": float(np.linalg.norm(mu_train)),
    }
    return mu_train, meta


def center_and_unit_normalize(raw_embs: np.ndarray, mu_train: np.ndarray) -> np.ndarray:
    """Apply `Norm(e - mu_train)` in float64 precision and return float32 unit vectors."""
    if len(raw_embs) == 0:
        return np.zeros((0, raw_embs.shape[1] if raw_embs.ndim == 2 else BGE_M3_DIM), dtype=np.float32)
    centered = raw_embs.astype(np.float64) - mu_train.astype(np.float64)[None, :]
    normed = l2_normalize_rows(centered, eps=EPS)
    return normed.astype(np.float32)


def _compute_eb_peer_anchor_from_sums(
    sum_all: np.ndarray,
    n_all: int,
    sum_tau: np.ndarray,
    n_tau: int,
    sum_c_tau: np.ndarray,
    n_c_tau: int,
    sum_a_tau: np.ndarray,
    n_a_tau: int,
    sum_ac_tau: np.ndarray,
    n_ac_tau: int,
    m1: float = 5.0,
    m2: float = 5.0,
    eta: float = 0.6,
) -> np.ndarray:
    """Two-Stage Empirical Bayes Hierarchical Shrinkage (`02_final_topic_decision.md` §1.5 Eq. 2).

    Mathematically guaranteed never to divide by zero even when `n_{a,c,tau} == 0`, `n_{a,tau} == 0`,
    or `n_{c,tau} == 0`!
    """
    if n_all <= 0:
        return np.zeros_like(sum_all, dtype=np.float64)

    e_bar_global = sum_all / float(n_all)
    e_bar_tau = (sum_tau / float(n_tau)) if n_tau > 0 else e_bar_global
    e_bar_c_tau = (sum_c_tau / float(n_c_tau)) if n_c_tau > 0 else e_bar_tau

    # Stage 1: Firm x Topic shrunk toward Global Topic prior (`sum_a_tau == 0` when `n_a_tau == 0`)
    mu_firm_a_tau = (sum_a_tau + m1 * e_bar_tau) / (float(n_a_tau) + m1)

    # Stage 2: Firm x Industry x Topic shrunk toward blended (Firm x Topic, Industry x Topic) prior
    blended_prior = eta * mu_firm_a_tau + (1.0 - eta) * e_bar_c_tau
    raw_peer = (sum_ac_tau + m2 * blended_prior) / (float(n_ac_tau) + m2)
    norm = float(np.linalg.norm(raw_peer))
    if norm <= EPS:
        return np.zeros_like(raw_peer, dtype=np.float64)
    return raw_peer / norm


def decouple_kam_nonnegative_cone(
    kam_items_df: pd.DataFrame,
    kam_unit_embs: np.ndarray,
    peer_mode: str = "lagged_t_minus_1",
    m1: float = 5.0,
    m2: float = 5.0,
    eta: float = 0.6,
) -> Dict[str, np.ndarray]:
    """Perform 2nd-order Non-Negative Cone Gram-Schmidt Decoupling on centered unit KAM vectors.

    Parameters
    ----------
    peer_mode : {"lagged_t_minus_1", "same_year_loo"}
        - `"lagged_t_minus_1"`: Strictly uses ONLY `t-1` full fiscal year KAM corpus (`E1` predictive
          protocol §1.5, 100% immune to same-year disclosure date look-ahead).
        - `"same_year_loo"`: Leave-One-Firm-Out Empirical Bayes anchor in year `t` (`C1-1` full
          2017-2024 econometric panel construct `Div_MK` §2.2).
    """
    if peer_mode not in {"lagged_t_minus_1", "same_year_loo"}:
        raise ValueError(f"Unknown peer_mode: {peer_mode}")

    n_items = len(kam_items_df)
    dim = kam_unit_embs.shape[1] if n_items > 0 else BGE_M3_DIM
    e_self = np.zeros((n_items, dim), dtype=np.float32)
    e_peer = np.zeros((n_items, dim), dtype=np.float32)
    e_spec = np.zeros((n_items, dim), dtype=np.float32)
    rho_self = np.zeros((n_items,), dtype=np.float32)
    rho_peer = np.zeros((n_items,), dtype=np.float32)
    spec_energy = np.zeros((n_items,), dtype=np.float32)

    if n_items == 0:
        return {
            "e_self": e_self, "e_peer": e_peer, "e_spec": e_spec,
            "rho_self": rho_self, "rho_peer": rho_peer, "spec_energy": spec_energy,
        }

    embs64 = kam_unit_embs.astype(np.float64)
    stks = kam_items_df["Stkcd"].astype(str).to_numpy()
    years = kam_items_df["Year"].astype(int).to_numpy()
    firms = kam_items_df["AuditFirmNorm"].astype(str).to_numpy()
    inds = kam_items_df["CSRC_Ind"].astype(str).to_numpy()
    topics = kam_items_df["topic_id"].astype(int).to_numpy()

    # Index firm's own historical KAM vectors `(stk, yr, tau) -> list of row indices`
    own_by_stk_yr_tau: Dict[Tuple[str, int, int], List[int]] = {}
    # Pre-aggregate sufficient statistics `(sum_vec, count)` by year and cell keys!
    sum_yr: Dict[int, np.ndarray] = {}
    cnt_yr: Dict[int, int] = {}
    sum_yr_tau: Dict[Tuple[int, int], np.ndarray] = {}
    cnt_yr_tau: Dict[Tuple[int, int], int] = {}
    sum_yr_c_tau: Dict[Tuple[int, str, int], np.ndarray] = {}
    cnt_yr_c_tau: Dict[Tuple[int, str, int], int] = {}
    sum_yr_a_tau: Dict[Tuple[int, str, int], np.ndarray] = {}
    cnt_yr_a_tau: Dict[Tuple[int, str, int], int] = {}
    sum_yr_ac_tau: Dict[Tuple[int, str, str, int], np.ndarray] = {}
    cnt_yr_ac_tau: Dict[Tuple[int, str, str, int], int] = {}

    # Also store per-firm `(stk, yr)` sums for O(1) Leave-One-Firm-Out subtraction in `same_year_loo`
    own_sum_stk_yr: Dict[Tuple[str, int], np.ndarray] = {}
    own_cnt_stk_yr: Dict[Tuple[str, int], int] = {}
    own_sum_stk_yr_tau: Dict[Tuple[str, int, int], np.ndarray] = {}
    own_cnt_stk_yr_tau: Dict[Tuple[str, int, int], int] = {}

    zero_vec = np.zeros((dim,), dtype=np.float64)

    def _accum(d: dict, key: object, vec: np.ndarray) -> None:
        if key in d:
            d[key] += vec
        else:
            d[key] = vec.copy()

    for i in range(n_items):
        v = embs64[i]
        stk, yr, a, c, tau = stks[i], int(years[i]), firms[i], inds[i], int(topics[i])
        own_by_stk_yr_tau.setdefault((stk, yr, tau), []).append(i)

        _accum(sum_yr, yr, v)
        cnt_yr[yr] = cnt_yr.get(yr, 0) + 1

        _accum(sum_yr_tau, (yr, tau), v)
        cnt_yr_tau[(yr, tau)] = cnt_yr_tau.get((yr, tau), 0) + 1

        _accum(sum_yr_c_tau, (yr, c, tau), v)
        cnt_yr_c_tau[(yr, c, tau)] = cnt_yr_c_tau.get((yr, c, tau), 0) + 1

        _accum(sum_yr_a_tau, (yr, a, tau), v)
        cnt_yr_a_tau[(yr, a, tau)] = cnt_yr_a_tau.get((yr, a, tau), 0) + 1

        _accum(sum_yr_ac_tau, (yr, a, c, tau), v)
        cnt_yr_ac_tau[(yr, a, c, tau)] = cnt_yr_ac_tau.get((yr, a, c, tau), 0) + 1

        _accum(own_sum_stk_yr, (stk, yr), v)
        own_cnt_stk_yr[(stk, yr)] = own_cnt_stk_yr.get((stk, yr), 0) + 1

        _accum(own_sum_stk_yr_tau, (stk, yr, tau), v)
        own_cnt_stk_yr_tau[(stk, yr, tau)] = own_cnt_stk_yr_tau.get((stk, yr, tau), 0) + 1

    for i in range(n_items):
        e_kam = embs64[i]
        stk, yr, a, c, tau = stks[i], int(years[i]), firms[i], inds[i], int(topics[i])

        # 1. Self-copy basis `u1_hat`: most similar t-1 KAM of same firm & topic tau
        lag_own_indices = own_by_stk_yr_tau.get((stk, yr - 1, tau), [])
        if lag_own_indices:
            cand_vecs = embs64[lag_own_indices]
            dots = np.einsum("ij,j->i", cand_vecs, e_kam)
            best_pos = int(np.argmax(dots))
            u1_hat = cand_vecs[best_pos]
        else:
            u1_hat = zero_vec

        # 2. Empirical Bayes Peer Anchor `e_bar_peer`
        if peer_mode == "lagged_t_minus_1":
            ref_y = yr - 1
            e_bar_peer = _compute_eb_peer_anchor_from_sums(
                sum_all=sum_yr.get(ref_y, zero_vec),
                n_all=cnt_yr.get(ref_y, 0),
                sum_tau=sum_yr_tau.get((ref_y, tau), zero_vec),
                n_tau=cnt_yr_tau.get((ref_y, tau), 0),
                sum_c_tau=sum_yr_c_tau.get((ref_y, c, tau), zero_vec),
                n_c_tau=cnt_yr_c_tau.get((ref_y, c, tau), 0),
                sum_a_tau=sum_yr_a_tau.get((ref_y, a, tau), zero_vec),
                n_a_tau=cnt_yr_a_tau.get((ref_y, a, tau), 0),
                sum_ac_tau=sum_yr_ac_tau.get((ref_y, a, c, tau), zero_vec),
                n_ac_tau=cnt_yr_ac_tau.get((ref_y, a, c, tau), 0),
                m1=m1, m2=m2, eta=eta,
            )
        else:
            # Leave-One-Firm-Out (`-i`) in year `yr`: subtract ALL of firm `stk`'s year-`yr` vectors
            own_s_all = own_sum_stk_yr.get((stk, yr), zero_vec)
            own_n_all = own_cnt_stk_yr.get((stk, yr), 0)
            own_s_tau = own_sum_stk_yr_tau.get((stk, yr, tau), zero_vec)
            own_n_tau = own_cnt_stk_yr_tau.get((stk, yr, tau), 0)
            e_bar_peer = _compute_eb_peer_anchor_from_sums(
                sum_all=sum_yr.get(yr, zero_vec) - own_s_all,
                n_all=cnt_yr.get(yr, 0) - own_n_all,
                sum_tau=sum_yr_tau.get((yr, tau), zero_vec) - own_s_tau,
                n_tau=cnt_yr_tau.get((yr, tau), 0) - own_n_tau,
                sum_c_tau=sum_yr_c_tau.get((yr, c, tau), zero_vec) - own_s_tau,
                n_c_tau=cnt_yr_c_tau.get((yr, c, tau), 0) - own_n_tau,
                sum_a_tau=sum_yr_a_tau.get((yr, a, tau), zero_vec) - own_s_tau,
                n_a_tau=cnt_yr_a_tau.get((yr, a, tau), 0) - own_n_tau,
                sum_ac_tau=sum_yr_ac_tau.get((yr, a, c, tau), zero_vec) - own_s_tau,
                n_ac_tau=cnt_yr_ac_tau.get((yr, a, c, tau), 0) - own_n_tau,
                m1=m1, m2=m2, eta=eta,
            )

        # 3. Non-Negative Cone 2nd-Order Gram-Schmidt Orthogonal Projection (§1.5 Eq. 3-5)
        c1 = max(0.0, float(np.dot(e_kam, u1_hat)))
        v_self = c1 * u1_hat
        r_vec = e_kam - v_self

        if np.linalg.norm(e_bar_peer) > 1e-8:
            if c1 > 0.0:
                u2_raw = e_bar_peer - float(np.dot(e_bar_peer, u1_hat)) * u1_hat
            else:
                u2_raw = e_bar_peer
            u2_norm = float(np.linalg.norm(u2_raw))
            u2_hat = (u2_raw / u2_norm) if u2_norm > 1e-8 else zero_vec
        else:
            u2_hat = zero_vec

        c2 = max(0.0, float(np.dot(r_vec, u2_hat)))
        v_peer = c2 * u2_hat
        v_spec = r_vec - v_peer

        e_self[i] = v_self.astype(np.float32)
        e_peer[i] = v_peer.astype(np.float32)
        e_spec[i] = v_spec.astype(np.float32)
        rho_self[i] = np.float32(c1 * c1)
        rho_peer[i] = np.float32(c2 * c2)
        spec_energy[i] = np.float32(np.dot(v_spec, v_spec))

    # Assert exact Pythagorean Energy Conservation across all decoupled items!
    total_energy = rho_self.astype(np.float64) + rho_peer.astype(np.float64) + spec_energy.astype(np.float64)
    max_dev = float(np.max(np.abs(total_energy - 1.0)))
    if max_dev > 1e-4:
        raise AssertionError(
            f"Pythagorean energy conservation violated (`rho_self + rho_peer + ||e_spec||^2 != 1`): max_dev={max_dev}"
        )

    return {
        "e_self": e_self,
        "e_peer": e_peer,
        "e_spec": e_spec,
        "rho_self": rho_self,
        "rho_peer": rho_peer,
        "spec_energy": spec_energy,
    }


def compute_c1_div_mk_panel(
    master_panel: pd.DataFrame,
    mda_segments_df: pd.DataFrame,
    mda_unit_embs: np.ndarray,
    kam_items_df: pd.DataFrame,
    decoupled_loo: Dict[str, np.ndarray],
    decoupled_lag: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compute deterministic `RawDiv`, `Div_MK` (LOO 2017-2024), and `Div_MK_lagpeer` (2018-2024)."""
    df = master_panel.copy().reset_index(drop=True)

    # Index MD&A risk segments `(stk, yr) -> (weights [M_r], unit_embs [M_r, D])`
    mda_risk_mask = mda_segments_df["is_risk_segment"].to_numpy() == 1
    mda_by_key: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
    for (stk, yr), grp in mda_segments_df[mda_risk_mask].groupby(["Stkcd", "Year"], sort=False):
        idx = grp.index.to_numpy(dtype=np.int64)
        w = grp["risk_weight"].to_numpy(dtype=np.float64)
        w_sum = float(w.sum())
        w_norm = (w / w_sum) if w_sum > 0 else np.full(len(w), 1.0 / max(1, len(w)))
        mda_by_key[(str(stk), int(yr))] = (w_norm, mda_unit_embs[idx].astype(np.float64))

    # Index KAM idiosyncratic vectors `(stk, yr) -> row indices`
    kam_idx_by_key: Dict[Tuple[str, int], np.ndarray] = {}
    if not kam_items_df.empty:
        for (stk, yr), grp in kam_items_df.groupby(["Stkcd", "Year"], sort=False):
            kam_idx_by_key[(str(stk), int(yr))] = grp.index.to_numpy(dtype=np.int64)

    raw_div_loo = np.full(len(df), np.nan, dtype=np.float64)
    raw_div_lag = np.full(len(df), np.nan, dtype=np.float64)
    rho_self_mean = np.full(len(df), np.nan, dtype=np.float64)
    rho_peer_mean = np.full(len(df), np.nan, dtype=np.float64)
    spec_energy_mean = np.full(len(df), np.nan, dtype=np.float64)

    stks_arr = df["Stkcd"].astype(str).to_numpy()
    years_arr = df["Year"].astype(int).to_numpy()
    is_disc_arr = (
        df["Is_Disclaimer"].fillna(0).astype(int).to_numpy()
        if "Is_Disclaimer" in df.columns
        else np.zeros(len(df), dtype=np.int64)
    )

    for r_i in range(len(df)):
        yr = int(years_arr[r_i])
        key = (stks_arr[r_i], yr)
        k_idx = kam_idx_by_key.get(key)
        m_pair = mda_by_key.get(key)
        # CSA 1504 Art. 6 & §2.2: Div_MK is defined on non-disclaimer observations legally disclosing KAM (`L_k >= 1`)
        if is_disc_arr[r_i] == 1 or k_idx is None or len(k_idx) == 0 or m_pair is None:
            continue

        w_m, E_m = m_pair  # [M_r], [M_r, D]
        E_spec_loo = decoupled_loo["e_spec"][k_idx].astype(np.float64)  # [L_k, D]
        sim_mat_loo = np.einsum("md,kd->mk", E_m, E_spec_loo)  # [M_r, L_k]
        max_cov_loo = np.maximum(0.0, np.max(sim_mat_loo, axis=1))
        raw_div_loo[r_i] = float(np.clip(np.sum(w_m * (1.0 - max_cov_loo)), 0.0, 1.0))

        rho_self_mean[r_i] = float(np.mean(decoupled_loo["rho_self"][k_idx]))
        rho_peer_mean[r_i] = float(np.mean(decoupled_loo["rho_peer"][k_idx]))
        spec_energy_mean[r_i] = float(np.mean(decoupled_loo["spec_energy"][k_idx]))

        if yr >= 2018:
            E_spec_lag = decoupled_lag["e_spec"][k_idx].astype(np.float64)
            sim_mat_lag = np.einsum("md,kd->mk", E_m, E_spec_lag)
            max_cov_lag = np.maximum(0.0, np.max(sim_mat_lag, axis=1))
            raw_div_lag[r_i] = float(np.clip(np.sum(w_m * (1.0 - max_cov_lag)), 0.0, 1.0))

    df["RawDiv"] = raw_div_loo
    df["RawDiv_lagpeer"] = raw_div_lag
    df["Rho_Self_Mean"] = rho_self_mean
    df["Rho_Peer_Mean"] = rho_peer_mean
    df["Spec_Energy_Mean"] = spec_energy_mean

    def _standardize_ind_year(s: pd.Series, ind_col: str = "CSRC_Ind") -> pd.Series:
        out = pd.Series(np.nan, index=df.index, dtype=float)
        valid_df = df[s.notna()]
        # Year-level fallback mean/std if an industry-year cell has < 2 firms
        yr_mu = s.groupby(df["Year"]).transform("mean")
        yr_sd = s.groupby(df["Year"]).transform("std")
        for (_, _), grp in valid_df.groupby([ind_col, "Year"]):
            idx = grp.index
            vals = s.loc[idx]
            mu = float(vals.mean())
            sd = float(vals.std(ddof=0))
            if len(vals) >= 2 and sd > 1e-8:
                out.loc[idx] = (vals - mu) / sd
            else:
                # Fallback to year standardization in tiny mock cells
                f_sd = yr_sd.loc[idx].fillna(1.0).replace(0.0, 1.0)
                out.loc[idx] = (vals - yr_mu.loc[idx]) / f_sd
        return winsorize_panel_series(out)

    df["Div_MK"] = _standardize_ind_year(df["RawDiv"])
    df["Div_MK_lagpeer"] = _standardize_ind_year(df["RawDiv_lagpeer"])

    # Populate final supply-side Dual IVs (`IV1_CPAPeerDiv`, `IV2_ProvFirmPeerDiv`) using `Div_MK`!
    df = compute_supply_side_ivs_and_spillover(df, div_col="Div_MK")
    df["Stkcd_num"] = pd.to_numeric(df["Stkcd"], errors="coerce").fillna(0).astype(np.int32)
    return df


def _save_e1_tensor_bundle(bundle_np: Dict[str, object], pt_path: Path) -> str:
    """Save `E1` training bundle via `torch.save` when PyTorch is available (or pickle fallback)."""
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import torch

        torch_bundle: Dict[str, object] = {}
        for k, v in bundle_np.items():
            if isinstance(v, np.ndarray):
                if v.dtype == np.bool_:
                    torch_bundle[k] = torch.from_numpy(v).to(torch.bool)
                elif np.issubdtype(v.dtype, np.integer):
                    torch_bundle[k] = torch.from_numpy(v).to(torch.long)
                elif v.dtype == np.float16:
                    torch_bundle[k] = torch.from_numpy(v).to(torch.float16)
                else:
                    torch_bundle[k] = torch.from_numpy(v).to(torch.float32)
            else:
                torch_bundle[k] = v
        torch_bundle["storage_backend"] = "pytorch_tensor"
        torch.save(torch_bundle, pt_path)
        return "pytorch_tensor"
    except ImportError:
        bundle_copy = dict(bundle_np, storage_backend="numpy_pickle_fallback")
        with open(pt_path, "wb") as fh:
            pickle.dump(bundle_copy, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return "numpy_pickle_fallback"


def load_e1_tensor_bundle(pt_path: Union[str, Path]) -> Dict[str, object]:
    """Load `shared_bge_m3_2017_2024.pt` seamlessly whether saved via `torch.save` or numpy fallback."""
    fpath = Path(pt_path)
    try:
        import torch

        return torch.load(fpath, map_location="cpu", weights_only=False)
    except ImportError:
        with open(fpath, "rb") as fh:
            return pickle.load(fh)


def export_c1_stata_and_parquet(
    c1_df: pd.DataFrame,
    parquet_path: Union[str, Path],
    dta_path: Union[str, Path],
) -> None:
    """Export Track C (`C1-1`) panel to `.parquet` and Stata 15+ UTF-8 `.dta` (`version=118`)."""
    p_path = Path(parquet_path)
    d_path = Path(dta_path)
    p_path.parent.mkdir(parents=True, exist_ok=True)
    d_path.parent.mkdir(parents=True, exist_ok=True)

    c1_cols = [c for c in STATA_VARIABLE_LABELS_C1.keys() if c in c1_df.columns]
    extra_keep = [c for c in ("EventTime_Rot", "DualHigh_Dummy", "opinion_code", "IsST") if c in c1_df.columns]
    export_df = c1_df[c1_cols + extra_keep].copy()
    export_df.to_parquet(p_path, index=False)

    # Convert nullable Int64 (`EventTime_Rot`) to float64 so `pandas.DataFrame.to_stata(version=118)` succeeds cleanly
    stata_df = export_df.copy()
    for col in stata_df.columns:
        if str(stata_df[col].dtype) == "Int64":
            stata_df[col] = stata_df[col].astype("float64")
        elif stata_df[col].dtype == object:
            stata_df[col] = stata_df[col].fillna("").astype(str)

    var_labels = {k: v[:80] for k, v in STATA_VARIABLE_LABELS_C1.items() if k in stata_df.columns}
    stata_df.to_stata(
        d_path,
        write_index=False,
        version=118,
        variable_labels=var_labels,
    )


def run_bge_m3_encode_and_decouple(
    processed_dir: Union[str, Path] = "data/processed",
    embeddings_dir: Union[str, Path] = "data/embeddings",
    model_name_or_path: str = "BAAI/bge-m3",
    use_mock_encoder: bool = False,
    precomputed_raw_dir: Optional[Union[str, Path]] = None,
    batch_size: Optional[int] = None,
    max_length: int = 512,
    checkpoint_every_firms: int = 1000,
    eb_m1: float = 5.0,
    eb_m2: float = 5.0,
    eb_eta: float = 0.6,
) -> Dict[str, object]:
    """End-to-end offline BGE-M3 encoding (or loading precomputed raw vectors), EB decoupling & dual export."""
    proc_path = Path(processed_dir)
    emb_path = Path(embeddings_dir)
    ckpt_dir = emb_path / "checkpoints"

    master_panel = pd.read_parquet(proc_path / "master_firm_year_panel.parquet")
    mda_segments_df = pd.read_parquet(proc_path / "04_mda_segments.parquet").reset_index(drop=True)
    kam_items_df = pd.read_parquet(proc_path / "04_kam_items.parquet").reset_index(drop=True)
    crid_aux_df = pd.read_parquet(proc_path / "04_crid_train_aux_labels.parquet")

    # 1. Load precomputed raw embeddings (decoupled Colab -> local CPU mode) OR encode on-the-fly
    if precomputed_raw_dir is not None:
        mda_raw_embs, kam_raw_embs, ckpt_stats = load_precomputed_raw_embeddings(
            raw_dir=precomputed_raw_dir,
            expected_n_mda=len(mda_segments_df),
            expected_n_kam=len(kam_items_df),
        )
    else:
        encoder_fn: Callable[[Sequence[str]], np.ndarray]
        if use_mock_encoder:
            encoder_fn = DeterministicMockBGEM3Encoder(dim=BGE_M3_DIM)
        else:
            encoder_fn = HuggingFaceBGEM3Encoder(
                model_name_or_path=model_name_or_path,
                batch_size=batch_size,
                max_length=max_length,
            )
        mda_raw_embs, kam_raw_embs, ckpt_stats = encode_with_firm_checkpoints(
            mda_segments_df=mda_segments_df,
            kam_items_df=kam_items_df,
            checkpoint_dir=ckpt_dir,
            encoder_fn=encoder_fn,
            checkpoint_every_firms=checkpoint_every_firms,
        )

    # 2. Train-Only (`2018-2021`) Global Mean Centering & Unit Normalization
    mu_train, mu_meta = fit_train_only_global_mean(
        mda_segments_df, mda_raw_embs, kam_items_df, kam_raw_embs
    )
    mda_unit_embs = center_and_unit_normalize(mda_raw_embs, mu_train)
    kam_unit_embs = center_and_unit_normalize(kam_raw_embs, mu_train)

    # 3. Non-Negative Cone 2nd-Order Gram-Schmidt Decoupling:
    #    (A) Strict `t-1` full-year Empirical Bayes peer anchor for Track E (`E1` predictive tensors)
    decoupled_lag = decouple_kam_nonnegative_cone(
        kam_items_df, kam_unit_embs, peer_mode="lagged_t_minus_1", m1=eb_m1, m2=eb_m2, eta=eb_eta
    )
    #    (B) Same-year Leave-One-Firm-Out Empirical Bayes peer anchor for Track C (`C1-1` 2017-2024 `Div_MK`)
    decoupled_loo = decouple_kam_nonnegative_cone(
        kam_items_df, kam_unit_embs, peer_mode="same_year_loo", m1=eb_m1, m2=eb_m2, eta=eb_eta
    )

    # 4. Assemble Track E (`E1: DeBoil-EDL`) sequence & tabular tensors
    panel_sorted = master_panel.merge(
        crid_aux_df[["Stkcd", "Year", "aux_mask"] + CRID_TOPIC_COLS_6],
        on=["Stkcd", "Year"],
        how="left",
    ).sort_values(["Stkcd", "Year"]).reset_index(drop=True)

    n_obs = len(panel_sorted)
    key_to_obs_idx = {
        (str(s), int(y)): idx
        for idx, (s, y) in enumerate(zip(panel_sorted["Stkcd"], panel_sorted["Year"]))
    }

    e_mda_seq = np.zeros((n_obs, MAX_MDA_SEGMENTS, BGE_M3_DIM), dtype=np.float16)
    mda_mask = np.zeros((n_obs, MAX_MDA_SEGMENTS), dtype=np.bool_)
    mda_lengths = np.zeros((n_obs,), dtype=np.int64)

    mda_unit_fp16 = mda_unit_embs.astype(np.float16, copy=False)
    for row_i, (stk, yr, s_pos) in enumerate(
        zip(
            mda_segments_df["Stkcd"].astype(str).to_numpy(),
            mda_segments_df["Year"].astype(int).to_numpy(),
            mda_segments_df["seg_idx"].astype(int).to_numpy(),
        )
    ):
        obs_i = key_to_obs_idx.get((stk, int(yr)))
        if obs_i is not None and 0 <= s_pos < MAX_MDA_SEGMENTS:
            e_mda_seq[obs_i, s_pos] = mda_unit_fp16[row_i]
            mda_mask[obs_i, s_pos] = True
            if s_pos + 1 > mda_lengths[obs_i]:
                mda_lengths[obs_i] = s_pos + 1

    e_kam_spec_seq = np.zeros((n_obs, MAX_KAM_ITEMS, BGE_M3_DIM), dtype=np.float16)
    kam_mask = np.zeros((n_obs, MAX_KAM_ITEMS), dtype=np.bool_)
    kam_lengths = np.zeros((n_obs,), dtype=np.int64)
    kam_topic_ids = np.zeros((n_obs, MAX_KAM_ITEMS), dtype=np.int64)
    rho_self_seq = np.zeros((n_obs, MAX_KAM_ITEMS), dtype=np.float32)
    rho_peer_seq = np.zeros((n_obs, MAX_KAM_ITEMS), dtype=np.float32)

    kam_spec_fp16 = decoupled_lag["e_spec"].astype(np.float16, copy=False)
    kam_rho_self = decoupled_lag["rho_self"]
    kam_rho_peer = decoupled_lag["rho_peer"]
    if len(kam_items_df) > 0:
        for row_i, (stk, yr, k_pos, t_id) in enumerate(
            zip(
                kam_items_df["Stkcd"].astype(str).to_numpy(),
                kam_items_df["Year"].astype(int).to_numpy(),
                kam_items_df["kam_idx"].astype(int).to_numpy(),
                kam_items_df["topic_id"].astype(int).to_numpy(),
            )
        ):
            obs_i = key_to_obs_idx.get((stk, int(yr)))
            if obs_i is not None and 0 <= k_pos < MAX_KAM_ITEMS:
                e_kam_spec_seq[obs_i, k_pos] = kam_spec_fp16[row_i]
                kam_mask[obs_i, k_pos] = True
                kam_topic_ids[obs_i, k_pos] = int(t_id)
                rho_self_seq[obs_i, k_pos] = kam_rho_self[row_i]
                rho_peer_seq[obs_i, k_pos] = kam_rho_peer[row_i]
                if k_pos + 1 > kam_lengths[obs_i]:
                    kam_lengths[obs_i] = k_pos + 1

    # Compute item-averaged `(rho_self_mean, rho_peer_mean)` for E1 `z^{mis}` (`0` when `L_k == 0`)
    denom_lk = np.maximum(kam_lengths.astype(np.float32), 1.0)
    rho_self_bar_e1 = (rho_self_seq.sum(axis=1) / denom_lk).astype(np.float32)
    rho_peer_bar_e1 = (rho_peer_seq.sum(axis=1) / denom_lk).astype(np.float32)

    fin_scaled_cols = [f"{c}_scaled" for c in FIN_FEATURE_COLS_28]
    gov_scaled_cols = [f"{c}_scaled" for c in GOV_FEATURE_COLS_10]
    x_fin = panel_sorted[fin_scaled_cols].fillna(0.0).to_numpy(dtype=np.float32)
    x_gov = panel_sorted[gov_scaled_cols].fillna(0.0).to_numpy(dtype=np.float32)

    y_inq_aux = panel_sorted[CRID_TOPIC_COLS_6].fillna(0.0).to_numpy(dtype=np.float32)
    inq_aux_mask = (panel_sorted["aux_mask"].fillna(0).to_numpy(dtype=np.int64) == 1)

    # Final Zero-Leakage Firewall Assertions before writing `.pt`
    non_train_mask = panel_sorted["partition"].to_numpy() != "train"
    if inq_aux_mask[non_train_mask].any() or (y_inq_aux[non_train_mask].sum() != 0.0):
        raise TemporalLeakageError("CRITICAL: Non-train rows have active `y_inq_aux` in E1 `.pt` bundle!")

    e1_bundle = {
        "stkcd": panel_sorted["Stkcd"].astype(str).tolist(),
        "year": panel_sorted["Year"].to_numpy(dtype=np.int64),
        "partition": panel_sorted["partition"].astype(str).tolist(),
        "clean_opinion": panel_sorted["CleanOpinion"].fillna(1).to_numpy(dtype=np.int64),
        "is_first_time_offender": panel_sorted["Is_FirstTime_Offender"].fillna(1).to_numpy(dtype=np.int64),
        "e_mda": e_mda_seq,
        "mda_mask": mda_mask,
        "mda_lengths": mda_lengths,
        "e_kam_spec": e_kam_spec_seq,
        "kam_mask": kam_mask,
        "kam_lengths": kam_lengths,
        "kam_topic_ids": kam_topic_ids,
        "rho_self": rho_self_seq,
        "rho_peer": rho_peer_seq,
        "rho_self_mean": rho_self_bar_e1,
        "rho_peer_mean": rho_peer_bar_e1,
        "x_fin": x_fin,
        "x_gov": x_gov,
        "fin_feature_names": FIN_FEATURE_COLS_28,
        "gov_feature_names": GOV_FEATURE_COLS_10,
        "y_train_tuning": panel_sorted["Y_train_tuning"].to_numpy(dtype=np.int64),
        "y_train_refit_2024": panel_sorted["Y_train_refit_2024"].to_numpy(dtype=np.int64),
        "y_val": panel_sorted["Y_val"].to_numpy(dtype=np.int64),
        "y_test": panel_sorted["Y_test"].to_numpy(dtype=np.int64),
        "y_active": panel_sorted["Y_e1_active"].to_numpy(dtype=np.int64),
        "y_inq_aux": y_inq_aux,
        "inq_aux_mask": inq_aux_mask,
        "mu_train": mu_train,
        "mu_train_meta": mu_meta,
        "eb_hyperparams": {"m1": eb_m1, "m2": eb_m2, "eta": eb_eta},
        "checkpoint_stats": ckpt_stats,
    }

    pt_file = emb_path / "shared_bge_m3_2017_2024.pt"
    backend_used = _save_e1_tensor_bundle(e1_bundle, pt_file)

    # 5. Compute Track C (`C1-1`) `Div_MK` + Dual IVs & Export `.parquet` + Stata `.dta`
    c1_panel = compute_c1_div_mk_panel(
        master_panel=master_panel,
        mda_segments_df=mda_segments_df,
        mda_unit_embs=mda_unit_embs,
        kam_items_df=kam_items_df,
        decoupled_loo=decoupled_loo,
        decoupled_lag=decoupled_lag,
    )
    c1_parquet = proc_path / "panel_c1_div_mk.parquet"
    c1_dta = proc_path / "panel_c1_div_mk.dta"
    export_c1_stata_and_parquet(c1_panel, parquet_path=c1_parquet, dta_path=c1_dta)
    # Also mirror a copy in `embeddings_dir` so Colab -> Google Drive sync delivers both outputs in one folder
    export_c1_stata_and_parquet(
        c1_panel,
        parquet_path=emb_path / "panel_c1_div_mk.parquet",
        dta_path=emb_path / "panel_c1_div_mk.dta",
    )

    return {
        "pt_path": pt_file,
        "storage_backend": backend_used,
        "c1_parquet_path": c1_parquet,
        "c1_dta_path": c1_dta,
        "c1_panel": c1_panel,
        "mu_train_meta": mu_meta,
        "checkpoint_stats": ckpt_stats,
    }
