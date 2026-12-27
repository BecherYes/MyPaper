"""Step 04: Segment CNRDS CMDA paragraphs, normalize KAMD 12 topics, and map CRID 6 inquiry topics.

Key Methodological & Anti-Leakage Guarantees:
1. ~30-line core regex segmenter splits `CMDA` along CSRC annual report section headers and natural
   paragraphs, retaining operating & risk/outlook sections (`L_m <= 32`), tagging `is_risk_section`,
   and computing normalized risk weights `w_{i,t,m}` for `C1-1` `Div_MK` + `AbTone_MDA` (王海林等, 2026).
2. Merges & cross-fills `CNRDS KAMD` with `CSMAR FIN_Audit_KAM`, maps every KAM to 12 canonical audit
   topics `tau in {1..12}`, strictly enforces CSA 1504 Article 6 (`L_k = 0` on Disclaimer of Opinion),
   caps `0 <= L_k <= 6`, and computes `TFIDF_Sim` (IDF fitted ONLY on 2018-2021 Train!) and
   `KAM_ProcVerb_Density`.
3. Maps `CNRDS CRID` contemporaneous annual report inquiry letters (`TargetYear == t`) to 6 canonical
   audit topics `y_{i,t}^{inq} in {0,1}^6` via keyword + prototype matching, and enforces a PHYSICAL
   TRAIN-ONLY FIREWALL: `val` and `test` rows have `aux_mask = 0` and all 6 targets zeroed out!
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.data_pipeline.constants import (
    AUDIT_PROCEDURE_VERBS,
    CHINESE_NEG_TERMS,
    CHINESE_POS_TERMS,
    CHINESE_RISK_TERMS,
    CRID_TOPIC_COLS_6,
    CRID_TOPICS_6,
    KAM_TOPIC_ID_TO_NAME,
    KAM_TOPICS_12,
    MAX_KAM_ITEMS,
    MAX_MDA_SEGMENTS,
    MDA_RISK_HEADER_PATTERNS,
    assign_e1_partition,
)
from src.data_pipeline.io_utils import (
    ReadOnlyDirSnapshot,
    TemporalLeakageError,
    assert_output_not_in_raw,
    extract_year,
    load_concat_tables,
    normalize_stkcd,
    winsorize_panel_series,
)

CMDA_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    "Accper": ("Accper", "Year", "会计年度", "统计截止日期"),
    "MDAContent": ("MDAContent", "Content", "经营讨论与分析内容", "管理层讨论与分析内容", "文本内容"),
    "PosWords": ("PosWords", "积极词数", "正面词数"),
    "NegWords": ("NegWords", "消极词数", "负面词数"),
    "Tone1": ("Tone1", "语调1"),
    "Tone2": ("Tone2", "语调2"),
}

KAMD_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "证券代码", "股票代码"),
    "Accper": ("Accper", "Year", "会计年度", "会计截止日期", "报表截止日", "统计截止日期"),
    "KAMTitle": ("KAMTitle", "KAMType", "MatterClass", "Classification", "关键审计事项标题", "关键审计事项类别", "关键审计事项分类", "事项标题", "事项分类"),
    "KAMDesc": ("KAMDesc", "Description", "关键审计事项描述", "事项描述", "关键审计事项内容"),
    "KAMResponse": ("KAMResponse", "AuditResp", "Method", "审计应对", "审计应对方法", "审计应对程序"),
}

CRID_TEXT_ALIASES: Dict[str, Sequence[str]] = {
    "Stkcd": ("Stkcd", "Symbol", "Scode", "SCode", "证券代码", "股票代码"),
    "LetterType": ("LetterType", "Ltrcat", "函件类别", "问询函类别"),
    "TargetYear": ("TargetYear", "ReportPeriod", "Accper", "针对报告期", "会计年度"),
    "InquiryDate": ("InquiryDate", "Dspthdt", "SendDate", "AnnounceDate", "发函日期", "收函日期"),
    "InquiryTitle": ("InquiryTitle", "Inqtitl", "问询标题"),
    "InquiryContent": ("InquiryContent", "Inqcntet", "QuestionContent", "Content", "问询具体内容", "问询内容", "问题内容"),
    "InquiryContent_Full": ("InquiryContent_Full",),
}

HEADER_SPLIT_RE = re.compile(
    r"(?m)(?=^(?:\s*[一二三四五六七八九十]+[、．.]|\s*\([一二三四五六七八九十]+\)|\s*（[一二三四五六七八九十]+）|\s*\d+[、．.]\s*[^\d]))"
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；])")
NOISE_LINE_RE = re.compile(r"^[\s\-_=*#0-9.|/\\table%]+$|^\s*(?:单位[:：]|币种[:：]|适用\s*□|□适用|√适用).*$")
EMPTY_KAM_PLACEHOLDERS = {"", "无", "不适用", "无关键审计事项", "本年度无关键审计事项", "-", "--", "NAN", "NONE", "N/A"}


def _count_lexicon_hits(text: str, terms: Sequence[str]) -> int:
    return sum(text.count(t) for t in terms)


def segment_mda_text(raw_text: object, max_segments: int = MAX_MDA_SEGMENTS) -> List[Dict[str, object]]:
    """~30-line regex MD&A paragraph segmenter aligned with CSRC annual report structure."""
    if raw_text is None or (isinstance(raw_text, float) and np.isnan(raw_text)):
        return []
    cleaned = re.sub(r"<[^>]+>", "\n", str(raw_text)).replace("\r\n", "\n").replace("\r", "\n")
    blocks = HEADER_SPLIT_RE.split(cleaned)
    in_risk_sec = False
    candidates: List[Dict[str, object]] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.split("\n") if ln.strip() and not NOISE_LINE_RE.match(ln)]
        if not lines:
            continue
        head = lines[0][:80]
        if any(pat in head for pat in MDA_RISK_HEADER_PATTERNS):
            in_risk_sec = True
        elif re.match(r"^[一二三四五六七八九十]+[、．.]", head):
            in_risk_sec = any(pat in head for pat in MDA_RISK_HEADER_PATTERNS)
        buf = ""
        for para in lines:
            chunks = SENTENCE_SPLIT_RE.split(para) if len(para) > 480 else [para]
            for ch in chunks:
                ch = re.sub(r"\s+", " ", ch).strip()
                if not ch:
                    continue
                buf = f"{buf} {ch}".strip() if buf else ch
                if len(buf) >= 35:
                    rw = _count_lexicon_hits(buf, CHINESE_RISK_TERMS)
                    candidates.append({"text": buf[:512], "is_risk": int(in_risk_sec or rw >= 2), "risk_words": rw})
                    buf = ""
        if len(buf) >= 20:
            rw = _count_lexicon_hits(buf, CHINESE_RISK_TERMS)
            candidates.append({"text": buf[:512], "is_risk": int(in_risk_sec or rw >= 2), "risk_words": rw})
    if len(candidates) > max_segments:
        risk_segs = [c for c in candidates if c["is_risk"] == 1]
        other_segs = [c for c in candidates if c["is_risk"] == 0]
        keep_risk = risk_segs[: max_segments // 2 + 4]
        keep_other = other_segs[: max(0, max_segments - len(keep_risk))]
        selected_ids = {id(x) for x in (keep_risk + keep_other)}
        candidates = [c for c in candidates if id(c) in selected_ids][:max_segments]
    return candidates


def classify_kam_topic_12(title: object, desc: object = "") -> Tuple[int, str]:
    """Normalize raw KAM title & description into 12 standard audit topics `tau in {1..12}`."""
    t_str = str(title or "").strip()
    d_str = str(desc or "").strip()[:300]

    # Title match takes 3x weight over body description so primary subject dominates
    best_tid = 12
    best_score = 0
    for tid, _, cname, keywords in KAM_TOPICS_12:
        score = sum(3 for kw in keywords if kw in t_str) + sum(1 for kw in keywords if kw in d_str)
        if score > best_score:
            best_score = score
            best_tid = tid
    return best_tid, KAM_TOPIC_ID_TO_NAME[best_tid]


def classify_crid_inquiry_6(text: object) -> np.ndarray:
    """Map annual report inquiry letter text into 6 binary audit topics `y^{inq} in {0, 1}^6`."""
    vec = np.zeros(len(CRID_TOPICS_6), dtype=int)
    s = str(text or "").strip()
    if not s or s.upper() in {"NAN", "NONE"}:
        return vec

    for idx, _, _, keywords in CRID_TOPICS_6:
        hits = sum(1 for kw in keywords if kw in s)
        if hits >= 1:
            vec[idx] = 1

    # Prototype char-bigram fallback if an inquiry letter used non-standard phrasing
    if vec.sum() == 0 and len(s) >= 8:
        s_grams = Counter(s[i : i + 2] for i in range(len(s) - 1))
        best_idx = 0
        best_sim = -1.0
        for idx, _, cname, keywords in CRID_TOPICS_6:
            proto = cname + "".join(keywords)
            p_grams = Counter(proto[i : i + 2] for i in range(len(proto) - 1))
            dot = sum(v * p_grams.get(k, 0) for k, v in s_grams.items())
            sim = dot / (math.sqrt(sum(v * v for v in s_grams.values())) * math.sqrt(sum(v * v for v in p_grams.values())) + 1e-8)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_sim > 0.05:
            vec[best_idx] = 1
    return vec


def _compute_train_fitted_tfidf_cosine(
    df_text: pd.DataFrame,
    mda_col: str = "MDA_FullText",
    kam_col: str = "KAM_FullText",
    partition_col: str = "partition",
    max_vocab: int = 4000,
) -> pd.Series:
    """Compute MD&A-KAM character-bigram TF-IDF cosine similarity with IDF fitted ONLY on Train."""
    def _bigrams(s: str) -> Counter:
        clean = re.sub(r"\s+|[，。！？；：、“”‘’（）()\[\]【】0-9a-zA-Z.,;:%\-]", "", s)
        if len(clean) < 2:
            return Counter()
        return Counter(clean[i : i + 2] for i in range(len(clean) - 1))

    train_rows = df_text[df_text[partition_col] == "train"]
    if train_rows.empty:
        raise TemporalLeakageError("Cannot fit TF-IDF vocabulary without `train` partition rows!")

    doc_freq: Counter = Counter()
    n_train_docs = 0
    for _, r in train_rows.iterrows():
        for txt in (str(r[mda_col] or ""), str(r[kam_col] or "")):
            bg = _bigrams(txt)
            if bg:
                doc_freq.update(bg.keys())
                n_train_docs += 1

    top_terms = [term for term, _ in doc_freq.most_common(max_vocab)]
    vocab = {term: idx for idx, term in enumerate(top_terms)}
    idf = np.array(
        [math.log((1.0 + n_train_docs) / (1.0 + doc_freq[term])) + 1.0 for term in top_terms],
        dtype=float,
    )

    sims: List[float] = []
    for _, r in df_text.iterrows():
        m_txt = str(r[mda_col] or "")
        k_txt = str(r[kam_col] or "")
        if not m_txt or not k_txt or not vocab:
            sims.append(0.0)
            continue
        m_bg = _bigrams(m_txt)
        k_bg = _bigrams(k_txt)
        common_keys = (set(m_bg.keys()) | set(k_bg.keys())) & set(vocab.keys())
        if not common_keys:
            sims.append(0.0)
            continue
        dot = 0.0
        norm_m = 0.0
        norm_k = 0.0
        for k, cnt in m_bg.items():
            vid = vocab.get(k)
            if vid is not None:
                w = cnt * idf[vid]
                norm_m += w * w
                if k in k_bg:
                    dot += w * (k_bg[k] * idf[vid])
        for k, cnt in k_bg.items():
            vid = vocab.get(k)
            if vid is not None:
                w = cnt * idf[vid]
                norm_k += w * w
        denom = math.sqrt(norm_m) * math.sqrt(norm_k)
        sims.append(float(dot / denom) if denom > 1e-12 else 0.0)

    return pd.Series(sims, index=df_text.index, dtype=float)


def _compute_abnormal_mda_tone(df: pd.DataFrame) -> pd.Series:
    """Compute Abnormal MD&A Tone `AbTone_MDA` (王海林等, 2026《会计研究》) via cross-sectional OLS residual."""
    tone = df["Tone_MDA"].to_numpy(dtype=float)
    ab_tone = pd.Series(np.nan, index=df.index, dtype=float)
    reg_cols = ["ROA", "Growth", "Size", "Lev", "Loss", "OCF"]

    for yr, grp in df.groupby("Year"):
        idx = grp.index
        y_vec = grp["Tone_MDA"].to_numpy(dtype=float)
        X_cols = [np.ones(len(grp), dtype=float)]
        for c in reg_cols:
            s = pd.to_numeric(grp[c], errors="coerce")
            s = s.fillna(s.median() if s.notna().any() else 0.0)
            X_cols.append(s.to_numpy(dtype=float))
        X_mat = np.column_stack(X_cols)
        if len(grp) > X_mat.shape[1]:
            beta, _, _, _ = np.linalg.lstsq(X_mat, y_vec, rcond=None)
            resid = y_vec - (X_mat @ beta)
        else:
            resid = y_vec - float(np.mean(y_vec))
        ab_tone.loc[idx] = resid

    return winsorize_panel_series(ab_tone)


def run_step04_text_segmentation(
    raw_dir: Union[str, Path],
    out_dir: Union[str, Path],
    fin_panel: Optional[pd.DataFrame] = None,
    gov_panel: Optional[pd.DataFrame] = None,
    min_year: int = 2017,
    max_year: int = 2024,
) -> Dict[str, pd.DataFrame]:
    """Execute Step 04: CMDA segmentation, KAMD 12-topic normalization, CRID 6-topic Train-only mapping."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    assert_output_not_in_raw(out_path, raw_path)
    snapshot = ReadOnlyDirSnapshot.capture(raw_path)

    if fin_panel is None:
        fin_panel = pd.read_parquet(out_path / "01_financials_panel.parquet")
    if gov_panel is None:
        gov_panel = pd.read_parquet(out_path / "02_audit_governance_panel.parquet")

    base = fin_panel[
        ["Stkcd", "Year", "partition", "CSRC_Ind", "CSRC_Major", "Size", "Lev", "ROA", "Loss", "Growth", "OCF"]
    ].merge(
        gov_panel[["Stkcd", "Year", "AuditFirmNorm", "Is_Disclaimer", "CleanOpinion"]],
        on=["Stkcd", "Year"],
        how="left",
    )
    base = base[(base["Year"] >= min_year) & (base["Year"] <= max_year)].sort_values(["Stkcd", "Year"]).reset_index(drop=True)

    # ========================================================================
    # 1. Load & Segment CNRDS `CMDA`
    # ========================================================================
    cmda_dir = raw_path / "cnrds" / "cmda"
    cmda_files_raw = load_concat_tables(
        cmda_dir, prefix_patterns=("CMDA",), alias_map=CMDA_ALIASES, required=("Stkcd", "Accper")
    )
    cmda = cmda_files_raw.copy()
    cmda["Stkcd"] = normalize_stkcd(cmda["Stkcd"])
    cmda["Year"] = extract_year(cmda["Accper"])
    cmda = cmda.dropna(subset=["Year"]).copy()
    cmda["Year"] = cmda["Year"].astype(int)
    # If text table and tone table were exported as two separate files in `cmda/`, aggregate by `(Stkcd, Year)`
    agg_dict: Dict[str, str] = {}
    if "MDAContent" in cmda.columns:
        cmda["MDAContent"] = cmda["MDAContent"].fillna("").astype(str)
        agg_dict["MDAContent"] = "max"
    for tc in ("PosWords", "NegWords", "Tone1", "Tone2"):
        if tc in cmda.columns:
            agg_dict[tc] = "first"
    cmda = cmda.groupby(["Stkcd", "Year"], as_index=False).agg(agg_dict)

    base_cmda = base.merge(cmda, on=["Stkcd", "Year"], how="left")
    base_cmda["MDAContent"] = base_cmda.get("MDAContent", pd.Series("", index=base_cmda.index)).fillna("").astype(str)

    mda_seg_rows: List[Dict[str, object]] = []
    mda_full_texts: List[str] = []
    tone_mda_vals: List[float] = []
    mda_seg_counts: List[int] = []
    mda_risk_seg_counts: List[int] = []

    for _, row in base_cmda.iterrows():
        stk = str(row["Stkcd"])
        yr = int(row["Year"])
        part = str(row["partition"])
        txt = str(row["MDAContent"])
        segs = segment_mda_text(txt, max_segments=MAX_MDA_SEGMENTS)
        mda_seg_counts.append(len(segs))

        # Identify substantive risk segment subset R_{i,t}^M for C1-1 Div_MK (§2.2)
        risk_indices = [i for i, sg in enumerate(segs) if sg["is_risk"] == 1]
        if not risk_indices and segs:
            # Graceful fallback if MD&A used non-standard section headers: include all segments
            risk_indices = list(range(len(segs)))
        mda_risk_seg_counts.append(len(risk_indices))
        denom_w = sum(int(segs[i]["risk_words"]) + 1 for i in risk_indices) if risk_indices else 1.0
        risk_idx_set = set(risk_indices)

        for s_idx, sg in enumerate(segs):
            in_r_set = s_idx in risk_idx_set
            w_m = ((int(sg["risk_words"]) + 1) / float(denom_w)) if in_r_set else 0.0
            mda_seg_rows.append(
                {
                    "Stkcd": stk,
                    "Year": yr,
                    "partition": part,
                    "seg_idx": s_idx,
                    "is_risk_segment": int(in_r_set),
                    "risk_words": int(sg["risk_words"]),
                    "risk_weight": float(w_m),
                    "seg_text": str(sg["text"]),
                }
            )

        mda_full_texts.append(" ".join(str(sg["text"]) for sg in segs))

        # Compute `Tone_MDA` from exported PosWords/NegWords or direct lexicon counts
        pos_w = pd.to_numeric(row.get("PosWords", np.nan), errors="coerce")
        neg_w = pd.to_numeric(row.get("NegWords", np.nan), errors="coerce")
        if pd.notna(pos_w) and pd.notna(neg_w) and (pos_w + neg_w) > 0:
            t_val = float((pos_w - neg_w) / (pos_w + neg_w + 1.0))
        else:
            pw = _count_lexicon_hits(txt, CHINESE_POS_TERMS)
            nw = _count_lexicon_hits(txt, CHINESE_NEG_TERMS)
            t_val = float((pw - nw) / (pw + nw + 1.0))
        tone_mda_vals.append(t_val)

    mda_segments_df = pd.DataFrame(
        mda_seg_rows,
        columns=["Stkcd", "Year", "partition", "seg_idx", "is_risk_segment", "risk_words", "risk_weight", "seg_text"],
    )

    # ========================================================================
    # 2. Load & Cross-Fill `CNRDS KAMD` + `CSMAR FIN_Audit_KAM` (12 Topics)
    # ========================================================================
    kamd_dir = raw_path / "cnrds" / "kamd"
    csmar_audit_dir = raw_path / "csmar" / "audit"
    kamd_raw = load_concat_tables(kamd_dir, prefix_patterns=("KAMD",), alias_map=KAMD_ALIASES, allow_empty=True)
    csmar_kam_raw = load_concat_tables(
        csmar_audit_dir, prefix_patterns=("FIN_Audit_KAM",), alias_map=KAMD_ALIASES, allow_empty=True
    )
    if kamd_raw.empty and csmar_kam_raw.empty:
        raise FileNotFoundError("Neither CNRDS `KAMD` nor CSMAR `FIN_Audit_KAM` found in `raw_dir`.")

    def _clean_kam_source(df_in: pd.DataFrame, src_tag: str) -> pd.DataFrame:
        if df_in.empty:
            return pd.DataFrame(columns=["Stkcd", "Year", "KAMTitle", "KAMDesc", "KAMResponse", "_src"])
        d = df_in.copy()
        d["Stkcd"] = normalize_stkcd(d["Stkcd"])
        d["Year"] = extract_year(d["Accper"])
        d = d.dropna(subset=["Year"]).copy()
        d["Year"] = d["Year"].astype(int)
        for col in ("KAMTitle", "KAMDesc", "KAMResponse"):
            d[col] = d.get(col, pd.Series("", index=d.index)).fillna("").astype(str).str.strip()
        # Drop placeholder empty KAM rows ("无", "不适用", etc.)
        non_empty = ~(
            d["KAMTitle"].str.upper().isin(EMPTY_KAM_PLACEHOLDERS)
            & d["KAMDesc"].str.upper().isin(EMPTY_KAM_PLACEHOLDERS)
        )
        d = d[non_empty & ((d["KAMTitle"].str.len() + d["KAMDesc"].str.len()) >= 6)].copy()
        d["_src"] = src_tag
        return d[["Stkcd", "Year", "KAMTitle", "KAMDesc", "KAMResponse", "_src"]]

    kam_cnrds = _clean_kam_source(kamd_raw, "CNRDS")
    kam_csmar = _clean_kam_source(csmar_kam_raw, "CSMAR")
    # Primary CNRDS KAMD; supplement firm-years missing in CNRDS from CSMAR FIN_Audit_KAM
    cnrds_keys = set(zip(kam_cnrds["Stkcd"], kam_cnrds["Year"]))
    kam_supp = kam_csmar[~kam_csmar.apply(lambda r: (r["Stkcd"], int(r["Year"])) in cnrds_keys, axis=1)]
    kam_all = pd.concat([kam_cnrds, kam_supp], ignore_index=True)

    disclaimer_keys = set(
        zip(
            base.loc[base["Is_Disclaimer"].fillna(0).astype(int) == 1, "Stkcd"],
            base.loc[base["Is_Disclaimer"].fillna(0).astype(int) == 1, "Year"].astype(int),
        )
    )
    firm_lookup = dict(zip(zip(base["Stkcd"], base["Year"].astype(int)), base["AuditFirmNorm"]))
    ind_lookup = dict(zip(zip(base["Stkcd"], base["Year"].astype(int)), base["CSRC_Ind"]))
    part_lookup = dict(zip(zip(base["Stkcd"], base["Year"].astype(int)), base["partition"]))
    valid_panel_keys = set(part_lookup.keys())

    kam_all = kam_all[kam_all.apply(lambda r: (r["Stkcd"], int(r["Year"])) in valid_panel_keys, axis=1)].copy()

    kam_item_rows: List[Dict[str, object]] = []
    kam_full_text_by_key: Dict[Tuple[str, int], str] = {}
    kam_count_by_key: Dict[Tuple[str, int], int] = {}
    kam_charlen_by_key: Dict[Tuple[str, int], int] = {}
    kam_verb_density_by_key: Dict[Tuple[str, int], float] = {}

    for (stk, yr_raw), grp in kam_all.groupby(["Stkcd", "Year"]):
        yr = int(yr_raw)
        key = (str(stk), yr)
        # CSA 1504 Article 6 Compliance: Disclaimer of Opinion is prohibited from communicating KAMs (`L_k = 0`)
        if key in disclaimer_keys:
            continue
        grp_sorted = grp.assign(_tlen=grp["KAMDesc"].str.len() + grp["KAMResponse"].str.len()).sort_values(
            "_tlen", ascending=False
        ).head(MAX_KAM_ITEMS)

        texts_concat: List[str] = []
        total_chars = 0
        total_verbs = 0
        total_resp_chars = 0

        for k_idx, (_, krow) in enumerate(grp_sorted.iterrows()):
            tid, tname = classify_kam_topic_12(krow["KAMTitle"], krow["KAMDesc"])
            combined_txt = (
                f"【事项】{krow['KAMTitle']} "
                f"【描述】{krow['KAMDesc'][:600]} "
                f"【审计应对】{krow['KAMResponse'][:600]}"
            ).strip()
            kam_item_rows.append(
                {
                    "Stkcd": str(stk),
                    "Year": yr,
                    "partition": part_lookup[key],
                    "AuditFirmNorm": firm_lookup.get(key, "UNKNOWN_FIRM"),
                    "CSRC_Ind": ind_lookup.get(key, "UNK"),
                    "kam_idx": k_idx,
                    "topic_id": int(tid),
                    "topic_name": tname,
                    "kam_title": krow["KAMTitle"],
                    "kam_text": combined_txt,
                }
            )
            texts_concat.append(combined_txt)
            total_chars += len(krow["KAMTitle"]) + len(krow["KAMDesc"]) + len(krow["KAMResponse"])
            resp_txt = str(krow["KAMResponse"])
            total_resp_chars += len(resp_txt)
            total_verbs += _count_lexicon_hits(resp_txt or combined_txt, AUDIT_PROCEDURE_VERBS)

        kam_full_text_by_key[key] = " ".join(texts_concat)
        kam_count_by_key[key] = len(grp_sorted)
        kam_charlen_by_key[key] = total_chars
        denom_chars = max(total_resp_chars, total_chars, 1)
        kam_verb_density_by_key[key] = (total_verbs * 1000.0) / float(denom_chars)

    kam_items_df = pd.DataFrame(
        kam_item_rows,
        columns=[
            "Stkcd", "Year", "partition", "AuditFirmNorm", "CSRC_Ind",
            "kam_idx", "topic_id", "topic_name", "kam_title", "kam_text",
        ],
    )

    # Assemble Firm-Year Text Summary Table (`AbTone_MDA`, `TFIDF_Sim`, `KAM_Num`, `KAM_Len`, `KAM_ProcVerb_Density`)
    text_summary = base[["Stkcd", "Year", "partition", "ROA", "Growth", "Size", "Lev", "Loss", "OCF", "Is_Disclaimer"]].copy()
    text_summary["MDA_Seg_Count"] = mda_seg_counts
    text_summary["MDA_Risk_Seg_Count"] = mda_risk_seg_counts
    text_summary["Tone_MDA"] = tone_mda_vals
    text_summary["AbTone_MDA"] = _compute_abnormal_mda_tone(text_summary)
    text_summary["MDA_FullText"] = mda_full_texts
    text_summary["KAM_FullText"] = [
        kam_full_text_by_key.get((str(s), int(y)), "")
        for s, y in zip(text_summary["Stkcd"], text_summary["Year"])
    ]
    text_summary["KAM_Num"] = [
        kam_count_by_key.get((str(s), int(y)), 0)
        for s, y in zip(text_summary["Stkcd"], text_summary["Year"])
    ]
    text_summary["KAM_Len"] = [
        math.log1p(kam_charlen_by_key.get((str(s), int(y)), 0))
        for s, y in zip(text_summary["Stkcd"], text_summary["Year"])
    ]
    text_summary["KAM_ProcVerb_Density"] = [
        kam_verb_density_by_key.get((str(s), int(y)), 0.0)
        for s, y in zip(text_summary["Stkcd"], text_summary["Year"])
    ]

    # Assert CSA 1504 Article 6 invariant: all Disclaimer opinions have `KAM_Num == 0`
    if (text_summary.loc[text_summary["Is_Disclaimer"].fillna(0) == 1, "KAM_Num"] > 0).any():
        raise AssertionError("CSA 1504 Art. 6 violation: Disclaimer of Opinion row retained non-zero KAM_Num!")

    text_summary["TFIDF_Sim"] = _compute_train_fitted_tfidf_cosine(text_summary)
    text_summary_out = text_summary[
        [
            "Stkcd", "Year", "partition", "MDA_Seg_Count", "MDA_Risk_Seg_Count",
            "Tone_MDA", "AbTone_MDA", "KAM_Num", "KAM_Len", "KAM_ProcVerb_Density", "TFIDF_Sim",
        ]
    ].copy()

    # ========================================================================
    # 3. Map `CNRDS CRID` 6 Topics with Physical Train-Only Firewall
    # ========================================================================
    crid_dir = raw_path / "cnrds" / "crid"
    crid_raw = load_concat_tables(crid_dir, prefix_patterns=("CRID",), alias_map=CRID_TEXT_ALIASES, allow_empty=True)

    topic_map_by_key: Dict[Tuple[str, int], np.ndarray] = {}
    if not crid_raw.empty:
        cr = crid_raw.copy()
        cr["Stkcd"] = normalize_stkcd(cr["Stkcd"])
        if "LetterType" in cr.columns:
            lt = cr["LetterType"].fillna("").astype(str)
            ttl = cr["InquiryTitle"].fillna("").astype(str) if "InquiryTitle" in cr.columns else pd.Series("", index=cr.index)
            is_ann_type = lt.str.contains("年报问询|年报审核问询", regex=True) | (
                lt.str.contains("年度报告|定期报告", regex=True) & ~ttl.str.contains("半年报|半年度|三季报|一季报", regex=True)
            )
            cr = cr[is_ann_type & ~ttl.str.contains("半年报|半年度|三季报|一季报", regex=True)].copy()
        if "TargetYear" not in cr.columns:
            inq_dt_s = cr["InquiryDate"].fillna("").astype(str) if "InquiryDate" in cr.columns else pd.Series("", index=cr.index)
            ttl_s = cr["InquiryTitle"].fillna("").astype(str) if "InquiryTitle" in cr.columns else pd.Series("", index=cr.index)
            cnt_s = cr["InquiryContent"].fillna("").astype(str) if "InquiryContent" in cr.columns else pd.Series("", index=cr.index)
            inf_yrs: List[str] = []
            for title, body, idt in zip(ttl_s, cnt_s, inq_dt_s):
                m_t = re.search(r"(20\d{2})\s*年(?:度)?(?:年度报告|年报)", str(title))
                if not m_t:
                    m_t = re.search(r"(20\d{2})\s*年(?:度)?(?:年度报告|年报)", str(body)[:400])
                if m_t:
                    inf_yrs.append(m_t.group(1))
                else:
                    m_d = re.match(r"^(\d{4})", str(idt))
                    inf_yrs.append(str(int(m_d.group(1)) - 1) if m_d else "")
            cr["TargetYear"] = inf_yrs
        cr["TargetYear_int"] = extract_year(cr["TargetYear"])
        cr = cr.dropna(subset=["TargetYear_int"]).copy()
        cr["TargetYear_int"] = cr["TargetYear_int"].astype(int)
        for _, r in cr.iterrows():
            key = (str(r["Stkcd"]), int(r["TargetYear_int"]))
            txt_use = str(r.get("InquiryContent", "") or "")
            if not txt_use or txt_use.upper() in {"NAN", "NONE"}:
                txt_use = str(r.get("InquiryContent_Full", "") or "")
            v = classify_crid_inquiry_6(txt_use)
            if key in topic_map_by_key:
                topic_map_by_key[key] = np.maximum(topic_map_by_key[key], v)
            else:
                topic_map_by_key[key] = v

    aux_rows: List[Dict[str, object]] = []
    for _, r in base[["Stkcd", "Year", "partition"]].iterrows():
        stk = str(r["Stkcd"])
        yr = int(r["Year"])
        part = str(r["partition"])
        is_train = int(part == "train")
        # PHYSICAL FIREWALL: Only populate ground-truth auxiliary targets on `train` (2018-2021)!
        # On `prior_base`, `val`, and `test`, force zero vector and `aux_mask = 0`!
        vec = topic_map_by_key.get((stk, yr), np.zeros(6, dtype=int)) if is_train else np.zeros(6, dtype=int)
        rec: Dict[str, object] = {
            "Stkcd": stk,
            "Year": yr,
            "partition": part,
            "aux_mask": is_train,
        }
        for c_idx, cname in enumerate(CRID_TOPIC_COLS_6):
            rec[cname] = int(vec[c_idx])
        aux_rows.append(rec)

    crid_aux_df = pd.DataFrame(aux_rows)
    # Double-assert physical firewall
    non_train_leaked = crid_aux_df.loc[crid_aux_df["partition"] != "train", CRID_TOPIC_COLS_6].to_numpy().sum()
    if non_train_leaked != 0:
        raise TemporalLeakageError("CRITICAL: Non-zero CRID auxiliary targets leaked outside `train` partition!")

    out_path.mkdir(parents=True, exist_ok=True)
    mda_segments_df.to_parquet(out_path / "04_mda_segments.parquet", index=False)
    kam_items_df.to_parquet(out_path / "04_kam_items.parquet", index=False)
    text_summary_out.to_parquet(out_path / "04_text_summary_panel.parquet", index=False)
    crid_aux_df.to_parquet(out_path / "04_crid_train_aux_labels.parquet", index=False)

    meta = {
        "n_firm_years": int(len(text_summary_out)),
        "total_mda_segments": int(len(mda_segments_df)),
        "total_kam_items": int(len(kam_items_df)),
        "kam_topic_distribution": {
            str(k): int(v) for k, v in kam_items_df["topic_name"].value_counts().to_dict().items()
        } if not kam_items_df.empty else {},
        "train_aux_positive_counts": {
            col: int(crid_aux_df.loc[crid_aux_df["partition"] == "train", col].sum())
            for col in CRID_TOPIC_COLS_6
        },
    }
    (out_path / "04_text_segmentation_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    snapshot.assert_unchanged()
    return {
        "mda_segments": mda_segments_df,
        "kam_items": kam_items_df,
        "text_summary": text_summary_out,
        "crid_aux": crid_aux_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 04: Segment CMDA, normalize KAMD 12 topics & CRID 6 topics.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--min-year", type=int, default=2017)
    parser.add_argument("--max-year", type=int, default=2024)
    args = parser.parse_args()
    outputs = run_step04_text_segmentation(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        min_year=args.min_year,
        max_year=args.max_year,
    )
    print(
        f"[Step 04 Done] MD&A segs={len(outputs['mda_segments'])}, "
        f"KAM items={len(outputs['kam_items'])} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
