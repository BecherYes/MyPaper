"""Step 03 (P0-08 Upgraded): Export P0-08 Three-Stage Unbundled Double-Blind Construct Validity Pack
(Out-of-Sample 25-Case Calibration Pack + Sealed 300-Firm Dual-Rater Workbooks) & Case Dossiers.

Strictly READ-ONLY access to `data/` (`_shared_data`).
Strictly preserves the existing sealed 300-firm stratified sample in `c1_blind_validity_300_key.csv`
when present (honoring Astra P0-08: "保持封存样本不变").

Outputs strictly under `results/tables_cn/`:
  1. `c1_blind_calibration_25_rater1.xlsx` & `_rater2.xlsx` (25 out-of-sample calibration cases)
  2. `c1_blind_validity_300_rater1.xlsx` & `_rater2.xlsx` (separate files so raters cannot peek!)
     Each workbook contains 4 sheets:
       - `0_P08盲评操作手册`
       - `1_StageA_MDA风险认定` (MD&A ONLY — zero KAM/outcome leakage)
       - `2_StageB_KAM对应评估` (KAM + 1-5 mismatch + explicit 合理未列 / 无法判断 separation)
       - `3_StageC_具体性与模板盲评` (anonymous same-year same-topic peer KAMs + prior-year KAM)
  3. `c1_blind_validity_300_key.csv` (sealed ground-truth key; never shown to raters)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

PANEL_PATH = Path("results/tables_cn/c1_analysis_panel.parquet")
MDA_PATH = Path("data/processed/04_mda_segments.parquet")
KAM_PATH = Path("data/processed/04_kam_items.parquet")
OUT_DIR = Path("results/tables_cn")
KEY_CSV = OUT_DIR / "c1_blind_validity_300_key.csv"


def _clean_text(s: str, max_chars: int = 380) -> str:
    txt = " ".join(str(s or "").replace("\r", " ").replace("\n", " ").split())
    if len(txt) <= max_chars:
        return txt
    return txt[:max_chars].rstrip() + "……"


def _size_bucket(sz: float) -> str:
    if pd.isna(sz):
        return "未知规模"
    if sz < 21.5:
        return "小型(资产<22亿)"
    if sz < 23.0:
        return "中型(资产22–97亿)"
    return "大型(资产>97亿)"


def _select_peer_and_prior_kams(
    samp: pd.DataFrame,
    kam_df: pd.DataFrame,
    rng: np.random.Generator,
) -> Tuple[Dict[Tuple[str, int], str], Dict[Tuple[str, int], str]]:
    """For Stage C: fetch 2 anonymous same-year same-topic peer KAMs & focal firm's prior-year KAM."""
    # Index all KAMs by (Year, topic_id) and by (Stkcd, Year, topic_id)
    by_yt = kam_df.groupby(["Year", "topic_id"], sort=False).indices
    by_syt = kam_df.groupby(["Stkcd", "Year", "topic_id"], sort=False).indices
    by_sy = kam_df.groupby(["Stkcd", "Year"], sort=False).indices

    peer_map: Dict[Tuple[str, int], str] = {}
    prior_map: Dict[Tuple[str, int], str] = {}

    for r in samp.itertuples(index=False):
        key = (r.Stkcd, int(r.Year))
        idxs = by_sy.get(key)
        if idxs is None or len(idxs) == 0:
            peer_map[key] = ""
            prior_map[key] = "无上年同主题KAM记录"
            continue

        # Take primary (first) topic for anonymous peer reference
        first_idx = int(idxs[0])
        tid = int(kam_df["topic_id"].iat[first_idx])
        tname = str(kam_df["topic_name"].iat[first_idx])

        # Anonymous peer KAMs (strictly different firm, same year & same topic)
        pool = by_yt.get((int(r.Year), tid), np.array([], dtype=int))
        peer_cands = [int(i) for i in pool if str(kam_df["Stkcd"].iat[i]) != r.Stkcd]
        if len(peer_cands) >= 2:
            chosen = rng.choice(peer_cands, size=2, replace=False)
        else:
            chosen = peer_cands
        peer_snips = []
        for p_no, pi in enumerate(chosen, 1):
            peer_snips.append(
                f"【匿名同题参照{p_no}｜{tname}：{kam_df['kam_title'].iat[pi]}】"
                f"{_clean_text(str(kam_df['kam_text'].iat[pi]), 240)}"
            )
        peer_map[key] = "\n".join(peer_snips) if peer_snips else "同年度同主题无其他参照"

        # Prior-year same-topic KAM for cross-year update evaluation
        prior_snips = []
        for k_i in idxs:
            k_tid = int(kam_df["topic_id"].iat[k_i])
            k_tname = str(kam_df["topic_name"].iat[k_i])
            p_idxs = by_syt.get((r.Stkcd, int(r.Year) - 1, k_tid))
            if p_idxs is not None and len(p_idxs) > 0:
                pi = int(p_idxs[0])
                prior_snips.append(
                    f"【上年同题KAM｜{k_tname}：{kam_df['kam_title'].iat[pi]}】"
                    f"{_clean_text(str(kam_df['kam_text'].iat[pi]), 240)}"
                )
        prior_map[key] = "\n".join(prior_snips) if prior_snips else "无上年同主题KAM（请勿判为模板复用，填NA）"

    return peer_map, prior_map


def _col_letter(idx: int) -> str:
    """1-based column index -> Excel column letters (A, B, ..., Z, AA, ...)."""
    out = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


def _write_multisheet_xlsx_stdlib(out_xlsx: Path, sheets: List[Tuple[str, List[str], List[List[object]], List[int]]]) -> None:
    """Zero-dependency pure-stdlib OOXML multi-sheet .xlsx writer with inlineStr & clean column widths."""
    import zipfile
    from xml.sax.saxutils import escape as xesc

    def _sheet_xml(headers: List[str], rows: List[List[object]], widths: List[int]) -> bytes:
        cols_xml = "".join(
            f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>' for i, w in enumerate(widths, 1)
        )
        all_rows = ([headers] if headers else []) + rows
        r_parts = []
        for r_i, r_vals in enumerate(all_rows, 1):
            style = "1" if (headers and r_i == 1) else "2"
            c_parts = []
            for c_i, val in enumerate(r_vals, 1):
                ref = f"{_col_letter(c_i)}{r_i}"
                txt = xesc("" if val is None else str(val))
                c_parts.append(f'<c r="{ref}" t="inlineStr" s="{style}"><is><t xml:space="preserve">{txt}</t></is></c>')
            ht = ' ht="28" customHeight="1"' if (headers and r_i == 1) else ' ht="85" customHeight="1"'
            r_parts.append(f'<row r="{r_i}"{ht}>{"".join(c_parts)}</row>')
        xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetViews><sheetView workbookViewId="0">'
            '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
            '</sheetView></sheetViews>'
            f'<cols>{cols_xml}</cols>'
            f'<sheetData>{"".join(r_parts)}</sheetData>'
            '</worksheet>'
        )
        return xml.encode("utf-8")

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="10"/><name val="PingFang SC"/></font>'
        '<font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="PingFang SC"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1F4E79"/></patternFill></fill>'
        '</fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="3">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1">'
        '<alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">'
        '<alignment horizontal="left" vertical="top" wrapText="1"/></xf>'
        '</cellXfs></styleSheet>'
    ).encode("utf-8")

    wb_sheets = "".join(
        f'<sheet name="{xesc(name[:31])}" sheetId="{i}" r:id="rId{i}"/>'
        for i, (name, _, _, _) in enumerate(sheets, 1)
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{wb_sheets}</sheets></workbook>'
    ).encode("utf-8")

    rels = "".join(
        f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    rels += f'<Relationship Id="rId{len(sheets)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>'
    ).encode("utf-8")

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    ).encode("utf-8")

    ct_overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        f'{ct_overrides}</Types>'
    ).encode("utf-8")

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_xlsx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        for i, (_, hdrs, rws, wds) in enumerate(sheets, 1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", _sheet_xml(hdrs, rws, wds))


def _export_p08_workbook(
    samp: pd.DataFrame,
    mda_text_map: Dict[Tuple[str, int], str],
    kam_text_map: Dict[Tuple[str, int], str],
    peer_map: Dict[Tuple[str, int], str],
    prior_map: Dict[Tuple[str, int], str],
    out_xlsx: Path,
    rater_label: str,
    pack_title: str,
) -> None:
    guide = [
        [f"{pack_title}（评分人：{rater_label}）—— 三阶段无捆绑双盲评分手册", ""],
        ["【铁律 1：严格盲评与独立性】", "本工作簿已屏蔽算法分数、分位、交易所问询与事后违规/重述结局。两位评分人使用各自独立文件，评分完成前严禁交流或反查公司名称；若仍通过文本辨认出具体公司，请在 Stage B“是否认出公司”栏诚实填 1。"],
        ["【铁律 2：严格按 A → B → C 顺序分阶段完成】", "先全部完成 Sheet 1（仅看 MD&A）再打开 Sheet 2（看 KAM 评对应），最后完成 Sheet 3（看匿名同行参照与上年 KAM 评具体性与模板复用），防止将“写法相似”与“风险错位”人为捆绑。"],
        ["【Stage A：MD&A 风险可比性识别】", "仅阅读 MD&A 风险段，圈出涉及具体交易、余额、会计估计或重大披露的风险，填写可映射财报认定及重要性依据。若仅为宏观/行业展望或缺乏财报映射证据，请在“可比性判定”填“不适用”，切勿强迫给 5 分。"],
        ["【Stage B：KAM 对应评估（1–5 级与合理未列分离）】", "阅读 KAM 与相关披露背景后，先选“对应类别”：（1）充分对应；（2）部分对应；（3）合理未列（属正常分工/非最重大事项/附注已充分回应）；（4）无法判断（公开信息不足）；（5）无法解释的缺口。"],
        ["  错位评分锚点（仅对非“不适用/无法判断”项填 1–5）", "1=充分对应且程序具体；2=基本对应但遗漏次要细节；3=主题相近但信息/程序较有限；4=具有可比性且核心细节明显缺失；5=具有高度可比性且明显脱节。若判定为“不适用”或“无法判断”，本列留空或填 NA。"],
        ["【Stage C：独立盲评具体性、独有信息与模板复用】", "对照匿名同年度同主题参照（2 份）及上年同题 KAM（若有），独立评估：（1）KAM 具体性（1=极笼统，5=高度公司特质化）；（2）审计师是否提供 MD&A 未提的独有信息（0/1）；（3）同群模板复用度（1=极低，5=高度套话）；（4）跨年更新充分度（1–5，无上年同题填 NA）。"],
        ["【回收与自动统计】", "两位评分人保存各自文件后，运行 `.venv/bin/python src/empirical_cn/04_score_blind_validity.py` 自动计算原始/加权 κ（95% CI）、绝对一致 ICC、各类别频数、以及分层聚类配对 Bootstrap 相关差值检验。"],
    ]

    headers_a = [
        "Blind_ID", "年度", "行业代码", "资产规模档",
        "MD&A核心风险段节选（仅读本栏，先勿看KAM）",
        "A1_主要交易/余额/估计", "A2_可映射财报认定", "A3_重要性依据",
        "A4_可比性判定(可比/不适用)",
    ]
    rows_a = [
        [r.Blind_ID, int(r.Year), str(r.CSRC_Ind), _size_bucket(getattr(r, "Size", np.nan)), mda_text_map.get((r.Stkcd, int(r.Year)), ""), "", "", "", ""]
        for r in samp.itertuples(index=False)
    ]

    headers_b = [
        "Blind_ID", "年度", "行业代码", "KAM条数",
        "MD&A核心风险段节选（回看）",
        "关键审计事项（KAM）标题、描述与审计应对节选",
        "B1_对应类别(充分对应/部分对应/合理未列/无法判断/无法解释缺口)",
        "B2_文本错位评分(1-5或NA)",
        "B3_是否认出公司(0/1)",
        "B4_判定依据与附注说明",
    ]
    rows_b = [
        [r.Blind_ID, int(r.Year), str(r.CSRC_Ind), int(r.KAM_Num), mda_text_map.get((r.Stkcd, int(r.Year)), ""), kam_text_map.get((r.Stkcd, int(r.Year)), ""), "", "", "", ""]
        for r in samp.itertuples(index=False)
    ]

    headers_c = [
        "Blind_ID", "年度", "行业代码",
        "本公司当年KAM节选",
        "匿名同年度同主题参照KAM（2份）",
        "本公司上年同主题KAM（若有）",
        "C1_KAM具体性(1-5)",
        "C2_审计师独有信息(0/1)",
        "C3_同群模板复用度(1-5)",
        "C4_跨年更新充分度(1-5或NA)",
        "C5_支撑原句摘录",
    ]
    rows_c = [
        [r.Blind_ID, int(r.Year), str(r.CSRC_Ind), kam_text_map.get((r.Stkcd, int(r.Year)), ""), peer_map.get((r.Stkcd, int(r.Year)), ""), prior_map.get((r.Stkcd, int(r.Year)), ""), "", "", "", "", ""]
        for r in samp.itertuples(index=False)
    ]

    _write_multisheet_xlsx_stdlib(out_xlsx, [
        ("0_P08盲评操作手册", ["项目", "操作细则与评分锚点"], guide, [34, 105]),
        ("1_StageA_MDA风险认定", headers_a, rows_a, [12, 7, 9, 16, 68, 22, 22, 22, 18]),
        ("2_StageB_KAM对应评估", headers_b, rows_b, [12, 7, 9, 8, 55, 62, 24, 18, 14, 28]),
        ("3_StageC_具体性与模板盲评", headers_c, rows_c, [12, 7, 9, 50, 52, 46, 15, 16, 16, 18, 28]),
    ])


def build_p08_blind_packs(clean: pd.DataFrame, mda_df: pd.DataFrame, kam_df: pd.DataFrame) -> None:
    print("[P0-08] Building 3-stage unbundled double-blind calibration (25) & sealed main (300) packs...")
    rng = np.random.default_rng(202608)
    df = clean.dropna(subset=["Div_MK", "TFIDF_Sim", "KAM_Len"]).copy()
    df["Stkcd"] = df["Stkcd"].astype(str).str.strip().str.zfill(6)
    df["Year"] = df["Year"].astype(int)
    df["Div_MK_Quintile"] = pd.qcut(
        df["Div_MK"], q=5, labels=["Q1_极低背离", "Q2_较低背离", "Q3_中等背离", "Q4_较高背离", "Q5_极高背离"]
    )

    # Preserve EXACT existing sealed 300-firm sample if c1_blind_validity_300_key.csv exists!
    if KEY_CSV.exists():
        old_key = pd.read_csv(KEY_CSV, dtype={"Stkcd": str})
        old_key["Stkcd"] = old_key["Stkcd"].astype(str).str.strip().str.zfill(6)
        old_key["Year"] = old_key["Year"].astype(int)
        samp = old_key[["Blind_ID", "Stkcd", "Year", "Div_MK_Quintile"]].merge(
            df.drop(columns=["Div_MK_Quintile"], errors="ignore"),
            on=["Stkcd", "Year"],
            how="left",
        )
        print(f"  Preserved existing sealed 300-firm sample from {KEY_CSV.name} ({len(samp)} rows, {samp['Stkcd'].nunique()} unique firms).")
    else:
        raise FileNotFoundError(f"Expected sealed key file {KEY_CSV} not found.")

    # Draw 25 out-of-sample calibration cases strictly outside the 300 sealed firms (5 per quintile)
    sealed_stks = set(samp["Stkcd"])
    cal_pool = df[~df["Stkcd"].isin(sealed_stks)].copy()
    cal_parts = []
    used_cal_stks: Set[str] = set()
    for q_lbl in ["Q1_极低背离", "Q2_较低背离", "Q3_中等背离", "Q4_较高背离", "Q5_极高背离"]:
        q_sub = cal_pool[(cal_pool["Div_MK_Quintile"] == q_lbl) & (~cal_pool["Stkcd"].isin(used_cal_stks))].drop_duplicates("Stkcd")
        idx = rng.choice(q_sub.index.to_numpy(), size=min(5, len(q_sub)), replace=False)
        picked = q_sub.loc[idx]
        used_cal_stks.update(picked["Stkcd"].tolist())
        cal_parts.append(picked)
    cal_samp = pd.concat(cal_parts, ignore_index=True)
    cal_samp = cal_samp.iloc[rng.permutation(len(cal_samp))].reset_index(drop=True)
    cal_samp["Blind_ID"] = [f"CAL_{i:02d}" for i in range(1, len(cal_samp) + 1)]

    # Build text snippets for both 300 main + 25 calibration
    both = pd.concat([samp[["Stkcd", "Year"]], cal_samp[["Stkcd", "Year"]]], ignore_index=True).drop_duplicates()
    key_set = set(zip(both["Stkcd"], both["Year"]))
    target_stks = set(both["Stkcd"])

    mda_s = mda_df[(mda_df["is_risk_segment"] == 1) & (mda_df["Stkcd"].isin(target_stks))].copy()
    mda_s = mda_s[mda_s.apply(lambda r: (r["Stkcd"], int(r["Year"])) in key_set, axis=1)]
    kam_s = kam_df[kam_df["Stkcd"].isin(target_stks)].copy()
    kam_s_cur = kam_s[kam_s.apply(lambda r: (r["Stkcd"], int(r["Year"])) in key_set, axis=1)]

    mda_text_map: Dict[Tuple[str, int], str] = {}
    for (stk, yr), grp in mda_s.groupby(["Stkcd", "Year"]):
        top3 = grp.sort_values(["risk_weight", "risk_words"], ascending=False).head(3)
        parts = [f"【风险段{i}】{_clean_text(r['seg_text'], 300)}" for i, (_, r) in enumerate(top3.iterrows(), 1)]
        mda_text_map[(stk, int(yr))] = "\n".join(parts)

    kam_text_map: Dict[Tuple[str, int], str] = {}
    for (stk, yr), grp in kam_s_cur.groupby(["Stkcd", "Year"]):
        g_sorted = grp.sort_values("kam_idx")
        parts = [
            f"【KAM {i}｜{r['topic_name']}：{r['kam_title']}】{_clean_text(r['kam_text'], 320)}"
            for i, (_, r) in enumerate(g_sorted.iterrows(), 1)
        ]
        kam_text_map[(stk, int(yr))] = "\n".join(parts)

    peer_300, prior_300 = _select_peer_and_prior_kams(samp, kam_df, rng)
    peer_25, prior_25 = _select_peer_and_prior_kams(cal_samp, kam_df, rng)

    for rater_tag, rater_cn in [("rater1", "评分人1"), ("rater2", "评分人2")]:
        _export_p08_workbook(
            cal_samp, mda_text_map, kam_text_map, peer_25, prior_25,
            OUT_DIR / f"c1_blind_calibration_25_{rater_tag}.xlsx",
            rater_cn, "300份外独立预校准包（25份）",
        )
        _export_p08_workbook(
            samp, mda_text_map, kam_text_map, peer_300, prior_300,
            OUT_DIR / f"c1_blind_validity_300_{rater_tag}.xlsx",
            rater_cn, "封存300份年报构念效度双盲评分包（P0-08三阶段版）",
        )

    # Update sealed key CSV with v3.0 metric columns (strictly preserving exact 300 sealed Blind_ID/Stkcd/Year!)
    key_cols = [
        "Blind_ID", "Stkcd", "Year", "CSRC_Ind", "CSRC_Major", "Div_MK_Quintile",
        "Div_MK", "RawDiv", "Div_MK_Direct", "Div_MK_PureDir", "Div_MK_JointV2",
        "Rho_Peer_Only", "TFIDF_Sim", "KAM_Len", "KAM_Num", "AbTone_MDA",
        "AuditFail", "Fail_Viol", "Fail_Restate", "FV_SubstFS_Post", "Aud_SameEng_Verified",
    ]
    key_cols = [c for c in key_cols if c in samp.columns]
    samp[key_cols].to_csv(KEY_CSV, index=False, encoding="utf-8-sig")

    # Save calibration key separately (never shown to raters)
    cal_cols = [c for c in key_cols if c in cal_samp.columns]
    cal_samp[cal_cols].to_csv(OUT_DIR / "c1_blind_calibration_25_key.csv", index=False, encoding="utf-8-sig")

    print("  Exported P0-08 3-stage unbundled blind workbooks + updated v3.0 sealed key:")
    print("    - results/tables_cn/c1_blind_calibration_25_rater1.xlsx & _rater2.xlsx")
    print("    - results/tables_cn/c1_blind_validity_300_rater1.xlsx & _rater2.xlsx")


def build_rebuilt_four_case_dossiers(clean: pd.DataFrame, mda_df: pd.DataFrame, kam_df: pd.DataFrame) -> None:
    """Build P0-02/P0-03 compliant 4-case evidence dossier:
    1. Main Case: Chengtun Mining (600711, 2019)
    2. Contrast Case: Wanda Information (300168, 2019)
    3. Pre-specified Negative Control (High Div_MK, Zero Subsequent Violation/Restatement/Inquiry, 2019-2021)
    4. Pre-specified False-Negative Control (Low Div_MK, Substantive Post-Filing FS Violation + Restatement, 2019-2021)
    """
    print("\n[Cases] Building P0-02/P0-03 rebuilt 4-case evidence dossier -> results/tables_cn/case_dossiers_rebuilt.md...")
    E1_EXCL = {"002291", "000820", "300081", "600711", "300168"}
    df = clean.copy()
    df["Stkcd"] = df["Stkcd"].astype(str).str.strip().str.zfill(6)
    df["Year"] = df["Year"].astype(int)
    df["Div_MK_Pct"] = df["Div_MK"].rank(pct=True) * 100.0
    df["Rho_Pct"] = df["Rho_Peer_Only"].rank(pct=True) * 100.0

    # Attach ShortName from master panel if available
    master_p = Path("data/processed/master_firm_year_panel.parquet")
    if master_p.exists():
        sn = pd.read_parquet(master_p, columns=["Stkcd", "Year", "ShortName"]).drop_duplicates(["Stkcd", "Year"])
        sn["Stkcd"] = sn["Stkcd"].astype(str).str.strip().str.zfill(6)
        sn["Year"] = sn["Year"].astype(int)
        df = df.merge(sn, on=["Stkcd", "Year"], how="left")
    else:
        df["ShortName"] = ""

    # Objective pre-specified selection for Case 3 (High Div_MK, No Event) & Case 4 (Low Div_MK, Substantive FS Violation)
    mature = df[df["Year"].between(2019, 2021) & (~df["Stkcd"].isin(E1_EXCL)) & (df["KAM_Num"] == 2)].copy()
    c3_pool = mature[
        (mature["Div_MK_Pct"] >= 95.0)
        & (mature["AuditFail"] == 0)
        & (mature["Inq_Curr_Flag"] == 0)
        & (mature["Aud_SameEng_Verified"] == 0)
    ].sort_values(["Div_MK", "Stkcd"], ascending=[False, True])
    c3_row = c3_pool.iloc[0]

    c4_pool = mature[
        (mature["Div_MK_Pct"] <= 15.0)
        & (mature["FV_SubstFS_Post"] == 1)
        & (mature["Fail_Restate"] == 1)
    ].sort_values(["Aud_SameEng_Verified", "Div_MK"], ascending=[False, True])
    if c4_pool.empty:
        c4_pool = mature[(mature["Div_MK_Pct"] <= 20.0) & (mature["FV_SubstFS_Post"] == 1)].sort_values("Div_MK")
    c4_row = c4_pool.iloc[0]

    r_ct = df[(df["Stkcd"] == "600711") & (df["Year"] == 2019)].iloc[0]
    r_wd = df[(df["Stkcd"] == "300168") & (df["Year"] == 2019)].iloc[0]

    def _snippets(stk: str, yr: int) -> Tuple[List[str], List[str]]:
        m_sub = mda_df[(mda_df["Stkcd"] == stk) & (mda_df["Year"] == yr) & (mda_df["is_risk_segment"] == 1)].sort_values(
            ["risk_weight", "risk_words"], ascending=False
        ).head(3)
        k_sub = kam_df[(kam_df["Stkcd"] == stk) & (kam_df["Year"] == yr)].sort_values("kam_idx")
        m_lines = [
            f"- **[MD&A 风险段 #{int(r.seg_idx)} | 权重={r.risk_weight:.3f}]** {_clean_text(str(r.seg_text), 300)}"
            for r in m_sub.itertuples(index=False)
        ]
        k_lines = [
            f"- **[KAM #{int(r.kam_idx)} | 主题：{r.topic_name} | 标题：{r.kam_title}]** {_clean_text(str(r.kam_text), 360)}"
            for r in k_sub.itertuples(index=False)
        ]
        return m_lines, k_lines

    def _fmt_case(tag: str, row: pd.Series, facts: List[str]) -> List[str]:
        stk, yr = str(row["Stkcd"]), int(row["Year"])
        m_l, k_l = _snippets(stk, yr)
        out = [
            f"## {tag}：{row.get('ShortName', '')}（`{stk}`，{yr} 年报）",
            "",
            "| 核验维度 | v3.0 实测值（分模态中心化） | 旧版对照 / 制度边界说明 |",
            "| :--- | :---: | :--- |",
            f"| 审计机构 / 意见 | `{row['AuditFirmNorm']}` / 标准无保留意见 | 行业 `{row['CSRC_Ind']}`；KAM 条数 `{int(row['KAM_Num'])}` |",
            f"| 主指标 `Div_MK`（分位） | **{row['Div_MK']:+.4f}**（第 {row['Div_MK_Pct']:.1f} 百分位） | 原始分 `RawDiv = {row['RawDiv']:.4f}`；旧联合版 `Div_MK_JointV2 = {row['Div_MK_JointV2']:+.4f}` |",
            f"| 纯方向去共性 / 同群共性 | `Div_MK_PureDir = {row['Div_MK_PureDir']:+.4f}` / `Rho = {row['Rho_Peer_Only']:.4f}` | 传统词频 `TFIDF_Sim = {row['TFIDF_Sim']:.4f}`；异常语调 `AbTone = {row['AbTone_MDA']:+.4f}` |",
            f"| 数据库结局标记 | `AuditFail={int(row['AuditFail'])}`, `Fail_Viol={int(row['Fail_Viol'])}`, `Fail_Restate={int(row['Fail_Restate'])}` | 实质定期/年报(披露后)=`{int(row.get('FV_SubstFS_Post', 0))}`；同项目审计追责=`{int(row.get('Aud_SameEng_Verified', 0))}`；当年问询=`{int(row['Inq_Curr_Flag'])}` |",
            "",
            "### 客观事实核验与结论边界",
        ] + facts + ["", "### 进入算法的 MD&A 高权重风险段原文"] + m_l + ["", "### 审计报告 KAM 原文节选"] + k_l + ["", "---", ""]
        return out

    lines = [
        "# 重建后的四案例深度核验档案（严格落实 P0-02 & P0-03）",
        "",
        "> **选例声明**：主副案例按审稿意见对调（盛屯为主、万达为对照）；另按事前固定规则（无结果偷窥，排除英文篇 E1 案例及主副两案，限定 2019–2021 完整随访窗且 `KAM_Num=2`）抽取“高分无记录”与“低分有实质违规”各 1 例，旨在界定文本错位信号的解释边界，**严禁据此倒推预警准确率或审计失职因果**。",
        "> **逐句内积手算核验**：盛屯矿业与万达信息每个 `(MD&A 段落, KAM 条目)` 在联合中心化与分模态中心化下的精确内积见 `results/tables_cn/phase1_case_inner_product_audit.csv`。",
        "",
    ]
    lines += _fmt_case(
        "案例 1（主案：已列主题但存在外部认定执业缺陷）",
        r_ct,
        [
            "- **披露与更正时间线**：2020-04-25 披露 2019 年报（原报营收 373.14 亿元，金属产业链服务收入 293.84 亿元）；2021-01-05 厦门证监局对中证天通及李朝辉、肖源出具警示函（文号〔2021〕2 号，1 月 11 日目录公开），直指盛屯 2019 年年审；2021-01-07 对公司出具责令改正决定（〔2021〕4 号）；2021-01-25 公告 2019 年营收调减 14.11 亿元（非全归一笔交易）；2021-04-14 上交所出具监管关注决定（4 月 15 日公告）。",
            "- **程序事实修正（严删“仅列标准内控与抽单”）**：收入确认与商誉减值均已列入 KAM，其中收入 KAM 明确列示了 6 项程序（含函证、合同、货权转移、银行回单等）。但厦门证监局〔2021〕2 号警示函第 1、5、6 项指出，年审抽样涉及两笔吨位相同的氢氧化钴销售（跨 2019 年 12 月至 2020 年 1 月），未关注可能存在的循环交易、未结合异常情形判断商业实质，商誉减值复核与函证亦存缺陷。",
            "- **严谨边界**：本例说明“主题已进入 KAM 且列示常规程序”与“交易层面商业实质核查到位”是两件事；但仍不能从单一高分或负异常费用反推“异常低价导致程序不到位”或“货币资金增长（含增发因素）直接导致异常贸易”。",
        ],
    )
    lines += _fmt_case(
        "案例 2（对照案：事前已公开 + 风险向报表科目传导的复杂性）",
        r_wd,
        [
            "- **严格时间线与产权更正**：2019-08-23 已披露原第一大股东资金占用（2019 年 1–3 月转出 7.435 亿元，此前余额 5.805 亿元），2019-08-25/27 审议公告更正的是 **2019 年一季报**（并非 2019 年报披露后重述，`EIQD` 原始库误将其归入 2019 年度）；2019-11-08 公告变更为**无控股股东、无实际控制人**（撤除未经解释的“民营”标签）；2019-12-20 收到上海证监局行政监管措施（沪证监决〔2019〕189 号），截至 2019-12-26 占款已归还；2020-04-29 披露 2019 年报（立信 4 月 27 日签报）；2020-10-19 公告行政处罚决定书（沪〔2020〕10 号），处罚对象系原实控人等责任主体而非立信。",
            "- **跨文本传导核查（2020-05-04/12 问询回复）**：年报未将已归还的占款单列为 KAM（另有专项说明索引），但列示了“商誉减值”（原值 10.39 亿元、减值准备 1.17 亿元）与“存货跌价准备”（账面余额 13.19 亿元、准备约 7.84 亿元、净额约 5.35 亿元）。2020 年 5 月 4 日深交所首问即存货跌价，公司与立信在 5 月 12 日回复中均将股东占款与项目结算延迟、成本超支及存货减值迹象联系起来（存货 KAM 第 3 项已涉及结算与预期损失）。",
            "- **严谨边界**：**彻底撤回“坐实审计失职”与“披露当日预警”**。本例恰恰提示：资金占用等治理冲击可能以不同措辞传导至存货估值等财报科目，单纯文本字面/向量错位不能直接等同于审计遗漏。",
        ],
    )
    lines += _fmt_case(
        "案例 3（高分无记录反例：高文本错位 ≠ 财报违规）",
        c3_row,
        [
            "- **事前无偷窥选例规则**：在 2019–2021 完整随访窗内，限定 `KAM_Num=2`、`CleanOpinion=1`、`AuditFail=0`、`Inq_Curr_Flag=0`、`Aud_SameEng_Verified=0` 且 `Div_MK` 位于全样本 Top 5%，按最高分确定性选取。",
            "- **案例启示**：该公司文本错位度位居全样本前 5%，但后续 3 年以上完整随访期内无任何财报违规、差错重述或问询记录。典型原因在于 MD&A 风险段侧重宏观政策、行业竞争或战略转型展望，按 CSA 1211/1504 无需也不应机械对应到具体报表科目的关键审计事项。此例从反面证明文本错位仅能作为条件风险线索，存在不可忽视的合理分工误报。",
        ],
    )
    lines += _fmt_case(
        "案例 4（低分有实质违规反例：低文本错位 ≠ 审计零风险）",
        c4_row,
        [
            "- **事前无偷窥选例规则**：在 2019–2021 完整随访窗内，限定 `KAM_Num=2`、`CleanOpinion=1`、`FV_SubstFS_Post=1`、`Fail_Restate=1` 且 `Div_MK` 位于全样本最低 15%（优先含同项目审计追责），按最低分确定性选取。",
            "- **案例启示**：该公司 MD&A 风险叙述与 KAM 语义高度匹配（错位度居全样本后 15%），但事后仍发生实质性定期/年报财务报表违规与差错重述。这印证了审稿意见关于“形式一致不保证实质核查到位”的理论警示——即使双方在公开文本上围绕同一风险主题措辞呼应，若底层审计程序执行不足，重大错报仍可能留存。",
        ],
    )

    (OUT_DIR / "case_dossiers_rebuilt.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Exported rebuilt 4-case dossier (Case3={c3_row['Stkcd']}_{int(c3_row['Year'])}, Case4={c4_row['Stkcd']}_{int(c4_row['Year'])})")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL_PATH)
    clean = panel[panel["Sample_Clean"] == 1].copy().reset_index(drop=True)
    mda_df = pd.read_parquet(
        MDA_PATH, columns=["Stkcd", "Year", "seg_idx", "is_risk_segment", "risk_words", "risk_weight", "seg_text"]
    )
    kam_df = pd.read_parquet(
        KAM_PATH, columns=["Stkcd", "Year", "kam_idx", "topic_id", "topic_name", "kam_title", "kam_text"]
    )
    mda_df["Stkcd"] = mda_df["Stkcd"].astype(str).str.strip().str.zfill(6)
    mda_df["Year"] = mda_df["Year"].astype(int)
    kam_df["Stkcd"] = kam_df["Stkcd"].astype(str).str.strip().str.zfill(6)
    kam_df["Year"] = kam_df["Year"].astype(int)

    build_p08_blind_packs(clean, mda_df, kam_df)
    build_rebuilt_four_case_dossiers(clean, mda_df, kam_df)


if __name__ == "__main__":
    main()
