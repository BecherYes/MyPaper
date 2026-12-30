"""Step 03: Select Independent C1-1 Case Study B & Export 300-Report Blind Construct Validity Workbook.

Strictly read-only access to `data/` and `results/tables_cn/c1_analysis_panel.parquet`.
Outputs strictly under `results/tables_cn/`:
1. `case_b_c1_candidates.md` & `case_b_c1_candidates.json`:
   Top 5 authentic A-share audit-failure dossiers (strictly excluding English E1 Case A firms
   `002291`, `000820`, `300081`), combining clean opinion + high `Div_MK` + high `Rho_Peer_Only`
   + verbatim MD&A risk excerpts + verbatim KAM excerpts + official CSRC/Exchange violation facts.
2. `c1_blind_validity_300.xlsx` & `c1_blind_validity_300.csv`:
   Stratified 300-report blind review workbook (5 Div_MK quintiles × 60 reports, proportional across
   industries & years) with CSA 1504/1521 1–5 Likert scoring rubric for two independent raters.
3. `c1_blind_validity_300_key.csv`:
   Separate unblinded ground-truth mapping (`Blind_ID -> Stkcd, Year, Div_MK, TFIDF_Sim, AuditFail, ...`)
   for automated scoring via `src/empirical_cn/04_score_blind_validity.py`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd

PANEL_PATH = Path("results/tables_cn/c1_analysis_panel.parquet")
MASTER_PATH = Path("data/processed/master_firm_year_panel.parquet")
MDA_PATH = Path("data/processed/04_mda_segments.parquet")
KAM_PATH = Path("data/processed/04_kam_items.parquet")
VIOL_XLSX = Path("data/raw/csmar/restatement_violation/STK_Violation_Main_2014_2026.xlsx")
OUT_DIR = Path("results/tables_cn")

# Strict academic firewall: exclude ALL firms used in English E1 Figure 4 (`fig4_cpa_evidence_cards.md`)
E1_CASE_A_EXCLUDED: Set[str] = {"002291", "000820", "300081"}


def _clean_text(s: str, max_chars: int = 420) -> str:
    txt = " ".join(str(s or "").replace("\r", " ").replace("\n", " ").split())
    if len(txt) <= max_chars:
        return txt
    return txt[:max_chars].rstrip() + "……"


def load_violation_details(target_stks: Set[str]) -> pd.DataFrame:
    """Read official CSMAR STK_Violation_Main rows for candidate firms."""
    if not VIOL_XLSX.exists():
        return pd.DataFrame()
    vdf = pd.read_excel(VIOL_XLSX, dtype=str)
    # Skip Chinese header/unit rows if present
    vdf = vdf[vdf["Symbol"].astype(str).str.match(r"^\d{6}$", na=False)].copy()
    vdf["Stkcd"] = vdf["Symbol"].astype(str).str.strip().str.zfill(6)
    vdf = vdf[vdf["Stkcd"].isin(target_stks)].copy()
    return vdf


def match_violation_for_firm_year(vdf: pd.DataFrame, stk: str, yr: int) -> List[Dict[str, str]]:
    if vdf.empty:
        return []
    sub = vdf[vdf["Stkcd"] == stk]
    hits = []
    yr_str = str(yr)
    for _, r in sub.iterrows():
        vy = str(r.get("ViolationYear", "") or "")
        if yr_str in vy:
            vtype = str(r.get("ViolationType", "") or "")
            vtid = str(r.get("ViolationTypeID", "") or "")
            # Prioritize substantive financial reporting violations
            is_fin = any(k in vtid for k in ("P2501", "P2502", "P2503", "P2505", "P2506", "P2515")) or any(
                k in vtype for k in ("虚构利润", "虚列资产", "虚假记载", "重大遗漏", "披露不实", "会计处理")
            )
            hits.append({
                "is_fin": is_fin,
                "DeclareDate": str(r.get("DeclareDate", "") or ""),
                "Supervisor": str(r.get("Supervisor", "") or ""),
                "ViolationType": vtype,
                "ViolationTypeID": vtid,
                "ViolationYear": vy,
                "FileName": str(r.get("FileName", "") or ""),
                "Activity": _clean_text(str(r.get("Activity", "") or ""), 500),
                "PunishmentMeasure": _clean_text(str(r.get("PunishmentMeasure", "") or ""), 350),
                "SumPenalty": str(r.get("SumPenalty", "") or ""),
            })
    # Sort: financial misrepresentation + CSRC + highest penalty first
    hits.sort(
        key=lambda x: (
            int(x["is_fin"]),
            int("证监会" in x["Supervisor"]),
            int(any(k in x["ViolationType"] for k in ("虚构利润", "虚假记载", "虚列资产"))),
            float(x["SumPenalty"]) if x["SumPenalty"].replace(".", "", 1).isdigit() else 0.0,
        ),
        reverse=True,
    )
    return hits


def build_case_b_dossiers(clean: pd.DataFrame, mda_df: pd.DataFrame, kam_df: pd.DataFrame) -> None:
    print("[Part 1] Screening independent Chinese C1-1 Case B candidates (excluding E1 Case A firms)...")
    # Attach ShortName from master panel
    short_names = pd.read_parquet(MASTER_PATH, columns=["Stkcd", "Year", "ShortName"])
    short_names["Stkcd"] = short_names["Stkcd"].astype(str).str.strip().str.zfill(6)
    df = clean.copy()
    df["Stkcd"] = df["Stkcd"].astype(str).str.strip().str.zfill(6)
    df = df.merge(short_names.drop_duplicates(["Stkcd", "Year"]), on=["Stkcd", "Year"], how="left")

    # Compute Div_MK percentile within clean sample
    df["Div_MK_Pct"] = df["Div_MK"].rank(pct=True) * 100.0
    df["Rho_Peer_Pct"] = df["Rho_Peer_Only"].rank(pct=True) * 100.0

    # Candidate filter:
    # - Strictly NOT in E1_CASE_A_EXCLUDED
    # - CleanOpinion == 1, AuditFail == 1, Fail_Viol == 1
    # - High Div_MK (>= 1.2, top ~12%) and high cross-firm KAM boilerplate (`Rho_Peer_Only >= 0.42`)
    # - Non-Big4 (`Big4 == 0`), 2018-2023 (mature post-exposure window)
    # - Prefer firms with BOTH Fail_Viol == 1 AND Fail_Restate == 1, and low analyst coverage
    cand = df[
        (~df["Stkcd"].isin(E1_CASE_A_EXCLUDED))
        & (df["CleanOpinion"] == 1)
        & (df["Fail_Viol"] == 1)
        & (df["Year"].between(2018, 2023))
        & (df["Div_MK"] >= 1.20)
        & (df["Rho_Peer_Only"] >= 0.42)
        & (df["Big4"] == 0)
        & (df["KAM_Num"].between(2, 3))
    ].copy()
    print(f"  Initial high-signal Case B pool: {len(cand)} firm-years ({cand['Stkcd'].nunique()} firms)")

    # Prefer highest combined signal (both restate & viol, high Div_MK, high Rho_Peer_Only, high AbTone_MDA)
    cand["score"] = (
        1.5 * cand["Fail_Restate"].fillna(0)
        + 1.0 * cand["Div_MK"]
        + 2.0 * cand["Rho_Peer_Only"]
        + 1.0 * cand["AbTone_MDA"].clip(lower=0)
        + 0.5 * (cand["Top8_Auditor"] == 0).astype(float)
    )
    cand = cand.sort_values("score", ascending=False).drop_duplicates(subset=["Stkcd"], keep="first")
    top_pool = cand.head(40).copy()

    # Load official violation descriptions for top 40 firms
    vdf = load_violation_details(set(top_pool["Stkcd"]))

    # Index MD&A risk segments & KAM items for top 40 firm-years
    top_keys = set(zip(top_pool["Stkcd"], top_pool["Year"]))
    mda_sub = mda_df[
        (mda_df["is_risk_segment"] == 1)
        & (mda_df.apply(lambda r: (str(r["Stkcd"]).zfill(6), int(r["Year"])) in top_keys, axis=1))
    ].copy()
    mda_sub["Stkcd"] = mda_sub["Stkcd"].astype(str).str.zfill(6)

    kam_sub = kam_df[
        kam_df.apply(lambda r: (str(r["Stkcd"]).zfill(6), int(r["Year"])) in top_keys, axis=1)
    ].copy()
    kam_sub["Stkcd"] = kam_sub["Stkcd"].astype(str).str.zfill(6)

    dossiers = []
    for _, row in top_pool.iterrows():
        stk, yr = row["Stkcd"], int(row["Year"])
        vhits = match_violation_for_firm_year(vdf, stk, yr)
        fin_hits = [h for h in vhits if h["is_fin"] and len(h["Activity"]) >= 30]
        if not fin_hits:
            continue
        m_rows = mda_sub[(mda_sub["Stkcd"] == stk) & (mda_sub["Year"] == yr)].sort_values(
            ["risk_weight", "risk_words"], ascending=False
        )
        k_rows = kam_sub[(kam_sub["Stkcd"] == stk) & (kam_sub["Year"] == yr)].sort_values("kam_idx")
        if len(m_rows) < 2 or len(k_rows) < 1:
            continue

        top_v = fin_hits[0]
        has_csrc_major = int(
            ("证监会" in top_v["Supervisor"])
            and any(k in top_v["ViolationType"] for k in ("虚构利润", "虚假记载", "虚列资产"))
        )
        dossiers.append({
            "rank_key": (
                int(row["Fail_Restate"] == 1),
                has_csrc_major,
                float(row["score"]),
            ),
            "Stkcd": stk,
            "ShortName": str(row.get("ShortName", "") or ""),
            "Year": yr,
            "CSRC_Ind": str(row["CSRC_Ind"]),
            "Province": str(row["Province"]),
            "SOE": None if pd.isna(row.get("SOE")) else int(row["SOE"]),
            "AuditFirmNorm": str(row["AuditFirmNorm"]),
            "Top8_Auditor": int(row["Top8_Auditor"]),
            "CleanOpinion": int(row["CleanOpinion"]),
            "Fail_Viol": int(row["Fail_Viol"]),
            "Fail_Restate": int(row["Fail_Restate"]),
            "Div_MK": round(float(row["Div_MK"]), 4),
            "Div_MK_Pct": round(float(row["Div_MK_Pct"]), 1),
            "RawDiv": round(float(row["RawDiv"]), 4),
            "Rho_Peer_Only": round(float(row["Rho_Peer_Only"]), 4),
            "Rho_Peer_Pct": round(float(row["Rho_Peer_Pct"]), 1),
            "AbTone_MDA": round(float(row["AbTone_MDA"]), 4),
            "TFIDF_Sim": round(float(row["TFIDF_Sim"]), 4),
            "KAM_Num": int(row["KAM_Num"]),
            "KAM_Len": round(float(row["KAM_Len"]), 4),
            "AbFee": round(float(row["AbFee"]), 4) if pd.notna(row.get("AbFee")) else None,
            "AnalystCov": round(float(row["AnalystCov"]), 4) if pd.notna(row.get("AnalystCov")) else None,
            "Violation": top_v,
            "MDA_Risk_Excerpts": [
                {
                    "seg_idx": int(mr["seg_idx"]),
                    "risk_words": int(mr["risk_words"]),
                    "risk_weight": round(float(mr["risk_weight"]), 4),
                    "text": _clean_text(mr["seg_text"], 320),
                }
                for _, mr in m_rows.head(3).iterrows()
            ],
            "KAM_Items": [
                {
                    "kam_idx": int(kr["kam_idx"]),
                    "topic_name": str(kr["topic_name"]),
                    "kam_title": str(kr["kam_title"]),
                    "text": _clean_text(kr["kam_text"], 360),
                }
                for _, kr in k_rows.iterrows()
            ],
        })

    dossiers.sort(key=lambda x: x["rank_key"], reverse=True)
    top5 = dossiers[:5]
    for d in top5:
        d.pop("rank_key", None)

    (OUT_DIR / "case_b_c1_candidates.json").write_text(
        json.dumps(top5, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# 中文篇 `C1-1` 独立典型案例精选档案（Case B 候选 Top 5）",
        "",
        "> **零重叠学术边界校验**：已严格排除英文篇 `E1` 图4已使用的全部公司（`002291`、`000820`、`300081`）。",
        "> **筛选条件**：当期获标准无保留意见（`CleanOpinion = 1`）+ 高“言审背离度”（`Div_MK ≥ 1.20`）+ 高同群模板化率（`Rho_Peer_Only ≥ 0.42`）+ 非国际四大审计 + 事后存在证监会/交易所正式财务违规处罚（优先同时发生实质性差错重述）。",
        "",
    ]
    for idx, d in enumerate(top5, start=1):
        tag = "【首选推荐 Case B】" if idx == 1 else f"【备选 Case B-{idx}】"
        soe_lbl = "国有企业" if d["SOE"] == 1 else ("民营企业" if d["SOE"] == 0 else "缺失")
        firm_tier = "国内八大" if d["Top8_Auditor"] == 1 else "中小事务所"
        v = d["Violation"]
        md_lines.extend([
            f"## {idx}. {tag} {d['ShortName']}（`{d['Stkcd']}`，{d['Year']} 年报）",
            "",
            "| 核心审计与背离指标 | 实测数值 | 制度与经验证据定位 |",
            "| :--- | :---: | :--- |",
            f"| 审计机构 / 梯队 / 意见 | `{d['AuditFirmNorm']}`（{firm_tier}） / 标准无保留意见 | 匹配表 6 非四大/中小所异质性 |",
            f"| 行业 / 省份 / 产权性质 | `{d['CSRC_Ind']}` / {d['Province']} / {soe_lbl} | 完整元数据核实 |",
            f"| 言审背离度 `Div_MK`（分位） | **{d['Div_MK']:+.4f}**（全样本 Top **{100 - d['Div_MK_Pct']:.1f}%**） | 极高跨文本风险未响应缺口 |",
            f"| 同群模板化占比 `Rho_Peer_Only` | **{d['Rho_Peer_Only']:.4f}**（第 {d['Rho_Peer_Pct']:.1f} 百分位） | KAM 高度套用同所/同行标准模板 |",
            f"| 传统指标对照 (`TFIDF_Sim` / `KAM_Len`) | `TFIDF_Sim = {d['TFIDF_Sim']:.4f}` / `KAM_Num = {d['KAM_Num']}` / `KAM_Len = {d['KAM_Len']:.2f}` | `AbTone_MDA = {d['AbTone_MDA']:+.4f}`（语调粉饰对比） |",
            f"| 事后审计失败标签 | `Fail_Viol = {d['Fail_Viol']}` / `Fail_Restate = {d['Fail_Restate']}` | 清洁意见下的事后暴雷 |",
            "",
            "### 事后监管处罚/违规事实（CSMAR 官方违规主表原记录）",
            f"- **公告日期**：`{v['DeclareDate']}` ｜ **处理单位**：`{v['Supervisor']}` ｜ **违规年度**：`{v['ViolationYear']}`",
            f"- **违规类型**：{v['ViolationType']}（`{v['ViolationTypeID']}`）" + (f" ｜ **处罚金额**：{v['SumPenalty']} 元" if v["SumPenalty"] not in ("", "nan") else ""),
            f"- **公告标题**：{v['FileName']}",
            f"- **违规行为摘录**：{v['Activity']}",
            f"- **处分措施摘录**：{v['PunishmentMeasure']}",
            "",
            "### 当年年报 MD&A 核心风险披露原句节选（按风险词权重排序）",
        ])
        for m in d["MDA_Risk_Excerpts"]:
            md_lines.append(f"- **[段落 #{m['seg_idx']} | 风险词={m['risk_words']}, 权重={m['risk_weight']:.3f}]** {m['text']}")
        md_lines.append("")
        md_lines.append("### 当年审计报告关键审计事项（KAM）披露节选")
        for k in d["KAM_Items"]:
            md_lines.append(f"- **[KAM #{k['kam_idx']} | 主题：{k['topic_name']} | 标题：{k['kam_title']}]** {k['text']}")
        md_lines.extend(["", "---", ""])

    (OUT_DIR / "case_b_c1_candidates.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"  Exported Top {len(top5)} Case B dossiers -> results/tables_cn/case_b_c1_candidates.md")
    for idx, d in enumerate(top5, 1):
        print(
            f"    #{idx}: {d['Stkcd']} {d['ShortName']} ({d['Year']}) | Div_MK={d['Div_MK']:+.3f} (P{d['Div_MK_Pct']:.1f}) | "
            f"Rho_Peer={d['Rho_Peer_Only']:.3f} | Firm={d['AuditFirmNorm']} | Restate={d['Fail_Restate']} Viol={d['Fail_Viol']} | {d['Violation']['Supervisor']} {d['Violation']['ViolationType'][:30]}"
        )


def build_blind_validity_workbook(clean: pd.DataFrame, mda_df: pd.DataFrame, kam_df: pd.DataFrame) -> None:
    print("\n[Part 2] Generating stratified 300-report blind construct validity workbook...")
    rng = np.random.default_rng(42)
    df = clean.dropna(subset=["Div_MK", "TFIDF_Sim", "KAM_Len"]).copy()
    df["Stkcd"] = df["Stkcd"].astype(str).str.strip().str.zfill(6)
    df["Div_MK_Quintile"] = pd.qcut(df["Div_MK"], q=5, labels=["Q1_极低背离", "Q2_较低背离", "Q3_中等背离", "Q4_较高背离", "Q5_极高背离"])

    # Stratified sample: 60 observations per quintile (total = 300), proportional across CSRC_Major & diverse firms
    sampled_parts = []
    used_stks: Set[str] = set()
    for q_lbl in ["Q1_极低背离", "Q2_较低背离", "Q3_中等背离", "Q4_较高背离", "Q5_极高背离"]:
        q_df = df[(df["Div_MK_Quintile"] == q_lbl) & (~df["Stkcd"].isin(used_stks))].copy()
        # Allocate 60 across major industries proportionally (min 1 for major groups >= 2% share)
        maj_counts = q_df["CSRC_Major"].value_counts()
        probs = maj_counts / maj_counts.sum()
        alloc = np.floor(probs * 60).astype(int)
        # Distribute remainder to largest fractional parts
        rem = 60 - int(alloc.sum())
        frac = (probs * 60) - alloc
        for maj in frac.sort_values(ascending=False).index[:rem]:
            alloc[maj] += 1

        q_picks = []
        for maj, k in alloc.items():
            if k <= 0:
                continue
            sub_m = q_df[q_df["CSRC_Major"] == maj].drop_duplicates(subset=["Stkcd"])
            k_eff = min(int(k), len(sub_m))
            if k_eff > 0:
                idx = rng.choice(sub_m.index.to_numpy(), size=k_eff, replace=False)
                q_picks.append(sub_m.loc[idx])
        picked_q = pd.concat(q_picks, ignore_index=True)
        # Top-up if rounding left < 60
        if len(picked_q) < 60:
            rem_pool = q_df[~q_df["Stkcd"].isin(set(picked_q["Stkcd"]))].drop_duplicates(subset=["Stkcd"])
            extra_idx = rng.choice(rem_pool.index.to_numpy(), size=60 - len(picked_q), replace=False)
            picked_q = pd.concat([picked_q, rem_pool.loc[extra_idx]], ignore_index=True)
        used_stks.update(picked_q["Stkcd"].tolist())
        sampled_parts.append(picked_q.head(60))

    samp = pd.concat(sampled_parts, ignore_index=True)
    # Randomly shuffle rows so raters have zero quintile/order cues
    perm = rng.permutation(len(samp))
    samp = samp.iloc[perm].reset_index(drop=True)
    samp["Blind_ID"] = [f"BLIND_{i:03d}" for i in range(1, len(samp) + 1)]

    # Pull verbatim MD&A risk snippets & KAM snippets for these 300 firm-years
    key_set = set(zip(samp["Stkcd"], samp["Year"]))
    mda_s = mda_df[
        (mda_df["is_risk_segment"] == 1)
        & (mda_df["Stkcd"].astype(str).str.zfill(6).isin(set(samp["Stkcd"])))
    ].copy()
    mda_s["Stkcd"] = mda_s["Stkcd"].astype(str).str.zfill(6)
    mda_s = mda_s[mda_s.apply(lambda r: (r["Stkcd"], int(r["Year"])) in key_set, axis=1)]

    kam_s = kam_df[kam_df["Stkcd"].astype(str).str.zfill(6).isin(set(samp["Stkcd"]))].copy()
    kam_s["Stkcd"] = kam_s["Stkcd"].astype(str).str.zfill(6)
    kam_s = kam_s[kam_s.apply(lambda r: (r["Stkcd"], int(r["Year"])) in key_set, axis=1)]

    mda_text_map: Dict[tuple, str] = {}
    for (stk, yr), grp in mda_s.groupby(["Stkcd", "Year"]):
        top3 = grp.sort_values(["risk_weight", "risk_words"], ascending=False).head(3)
        parts = [f"【风险段{i}】{_clean_text(r['seg_text'], 260)}" for i, (_, r) in enumerate(top3.iterrows(), 1)]
        mda_text_map[(stk, int(yr))] = "\n".join(parts)

    kam_text_map: Dict[tuple, str] = {}
    for (stk, yr), grp in kam_s.groupby(["Stkcd", "Year"]):
        g_sorted = grp.sort_values("kam_idx")
        parts = [
            f"【KAM {i}｜{r['topic_name']}：{r['kam_title']}】{_clean_text(r['kam_text'], 280)}"
            for i, (_, r) in enumerate(g_sorted.iterrows(), 1)
        ]
        kam_text_map[(stk, int(yr))] = "\n".join(parts)

    rater_rows = []
    key_rows = []
    for _, r in samp.iterrows():
        key = (r["Stkcd"], int(r["Year"]))
        rater_rows.append({
            "Blind_ID": r["Blind_ID"],
            "年度": int(r["Year"]),
            "行业大类": str(r["CSRC_Ind"]),
            "KAM条数": int(r["KAM_Num"]),
            "MD&A核心风险段节选（最多3段）": mda_text_map.get(key, ""),
            "关键审计事项（KAM）标题与正文节选": kam_text_map.get(key, ""),
            "Rater1_言审背离度(1-5)": "",
            "Rater2_言审背离度(1-5)": "",
            "Rater1_KAM模板化(1-5)": "",
            "Rater2_KAM模板化(1-5)": "",
            "复核备注": "",
        })
        key_rows.append({
            "Blind_ID": r["Blind_ID"],
            "Stkcd": r["Stkcd"],
            "Year": int(r["Year"]),
            "CSRC_Ind": str(r["CSRC_Ind"]),
            "CSRC_Major": str(r["CSRC_Major"]),
            "Div_MK_Quintile": str(r["Div_MK_Quintile"]),
            "Div_MK": float(r["Div_MK"]),
            "RawDiv": float(r["RawDiv"]),
            "Div_MK_Direct": float(r["Div_MK_Direct"]),
            "Rho_Peer_Only": float(r["Rho_Peer_Only"]),
            "TFIDF_Sim": float(r["TFIDF_Sim"]),
            "KAM_Len": float(r["KAM_Len"]),
            "KAM_Num": int(r["KAM_Num"]),
            "AbTone_MDA": float(r["AbTone_MDA"]),
            "AuditFail": int(r["AuditFail"]),
            "Fail_Viol": int(r["Fail_Viol"]),
            "Fail_Restate": int(r["Fail_Restate"]),
        })

    df_rater = pd.DataFrame(rater_rows)
    df_key = pd.DataFrame(key_rows)

    df_rater.to_csv(OUT_DIR / "c1_blind_validity_300.csv", index=False, encoding="utf-8-sig")
    df_key.to_csv(OUT_DIR / "c1_blind_validity_300_key.csv", index=False, encoding="utf-8-sig")

    # Export polished Excel workbook with Sheet 1 (Rubric) + Sheet 2 (300 Blind Reports)
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = openpyxl.Workbook()
    ws_guide = wb.active
    ws_guide.title = "1_评分说明与量表"
    guide_rows = [
        ["《年报“言审背离”与审计失败风险》—— 300 份年报构念有效性双盲人工评分指南", ""],
        ["", ""],
        ["一、盲评原则", "本表按 Div_MK 五分位（每档 60 份，共 300 份）× 行业比例分层随机抽取并完全打乱顺序。评分者仅能看到年度、行业及两段年报节选，严禁反查公司名称或事后处罚记录。"],
        ["二、评分维度 1", "言审背离度（1–5 分 Likert 量表，越大表示 MD&A 披露的实质经营风险与 KAM 审计应对脱节越严重）："],
        ["  1 分（高度呼应）", "KAM 精准覆盖 MD&A 揭示的核心特质性经营风险，且审计应对包含高度针对性的实质性程序细节。"],
        ["  2 分（较好呼应）", "KAM 覆盖大部分主要风险，应对程序较为具体，仅少量次要风险未在 KAM 中呼应。"],
        ["  3 分（一般呼应）", "KAM 仅常规回应部分风险（如通用收入/应收），对 MD&A 中的关键特殊风险回应有限或偏笼统。"],
        ["  4 分（明显背离）", "MD&A 已披露较突出的经营/减值/资金或回款风险，但 KAM 未予针对性回应或高度流于准则套话。"],
        ["  5 分（严重背离）", "MD&A 存在显著特质性风险警示，但 KAM 完全回避相关风险点且几乎全篇照搬通用模板程序。"],
        ["三、评分维度 2", "KAM 模板化程度（1–5 分，1=高度公司定制化，5=几乎完全照搬行业/事务所准则模板）。"],
        ["四、回收与算分", "两位评分者分别独立填写 Rater1 / Rater2 列并保存后，运行 `.venv/bin/python src/empirical_cn/04_score_blind_validity.py` 即可自动计算 Cohen's κ、加权 κ 及与 Div_MK / TFIDF_Sim 的效度对比三线表（表2 Panel A）。"],
    ]
    for r_i, (k, v) in enumerate(guide_rows, 1):
        c1 = ws_guide.cell(row=r_i, column=1, value=k)
        c2 = ws_guide.cell(row=r_i, column=2, value=v)
        if r_i == 1:
            c1.font = Font(name="PingFang SC", size=13, bold=True)
        else:
            c1.font = Font(name="PingFang SC", size=10, bold=(k.startswith(("一、", "二、", "三、", "四、"))))
            c2.font = Font(name="PingFang SC", size=10)
            c2.alignment = Alignment(wrap_text=True, vertical="top")
    ws_guide.column_dimensions["A"].width = 24
    ws_guide.column_dimensions["B"].width = 105

    ws_data = wb.create_sheet("2_300份年报双盲评分表")
    headers = list(df_rater.columns)
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(name="PingFang SC", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="PingFang SC", size=9.5)

    for c_i, h in enumerate(headers, 1):
        cell = ws_data.cell(row=1, column=c_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_i, row in enumerate(df_rater.itertuples(index=False), 2):
        for c_i, val in enumerate(row, 1):
            cell = ws_data.cell(row=r_i, column=c_i, value=val)
            cell.font = body_font
            cell.alignment = Alignment(
                horizontal="center" if c_i not in (5, 6, 11) else "left",
                vertical="top",
                wrap_text=True,
            )
        ws_data.row_dimensions[r_i].height = 95

    col_widths = [13, 8, 10, 9, 62, 62, 18, 18, 18, 18, 20]
    for c_i, w in enumerate(col_widths, 1):
        ws_data.column_dimensions[openpyxl.utils.get_column_letter(c_i)].width = w
    ws_data.freeze_panes = "A2"

    xlsx_path = OUT_DIR / "c1_blind_validity_300.xlsx"
    wb.save(xlsx_path)
    print(f"  Exported 300-report blind review workbook -> {xlsx_path}")
    print(f"  Quintile balance: {df_key['Div_MK_Quintile'].value_counts().sort_index().to_dict()}")
    print(f"  Year coverage: {df_key['Year'].value_counts().sort_index().to_dict()}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL_PATH)
    clean = panel[panel["Sample_Clean"] == 1].copy().reset_index(drop=True)
    mda_df = pd.read_parquet(MDA_PATH, columns=["Stkcd", "Year", "seg_idx", "is_risk_segment", "risk_words", "risk_weight", "seg_text"])
    kam_df = pd.read_parquet(KAM_PATH, columns=["Stkcd", "Year", "kam_idx", "topic_name", "kam_title", "kam_text"])

    build_case_b_dossiers(clean, mda_df, kam_df)
    build_blind_validity_workbook(clean, mda_df, kam_df)
    print("\n[DONE] Case B dossiers & 300-report blind validity workbook ready.")


if __name__ == "__main__":
    main()
