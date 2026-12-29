"""CPA-auditable red-flag evidence card utilities for DeBoil-EDL (Figure 4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _csa_review_prompts(
    u_fused: float,
    conflict_vec: Sequence[float],
    a_null_mean: float,
    mean_boilerplate: float,
) -> List[str]:
    """Map quantitative DeBoil-EDL signals to CSA 1504 / CSA 1521 audit procedures."""
    prompts: List[str] = []
    c_mis_gov = float(conflict_vec[0]) if len(conflict_vec) > 0 else 0.0
    c_mis_fin = float(conflict_vec[1]) if len(conflict_vec) > 1 else 0.0
    c_fin_gov = float(conflict_vec[2]) if len(conflict_vec) > 2 else 0.0

    if a_null_mean >= 0.45:
        prompts.append(
            "[CSA 1504 §11-13] High MD&A-to-KAM Null-Sink escape rate: verify whether "
            "management-disclosed operational/impairment risks were substantively addressed "
            "in audit workpapers rather than omitted from Key Audit Matters."
        )
    if mean_boilerplate >= 0.55:
        prompts.append(
            "[CSA 1504 §A34-A40] Elevated KAM boilerplate ratio (self-rollover / peer-template): "
            "request entity-specific substantive testing evidence and sample-level audit trail."
        )
    if c_mis_gov >= 0.05 or c_fin_gov >= 0.05:
        prompts.append(
            "[CSA 1521 & CSA 1101] Governance/Opinion vs. Risk Conflict: clean opinion issued "
            "despite high financial or narrative red flags; escalate to EQCR partner for "
            "professional skepticism review."
        )
    if c_mis_fin >= 0.05:
        prompts.append(
            "[CSA 1315] Narrative-Financial Divergence: cross-check MD&A risk disclosures "
            "against as-first-reported revenue-cashflow scissors, receivables, and goodwill."
        )
    if u_fused >= 0.20:
        prompts.append(
            "[Epistemic Triage] High fused epistemic uncertainty (u_fused): route engagement "
            "to Senior CPA manual inspection instead of automated clearance."
        )
    if not prompts:
        prompts.append(
            "[CSA 1504] Perform standard targeted verification of top-ranked MD&A risk "
            "segments against KAM audit response procedures."
        )
    return prompts


def build_evidence_cards(
    stkcd: List[str],
    year: np.ndarray,
    prob: np.ndarray,
    u_fused: np.ndarray,
    conflict_vec: np.ndarray,
    a_null_per_seg: np.ndarray,
    mda_mask: np.ndarray,
    rho_self: np.ndarray,
    rho_peer: np.ndarray,
    kam_mask: np.ndarray,
    top_k: int = 20,
) -> List[Dict[str, Any]]:
    """Build structured top-k CPA review cards without modifying raw texts."""
    order = np.argsort(-prob, kind="mergesort")[: max(1, min(int(top_k), len(prob)))]
    cards: List[Dict[str, Any]] = []
    for rank, idx in enumerate(order, start=1):
        i = int(idx)
        valid_m = np.where(mda_mask[i].astype(bool))[0]
        if len(valid_m) > 0:
            esc = a_null_per_seg[i, valid_m]
            top_m_local = np.argsort(-esc)[:3]
            top_mda_segs = [
                {"seg_idx": int(valid_m[j]), "a_null_escape": float(esc[j])}
                for j in top_m_local
            ]
            a_null_mean = float(esc.mean())
        else:
            top_mda_segs = []
            a_null_mean = 1.0

        valid_k = np.where(kam_mask[i].astype(bool))[0]
        kam_items = [
            {
                "kam_idx": int(k),
                "rho_self": float(rho_self[i, k]),
                "rho_peer": float(rho_peer[i, k]),
                "boilerplate_total": float(min(1.0, rho_self[i, k] + rho_peer[i, k])),
                "spec_energy": float(max(0.0, 1.0 - rho_self[i, k] - rho_peer[i, k])),
            }
            for k in valid_k
        ]
        mean_boil = (
            float(np.mean([it["boilerplate_total"] for it in kam_items]))
            if kam_items
            else 0.0
        )
        c_list = [float(v) for v in conflict_vec[i]]

        cards.append(
            {
                "rank": rank,
                "stkcd": str(stkcd[i]),
                "year": int(year[i]),
                "p_hat": float(prob[i]),
                "u_fused": float(u_fused[i]),
                "conflict_vec": c_list,
                "conflict_l1": float(sum(abs(v) for v in c_list)),
                "a_null_mean": a_null_mean,
                "mean_kam_boilerplate": mean_boil,
                "n_valid_mda_segs": int(len(valid_m)),
                "n_valid_kams": int(len(valid_k)),
                "top_unaddressed_mda_segments": top_mda_segs,
                "kam_boilerplate_breakdown": kam_items,
                "csa_review_prompts": _csa_review_prompts(
                    float(u_fused[i]), c_list, a_null_mean, mean_boil
                ),
            }
        )
    return cards


def _attach_optional_texts(
    cards: List[Dict[str, Any]],
    mda_parquet: Optional[Path] = None,
    kam_parquet: Optional[Path] = None,
) -> None:
    """Optionally attach raw MD&A segment excerpts and KAM titles/descriptions if parquet exists."""
    try:
        import pandas as pd
    except ImportError:
        return

    keys = {(c["stkcd"], int(c["year"])) for c in cards}

    if mda_parquet is not None and mda_parquet.exists():
        try:
            df_m = pd.read_parquet(mda_parquet)
            stk_col = next((c for c in ("stkcd", "Stkcd", "symbol") if c in df_m.columns), None)
            yr_col = next((c for c in ("year", "Year", "accper_year") if c in df_m.columns), None)
            seg_col = next((c for c in ("seg_idx", "segment_idx", "idx") if c in df_m.columns), None)
            txt_col = next((c for c in ("text", "segment_text", "content", "mda_text") if c in df_m.columns), None)
            if stk_col and yr_col and txt_col:
                df_m[stk_col] = df_m[stk_col].astype(str).str.zfill(6)
                df_m[yr_col] = df_m[yr_col].astype(int)
                sub = df_m[df_m.apply(lambda r: (r[stk_col], r[yr_col]) in keys, axis=1)]
                for card in cards:
                    rows = sub[(sub[stk_col] == card["stkcd"].zfill(6)) & (sub[yr_col] == card["year"])]
                    if seg_col:
                        rows = rows.sort_values(seg_col)
                    txt_list = rows[txt_col].astype(str).tolist()
                    for seg in card["top_unaddressed_mda_segments"]:
                        sidx = seg["seg_idx"]
                        if 0 <= sidx < len(txt_list):
                            excerpt = txt_list[sidx].strip().replace("\n", " ")
                            seg["excerpt"] = excerpt[:280] + ("..." if len(excerpt) > 280 else "")
        except Exception as exc:
            print(f"[WARN] Could not attach MD&A text excerpts: {exc}")

    if kam_parquet is not None and kam_parquet.exists():
        try:
            df_k = pd.read_parquet(kam_parquet)
            stk_col = next((c for c in ("stkcd", "Stkcd", "symbol") if c in df_k.columns), None)
            yr_col = next((c for c in ("year", "Year", "accper_year") if c in df_k.columns), None)
            idx_col = next((c for c in ("kam_idx", "item_idx", "idx") if c in df_k.columns), None)
            title_col = next((c for c in ("kam_title", "title", "topic", "kam_topic") if c in df_k.columns), None)
            desc_col = next((c for c in ("kam_text", "text", "description", "content") if c in df_k.columns), None)
            if stk_col and yr_col:
                df_k[stk_col] = df_k[stk_col].astype(str).str.zfill(6)
                df_k[yr_col] = df_k[yr_col].astype(int)
                sub = df_k[df_k.apply(lambda r: (r[stk_col], r[yr_col]) in keys, axis=1)]
                for card in cards:
                    rows = sub[(sub[stk_col] == card["stkcd"].zfill(6)) & (sub[yr_col] == card["year"])]
                    if idx_col:
                        rows = rows.sort_values(idx_col)
                    titles = rows[title_col].astype(str).tolist() if title_col else []
                    descs = rows[desc_col].astype(str).tolist() if desc_col else []
                    for item in card["kam_boilerplate_breakdown"]:
                        kidx = item["kam_idx"]
                        if 0 <= kidx < len(titles):
                            item["kam_title"] = titles[kidx].strip()
                        if 0 <= kidx < len(descs):
                            ex = descs[kidx].strip().replace("\n", " ")
                            item["excerpt"] = ex[:200] + ("..." if len(ex) > 200 else "")
        except Exception as exc:
            print(f"[WARN] Could not attach KAM text excerpts: {exc}")


def select_clean_opinion_restatement_cases(
    stkcd: Sequence[str],
    year: np.ndarray,
    y_true: np.ndarray,
    clean_opinion: np.ndarray,
    prob: np.ndarray,
    u_fused: np.ndarray,
    conflict_vec: np.ndarray,
    a_null_per_seg: np.ndarray,
    mda_mask: np.ndarray,
    rho_self: np.ndarray,
    rho_peer: np.ndarray,
    kam_mask: np.ndarray,
    view_b1: Optional[Dict[str, np.ndarray]] = None,
    view_u: Optional[Dict[str, np.ndarray]] = None,
    top_n: int = 3,
    require_kam: bool = True,
    distinct_firms: bool = True,
    mda_parquet: Optional[Path] = None,
    kam_parquet: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Select Top-N real 'Clean Opinion + Subsequent Restatement' cases from Test Set."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    clean_arr = np.asarray(clean_opinion, dtype=np.int64)
    kam_counts = kam_mask.astype(bool).sum(axis=1)

    elig = (y_arr >= 0.5) & (clean_arr == 1)
    if require_kam and (elig & (kam_counts >= 1)).sum() >= top_n:
        elig = elig & (kam_counts >= 1)

    elig_idx = np.where(elig)[0]
    if len(elig_idx) == 0:
        return []

    order = elig_idx[np.argsort(-prob[elig_idx], kind="mergesort")]
    chosen: List[int] = []
    seen_firms = set()
    for idx in order:
        firm = str(stkcd[int(idx)])
        if distinct_firms and firm in seen_firms:
            continue
        chosen.append(int(idx))
        seen_firms.add(firm)
        if len(chosen) >= top_n:
            break

    sub_cards = build_evidence_cards(
        stkcd=[str(stkcd[i]) for i in chosen],
        year=year[chosen],
        prob=prob[chosen],
        u_fused=u_fused[chosen],
        conflict_vec=conflict_vec[chosen],
        a_null_per_seg=a_null_per_seg[chosen],
        mda_mask=mda_mask[chosen],
        rho_self=rho_self[chosen],
        rho_peer=rho_peer[chosen],
        kam_mask=kam_mask[chosen],
        top_k=len(chosen),
    )

    for card, orig_i in zip(sub_cards, chosen):
        card["clean_opinion"] = 1
        card["subsequent_restatement"] = 1
        card["test_index"] = int(orig_i)
        if view_b1 is not None and view_u is not None:
            card["view_evidence"] = {
                v: {
                    "b1": float(view_b1[v][orig_i]),
                    "u": float(view_u[v][orig_i]),
                }
                for v in ("mis", "fin", "gov")
                if v in view_b1 and v in view_u
            }

    _attach_optional_texts(sub_cards, mda_parquet=mda_parquet, kam_parquet=kam_parquet)
    return sub_cards


def export_evidence_cards(
    cards: Sequence[Dict[str, Any]],
    out_json: str | Path,
    out_md: str | Path,
) -> None:
    """Export CPA red-flag evidence cards to structured JSON and Markdown workpapers."""
    json_path = Path(out_json)
    md_path = Path(out_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(list(cards), indent=2, ensure_ascii=False), encoding="utf-8")

    lines: List[str] = [
        "# Figure 4: CPA-Auditable Red-Flag Evidence Cards (Clean Opinion + Subsequent Restatement)",
        "",
        f"> Automatically screened from the 2023–2024 A-Share Out-of-Time Test Set (`clean_opinion == 1` & `subsequent_restatement == 1`).",
        "",
    ]
    for c in cards:
        lines.extend(
            [
                f"## Case #{c['rank']}: Firm `{c['stkcd']}` (Fiscal Year {c['year']})",
                "",
                "| Signal | Value | Audit Interpretation |",
                "| :--- | :---: | :--- |",
                f"| Predicted Restatement Risk ($\\hat{{p}}$) | **{c['p_hat']:.4f}** | Top-tier risk alert under Clean Unqualified Opinion |",
                f"| Fused Epistemic Uncertainty ($u^{{\\text{{fused}}}}$) | **{c['u_fused']:.4f}** | Senior CPA / EQCR triage priority |",
                f"| Directional Conflict $\\mathbf{{c}} = [c_{{m\\to g}}, c_{{m\\to f}}, c_{{f\\to g}}]$ | `[{c['conflict_vec'][0]:.4f}, {c['conflict_vec'][1]:.4f}, {c['conflict_vec'][2]:.4f}]` | L1 Norm = {c['conflict_l1']:.4f} |",
                f"| Mean MD&A Null-Sink Escape ($\\bar{{a}}_{{\\emptyset}}$) | {c['a_null_mean']:.4f} | Unaddressed management risk ratio ({c['n_valid_mda_segs']} MD&A segs) |",
                f"| Mean KAM Boilerplate ($\\bar{{\\rho}}_{{\\text{{self}}}} + \\bar{{\\rho}}_{{\\text{{peer}}}}$) | {c['mean_kam_boilerplate']:.4f} | Non-idiosyncratic template share ({c['n_valid_kams']} KAM items) |",
                "",
            ]
        )
        if "view_evidence" in c:
            ve = c["view_evidence"]
            lines.append("**Per-View Evidential Opinions ($b_1^{(v)}, u^{(v)}$)**: " + ", ".join(
                f"`{v}`: ($b_1={ve[v]['b1']:.3f}, u={ve[v]['u']:.3f}$)" for v in ("mis", "fin", "gov") if v in ve
            ))
            lines.append("")

        lines.append("### Top-3 Unaddressed MD&A Risk Segments (Highest Null-Sink Escape $a_{m,\\emptyset}$)")
        for seg in c["top_unaddressed_mda_segments"]:
            ex = f" — *\"{seg['excerpt']}\"*" if "excerpt" in seg else ""
            lines.append(f"- **Segment #{seg['seg_idx']}**: $a_{{m,\\emptyset}} = {seg['a_null_escape']:.4f}${ex}")
        lines.append("")

        lines.append("### KAM Boilerplate Decomposition ($\\rho_{\\text{self}} + \\rho_{\\text{peer}} + \\|\\mathbf{e}^{\\text{spec}}\\|_2^2 = 1$)")
        if c["kam_boilerplate_breakdown"]:
            lines.append("| KAM # | Title / Topic | $\\rho_{\\text{self}}$ | $\\rho_{\\text{peer}}$ | Total Boilerplate | Idiosyncratic Energy |")
            lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
            for k in c["kam_boilerplate_breakdown"]:
                title = k.get("kam_title", f"KAM-{k['kam_idx']}")
                lines.append(
                    f"| {k['kam_idx']} | {title} | {k['rho_self']:.4f} | {k['rho_peer']:.4f} | "
                    f"{k['boilerplate_total']:.4f} | {k['spec_energy']:.4f} |"
                )
        else:
            lines.append("- _No KAM disclosed ($L_k = 0$); natively handled by Null-Sink ($a_{m,\\emptyset} \\equiv 1.0$)._")
        lines.append("")

        lines.append("### CSA 1504 / CSA 1521 Actionable CPA Workpaper Prompts")
        for pr in c["csa_review_prompts"]:
            lines.append(f"- {pr}")
        lines.append("")
        lines.append("---")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
