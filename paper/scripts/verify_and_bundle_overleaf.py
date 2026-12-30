"""Comprehensive LaTeX QA, numeric-fidelity auditor, and Overleaf zip bundler for E1 DeBoil-EDL.

Performs:
1. BibTeX syntax, uniqueness, DOI/URL verification, and 100% \\cite* closure check.
2. Full \\label / \\ref / \\eqref closure across main.tex, sections/*.tex, and \\inputtable* files.
3. Strict LaTeX syntax & Overleaf-hygiene checks:
   - Environment nesting, brace balance, math-mode balance, unescaped text underscores;
   - Zero residual Markdown (** or stray single backticks) and zero non-ASCII Unicode;
   - Zero duplicate consecutive words;
   - Zero horizontal-mode \\vspace directly after \\includegraphics or \\resizebox;
   - elsarticle + hyperref \\corref guard (\\pdfstringdefDisableCommands);
   - Presence of \\appendix satisfying frozen Table 3 footnote;
   - Elsevier Highlights count (3-5) & <=85-character enforcement.
4. Automated numeric ground-truth verification across main.tex and Sections 3-6 against:
   - All frozen results/tables/*.csv and fig4_cpa_evidence_cards.json (dynamic, no hardcoded baselines);
   - Exact algebraic verification of all 30 Mean +/- SD cells in Table tab:cost_utility;
   - Exact analytical parameter & percentage verification of Appendix Table tab:param_audit.
5. Self-contained Overleaf bundle creation (`paper/E1_DeBoil_EDL_overleaf.zip`) + zip CRC
   and internal path resolution verification.
"""

from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"
SECTIONS_DIR = PAPER_DIR / "sections"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
ZIP_OUT = PAPER_DIR / "E1_DeBoil_EDL_overleaf.zip"


def strip_latex_comments(text: str) -> str:
    """Remove unescaped % comments line by line."""
    out_lines = []
    for line in text.splitlines():
        m = re.search(r"(?<!\\)%", line)
        out_lines.append(line[: m.start()] if m else line)
    return "\n".join(out_lines)


def _extract_brace_block(text: str, open_pos: int) -> Tuple[str, int]:
    """Return balanced `{...}` substring starting at `open_pos` and its end index, or `("", -1)`."""
    if open_pos < 0 or open_pos >= len(text) or text[open_pos] != "{":
        return "", -1
    depth = 0
    i = open_pos
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_pos : i + 1], i + 1
        i += 1
    return "", -1


def parse_bib(bib_path: Path) -> Tuple[Dict[str, str], List[str]]:
    errors: List[str] = []
    text = bib_path.read_text(encoding="utf-8")
    if any(ord(c) > 127 for c in text):
        errors.append("references.bib contains non-ASCII characters")
    entries: Dict[str, str] = {}
    pattern = re.compile(r"(?m)^\s*@(\w+)\s*\{\s*([^,\s]+)\s*,")
    matches = list(pattern.finditer(text))
    for idx, m in enumerate(matches):
        etype, key = m.group(1).lower(), m.group(2).strip()
        if etype in {"comment", "preamble", "string"}:
            continue
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        brace_pos = text.find("{", m.start())
        _, end_pos = _extract_brace_block(text, brace_pos)
        if end_pos == -1:
            errors.append(f"Unclosed brace in BibTeX entry {key}")
            body = text[m.start() : next_start]
        else:
            body = text[m.start() : end_pos]
            trailing = strip_latex_comments(text[end_pos:next_start]).strip()
            if trailing:
                errors.append(f"Unexpected trailing tokens after BibTeX entry {key} (possible extra `}}`): {trailing[:40]!r}")
        if key in entries:
            errors.append(f"Duplicate BibTeX key: {key}")
        entries[key] = body
        if "[UNVERIFIED]" in body.upper():
            errors.append(f"Unverified marker found in BibTeX entry {key}")
        has_doi = re.search(r"\bdoi\s*=", body, re.IGNORECASE) is not None
        has_url = re.search(r"\burl\s*=", body, re.IGNORECASE) is not None
        if not (has_doi or has_url):
            errors.append(f"BibTeX entry {key} lacks both doi and url")
    return entries, errors


def check_tex_syntax(name: str, raw_text: str, is_frozen_table: bool = False) -> List[str]:
    errors: List[str] = []
    text = strip_latex_comments(raw_text)

    # 0. Pure ASCII hygiene
    if any(ord(c) > 127 for c in raw_text):
        errors.append(f"[{name}] Contains non-ASCII character(s)")

    # 1. Markdown leaks (allow LaTeX significance stars like ^{***}, ^{**}, (***), (**))
    text_no_sigstars = re.sub(r"\^\{\*{2,3}\}|\(\*{2,3}\)", "", text)
    if "**" in text_no_sigstars:
        errors.append(f"[{name}] Found residual Markdown bold `**`")
    no_double_bt = text.replace("``", "")
    if "`" in no_double_bt:
        for m in re.finditer(r".{0,20}`.{0,20}", no_double_bt):
            errors.append(f"[{name}] Found stray single backtick: {m.group(0)!r}")

    # 2. Duplicate consecutive words (skip frozen tables)
    if not is_frozen_table:
        for m in re.finditer(r"\b([A-Za-z]+)\s+\1\b", text, flags=re.IGNORECASE):
            errors.append(f"[{name}] Repeated consecutive word: {m.group(0)!r}")

    # 3. Horizontal-mode \vspace after \includegraphics (or after \resizebox in non-frozen sections)
    if re.search(r"\\includegraphics[^\n]*\n[ \t]*\\vspace", text):
        errors.append(f"[{name}] Found horizontal-mode \\vspace directly after \\includegraphics (missing blank line / \\par)")
    if not is_frozen_table and name not in {"01_introduction.tex", "02_literature_review.tex"}:
        if re.search(r"\\end\{tabular\}[ \t]*\n[ \t]*\}[ \t]*\n[ \t]*\\vspace", text):
            errors.append(f"[{name}] Found horizontal-mode \\vspace directly after \\resizebox tabular (use \\par\\vspace)")

    # 3b. Ensure \label never precedes \caption inside float environments
    for env in ("table", "table*", "figure", "figure*"):
        for fm in re.finditer(rf"\\begin\{{{re.escape(env)}\}}(.*?)\\end\{{{re.escape(env)}\}}", text, flags=re.DOTALL):
            fbody = fm.group(1)
            cap_pos = fbody.find("\\caption")
            lbl_pos = fbody.find("\\label")
            if cap_pos != -1 and lbl_pos != -1 and lbl_pos < cap_pos:
                errors.append(f"[{name}] \\label precedes \\caption inside {env} environment")

    # 4. Brace balance (ignoring \{ and \})
    brace_depth = 0
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            i += 2
            continue
        if text[i] == "{":
            brace_depth += 1
        elif text[i] == "}":
            brace_depth -= 1
            if brace_depth < 0:
                errors.append(f"[{name}] Negative brace depth at offset {i}")
                break
        i += 1
    if brace_depth != 0:
        errors.append(f"[{name}] Unbalanced braces: final depth = {brace_depth}")

    # 5. Environment nesting
    env_stack: List[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            env_stack.append(env)
        else:
            if not env_stack:
                errors.append(f"[{name}] Unexpected \\end{{{env}}} with empty stack")
            elif env_stack[-1] != env:
                errors.append(f"[{name}] Mismatched env: expected \\end{{{env_stack[-1]}}}, got \\end{{{env}}}")
            else:
                env_stack.pop()
    if env_stack:
        errors.append(f"[{name}] Unclosed environments: {env_stack}")

    # 6. Inline math $ balance (ignoring \$) and ban legacy $$
    if re.search(r"(?<!\\)\$\$", text):
        errors.append(f"[{name}] Found legacy `$$` display math; use equation/align instead")
    dollar_positions = [m.start() for m in re.finditer(r"(?<!\\)\$", text)]
    if len(dollar_positions) % 2 != 0:
        errors.append(f"[{name}] Odd number of inline `$` delimiters ({len(dollar_positions)})")

    # 7. Unescaped underscore outside math / raw-argument commands
    masked = text
    for env in ("equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*"):
        masked = re.sub(rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}", " ", masked, flags=re.DOTALL)
    masked = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " ", masked, flags=re.DOTALL)
    for cmd in (
        "label", "ref", "eqref", "cite", "citet", "citep", "citealt", "citealp",
        "input", "inputtable", "inputtablecompact", "includegraphics",
        "bibliography", "bibliographystyle", "url", "href",
    ):
        masked = re.sub(rf"\\{cmd}(?:\[[^\]]*\])*\{{[^}}]*\}}", " ", masked)
    for m in re.finditer(r"(?<!\\)_", masked):
        snippet = masked[max(0, m.start() - 25) : min(len(masked), m.end() + 25)].replace("\n", " ")
        errors.append(f"[{name}] Possible unescaped underscore in text mode: {snippet!r}")

    return errors


def check_elsarticle_hygiene(main_text: str) -> List[str]:
    errors: List[str] = []
    clean = strip_latex_comments(main_text)
    if "\\usepackage{hyperref}" in clean and "\\corref" in clean:
        if "\\pdfstringdefDisableCommands" not in clean:
            errors.append("main.tex uses hyperref + \\corref without \\pdfstringdefDisableCommands guard")
    if re.search(r"\\usepackage\[[^\]]+\]\{geometry\}", clean):
        errors.append("main.tex passes options to \\usepackage[...]{geometry}; use \\usepackage{geometry} + \\geometry{...} to avoid elsarticle option clash")
    if "\\appendix" not in clean:
        errors.append("main.tex lacks \\appendix (referenced by frozen table3_ablation.tex footnote)")

    preamble_tokens = (
        "\\newsavebox{\\deboiltablebox}",
        "\\newcount\\deboil@tabdepth",
        "\\makeatletter",
        "\\makeatother",
    )
    missing_preamble = [tok for tok in preamble_tokens if tok not in clean]
    if missing_preamble:
        errors.append(f"main.tex missing \\inputtablecompact preamble tokens: {missing_preamble}")

    cmd_match = re.search(r"\\newcommand\{\\inputtablecompact\}\[1\]\s*\{", clean)
    if not cmd_match:
        errors.append("main.tex is missing \\newcommand{\\inputtablecompact}[1]{...}")
    else:
        macro_body, _ = _extract_brace_block(clean, cmd_match.end() - 1)
        required_tokens = (
            "\\begingroup",
            "\\endgroup",
            "\\global\\deboil@tabdepth=\\z@",
            "\\let\\deboilorigtabular\\tabular",
            "\\let\\deboilorigendtabular\\endtabular",
            "\\setbox\\deboiltablebox\\hbox\\bgroup",
            "\\color@begingroup",
            "\\color@endgroup",
            "\\ifdim\\wd\\deboiltablebox>\\textwidth",
            "\\resizebox{\\textwidth}{!}{\\usebox{\\deboiltablebox}}",
        )
        missing_toks = [tok for tok in required_tokens if tok not in macro_body]
        if missing_toks:
            errors.append(f"main.tex \\inputtablecompact missing exact box-capture/resize tokens: {missing_toks}")
        for forbidden in ("\\fontsize", "\\tabcolsep"):
            if forbidden in macro_body:
                errors.append(f"main.tex \\inputtablecompact still contains forbidden heuristic override `{forbidden}`")
    return errors


def check_highlights(main_text: str) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    items_plain: List[str] = []
    m = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", strip_latex_comments(main_text), flags=re.DOTALL)
    if not m:
        return [], ["main.tex is missing \\begin{highlights}...\\end{highlights}"]
    body = m.group(1)
    raw_items = [it.strip() for it in re.split(r"\\item\b", body)[1:]]
    if not (3 <= len(raw_items) <= 5):
        errors.append(f"Highlights must have 3-5 items, found {len(raw_items)}")
    for idx, it in enumerate(raw_items, start=1):
        plain = re.sub(r"\\&", "&", it)
        plain = re.sub(r"\$([^$]+)\$", lambda mm: mm.group(1).replace("_", ""), plain)
        plain = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", plain)
        plain = re.sub(r"\s+", " ", plain).strip()
        items_plain.append(plain)
        if len(plain) > 85:
            errors.append(f"Highlight #{idx} exceeds 85 chars ({len(plain)}): {plain!r}")
    return items_plain, errors


def build_ground_truth_4dec_set() -> Set[str]:
    """Dynamically collect every legitimate 4-decimal number from frozen CSVs, JSONs, and Figures 2/3."""
    gt: Set[str] = set()

    def add_float(val: float) -> None:
        gt.add(f"{val:.4f}")
        gt.add(f"{abs(val):.4f}")

    # 1. All frozen CSV files
    for csv_path in sorted(TABLES_DIR.glob("*.csv")):
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for v in row.values():
                    if not v:
                        continue
                    for tok in re.findall(r"-?\d+\.\d+", v):
                        fv = float(tok)
                        add_float(fv)
                        gt.add(tok.lstrip("+-"))

    # 2. CPA Evidence Cards JSON
    cards_path = TABLES_DIR / "fig4_cpa_evidence_cards.json"
    if cards_path.exists():
        def walk(obj) -> None:
            if isinstance(obj, dict):
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)
            elif isinstance(obj, (int, float)):
                add_float(float(obj))
        walk(json.loads(cards_path.read_text(encoding="utf-8")))

    # 3. Verified numbers directly rendered on frozen Figures 2 & 3 (verified visually on PNGs)
    fig_gt = [
        "0.2240", "0.2215", "0.1975", "0.2046",  # Fig 2(b) 5-seed ensemble AP
        "0.0083", "0.3600", "0.3341", "0.0564",  # Fig 2(c) 5-seed ensemble ECE
        "0.0458", "0.0426", "0.0140", "0.0002",  # Fig 3(b) Exact 4-cluster Group Shapley
    ]
    gt.update(fig_gt)

    # 4. Dynamic train visible positive rate prior a = visible_pos / n_obs
    with open(TABLES_DIR / "table1_dataset_protocol.csv", encoding="utf-8") as f:
        t1_rows = {r["partition"]: r for r in csv.DictReader(f)}
    add_float(float(t1_rows["train"]["visible_pos"]) / float(t1_rows["train"]["n_obs"]))

    # 5. Dynamic Table 3 deltas vs Full (seed 42) -- raw AND rounded-table diffs
    with open(TABLES_DIR / "table3_ablation.csv", encoding="utf-8") as f:
        t3_rows = list(csv.DictReader(f))
    t3_full = next(r for r in t3_rows if r["ablation"] == "full")
    for r in t3_rows:
        for col in ("pr_auc", "auroc", "recall_at_5pct", "recall_at_10pct", "precision_at_100", "ndcg_at_100", "f1", "ece"):
            v_r, v_f = float(r[col]), float(t3_full[col])
            add_float(v_r - v_f)
            add_float(round(v_r, 4) - round(v_f, 4))

    # 6. Dynamic Table 4 pairwise differences (DeBoil-EDL vs baselines)
    with open(TABLES_DIR / "table4_panelA_stress.csv", encoding="utf-8") as f:
        t4_rows = list(csv.DictReader(f))
    by_sg: Dict[str, Dict[str, Dict[str, str]]] = {}
    for r in t4_rows:
        by_sg.setdefault(r["subgroup"], {})[r["model"]] = r
    for mdict in by_sg.values():
        if "DeBoil-EDL" in mdict:
            d = mdict["DeBoil-EDL"]
            for bname, b in mdict.items():
                if bname == "DeBoil-EDL":
                    continue
                for col in ("pr_auc_mean", "auroc_mean", "recall_at_5pct_mean", "precision_at_100_mean", "ndcg_at_100_mean"):
                    vd, vb = float(d[col]), float(b[col])
                    add_float(vd - vb)
                    add_float(round(vd, 4) - round(vb, 4))

    return gt


def check_cost_utility_table_exact(sec4_text: str) -> List[str]:
    """Algebraically verify every Mean +/- SD cell in Table tab:cost_utility against table2_main_5seed.csv."""
    errors: List[str] = []
    n = 10421
    n_pos = 851.0
    n_neg = n - n_pos

    def exact_cs(recall_mean: float, recall_std: float, budget_pct: float, ratio: float) -> Tuple[float, float]:
        k = math.ceil(n * budget_pct)
        frac = k / n
        loss_rand = ratio * (1.0 - frac) * n_pos + 1.0 * frac * n_neg
        slope = (ratio + 1.0) * n_pos / loss_rand * 100.0
        return slope * (recall_mean - frac), slope * recall_std

    with open(TABLES_DIR / "table2_main_5seed.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r5_m, r5_s = float(r["recall_at_5pct_mean"]), float(r["recall_at_5pct_std"])
            r10_m, r10_s = float(r["recall_at_10pct_mean"]), float(r["recall_at_10pct_std"])
            for b_pct, rm, rs in ((0.05, r5_m, r5_s), (0.10, r10_m, r10_s)):
                for ratio in (5.0, 10.0, 20.0):
                    cm, cs = exact_cs(rm, rs, b_pct, ratio)
                    expected_cell = f"{cm:.2f} \\pm {cs:.2f}"
                    if expected_cell not in sec4_text:
                        errors.append(
                            f"Table tab:cost_utility missing exact cell `{expected_cell}` "
                            f"for {r['model']} (budget={b_pct:.0%}, ratio={int(ratio)}:1)"
                        )
    return errors


def check_param_audit_exact(main_and_sec3: str) -> List[str]:
    """Verify exact analytical parameter counts of DeBoilEDL (src/models/deboil_edl.py)."""
    errors: List[str] = []

    def lin(i: int, o: int, bias: bool = True) -> int:
        return i * o + (o if bias else 0)

    def ln(d: int) -> int:
        return 2 * d

    def p_plr_cross(in_dim: int, hid: int, num_freqs: int = 8, n_cross: int = 2, n_res: int = 2) -> int:
        plr = in_dim * num_freqs
        plr_out = in_dim * (2 * num_freqs + 1)
        in_proj = lin(plr_out, hid, True) + ln(hid)
        rank = max(32, hid // 4)
        cross = n_cross * (lin(hid, rank, False) + lin(rank, hid, True) + ln(hid))
        res = n_res * (ln(hid) + lin(hid, hid * 2, True) + lin(hid, hid, True))
        return plr + in_proj + cross + res + ln(hid)

    p_adapter = lin(1024, 256, True) + 2 * ln(256)
    p_cross = (
        5 * lin(256, 256, False) + 256 + ln(256)
        + lin(513, 256, True) + lin(256, 512, True) + lin(512, 256, True) + ln(256)
        + lin(256, 128, True) + lin(128, 1, True)
    )
    p_mis_head = lin(263, 128, True) + ln(128) + lin(128, 2, True) + 1
    p_fin_enc = p_plr_cross(28, 192)
    p_fin_head = lin(192, 96, True) + ln(96) + lin(96, 2, True) + 1
    p_gov_enc = p_plr_cross(10, 96)
    p_gov_head = lin(96, 48, True) + ln(48) + lin(48, 2, True) + 1
    p_tab_joint = lin(288, 128, True) + ln(128) + lin(128, 1, True)
    p_scalars = 4
    p_aux = lin(263, 128, True) + lin(128, 6, True)

    tot_infer = p_adapter + p_cross + p_mis_head + p_fin_enc + p_fin_head + p_gov_enc + p_gov_head + p_tab_joint + p_scalars
    tot_train = tot_infer + p_aux

    for val in (p_adapter, p_cross, p_mis_head, p_fin_enc, p_fin_head, p_gov_enc, p_gov_head, p_tab_joint, p_aux, tot_infer, tot_train):
        tex_num = f"{val:,}".replace(",", "{,}")
        plain_num = f"{val:,}"
        if tex_num not in main_and_sec3 and plain_num not in main_and_sec3:
            errors.append(f"Parameter count {plain_num} missing from main.tex / 03_methodology.tex")

    for name, val in (
        ("Shared Siamese Risk Adapter", p_adapter),
        ("Null-Sink Cross-Attention", p_cross),
        ("Misalignment Evidence Head", p_mis_head),
        ("Financial PLR-CrossNet", p_fin_enc),
        ("Financial Evidence Head", p_fin_head),
        ("Governance PLR-CrossNet", p_gov_enc),
        ("Governance Evidence Head", p_gov_head),
        ("Cross-Tabular Joint Residual", p_tab_joint),
    ):
        pct_str = f"${val / tot_infer * 100.0:.2f}$"
        if pct_str not in main_and_sec3:
            errors.append(f"Appendix Table tab:param_audit missing exact Infer Share `{pct_str}` for {name}")
    return errors


def check_key_metrics_exact(all_prose: str, sec4_text: str, sec5_text: str) -> List[str]:
    """Verify mandatory key numbers & consistency checks across Tables 1-5 & Case A."""
    errors: List[str] = []

    gt = build_ground_truth_4dec_set()
    found_4dec = sorted(set(re.findall(r"\b\d+\.\d{4}\b", all_prose)))
    unknown_4dec = [num for num in found_4dec if num not in gt]
    if unknown_4dec:
        errors.append(f"4-decimal numbers in prose NOT found in frozen CSV/JSON/Figure ground truth: {unknown_4dec}")

    # Regression guards for fixed typos / indexing / prose consistency bugs
    if "Mean Boilers" in sec5_text:
        errors.append("05_discussion_implications.tex still contains typo `Mean Boilers`")
    if re.search(r"\bKAM[~ ]0\b", sec5_text):
        errors.append("05_discussion_implications.tex contains 0-indexed `KAM 0` inconsistent with 1-indexed Figure 4")
    if re.search(r"Cases?[~ ]\\#1\b", sec5_text):
        errors.append("05_discussion_implications.tex uses `Case(s) #1` instead of consistent `Case~A` naming")
    if "F1 ($0.2608$)" not in sec4_text:
        errors.append("04_experiments.tex Section 4.3 `w/o CRID Aux Head` missing `F1 ($0.2608$)` in 7-metric list")

    mandatory_strings = [
        # Table 1
        "35{,}313", "4{,}694", "13.29", "3{,}559", "16{,}424", "1{,}942", "11.82",
        "4{,}909", "370", "7.54", "10{,}421", "851", "8.17", "31{,}754", "3{,}163", "9.96",
        "1{,}093{,}778", "67{,}869", "3{,}544", "3{,}405", "812",
        # Table 2 (DeBoil-EDL & XGBoost)
        "0.2194", "0.0072", "0.7213", "0.1833", "0.2870", "0.4960", "0.0089",
        "0.5301", "0.0125", "0.0092", "0.0012", "20.30", "0.3600", "0.4996",
        # Table 2 significance
        "0.0265", "0.0010", "0.0194", "0.0130", "0.0213", "0.0009", "0.7016",
        # Table 3 ablations
        "0.2226", "0.7259", "0.5268", "0.2200", "0.4736", "0.2242", "0.5451", "0.1196",
        # Table 4 subgroups
        "10{,}228", "760", "7.43", "0.1478", "0.2489", "0.2147",
        "7{,}607", "406", "5.34", "0.1493", "0.1401", "0.3000", "0.2560", "0.3725", "0.3177",
        "0.2715", "0.1776", "0.5209", "0.3991",
        # Table 5 triage
        "4.09", "3.63", "19.32", "11.23", "507.4", "0.2547", "0.2308", "0.2128",
        # Group Shapley & Heatmap
        "0.0458", "0.0426", "0.0140", "0.0002", "14.3", "13.0", "2.4",
        # Case A 002291 + Cases 000820 & 300081
        "002291", "0.3875", "0.4531", "0.2350", "0.6506", "0.9543",
        "0.9619", "0.9565", "0.9354", "0.7335",
        "000820", "0.3781", "0.4557", "0.4050", "0.5820",
        "300081", "0.3490", "0.4528", "0.1921", "0.9559",
    ]
    missing = [s for s in mandatory_strings if s not in all_prose]
    if missing:
        errors.append(f"Expected ground-truth strings missing from manuscript prose: {missing}")

    errors.extend(check_cost_utility_table_exact(sec4_text))
    return errors


def build_and_verify_overleaf_zip(
    table_files: Set[str],
    fig_files: Set[str],
) -> List[str]:
    errors: List[str] = []

    files_to_pack: List[Tuple[Path, str]] = [
        (PAPER_DIR / "main.tex", "main.tex"),
        (PAPER_DIR / "references.bib", "references.bib"),
    ]
    for sec in sorted(SECTIONS_DIR.glob("*.tex")):
        files_to_pack.append((sec, f"sections/{sec.name}"))
    for tf in sorted(table_files):
        src = TABLES_DIR / tf
        if not src.exists():
            errors.append(f"Referenced table file not found: {src}")
        else:
            files_to_pack.append((src, f"results/tables/{tf}"))
    for ff in sorted(fig_files):
        src = FIGURES_DIR / ff
        if not src.exists():
            errors.append(f"Referenced figure file not found: {src}")
        else:
            files_to_pack.append((src, f"results/figures/{ff}"))

    if errors:
        return errors

    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in files_to_pack:
            zf.write(src, arcname=arcname)

    with zipfile.ZipFile(ZIP_OUT, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            errors.append(f"Corrupted file inside zip: {bad}")
        members = set(zf.namelist())
        expected_members = {arc for _, arc in files_to_pack}
        if members != expected_members:
            errors.append(f"Zip member mismatch: extra={members - expected_members}, missing={expected_members - members}")

        main_txt = strip_latex_comments(zf.read("main.tex").decode("utf-8"))
        doc_body = main_txt.split(r"\begin{document}", 1)[-1]
        for m in re.finditer(r"\\input\{([^}]+)\}", doc_body):
            target = m.group(1)
            if not target.endswith(".tex"):
                target += ".tex"
            if target not in members:
                errors.append(f"Zip missing \\input target: {target}")
        if "references.bib" not in members:
            errors.append("Zip missing references.bib")
        for tf in table_files:
            if f"results/tables/{tf}" not in members:
                errors.append(f"Zip missing table: results/tables/{tf}")
        for ff in fig_files:
            if f"results/figures/{ff}" not in members:
                errors.append(f"Zip missing figure: results/figures/{ff}")

        # Verify every zipped section resolves its \inputtable* and \includegraphics targets inside the zip
        for member in sorted(m for m in members if m.startswith("sections/") and m.endswith(".tex")):
            sec_txt = strip_latex_comments(zf.read(member).decode("utf-8"))
            for tm in re.finditer(r"\\inputtable(?:compact)?\{([^}]+)\}", sec_txt):
                t_ref = tm.group(1).strip()
                if not t_ref.endswith(".tex"):
                    t_ref += ".tex"
                if f"results/tables/{t_ref}" not in members:
                    errors.append(f"Zipped {member} references missing table: results/tables/{t_ref}")
            for fm in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", sec_txt):
                f_ref = fm.group(1).strip()
                if f"results/figures/{f_ref}" not in members:
                    errors.append(f"Zipped {member} references missing figure: results/figures/{f_ref}")

    return errors


def main() -> int:
    all_errors: List[str] = []

    print("=== 1. Validating paper/references.bib ===")
    bib_entries, bib_errs = parse_bib(PAPER_DIR / "references.bib")
    all_errors.extend(bib_errs)
    print(f"  Parsed {len(bib_entries)} verified BibTeX entries (errors: {len(bib_errs)})")

    tex_files: List[Path] = [PAPER_DIR / "main.tex"] + sorted(SECTIONS_DIR.glob("*.tex"))

    print("=== 2. Checking LaTeX syntax, elsarticle hygiene, braces, math & highlights ===")
    main_text = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    all_errors.extend(check_elsarticle_hygiene(main_text))
    highlights, hl_errs = check_highlights(main_text)
    all_errors.extend(hl_errs)
    for idx, h in enumerate(highlights, start=1):
        print(f"  Highlight {idx} ({len(h):2d}/85 chars): {h}")

    cited_keys: Set[str] = set()
    labels_all: Dict[str, List[str]] = {}
    refs_all: List[Tuple[str, str]] = []
    table_files: Set[str] = set()
    fig_files: Set[str] = set()

    for tf in tex_files:
        raw = tf.read_text(encoding="utf-8")
        syn_errs = check_tex_syntax(tf.name, raw, is_frozen_table=False)
        all_errors.extend(syn_errs)
        clean = strip_latex_comments(raw)

        if tf.name in {"01_introduction.tex", "02_literature_review.tex"}:
            lit_sec = re.findall(r"Section~[3-6]\b", clean)
            if lit_sec:
                all_errors.append(f"[{tf.name}] Still contains literal section refs: {lit_sec}")

        for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", clean):
            for k in m.group(1).split(","):
                k_s = k.strip()
                if k_s:
                    cited_keys.add(k_s)

        for m in re.finditer(r"\\label\{([^}]+)\}", clean):
            labels_all.setdefault(m.group(1).strip(), []).append(tf.name)
        for m in re.finditer(r"\\(?:eq)?ref\{([^}]+)\}", clean):
            refs_all.append((tf.name, m.group(1).strip()))

        for m in re.finditer(r"\\inputtable(?:compact)?\{([^}]+)\}", clean):
            tname = m.group(1).strip()
            if not tname.endswith(".tex"):
                tname += ".tex"
            # Skip macro parameter placeholder `#1` inside \newcommand definition
            if "#" in tname:
                continue
            table_files.add(tname)
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
            fig_files.add(m.group(1).strip())

    for tname in sorted(table_files):
        tpath = TABLES_DIR / tname
        if tpath.exists():
            traw = tpath.read_text(encoding="utf-8")
            all_errors.extend(check_tex_syntax(f"results/tables/{tname}", traw, is_frozen_table=True))
            tclean = strip_latex_comments(traw)
            for m in re.finditer(r"\\label\{([^}]+)\}", tclean):
                labels_all.setdefault(m.group(1).strip(), []).append(f"results/tables/{tname}")
        else:
            all_errors.append(f"Missing \\inputtable file: {tpath}")

    print("=== 3. Checking 100% \\cite & \\ref/\\label closure ===")
    missing_cites = sorted(cited_keys - set(bib_entries.keys()))
    if missing_cites:
        all_errors.append(f"Undefined citations not in references.bib: {missing_cites}")
    unused_bib = sorted(set(bib_entries.keys()) - cited_keys)
    print(f"  Cited keys: {len(cited_keys)} | Missing: {len(missing_cites)} | Unused in bib: {len(unused_bib)}")
    if unused_bib:
        all_errors.append(f"Unused BibTeX entries in references.bib: {unused_bib}")

    dup_labels = {k: v for k, v in labels_all.items() if len(v) > 1}
    if dup_labels:
        all_errors.append(f"Duplicate \\label definitions: {dup_labels}")

    undefined_refs = [(fn, r) for fn, r in refs_all if r not in labels_all]
    if undefined_refs:
        all_errors.append(f"Undefined \\ref/\\eqref targets: {undefined_refs}")
    print(f"  Labels: {len(labels_all)} | References: {len(refs_all)} | Undefined: {len(undefined_refs)} | Duplicates: {len(dup_labels)}")

    print("=== 4. Auditing numeric fidelity (Sections 3-6, Cost Utility, Param Audit) ===")
    sec3_clean = strip_latex_comments((SECTIONS_DIR / "03_methodology.tex").read_text(encoding="utf-8"))
    sec4_clean = strip_latex_comments((SECTIONS_DIR / "04_experiments.tex").read_text(encoding="utf-8"))
    sec5_clean = strip_latex_comments((SECTIONS_DIR / "05_discussion_implications.tex").read_text(encoding="utf-8"))
    sec6_clean = strip_latex_comments((SECTIONS_DIR / "06_conclusion.tex").read_text(encoding="utf-8"))
    main_clean = strip_latex_comments(main_text)

    num_errs = check_key_metrics_exact(
        "\n".join([main_clean, sec3_clean, sec4_clean, sec5_clean, sec6_clean]),
        sec4_text=sec4_clean,
        sec5_text=sec5_clean,
    )
    param_errs = check_param_audit_exact(main_clean + "\n" + sec3_clean)
    all_errors.extend(num_errs)
    all_errors.extend(param_errs)
    print(f"  Numeric ground-truth audit errors: {len(num_errs)} | Parameter audit errors: {len(param_errs)}")

    print("=== 5. Building & verifying paper/E1_DeBoil_EDL_overleaf.zip ===")
    print(f"  Tables bundled ({len(table_files)}): {sorted(table_files)}")
    print(f"  Figures bundled ({len(fig_files)}): {sorted(fig_files)}")
    zip_errs = build_and_verify_overleaf_zip(table_files, fig_files)
    all_errors.extend(zip_errs)
    if ZIP_OUT.exists():
        print(f"  Bundle created: {ZIP_OUT} ({ZIP_OUT.stat().st_size / 1024:.1f} KB)")

    print("\n=== SUMMARY ===")
    if all_errors:
        print(f"FAILED with {len(all_errors)} error(s):")
        for e in all_errors:
            print(f"  [ERROR] {e}")
        return 1
    print("ALL CHECKS PASSED WITH ZERO ERRORS!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
