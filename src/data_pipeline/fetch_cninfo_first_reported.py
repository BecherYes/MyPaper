"""Targeted CNINFO As-First-Reported Financial Statement Restorer (Plan A).

Why this exists:
CSMAR's institutional `FS_Combas` / `FS_Comins` / `FS_Comscfd` overwrite restated firm-years
in-place (`IfCorrect = 1` replaces `IfCorrect = 0`). Simply dropping post-cutoff `IfCorrect = 1`
rows removes >80% of substantive restatement positives (`Y = 1`) and ~2/3 of material internal
control weaknesses — causing catastrophic survivorship/selection bias.

Instead, this script targets ONLY the overwritten non-ST, non-financial `(Stkcd, Year)` rows
(`~3,787` firm-years across 2016-2024), fetches the **original un-restated statutory annual
report PDF** (`<= (Year+1)-04-30`, including filings later marked `已取消` because those are
literally the Point-in-Time first-reported filings!), extracts ONLY the 3 consolidated financial
statement tables (`合并资产负债表`, `合并利润表`, `合并现金流量表`) in memory using PyMuPDF
word coordinates, verifies the accounting identity `|TotalAssets - (TotalLiabilities + TotalEquity)|
/ TotalAssets <= 0.005` AND unit-scale sanity vs CSMAR, and outputs auditable CSV patch files
plus a provenance manifest (`first_reported_manifest.jsonl`) with every exact PDF URL and filing date.

Safety rules:
- Streams PDFs strictly in memory (zero bulk PDF disk bloat).
- Respects HTTP 403/429 by stopping immediately (never bypasses CAPTCHAs or anti-bot gates).
- Atomic checkpointing via JSONL so interrupted runs resume cleanly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import fitz  # PyMuPDF
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_pipeline.constants import feature_freeze_date
from src.data_pipeline.io_utils import max_iso_date_str, normalize_stkcd

CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_TOPSEARCH_URL = "http://www.cninfo.com.cn/new/information/topSearch/query"
CNINFO_PDF_BASE = "http://static.cninfo.com.cn/"
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "http://www.cninfo.com.cn/",
    "Accept": "application/json, text/plain, */*",
}

BS_NUMERIC_COLS = [
    "Cash", "TradFinAssets", "NotesRec", "AccountsRec", "Prepayments", "OtherRec",
    "Inventory", "CurrentAssets", "LTEquityInv", "PPE", "CIP", "Intangibles", "Goodwill",
    "TotalAssets", "ShortTermDebt", "NotesPayable", "AccountsPayable", "CurrPortionLTD",
    "CurrentLiabilities", "LongTermLoan", "BondsPayable", "TotalLiabilities", "TotalEquity",
]
IS_NUMERIC_COLS = [
    "TotalOpRev", "Revenue", "COGS", "SellingExp", "AdminExp", "RnDExp",
    "FinExp", "OperatingProfit", "TotalProfit", "NetIncome",
]
CF_NUMERIC_COLS = [
    "CashFromSales", "OCF", "CapEx", "ICF", "CashFromEquityIssue", "CashFromBorrowing", "FCF",
]

BS_LABEL_MAP: Dict[str, str] = {
    "货币资金": "Cash",
    "交易性金融资产": "TradFinAssets",
    "以公允价值计量且其变动计入当期损益的金融资产": "TradFinAssets",
    "应收票据": "NotesRec",
    "应收账款": "AccountsRec",
    "预付款项": "Prepayments",
    "其他应收款": "OtherRec",
    "存货": "Inventory",
    "流动资产合计": "CurrentAssets",
    "长期股权投资": "LTEquityInv",
    "固定资产": "PPE",
    "在建工程": "CIP",
    "无形资产": "Intangibles",
    "商誉": "Goodwill",
    "资产总计": "TotalAssets",
    "资产合计": "TotalAssets",
    "短期借款": "ShortTermDebt",
    "应付票据": "NotesPayable",
    "应付账款": "AccountsPayable",
    "一年内到期的非流动负债": "CurrPortionLTD",
    "流动负债合计": "CurrentLiabilities",
    "长期借款": "LongTermLoan",
    "应付债券": "BondsPayable",
    "负债合计": "TotalLiabilities",
    "所有者权益合计": "TotalEquity",
    "股东权益合计": "TotalEquity",
    "所有者权益或股东权益合计": "TotalEquity",
}

# Fallback for 2018-2019 MOF merged lines (`应收票据及应收账款`, `应付票据及应付账款`)
BS_MERGED_FALLBACK: Dict[str, str] = {
    "应收票据及应收账款": "AccountsRec",
    "应付票据及应付账款": "AccountsPayable",
}

IS_LABEL_MAP: Dict[str, str] = {
    "营业总收入": "TotalOpRev",
    "营业收入": "Revenue",
    "营业成本": "COGS",
    "销售费用": "SellingExp",
    "管理费用": "AdminExp",
    "研发费用": "RnDExp",
    "财务费用": "FinExp",
    "营业利润": "OperatingProfit",
    "利润总额": "TotalProfit",
    "净利润": "NetIncome",
}

CF_LABEL_MAP: Dict[str, str] = {
    "销售商品提供劳务收到的现金": "CashFromSales",
    "经营活动产生的现金流量净额": "OCF",
    "购建固定资产无形资产和其他长期资产支付的现金": "CapEx",
    "购建固定资产无形资产和其他长期资产所支付的现金": "CapEx",
    "投资活动产生的现金流量净额": "ICF",
    "吸收投资收到的现金": "CashFromEquityIssue",
    "取得借款收到的现金": "CashFromBorrowing",
    "筹资活动产生的现金流量净额": "FCF",
}

SKIP_TITLE_KW = ("摘要", "英文", "English", "业绩快报", "半年度", "季度", "更正公告", "补充公告", "修订", "更新后", "更正后", "审计报告")
NUM_RE = re.compile(r"^[（\(]?[-−–—]?\d{1,3}(?:,\d{3})*(?:\.\d+)?[）\)]?$|^[（\(]?[-−–—]?\d+(?:\.\d+)?[）\)]?$")
LEAD_PREFIX_RE = re.compile(
    r"^(?:[一二三四五六七八九十]+[、.．]|（[一二三四五六七八九十\d]+）|\([一二三四五六七八九十\d]+\)|\d+[、.．]|其中[:：]?|加[:：]?|减[:：]?|附注[:：]?|\s)+"
)


def _norm_label(text: str) -> str:
    """Normalize Chinese financial statement line-item label for exact matching."""
    s = text.replace("\u3000", "").replace(" ", "").replace("\t", "")
    # Strip leading numbering / connectors repeatedly (e.g. `一、其中：`)
    prev = None
    while prev != s:
        prev = s
        s = LEAD_PREFIX_RE.sub("", s)
    # Strip trailing punctuation/parenthetical commentary notes (including line-wrapped unclosed parens!)
    s = re.sub(r"[（\(][^）\)]*(?:填列|亏损|损失|减少|净流出)[^）\)]*[）\)]", "", s)
    s = re.sub(r"[（\(](?:净?亏损|损失|减少|净流出|以[“\"]?[－\-]|总额以|号填)[^）\)]*$", "", s)
    s = s.replace("、", "").replace("，", "").replace(",", "").replace("：", "").replace(":", "")
    # Strip trailing parenthetical `(七).1` / `（五）12` and bare Chinese-numeral note refs (`七61`, `十七4`)
    s = re.sub(r"[（\(][一二三四五六七八九十\d]+[）\)][\.、]?\d*$", "", s)
    s = re.sub(r"(?:^|(?<=[\u4e00-\u9fff]))[一二三四五六七八九十]+\d*(?:\.\d+)*$", "", s)
    s = re.sub(r"[（\(](?:股东权益|所有者权益)[）\)]", "或股东权益", s)
    s = s.replace("“", "").replace("”", "").replace("（", "(").replace("）", ")")
    s = re.sub(r"\([^)]*附注[^)]*\)", "", s)
    s = s.replace("()", "")
    # Canonicalize `(或股东权益)` forms
    s = s.replace("所有者权益(或股东权益)合计", "所有者权益合计")
    s = s.replace("负债和所有者权益(或股东权益)总计", "负债和所有者权益总计")
    s = s.replace("净利润(净亏损)", "净利润")
    s = s.replace("营业利润(亏损)", "营业利润")
    s = s.replace("利润总额(亏损总额)", "利润总额")
    return s.strip()


def _parse_amount(token: str) -> Optional[float]:
    t = token.strip().replace(" ", "").replace("，", ",")
    if t in {"-", "—", "–", "--", "－", "/"}:
        return 0.0
    if not NUM_RE.fullmatch(t):
        return None
    neg = False
    if (t.startswith("(") and t.endswith(")")) or (t.startswith("（") and t.endswith("）")):
        neg = True
        t = t[1:-1]
    t = t.replace(",", "").replace("−", "-").replace("–", "-").replace("—", "-").replace("－", "-")
    try:
        val = float(t)
        return -abs(val) if neg else val
    except ValueError:
        return None


def _detect_unit_mult(page_text: str, default: float = 1.0) -> float:
    m = re.search(r"单位\s*[:：]?\s*(?:人民币)?\s*(亿元|万元|千元|百万元|元)", page_text[:600])
    if not m:
        return default
    u = m.group(1)
    return {"元": 1.0, "千元": 1000.0, "万元": 10000.0, "百万元": 1e6, "亿元": 1e8}.get(u, default)


def _group_page_rows(page: fitz.Page, y_tol: float = 4.0) -> List[Tuple[float, List[Tuple[float, str]]]]:
    """Group PyMuPDF words into horizontal visual rows sorted left-to-right."""
    words = page.get_text("words")
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: ((w[1] + w[3]) * 0.5, w[0]))
    rows: List[Tuple[float, List[Tuple[float, str]]]] = []
    cur_y: Optional[float] = None
    cur_items: List[Tuple[float, str]] = []
    for x0, y0, x1, y1, txt, *_ in words_sorted:
        ym = (y0 + y1) * 0.5
        if cur_y is None or abs(ym - cur_y) <= y_tol:
            cur_items.append((x0, txt))
            cur_y = ym if cur_y is None else (cur_y * 0.7 + ym * 0.3)
        else:
            rows.append((cur_y, sorted(cur_items, key=lambda p: p[0])))
            cur_y = ym
            cur_items = [(x0, txt)]
    if cur_items and cur_y is not None:
        rows.append((cur_y, sorted(cur_items, key=lambda p: p[0])))
    return rows


def _find_stmt_heading_row(rows: List[Tuple[float, List[Tuple[float, str]]]], target: str) -> Optional[int]:
    """Return row index of standalone consolidated statement heading (rejects TOC & prose mentions)."""
    pat = (
        re.compile(r"^(?:[一二三四五六七八九十\d]+[、.．])?合并资产负债表(?:[（\(](?:资产|续|一)[）\)])?$") if target == "BS"
        else re.compile(r"^(?:[一二三四五六七八九十\d]+[、.．])?合并利润表(?:[（\(](?:续|一)[）\)])?$") if target == "IS"
        else re.compile(r"^(?:[一二三四五六七八九十\d]+[、.．])?合并现金流量表(?:[（\(](?:续|一)[）\)])?$")
    )
    for i, (_, items) in enumerate(rows):
        line = re.sub(r"[ \t\u3000]+", "", "".join(t for _, t in items))
        if "母公司" in line or "...." in line or "……" in line:
            continue
        if pat.match(line):
            return i
    return None


def _is_stmt_stop_row(line_compact: str, target: str) -> bool:
    if target == "BS":
        return bool(re.match(r"^(?:[一二三四五六七八九十\d]+[、.．])?(?:母公司资产负债表|合并利润表)$", line_compact))
    if target == "IS":
        return bool(re.match(r"^(?:[一二三四五六七八九十\d]+[、.．])?(?:母公司利润表|合并现金流量表)$", line_compact))
    if target == "CF":
        return bool(re.match(r"^(?:[一二三四五六七八九十\d]+[、.．])?(?:母公司现金流量表|合并所有者权益变动表|合并股东权益变动表)$", line_compact))
    return False


def _parse_table_pages(
    doc: fitz.Document,
    start_idx: int,
    start_row_idx: int,
    max_pages: int,
    target: str,
    label_map: Dict[str, str],
    merged_fallback: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, float], float]:
    """Parse multi-page consolidated financial statement using x-coordinate column alignment."""
    extracted: Dict[str, float] = {}
    fallback_vals: Dict[str, float] = {}
    unit_mult = _detect_unit_mult(doc[start_idx].get_text("text"), default=1.0)

    # First pass across statement pages: slice strictly AFTER heading row and BEFORE next statement heading
    all_rows: List[Tuple[str, List[Tuple[float, str]]]] = []
    for p_off in range(max_pages):
        pi = start_idx + p_off
        if pi >= len(doc):
            break
        page_rows = _group_page_rows(doc[pi])
        if p_off == 0:
            unit_mult = _detect_unit_mult(doc[pi].get_text("text"), default=unit_mult)
            page_rows = page_rows[start_row_idx + 1 :]
            # Also update unit_mult if heading appears mid-page right above `单位：元`
            head_txt = "\n".join("".join(t for _, t in items) for _, items in page_rows[:6])
            unit_mult = _detect_unit_mult(head_txt, default=unit_mult)
        hit_stop = False
        for _, items in page_rows:
            row_txt = "".join(t for _, t in items)
            compact_row = re.sub(r"[ \t\u3000]+", "", row_txt)
            if _is_stmt_stop_row(compact_row, target):
                hit_stop = True
                break
            all_rows.append((row_txt, items))
        if hit_stop:
            break

    # Determine x-position threshold for the "current period" (leftmost numeric amount column).
    big_num_xs: List[float] = []
    page_w = float(doc[start_idx].rect.width) if len(doc) > start_idx else 595.0
    for _, items in all_rows:
        row_amt_xs = [
            x for x, t in items
            if x > page_w * 0.32 and ("," in t or "." in t) and _parse_amount(t) is not None
        ]
        if len(row_amt_xs) >= 2:
            big_num_xs.append(row_amt_xs[0])
    # Leftmost cluster median identifies "本期 / 期末余额"
    curr_x_anchor = sorted(big_num_xs)[len(big_num_xs) // 2] if big_num_xs else page_w * 0.58
    # Also compute prior-column gap so we never mistake a prior-period-only single number for current period
    x_tol = page_w * 0.16

    for r_idx, (_, items) in enumerate(all_rows):
        label_parts: List[str] = []
        num_tokens: List[Tuple[float, str, float]] = []
        for x, tok in items:
            # Recognize numeric tokens strictly in the numeric column zone (or trailing end of line)
            if x >= page_w * 0.28:
                val = _parse_amount(tok)
                if val is not None:
                    if ("," not in tok and "." not in tok and abs(val) < 120 and x < curr_x_anchor - page_w * 0.05):
                        continue
                    num_tokens.append((x, tok, val))
                    continue
            if x < curr_x_anchor - page_w * 0.04:
                label_parts.append(tok)

        if not label_parts:
            continue
        raw_lbl_str = "".join(label_parts)
        lbl_norm = _norm_label(raw_lbl_str)
        # Join wrapped 2-line Chinese row labels (even when vertically centered pure-number row sits in between!)
        lbl_joined_norm = ""
        if lbl_norm not in label_map:
            acc_lbl = raw_lbl_str
            for off_l in (1, 2):
                if r_idx + off_l >= len(all_rows):
                    break
                nxt_lbl_only = "".join(
                    t for x, t in all_rows[r_idx + off_l][1]
                    if x < curr_x_anchor - page_w * 0.04 and _parse_amount(t) is None
                )
                if not nxt_lbl_only:
                    continue  # Pure numeric mid-row — keep peeking at off_l=2!
                if len(nxt_lbl_only) > 22:
                    break
                acc_lbl += nxt_lbl_only
                cand = _norm_label(acc_lbl)
                if cand in label_map:
                    lbl_joined_norm = cand
                    break
        if lbl_joined_norm:
            lbl_norm = lbl_joined_norm

        canon = label_map.get(lbl_norm)
        # Guard against matching `所有者权益：` header with no numbers:
        if canon is None and lbl_norm in ("所有者权益(或股东权益)", "所有者权益", "股东权益"):
            continue
        is_fallback = False
        if canon is None and merged_fallback and lbl_norm in merged_fallback:
            canon = merged_fallback[lbl_norm]
            is_fallback = True
        if canon is None:
            continue
        if canon in extracted and not is_fallback:
            continue

        # Handle wrapped-line table cells where numeric amounts are vertically centered at
        # y ≈ (y_line1 + y_line2) / 2, sitting on row `r_idx + 1` (pure numbers) or right with `列）` / `合计` / `量净额`!
        if not num_tokens:
            for look_off in (1, 2):
                if r_idx + look_off >= len(all_rows):
                    break
                nxt_items = all_rows[r_idx + look_off][1]
                nxt_non_num = "".join(t for _, t in nxt_items if _parse_amount(t) is None).strip()
                nxt_nums = [
                    (x, tok, _parse_amount(tok))
                    for x, tok in nxt_items
                    if x >= page_w * 0.28 and _parse_amount(tok) is not None
                ]
                nxt_nums_clean = [
                    (x, tok, v) for x, tok, v in nxt_nums
                    if v is not None and not ("," not in tok and "." not in tok and abs(v) < 120 and x < curr_x_anchor - page_w * 0.05)
                ]
                # Pure-numeric mid-row (vertically centered cell value)
                if nxt_non_num == "" and nxt_nums_clean:
                    num_tokens = nxt_nums_clean
                    break
                # Continuation text fragment carrying the numbers (e.g. `列）`, `合计`, `量净额`, `益）合计`, `付的现金`)
                if nxt_non_num and len(nxt_non_num) <= 22 and (
                    lbl_joined_norm
                    or any(c in nxt_non_num for c in ("）", ")", "列", "填", "号", "额", "－", "损", "合计", "总计", "净额", "现金"))
                ):
                    if nxt_nums_clean:
                        num_tokens = nxt_nums_clean
                        break
                    continue
                break
        if not num_tokens:
            continue

        best_tok = min(num_tokens, key=lambda nt: abs(nt[0] - curr_x_anchor))
        if abs(best_tok[0] - curr_x_anchor) > x_tol:
            if len(num_tokens) >= 2:
                best_tok = num_tokens[0]
            else:
                continue
        val_scaled = best_tok[2] * unit_mult
        if is_fallback:
            fallback_vals.setdefault(canon, val_scaled)
        else:
            extracted[canon] = val_scaled

    for k, v in fallback_vals.items():
        if k not in extracted:
            extracted[k] = v
    return extracted, unit_mult


def parse_annual_report_pdf_bytes(pdf_bytes: bytes) -> Dict[str, object]:
    """Locate & extract consolidated BS, IS, CF from an original annual report PDF in memory."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        bs_pos: Optional[Tuple[int, int]] = None
        is_pos: Optional[Tuple[int, int]] = None
        cf_pos: Optional[Tuple[int, int]] = None
        n_pages = len(doc)
        # Skip TOC (first 3 pages), then locate standalone headings in statutory order BS -> IS -> CF
        for pi in range(3, min(n_pages, 300)):
            ptxt = doc[pi].get_text("text")
            has_bs_kw = "合并资产负债表" in ptxt
            has_is_kw = "合并利润表" in ptxt
            has_cf_kw = "合并现金流量表" in ptxt
            if not (has_bs_kw or has_is_kw or has_cf_kw):
                continue
            rows = _group_page_rows(doc[pi])
            if bs_pos is None and has_bs_kw:
                ri = _find_stmt_heading_row(rows, "BS")
                if ri is not None:
                    # Confirm it's actually the financial statement (not TOC/appendix)
                    if "货币资金" in ptxt or "流动资产" in ptxt or (pi + 1 < n_pages and "货币资金" in doc[pi + 1].get_text("text")):
                        bs_pos = (pi, ri)
            if bs_pos is not None and is_pos is None and has_is_kw:
                ri = _find_stmt_heading_row(rows, "IS")
                if ri is not None and (pi > bs_pos[0] or ri > bs_pos[1]):
                    is_pos = (pi, ri)
            if is_pos is not None and cf_pos is None and has_cf_kw:
                ri = _find_stmt_heading_row(rows, "CF")
                if ri is not None and (pi > is_pos[0] or ri > is_pos[1]):
                    cf_pos = (pi, ri)
                    break

        bs, bs_unit = (_parse_table_pages(doc, bs_pos[0], bs_pos[1], 5, "BS", BS_LABEL_MAP, BS_MERGED_FALLBACK) if bs_pos is not None else ({}, 1.0))
        inc, is_unit = (_parse_table_pages(doc, is_pos[0], is_pos[1], 4, "IS", IS_LABEL_MAP) if is_pos is not None else ({}, 1.0))
        cf, cf_unit = (_parse_table_pages(doc, cf_pos[0], cf_pos[1], 4, "CF", CF_LABEL_MAP) if cf_pos is not None else ({}, 1.0))
        return {
            "n_pages": n_pages,
            "idx_bs": bs_pos[0] if bs_pos else None,
            "idx_is": is_pos[0] if is_pos else None,
            "idx_cf": cf_pos[0] if cf_pos else None,
            "bs_unit": bs_unit, "is_unit": is_unit, "cf_unit": cf_unit,
            "bs": bs, "is": inc, "cf": cf,
        }
    finally:
        doc.close()


def _http_json(url: str, data: Optional[bytes] = None, timeout: int = 20) -> object:
    req = urllib.request.Request(url, data=data, headers=DEFAULT_HEADERS, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status in (403, 429):
            raise RuntimeError(f"HTTP_{resp.status}")
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


class _OrgIdCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}

    def get(self, stkcd: str) -> str:
        with self._lock:
            if stkcd in self._cache:
                return self._cache[stkcd]
        url = f"{CNINFO_TOPSEARCH_URL}?keyWord={urllib.parse.quote(stkcd)}&maxNum=5"
        try:
            hits = _http_json(url, data=b"", timeout=15)
            org_id = ""
            if isinstance(hits, list):
                org_id = next((str(h.get("orgId", "")) for h in hits if str(h.get("code", "")) == stkcd), "")
        except Exception:
            org_id = ""
        with self._lock:
            self._cache[stkcd] = org_id
        return org_id


def find_original_annual_report_pdf(stkcd: str, fy: int, org_cache: _OrgIdCache) -> Optional[Dict[str, str]]:
    """Find the EARLIEST full statutory annual report PDF filed <= (fy+1)-04-30 (even if later marked 已取消)."""
    cutoff = feature_freeze_date(fy)
    org_id = org_cache.get(stkcd)
    stock = f"{stkcd},{org_id}" if org_id else stkcd
    se_date = f"{fy + 1}-01-01~{fy + 1}-05-15"
    payload = urllib.parse.urlencode({
        "pageNum": 1, "pageSize": 30, "column": "szse", "tabName": "fulltext",
        "plate": "", "stock": stock, "searchkey": f"{fy}年年度报告",
        "secid": "", "category": "category_ndbg_szsh", "trade": "",
        "seDate": se_date, "sortName": "", "sortType": "", "isHLtitle": "false",
    }).encode("utf-8")
    res = _http_json(CNINFO_QUERY_URL, data=payload, timeout=20)
    if not isinstance(res, dict):
        return None
    anns = res.get("announcements") or []
    yr_pat = re.compile(rf"{fy}\s*年(?:度)?(?:年度报告|年报)")
    cands: List[Tuple[str, int, str, str]] = []
    for a in anns:
        title = re.sub(r"<[^>]+>", "", str(a.get("announcementTitle", ""))).strip()
        adj = str(a.get("adjunctUrl", "")).strip()
        if not adj.lower().endswith(".pdf"):
            continue
        if not yr_pat.search(title):
            continue
        if any(k in title for k in SKIP_TITLE_KW):
            continue
        ts_ms = int(a.get("announcementTime") or 0)
        dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0).strftime("%Y-%m-%d") if ts_ms else ""
        if not dt or dt > cutoff:
            continue
        # Prefer `已取消` earlier original over later replacement if same day; sort by earliest date first
        is_orig_cancelled = 0 if "已取消" in title else 1
        cands.append((dt, is_orig_cancelled, title, CNINFO_PDF_BASE + adj))
    if not cands:
        return None
    cands.sort()
    dt, _, title, url = cands[0]
    return {"stkcd": stkcd, "year": str(fy), "announce_date": dt, "title": title, "pdf_url": url}


def compute_overwritten_targets(raw_dir: Path, min_year: int = 2016, max_year: int = 2024) -> Tuple[List[Tuple[str, int]], Dict[Tuple[str, int], Dict[str, float]]]:
    """Identify exact non-ST, non-J (Stkcd, Year) rows overwritten in CSMAR with post-cutoff IfCorrect=1."""
    prof = pd.read_csv(
        raw_dir / "csmar" / "company_profile" / "STK_ListedCoInfoAnl_2016_2025.csv",
        dtype=str, skiprows=[1, 2],
    )
    ind_col = "IndustryCodeC" if "IndustryCodeC" in prof.columns else "IndustryCode"
    prof["Stkcd"] = normalize_stkcd(prof["Symbol"])
    prof["Year"] = prof["EndDate"].str[:4].astype(int)
    valid_pairs: Set[Tuple[str, int]] = set()
    for _, r in prof.iterrows():
        sn = str(r.get("ShortName", ""))
        ind = str(r.get(ind_col, ""))
        if "ST" in sn.upper() or "PT" in sn.upper() or ind.startswith("J"):
            continue
        if min_year <= int(r["Year"]) <= max_year:
            valid_pairs.add((r["Stkcd"], int(r["Year"])))

    csmar_ref: Dict[Tuple[str, int], Dict[str, float]] = {}

    def _bad_set(csv_path: Path, ref_col: str, ref_key: str) -> Set[Tuple[str, int]]:
        df = pd.read_csv(csv_path, dtype=str, skiprows=[1, 2], usecols=["Stkcd", "Accper", "Typrep", "IfCorrect", "DeclareDate", ref_col])
        df["Stkcd"] = normalize_stkcd(df["Stkcd"])
        df = df[df["Accper"].str.endswith("-12-31") & (df["Typrep"] == "A")].copy()
        df["Year"] = df["Accper"].str[:4].astype(int)
        df = df[df["Year"].between(min_year, max_year)].copy()
        for _, r in df.iterrows():
            v = pd.to_numeric(r[ref_col], errors="coerce")
            if pd.notna(v):
                csmar_ref.setdefault((r["Stkcd"], int(r["Year"])), {})[ref_key] = float(v)
        df["is_1"] = df["IfCorrect"].fillna("").str.strip().isin({"1", "1.0"})
        df["max_dt"] = max_iso_date_str(df["DeclareDate"])
        df["cutoff"] = df["Year"].map(feature_freeze_date)
        bad = df[df["is_1"] & ((df["max_dt"] == "") | (df["max_dt"] > df["cutoff"]))]
        return set(zip(bad["Stkcd"], bad["Year"]))

    fin_dir = raw_dir / "csmar" / "financials"
    bad_bs = _bad_set(fin_dir / "FS_Combas_2016_2025.csv", "A001000000", "ta")
    bad_is = _bad_set(fin_dir / "FS_Comins_2016_2025.csv", "B001101000", "rev")
    bad_cf = _bad_set(fin_dir / "FS_Comscfd_2016_2025.csv", "C001000000", "ocf")
    targets = sorted((bad_bs | bad_is | bad_cf) & valid_pairs, key=lambda p: (p[1], p[0]))
    return targets, csmar_ref


def _process_one(
    stkcd: str,
    fy: int,
    ref: Dict[str, float],
    org_cache: _OrgIdCache,
    sleep_sec: float,
) -> Dict[str, object]:
    if sleep_sec > 0:
        time.sleep(sleep_sec)
    meta = find_original_annual_report_pdf(stkcd, fy, org_cache)
    if meta is None:
        return {"stkcd": stkcd, "year": fy, "status": "no_pre_cutoff_pdf"}

    req = urllib.request.Request(meta["pdf_url"], headers=DEFAULT_HEADERS)
    with urllib.request.urlopen(req, timeout=45) as resp:
        if resp.status in (403, 429):
            raise RuntimeError(f"HTTP_{resp.status}")
        pdf_bytes = resp.read()

    parsed = parse_annual_report_pdf_bytes(pdf_bytes)
    bs: Dict[str, float] = parsed["bs"]  # type: ignore[assignment]
    inc: Dict[str, float] = parsed["is"]  # type: ignore[assignment]
    cf: Dict[str, float] = parsed["cf"]  # type: ignore[assignment]

    ta = bs.get("TotalAssets")
    tl = bs.get("TotalLiabilities")
    te = bs.get("TotalEquity")
    bs_err = None
    if ta and tl is not None and te is not None and abs(ta) > 1.0:
        bs_err = abs(ta - (tl + te)) / abs(ta)
    ref_ta = ref.get("ta")
    ta_ratio = (ta / ref_ta) if (ta and ref_ta and abs(ref_ta) > 1.0) else None
    bs_ok = bool(bs_err is not None and bs_err <= 0.005 and (ta_ratio is None or 0.1 <= ta_ratio <= 10.0))
    is_ok = bool(inc.get("Revenue") is not None and inc.get("NetIncome") is not None)
    cf_ok = bool(cf.get("OCF") is not None)

    return {
        "stkcd": stkcd,
        "year": fy,
        "status": "ok" if (bs_ok and is_ok and cf_ok) else "partial",
        "announce_date": meta["announce_date"],
        "title": meta["title"],
        "pdf_url": meta["pdf_url"],
        "n_pages": parsed["n_pages"],
        "idx_bs": parsed["idx_bs"],
        "idx_is": parsed["idx_is"],
        "idx_cf": parsed["idx_cf"],
        "bs_unit": parsed["bs_unit"],
        "is_unit": parsed["is_unit"],
        "cf_unit": parsed["cf_unit"],
        "bs_identity_err": round(bs_err, 6) if bs_err is not None else None,
        "ta_vs_csmar_ratio": round(ta_ratio, 4) if ta_ratio is not None else None,
        "bs_ok": bs_ok,
        "is_ok": is_ok,
        "cf_ok": cf_ok,
        "bs": bs,
        "is": inc,
        "cf": cf,
    }


def _export_patch_csvs(manifest_path: Path, out_dir: Path) -> Dict[str, int]:
    """Consolidate verified JSONL records into Step-01-compatible CSV patch files."""
    bs_rows: List[Dict[str, object]] = []
    is_rows: List[Dict[str, object]] = []
    cf_rows: List[Dict[str, object]] = []
    seen_ok: Dict[Tuple[str, int], Dict[str, object]] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (str(rec["stkcd"]), int(rec["year"]))
        if rec.get("status") in ("ok", "partial"):
            score = int(bool(rec.get("bs_ok"))) + int(bool(rec.get("is_ok"))) + int(bool(rec.get("cf_ok")))
            prev = seen_ok.get(key)
            prev_score = (int(bool(prev.get("bs_ok"))) + int(bool(prev.get("is_ok"))) + int(bool(prev.get("cf_ok")))) if prev else -1
            if score >= prev_score:
                seen_ok[key] = rec

    for (stk, yr), rec in sorted(seen_ok.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        ann_dt = str(rec.get("announce_date", ""))
        accper = f"{yr}-12-31"
        if rec.get("bs_ok"):
            row = {"Stkcd": stk, "Accper": accper, "Typrep": "A", "IfCorrect": "0", "DeclareDate": ann_dt, "Source": "CNINFO_ORIG_PDF"}
            bs_d = rec.get("bs", {})
            for col in BS_NUMERIC_COLS:
                row[col] = bs_d.get(col, "")
            bs_rows.append(row)
        if rec.get("is_ok"):
            row = {"Stkcd": stk, "Accper": accper, "Typrep": "A", "IfCorrect": "0", "DeclareDate": ann_dt, "Source": "CNINFO_ORIG_PDF"}
            is_d = rec.get("is", {})
            for col in IS_NUMERIC_COLS:
                row[col] = is_d.get(col, "")
            is_rows.append(row)
        if rec.get("cf_ok"):
            row = {"Stkcd": stk, "Accper": accper, "Typrep": "A", "IfCorrect": "0", "DeclareDate": ann_dt, "Source": "CNINFO_ORIG_PDF"}
            cf_d = rec.get("cf", {})
            for col in CF_NUMERIC_COLS:
                row[col] = cf_d.get(col, "")
            cf_rows.append(row)

    for fname, rows, num_cols in (
        ("first_reported_bs_2016_2024.csv", bs_rows, BS_NUMERIC_COLS),
        ("first_reported_is_2016_2024.csv", is_rows, IS_NUMERIC_COLS),
        ("first_reported_cf_2016_2024.csv", cf_rows, CF_NUMERIC_COLS),
    ):
        cols = ["Stkcd", "Accper", "Typrep", "IfCorrect", "DeclareDate", "Source"] + num_cols
        with (out_dir / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    return {"bs_verified": len(bs_rows), "is_verified": len(is_rows), "cf_verified": len(cf_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore As-First-Reported financials from original CNINFO annual reports.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--out-dir", type=str, default="data/raw/cninfo/first_reported_patch")
    parser.add_argument("--years", type=int, nargs="*", default=None)
    parser.add_argument("--sample", type=str, nargs="*", default=None, help="Explicit STKCD:YEAR pairs for smoke test.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=0.15)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--retry-partial", action="store_true", help="Re-parse non-BSE partial/error records only.")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "first_reported_manifest.jsonl"

    if args.export_only:
        stats = _export_patch_csvs(manifest_path, out_dir)
        print("[Export Done]", stats)
        return

    targets, csmar_ref = compute_overwritten_targets(raw_dir)
    if args.sample:
        targets = [(p.split(":")[0].zfill(6), int(p.split(":")[1])) for p in args.sample]
    elif args.years:
        yr_set = set(args.years)
        targets = [t for t in targets if t[1] in yr_set]

    done: Set[Tuple[str, int]] = set()
    if manifest_path.exists():
        latest_status: Dict[Tuple[str, int], str] = {}
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            latest_status[(str(r["stkcd"]), int(r["year"]))] = str(r.get("status", ""))
        if args.retry_partial:
            done = {
                k for k, st in latest_status.items()
                if st in ("ok", "no_pre_cutoff_pdf") or k[0].startswith(("9", "8", "4"))
            }
        else:
            done = set(latest_status.keys())

    todo = [t for t in targets if t not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"[Plan A] Total targets={len(targets)}, already_done={len(done)}, todo={len(todo)}", flush=True)

    org_cache = _OrgIdCache()
    write_lock = threading.Lock()
    counts = {"ok": 0, "partial": 0, "no_pre_cutoff_pdf": 0, "error": 0}
    stop_flag = threading.Event()

    def _task(pair: Tuple[str, int]) -> Dict[str, object]:
        if stop_flag.is_set():
            return {"stkcd": pair[0], "year": pair[1], "status": "aborted"}
        try:
            return _process_one(pair[0], pair[1], csmar_ref.get(pair, {}), org_cache, args.sleep)
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                stop_flag.set()
            return {"stkcd": pair[0], "year": pair[1], "status": f"http_{e.code}"}
        except Exception as e:
            msg = str(e)
            if "HTTP_403" in msg or "HTTP_429" in msg:
                stop_flag.set()
            return {"stkcd": pair[0], "year": pair[1], "status": "error", "error": msg[:200]}

    with manifest_path.open("a", encoding="utf-8") as mf:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(_task, pair): pair for pair in todo}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = fut.result()
                st = str(rec.get("status", "error"))
                if st == "aborted":
                    continue
                if st in counts:
                    counts[st] += 1
                else:
                    counts["error"] += 1
                with write_lock:
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if i % 20 == 0 or i == len(todo):
                        mf.flush()
                if i <= 10 or i % 50 == 0 or i == len(todo):
                    print(
                        f"  [{i}/{len(todo)}] {rec['stkcd']}:{rec['year']} -> {st} "
                        f"bs_err={rec.get('bs_identity_err')} ta_ratio={rec.get('ta_vs_csmar_ratio')} "
                        f"bs_ok={rec.get('bs_ok')} is_ok={rec.get('is_ok')} cf_ok={rec.get('cf_ok')}",
                        flush=True,
                    )
                if stop_flag.is_set():
                    print(f"[STOP] Rate-limit/block detected on {rec['stkcd']}:{rec['year']} ({st}). Stopping cleanly.", flush=True)
                    break

    stats = _export_patch_csvs(manifest_path, out_dir)
    print(f"[Done] counts={counts} exported={stats}", flush=True)


if __name__ == "__main__":
    main()
