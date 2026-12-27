"""Resumable CNINFO A-share annual report MD&A extractor (replaces locked CNRDS `CMDA`).

Streams each statutory annual report PDF (`category_ndbg_szsh`) in memory (or via temp file deleted
immediately after extraction so total disk stays < 500 MB instead of ~50 GB!), extracts the
`管理层讨论与分析` / `经营情况讨论与分析` section using PyMuPDF (`fitz`) or `pdfplumber`, computes
basic lexicon counts (`PosWords`, `NegWords`, `Tone1`, `Tone2`), and appends sharded CSVs compatible
with Step 04 (`data/raw/cnrds/cmda/CMDA_cninfo_<year>.csv`).

NOTE:
- Requires `pymupdf` (`pip install pymupdf`) in the networked environment where you run extraction.
- Strictly stops on HTTP 403/429 or non-JSON responses (never bypasses CAPTCHAs/anti-bot gates).
- Supports atomic per-year resume via a `.done.jsonl` checkpoint so interrupted runs lose zero work.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from src.data_pipeline.constants import CHINESE_NEG_TERMS, CHINESE_POS_TERMS
from src.data_pipeline.fetch_cninfo_restatements import (
    CNINFO_PDF_BASE,
    DEFAULT_HEADERS,
    _query_page,
    _ts_ms_to_iso_date,
)

MDA_START_RE = re.compile(
    r"(?:第[三四]节|第[三四]章)\s*(?:管理层讨论与分析|经营情况讨论与分析|董事会报告)"
)
MDA_END_RE = re.compile(
    r"(?:第[四五六]节|第[四五六]章)\s*(?:公司治理|环境和社会责任|环境与社会责任|重要事项|股份变动)"
)
SKIP_ANNUAL_TITLE_KW = ("摘要", "英文", "English", "已取消", "更正公告", "补充公告", "提示性", "业绩快报", "半年度", "季度")


def extract_mda_section(full_text: str) -> str:
    """Slice the statutory MD&A chapter out of full annual report text, skipping TOC lines."""
    txt = full_text.replace("\r\n", "\n").replace("\r", "\n")
    # Skip first 8% (table of contents often matches chapter headings)
    search_offset = min(len(txt) // 12, 12000)
    body = txt[search_offset:]
    m_start = MDA_START_RE.search(body)
    if not m_start:
        m_start = MDA_START_RE.search(txt)
        if not m_start:
            return ""
        sub = txt[m_start.start():]
    else:
        sub = body[m_start.start():]
    m_end = MDA_END_RE.search(sub[300:])
    if m_end:
        sub = sub[: 300 + m_end.start()]
    # Cap runaway captures in malformed PDFs (normal MD&A is ~10k–80k chars)
    return sub[:150000].strip()


def _extract_pdf_text_bytes(pdf_bytes: bytes) -> str:
    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError:
        fitz = None
    if fitz is not None:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            return "\n".join(page.get_text("text") for page in doc)
        finally:
            doc.close()
    try:
        import pdfplumber  # type: ignore[import-not-found]
    except ImportError as err:
        raise ImportError(
            "PDF extraction requires `pymupdf` (preferred) or `pdfplumber`: "
            "run `.venv/bin/pip install pymupdf`"
        ) from err
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages)


def _compute_tone_metrics(text: str) -> Tuple[int, int, int, float, float]:
    total_chars = len(re.sub(r"\s+", "", text))
    pos = sum(text.count(t) for t in CHINESE_POS_TERMS)
    neg = sum(text.count(t) for t in CHINESE_NEG_TERMS)
    denom_pn = max(pos + neg, 1)
    tone1 = (pos - neg) / float(denom_pn)
    tone2 = (pos - neg) / float(max(total_chars, 1))
    return total_chars, pos, neg, round(tone1, 6), round(tone2, 6)


def fetch_annual_report_index(
    fiscal_year: int,
    target_stkcds: Optional[Set[str]] = None,
    sleep_sec: float = 0.5,
    max_pages_per_col: Optional[int] = None,
) -> Dict[str, Dict[str, str]]:
    """Query CNINFO annual report announcements filed in `fiscal_year + 1` (Jan 1 – May 31)."""
    start_dt = f"{fiscal_year + 1}-01-01"
    end_dt = f"{fiscal_year + 1}-05-31"
    chosen: Dict[str, Dict[str, str]] = {}
    yr_pat = re.compile(rf"{fiscal_year}\s*年(?:度)?(?:年度报告|年报)")

    for col in ("szse", "sse"):
        page = 1
        while True:
            if max_pages_per_col is not None and page > max_pages_per_col:
                break
            res = _query_page(
                col, start_dt, end_dt, searchkey=f"{fiscal_year}年年度报告",
                category="category_ndbg_szsh", page_num=page,
            )
            items = res.get("announcements") or []
            if not isinstance(items, list) or not items:
                break
            for item in items:
                stk = str(item.get("secCode") or "").strip().zfill(6)
                if not re.fullmatch(r"\d{6}", stk):
                    continue
                if target_stkcds is not None and stk not in target_stkcds:
                    continue
                title = re.sub(r"<[^>]+>", "", str(item.get("announcementTitle") or "")).strip()
                if not yr_pat.search(title) or any(k in title for k in SKIP_ANNUAL_TITLE_KW):
                    continue
                ann_dt = _ts_ms_to_iso_date(item.get("announcementTime"))
                adj = str(item.get("adjunctUrl") or "").lstrip("/")
                if not adj:
                    continue
                # Keep earliest non-updated full annual report (As-First-Reported!)
                if stk not in chosen or (ann_dt and ann_dt < chosen[stk]["DeclareDate"]):
                    chosen[stk] = {
                        "Stkcd": stk,
                        "Accper": f"{fiscal_year}-12-31",
                        "DeclareDate": ann_dt,
                        "Title": title,
                        "PDF_URL": f"{CNINFO_PDF_BASE}{adj}",
                    }
            total = int(res.get("totalRecordNum") or 0)
            if page * 30 >= total:
                break
            page += 1
            time.sleep(sleep_sec)
    return chosen


def run_year(
    fiscal_year: int,
    out_dir: Path,
    target_stkcds: Optional[Set[str]] = None,
    sleep_sec: float = 0.6,
    limit: Optional[int] = None,
    index_only: bool = False,
    max_pages_per_col: Optional[int] = None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = out_dir / f"CMDA_index_{fiscal_year}.json"
    if idx_path.exists():
        index_map = json.loads(idx_path.read_text(encoding="utf-8"))
    else:
        index_map = fetch_annual_report_index(
            fiscal_year, target_stkcds=target_stkcds, sleep_sec=sleep_sec,
            max_pages_per_col=max_pages_per_col,
        )
        idx_path.write_text(json.dumps(index_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{fiscal_year}] indexed {len(index_map)} annual reports -> {idx_path}")
    if index_only:
        return len(index_map)

    out_csv = out_dir / f"CMDA_cninfo_{fiscal_year}.csv"
    ckpt_path = out_dir / f".cmda_{fiscal_year}.done.txt"
    done: Set[str] = set()
    if ckpt_path.exists():
        done = {ln.strip() for ln in ckpt_path.read_text(encoding="utf-8").splitlines() if ln.strip()}

    write_header = not out_csv.exists()
    fieldnames = ["Stkcd", "Accper", "DeclareDate", "TotalWords", "PosWords", "NegWords", "Tone1", "Tone2", "MDAContent"]
    processed = 0
    with out_csv.open("a", encoding="utf-8-sig", newline="") as f_csv, ckpt_path.open("a", encoding="utf-8") as f_ck:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for stk in sorted(index_map):
            if stk in done:
                continue
            if limit is not None and processed >= limit:
                break
            meta = index_map[stk]
            req = urllib.request.Request(meta["PDF_URL"], headers={"User-Agent": DEFAULT_HEADERS["User-Agent"]})
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = getattr(resp, "status", 200)
                if status in (403, 429):
                    raise RuntimeError(f"CNINFO PDF returned HTTP {status}. Stopping cleanly (progress saved).")
                pdf_bytes = resp.read()
            full_text = _extract_pdf_text_bytes(pdf_bytes)
            mda_text = extract_mda_section(full_text)
            tot, pos, neg, t1, t2 = _compute_tone_metrics(mda_text)
            writer.writerow(
                {
                    "Stkcd": stk,
                    "Accper": meta["Accper"],
                    "DeclareDate": meta["DeclareDate"],
                    "TotalWords": tot,
                    "PosWords": pos,
                    "NegWords": neg,
                    "Tone1": t1,
                    "Tone2": t2,
                    "MDAContent": mda_text,
                }
            )
            f_csv.flush()
            f_ck.write(f"{stk}\n")
            f_ck.flush()
            processed += 1
            time.sleep(sleep_sec)
    print(f"[{fiscal_year}] extracted {processed} new MD&A records -> {out_csv}")
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-extract A-share MD&A text from CNINFO annual reports.")
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2016, 2025)))
    parser.add_argument("--out-dir", default="data/raw/cnrds/cmda")
    parser.add_argument("--stkcd-parquet", default="data/processed/01_financials_panel.parquet")
    parser.add_argument("--sleep", type=float, default=0.6)
    parser.add_argument("--limit", type=int, default=None, help="Per-year cap for quick smoke tests.")
    parser.add_argument("--index-only", action="store_true", help="Fetch PDF metadata index only (no PDF downloads).")
    parser.add_argument("--max-pages-per-col", type=int, default=None)
    args = parser.parse_args()

    target_stkcds: Optional[Set[str]] = None
    p_stk = Path(args.stkcd_parquet)
    if p_stk.exists():
        import pandas as pd
        target_stkcds = set(pd.read_parquet(p_stk, columns=["Stkcd"])["Stkcd"].astype(str))
        print(f"Loaded {len(target_stkcds)} target non-financial A-share firms from {p_stk}")

    for yr in args.years:
        run_year(
            fiscal_year=yr,
            out_dir=Path(args.out_dir),
            target_stkcds=target_stkcds,
            sleep_sec=args.sleep,
            limit=args.limit,
            index_only=args.index_only,
            max_pages_per_col=args.max_pages_per_col,
        )


if __name__ == "__main__":
    main()
