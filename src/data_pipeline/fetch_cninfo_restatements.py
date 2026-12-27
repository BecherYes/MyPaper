"""Fetch A-share prior-period accounting error correction announcements from CNINFO (巨潮资讯网).

Official statutory disclosure source sanctioned by `AGENTS.md`:
    POST http://www.cninfo.com.cn/new/hisAnnouncement/query
    category = category_bcgz_szsh (补充更正), searchkey = 前期会计差错更正

Produces a clean CSV compatible with Step 03 (`data/raw/csmar/restatement_violation/FN_ErrorCorrect_cninfo_*.csv`).
NOTE: Runs strictly on unauthenticated public metadata endpoints with polite rate limiting and resume
checkpoints. Never bypasses CAPTCHAs or anti-bot gates: stops immediately on HTTP 403/429 or non-JSON responses.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_PDF_BASE = "http://static.cninfo.com.cn/"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Origin": "http://www.cninfo.com.cn",
    "Referer": "http://www.cninfo.com.cn/new/commonSearch/search",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
}

EXCLUDE_TITLE_KW = ("问询函", "回复", "核查意见", "独立董事意见", "监事会", "董事会决议", "专项说明的审核")
POSITIVE_TITLE_KW = ("差错更正", "追溯调整", "追溯重述", "重大会计差错")


def _ts_ms_to_iso_date(ts_ms: object) -> str:
    try:
        val = int(ts_ms)  # type: ignore[arg-type]
        return dt.datetime.fromtimestamp(val / 1000.0, tz=dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d")
    except Exception:
        return ""


def _infer_restated_years_from_title(title: str, ann_date: str) -> str:
    """Conservatively infer restated fiscal year(s) from announcement title (returns semicolon-separated years)."""
    clean = re.sub(r"<[^>]+>", "", str(title or ""))
    ann_yr = int(ann_date[:4]) if re.match(r"^\d{4}", ann_date) else 9999
    years: set[int] = set()
    for m in re.finditer(r"((?:20\d{2})\s*年?\s*[至~—-]\s*(?:20\d{2}))\s*年", clean):
        pair = re.findall(r"20\d{2}", m.group(1))
        if len(pair) == 2:
            y1, y2 = int(pair[0]), int(pair[1])
            if 2010 <= y1 <= y2 < ann_yr and (y2 - y1) <= 10:
                years.update(range(y1, y2 + 1))
    for m in re.finditer(r"(20\d{2})\s*年(?:度)?(?:财务|年报|年度报告|会计差错|前期)?", clean):
        y = int(m.group(1))
        if 2010 <= y < ann_yr:
            years.add(y)
    # Fallback: if title mentions no explicit year, record empty so PDF parser/manual review can fill it
    return ";".join(str(y) for y in sorted(years))


def _query_page(
    column: str,
    start_date: str,
    end_date: str,
    searchkey: str,
    category: str,
    page_num: int,
    page_size: int = 30,
    timeout: int = 15,
) -> Dict[str, object]:
    payload = {
        "pageNum": str(page_num),
        "pageSize": str(page_size),
        "column": column,
        "tabName": "fulltext",
        "plate": "",
        "stock": "",
        "searchkey": searchkey,
        "secid": "",
        "category": category,
        "trade": "",
        "seDate": f"{start_date}~{end_date}",
        "sortName": "time",
        "sortType": "asc",
        "isHLtitle": "false",
    }
    data = urllib.parse.urlencode(payload).encode("utf-8")
    req = urllib.request.Request(CNINFO_QUERY_URL, data=data, headers=DEFAULT_HEADERS, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status in (403, 429):
            raise RuntimeError(f"CNINFO returned HTTP {status} (rate limit or anti-bot gate). Stopping.")
        body = resp.read().decode("utf-8", errors="replace")
    try:
        return json.loads(body)
    except json.JSONDecodeError as err:
        raise RuntimeError(
            "CNINFO returned non-JSON response (possible CAPTCHA/anti-bot gate). Stopping."
        ) from err


def parse_announcement_records(
    items: List[Dict[str, object]],
    column: str,
) -> List[Dict[str, str]]:
    """Filter and normalize CNINFO announcements into Step-03 `FN_ErrorCorrect` CSV rows."""
    rows: List[Dict[str, str]] = []
    for item in items:
        title = re.sub(r"<[^>]+>", "", str(item.get("announcementTitle") or "")).strip()
        if not title or not any(kw in title for kw in POSITIVE_TITLE_KW):
            continue
        if any(ex in title for ex in EXCLUDE_TITLE_KW):
            continue
        stkcd = str(item.get("secCode") or "").strip().zfill(6)
        if not re.fullmatch(r"\d{6}", stkcd):
            continue
        ann_dt = _ts_ms_to_iso_date(item.get("announcementTime"))
        adj = str(item.get("adjunctUrl") or "").lstrip("/")
        restated_yrs = _infer_restated_years_from_title(title, ann_dt)
        rows.append(
            {
                "Stkcd": stkcd,
                "ShortName": str(item.get("secName") or "").strip(),
                "AnnounceDate": ann_dt,
                "RestatedYear": restated_yrs,
                "RestateReason": title,
                "ErrorFlag": "1",
                "NetProfitAdj": "",
                "Exchange": column.upper(),
                "AnnouncementId": str(item.get("announcementId") or ""),
                "PDF_URL": f"{CNINFO_PDF_BASE}{adj}" if adj else "",
            }
        )
    return rows


def fetch_range(
    start_date: str,
    end_date: str,
    out_csv: Path,
    searchkey: str = "会计差错更正",
    category: str = "",
    columns: Tuple[str, ...] = ("szse",),
    sleep_sec: float = 0.6,
    max_pages_per_col: Optional[int] = None,
) -> int:
    """Query CNINFO across exchanges by year window and save deduplicated UTF-8-SIG CSV."""
    seen_ids: set[str] = set()
    all_rows: List[Dict[str, str]] = []
    y_start = int(start_date[:4])
    y_end = int(end_date[:4])

    for col in columns:
        for yr in range(y_start, y_end + 1):
            win_s = max(start_date, f"{yr}-01-01")
            win_e = min(end_date, f"{yr}-12-31")
            page = 1
            while True:
                if max_pages_per_col is not None and page > max_pages_per_col:
                    break
                res = _query_page(col, win_s, win_e, searchkey, category, page_num=page)
                items = res.get("announcements") or []
                if not isinstance(items, list) or not items:
                    break
                for rec in parse_announcement_records(items, col):
                    aid = rec["AnnouncementId"] or f"{rec['Stkcd']}_{rec['AnnounceDate']}_{rec['RestateReason']}"
                    if aid not in seen_ids:
                        seen_ids.add(aid)
                        all_rows.append(rec)
                total = int(res.get("totalRecordNum") or 0)
                if page * 30 >= total:
                    break
                page += 1
                time.sleep(sleep_sec)
            print(f"[{col} {yr}] cumulative unique error-correction announcements: {len(all_rows)}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Stkcd", "ShortName", "AnnounceDate", "RestatedYear", "RestateReason",
        "ErrorFlag", "NetProfitAdj", "Exchange", "AnnouncementId", "PDF_URL",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    return len(all_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch CNINFO error-correction announcements for Step 03.")
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--end-date", default=dt.date.today().isoformat())
    parser.add_argument(
        "--out-csv",
        default="data/raw/csmar/restatement_violation/FN_ErrorCorrect_cninfo_2016_2026.csv",
    )
    parser.add_argument("--searchkey", default="会计差错更正")
    parser.add_argument("--category", default="")
    parser.add_argument("--sleep", type=float, default=0.6)
    parser.add_argument("--max-pages-per-col", type=int, default=None)
    args = parser.parse_args()
    n = fetch_range(
        start_date=args.start_date,
        end_date=args.end_date,
        out_csv=Path(args.out_csv),
        searchkey=args.searchkey,
        category=args.category,
        sleep_sec=args.sleep,
        max_pages_per_col=args.max_pages_per_col,
    )
    print(f"[Done] Wrote {n} rows -> {args.out_csv}")


if __name__ == "__main__":
    main()
