"""Read-only raw directory guards, flexible CSMAR/CNRDS table loaders, and Train-Only scalers.

Enforces:
1. `data/raw/` strict read-only invariant (byte/mtime snapshot verification).
2. Automatic stripping of CSMAR 1-2 row Chinese description/unit sub-headers.
3. 6-digit zero-padded `Stkcd` normalization and CSRC 2012 industry code parsing.
4. `TrainOnlyWinsorizerScaler` that physically rejects fitting on Val/Test partitions.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".parquet", ".csv", ".xlsx", ".xls", ".dta")
CSMAR_METADATA_MARKERS: Tuple[str, ...] = (
    "证券代码", "股票代码", "统计截止日期", "会计期间", "报表类型", "[单位]", "没有单位",
)


class ReadOnlyRawViolationError(RuntimeError):
    """Raised if any pipeline step mutates or attempts to write inside `data/raw/`."""


class TemporalLeakageError(ValueError):
    """Raised when a zero-look-ahead temporal constraint is violated."""


@dataclass
class ReadOnlyDirSnapshot:
    """Captures file count, sizes, and mtime_ns under `raw_dir` to assert zero mutation."""

    root: Path
    entries: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def capture(cls, raw_dir: Union[str, Path]) -> "ReadOnlyDirSnapshot":
        root = Path(raw_dir).resolve()
        entries: Dict[str, Tuple[int, int]] = {}
        if root.exists():
            for dirpath, _, filenames in os.walk(root):
                for fname in sorted(filenames):
                    fpath = Path(dirpath) / fname
                    st = fpath.stat()
                    rel = str(fpath.relative_to(root))
                    entries[rel] = (int(st.st_size), int(st.st_mtime_ns))
        return cls(root=root, entries=entries)

    def assert_unchanged(self) -> None:
        after = ReadOnlyDirSnapshot.capture(self.root)
        if self.entries != after.entries:
            added = set(after.entries) - set(self.entries)
            removed = set(self.entries) - set(after.entries)
            modified = {
                k for k in (set(self.entries) & set(after.entries))
                if self.entries[k] != after.entries[k]
            }
            raise ReadOnlyRawViolationError(
                f"CRITICAL: Read-only directory `{self.root}` was mutated! "
                f"Added={added}, Removed={removed}, Modified={modified}"
            )


def assert_output_not_in_raw(out_path: Union[str, Path], raw_dir: Union[str, Path]) -> None:
    """Ensure an output path never resolves inside `raw_dir`."""
    out_resolved = Path(out_path).resolve()
    raw_resolved = Path(raw_dir).resolve()
    if out_resolved == raw_resolved or raw_resolved in out_resolved.parents:
        raise ReadOnlyRawViolationError(
            f"Forbidden write target `{out_resolved}` inside read-only raw_dir `{raw_resolved}`!"
        )


def normalize_stkcd(values: Union[pd.Series, Sequence[object], object]) -> Union[pd.Series, str]:
    """Normalize A-share stock codes (e.g., 1, '1.0', '000001.SZ', 'SH600519') to 6-digit strings."""
    def _clean_one(val: object) -> str:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        s = str(val).strip().upper()
        if not s or s in {"NAN", "NONE", "<NA>"}:
            return ""
        if re.fullmatch(r"\d+\.0+", s):
            s = s.split(".")[0]
        digits = re.findall(r"\d+", s)
        if not digits:
            return s
        return digits[0].zfill(6)

    if isinstance(values, pd.Series):
        return values.map(_clean_one)
    if isinstance(values, (list, tuple, np.ndarray)):
        return pd.Series(values).map(_clean_one)
    return _clean_one(values)


def parse_date_str(values: pd.Series) -> pd.Series:
    """Normalize date strings (`2021/4/28`, `20210428`, `2021-04-28 00:00:00`) to `YYYY-MM-DD`."""
    def _fmt(v: object) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        s = str(v).strip()
        if not s or s.upper() in {"NAN", "NONE", "NAT", "<NA>"}:
            return ""
        s = s.split(" ")[0].replace("/", "-").replace(".", "-")
        if re.fullmatch(r"\d{8}", s):
            return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", s)
        if m:
            return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        return s

    return values.map(_fmt)


def max_iso_date_str(values: pd.Series) -> pd.Series:
    """Extract the LATEST `YYYY-MM-DD` date from single or comma/semicolon-separated date strings."""
    iso_pat = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")

    def _latest(v: object) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        s = str(v).strip()
        if not s or s.upper() in {"NAN", "NONE", "NAT", "<NA>"}:
            return ""
        found = [
            f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
            for y, m, d in iso_pat.findall(s)
        ]
        if found:
            return max(found)
        for tok in re.findall(r"\b(\d{8})\b", s):
            found.append(f"{tok[:4]}-{tok[4:6]}-{tok[6:8]}")
        return max(found) if found else ""

    return values.map(_latest)


def is_annual_dec31(accper: pd.Series) -> pd.Series:
    """Return boolean mask strictly True ONLY for `YYYY-12-31` annual period-end rows.

    Explicitly rejects `YYYY-01-01` CSMAR opening balance adjustment rows and quarterly rows.
    """
    norm = parse_date_str(accper)
    return norm.str.match(r"^\d{4}-12-31$", na=False)


def extract_year(series: pd.Series) -> pd.Series:
    """Extract 4-digit integer fiscal year from `YYYY-MM-DD` or `YYYY`."""
    def _yr(v: object) -> Optional[int]:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        m = re.search(r"(19|20)\d{2}", str(v))
        return int(m.group(0)) if m else None

    return pd.to_numeric(series.map(_yr), errors="coerce").astype("Int64")


def normalize_csrc_industry(ind_series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Parse CSRC 2012 industry code into (detail_code, major_1letter_code).

    Convention in Chinese accounting/auditing literature:
    - Manufacturing (`C`): retain 2-digit sub-sector (`C13`..`C43`) as `detail_code`, `C` as `major_code`.
    - Non-manufacturing (`A, B, D..S`): retain 1-letter code as both `detail_code` and `major_code`.
    """
    def _detail(v: object) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "UNK"
        s = str(v).strip().upper()
        if not s or s in {"NAN", "NONE"}:
            return "UNK"
        if s.startswith("C") and len(s) >= 3 and s[1:3].isdigit():
            return s[:3]
        if s[0].isalpha():
            return s[0]
        return s

    detail = ind_series.map(_detail)
    major = detail.map(lambda x: x[0] if x and x != "UNK" else "UNK")
    return detail, major


def _strip_csmar_subheader_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove CSMAR's 1-2 leading Chinese description/unit rows below English column names."""
    if df.empty:
        return df
    drop_indices: List[object] = []
    check_rows = min(3, len(df))
    for idx in df.index[:check_rows]:
        row_vals = " | ".join(str(v) for v in df.loc[idx].values[: min(8, df.shape[1])])
        if any(marker in row_vals for marker in CSMAR_METADATA_MARKERS):
            drop_indices.append(idx)
    if drop_indices:
        df = df.drop(index=drop_indices).reset_index(drop=True)
    return df


def read_table_flexible(path: Union[str, Path]) -> pd.DataFrame:
    """Load `.csv`, `.xlsx`, `.xls`, `.parquet`, or `.dta` with encoding fallback & CSMAR cleanup."""
    fpath = Path(path)
    suffix = fpath.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(fpath)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(fpath, dtype=str)
    elif suffix == ".dta":
        df = pd.read_stata(fpath)
    elif suffix in {".csv", ".tsv", ".txt"}:
        sep = "\t" if suffix == ".tsv" else ","
        detected_enc: Optional[str] = None
        raw_head = fpath.read_bytes()[:65536]
        for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
            try:
                raw_head.decode(enc)
                detected_enc = enc
                break
            except UnicodeDecodeError:
                continue
        if detected_enc is None:
            detected_enc = "utf-8-sig"
        df = pd.read_csv(fpath, dtype=str, sep=sep, encoding=detected_enc, low_memory=False)
    else:
        raise ValueError(f"Unsupported table extension: {fpath}")

    df.columns = [str(c).strip() for c in df.columns]
    return _strip_csmar_subheader_rows(df)


def apply_column_aliases(
    df: pd.DataFrame,
    alias_map: Dict[str, Sequence[str]],
    required: Sequence[str] = (),
) -> pd.DataFrame:
    """Rename raw CSMAR/CNRDS columns (English or Chinese) to canonical internal names."""
    out = df.copy()
    existing_lower = {c.lower(): c for c in out.columns}
    rename_dict: Dict[str, str] = {}
    for canonical, candidates in alias_map.items():
        if canonical in out.columns:
            continue
        for cand in candidates:
            if cand in out.columns:
                rename_dict[cand] = canonical
                break
            if cand.lower() in existing_lower:
                rename_dict[existing_lower[cand.lower()]] = canonical
                break
    if rename_dict:
        out = out.rename(columns=rename_dict)
    missing = [req for req in required if req not in out.columns]
    if missing:
        raise KeyError(
            f"Missing required canonical columns {missing}. Found columns: {list(out.columns)}"
        )
    return out


def discover_files(
    directory: Union[str, Path],
    prefix_patterns: Optional[Sequence[str]] = None,
    exclude_patterns: Optional[Sequence[str]] = None,
) -> List[Path]:
    """Find all supported data files in `directory` optionally matching/excluding filename prefixes."""
    dpath = Path(directory)
    if not dpath.exists():
        return []
    files: List[Path] = []
    for f in sorted(dpath.iterdir()):
        if not f.is_file() or f.name.startswith(".") or f.name.startswith("~$"):
            continue
        if f.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if prefix_patterns:
            if not any(f.name.lower().startswith(p.lower()) for p in prefix_patterns):
                continue
        if exclude_patterns:
            if any(f.name.lower().startswith(p.lower()) for p in exclude_patterns):
                continue
        files.append(f)
    return files


def load_concat_tables(
    directory: Union[str, Path],
    prefix_patterns: Optional[Sequence[str]] = None,
    alias_map: Optional[Dict[str, Sequence[str]]] = None,
    required: Sequence[str] = (),
    allow_empty: bool = False,
    exclude_patterns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load and concatenate multi-part exported tables inside a standard `data/raw/...` subdir."""
    files = discover_files(
        directory, prefix_patterns=prefix_patterns, exclude_patterns=exclude_patterns
    )
    if not files:
        if allow_empty:
            return pd.DataFrame()
        raise FileNotFoundError(
            f"No data files matching {prefix_patterns or '*'} found in `{directory}`."
        )
    frames = []
    for f in files:
        part = read_table_flexible(f)
        if alias_map:
            part = apply_column_aliases(part, alias_map, required=())
        frames.append(part)
    merged = pd.concat(frames, ignore_index=True)
    if alias_map:
        merged = apply_column_aliases(merged, alias_map, required=required)
    elif required:
        missing = [r for r in required if r not in merged.columns]
        if missing:
            raise KeyError(f"Missing required columns {missing} in `{directory}`.")
    return merged


def winsorize_panel_series(
    s: pd.Series,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> pd.Series:
    """Standard 1% and 99% winsorization for Track C (`C1-1`) econometric continuous variables."""
    num = pd.to_numeric(s, errors="coerce")
    valid = num.dropna()
    if len(valid) < 5:
        return num
    lo = float(valid.quantile(lower_q))
    hi = float(valid.quantile(upper_q))
    return num.clip(lower=lo, upper=hi)


@dataclass
class TrainOnlyWinsorizerScaler:
    """Winsorizer + StandardScaler fitted STRICTLY on the Training partition (2018-2021).

    Prevents quantile/mean/variance look-ahead leakage into 2022 Val and 2023-2024 Test sets.
    """

    lower_q: float = 0.01
    upper_q: float = 0.99
    feature_cols: List[str] = field(default_factory=list)
    q_low_: Dict[str, float] = field(default_factory=dict)
    q_high_: Dict[str, float] = field(default_factory=dict)
    mean_: Dict[str, float] = field(default_factory=dict)
    std_: Dict[str, float] = field(default_factory=dict)
    fitted_years_: List[int] = field(default_factory=list)

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        partition_col: str = "partition",
        year_col: str = "Year",
    ) -> "TrainOnlyWinsorizerScaler":
        if partition_col not in df.columns:
            raise KeyError(f"Missing `{partition_col}` column required for train-only fitting.")
        non_train = df[df[partition_col] != "train"]
        if len(non_train) > 0:
            raise TemporalLeakageError(
                f"LOOK-AHEAD LEAKAGE BLOCKED: `TrainOnlyWinsorizerScaler.fit()` received "
                f"{len(non_train)} non-train rows (partitions={non_train[partition_col].unique().tolist()})!"
            )
        if df.empty:
            raise ValueError("Cannot fit TrainOnlyWinsorizerScaler on empty training DataFrame.")
        if year_col in df.columns:
            years = sorted(int(y) for y in df[year_col].dropna().unique())
            if any(y >= 2022 for y in years):
                raise TemporalLeakageError(
                    f"LOOK-AHEAD LEAKAGE BLOCKED: Training scaler received year >= 2022 ({years})!"
                )
            self.fitted_years_ = years

        self.feature_cols = list(feature_cols)
        for col in self.feature_cols:
            s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            valid = s.dropna()
            if len(valid) == 0:
                self.q_low_[col] = 0.0
                self.q_high_[col] = 0.0
                self.mean_[col] = 0.0
                self.std_[col] = 1.0
                continue
            lo = float(valid.quantile(self.lower_q)) if len(valid) >= 5 else float(valid.min())
            hi = float(valid.quantile(self.upper_q)) if len(valid) >= 5 else float(valid.max())
            clipped = valid.clip(lower=lo, upper=hi)
            mu = float(clipped.mean())
            sd = float(clipped.std(ddof=0))
            if sd < 1e-8 or np.isnan(sd):
                sd = 1.0
            self.q_low_[col] = lo
            self.q_high_[col] = hi
            self.mean_[col] = mu
            self.std_[col] = sd
        return self

    def transform(self, df: pd.DataFrame, suffix: str = "_scaled") -> pd.DataFrame:
        if not self.feature_cols:
            raise RuntimeError("TrainOnlyWinsorizerScaler must be fitted before transform().")
        out = pd.DataFrame(index=df.index)
        for col in self.feature_cols:
            s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            clipped = s.clip(lower=self.q_low_[col], upper=self.q_high_[col])
            filled = clipped.fillna(self.mean_[col])
            out[f"{col}{suffix}"] = (filled - self.mean_[col]) / self.std_[col]
        return out

    def to_metadata_dict(self) -> Dict[str, object]:
        return {
            "lower_q": self.lower_q,
            "upper_q": self.upper_q,
            "fitted_years": self.fitted_years_,
            "feature_cols": self.feature_cols,
            "q_low": self.q_low_,
            "q_high": self.q_high_,
            "mean": self.mean_,
            "std": self.std_,
        }
