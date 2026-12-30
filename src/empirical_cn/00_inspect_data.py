"""Step 0: Thorough inspection of panel_c1_div_mk.parquet and data/processed/ panels."""
import json
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data")
EMB_PATH = DATA_DIR / "embeddings" / "panel_c1_div_mk.parquet"
PROC_DIR = DATA_DIR / "processed"

print("=" * 80)
print("1. Inspecting data/embeddings/panel_c1_div_mk.parquet")
print("=" * 80)
df = pd.read_parquet(EMB_PATH)
print(f"Shape: {df.shape}")
print(f"Columns ({len(df.columns)}):")
for col in df.columns:
    dtype = str(df[col].dtype)
    n_miss = int(df[col].isna().sum())
    pct_miss = n_miss / len(df) * 100
    nunique = int(df[col].nunique(dropna=True))
    sample_vals = df[col].dropna().head(3).tolist()
    print(f"  {col:30s} | {dtype:12s} | miss={n_miss:6d} ({pct_miss:5.1f}%) | nuniq={nunique:6d} | ex={sample_vals}")

print("\nYear distribution:")
year_col = "Year" if "Year" in df.columns else ("year" if "year" in df.columns else None)
stk_col = "Stkcd" if "Stkcd" in df.columns else ("stkcd" if "stkcd" in df.columns else None)
if year_col:
    print(df[year_col].value_counts().sort_index())
if stk_col:
    print(f"Unique firms ({stk_col}): {df[stk_col].nunique()}")

print("\nKey target/filter checks:")
for c in df.columns:
    if any(k in c.lower() for k in ["fail", "restate", "viol", "mao", "opinion", "kam", "div", "tone", "tfidf", "iv", "rot", "inq", "client", "lag", "verb", "da", "st", "fin", "soe", "big4", "ind"]):
        if pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].dropna()
            if len(s) > 0:
                print(f"  [NUM] {c:28s}: n={len(s):6d}, mean={s.mean():.4f}, std={s.std():.4f}, min={s.min():.4f}, p50={s.median():.4f}, max={s.max():.4f}")
        else:
            print(f"  [CAT] {c:28s}: top5={df[c].value_counts(dropna=False).head(5).to_dict()}")

print("\n" + "=" * 80)
print("2. Inspecting data/processed/ parquet schemas & meta JSONs")
print("=" * 80)
for p in sorted(PROC_DIR.glob("*.json")):
    print(f"\n--- META: {p.name} ---")
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
        print(json.dumps(meta, ensure_ascii=False, indent=2)[:1500])
    except Exception as e:
        print(f"Error reading {p.name}: {e}")

for p in sorted(PROC_DIR.glob("*.parquet")):
    try:
        pf = pd.read_parquet(p)
        print(f"\n--- PARQUET: {p.name} | shape={pf.shape} ---")
        print("  Columns:", list(pf.columns))
    except Exception as e:
        print(f"Error reading {p.name}: {e}")
