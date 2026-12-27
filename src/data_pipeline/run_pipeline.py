"""Master runner executing Steps 01-04 of the shared CSMAR/CNRDS data pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from src.data_pipeline import (
    run_step01_financials,
    run_step02_audit_governance,
    run_step03_labels,
    run_step04_text_segmentation,
)
from src.data_pipeline.io_utils import ReadOnlyDirSnapshot, assert_output_not_in_raw


def run_full_tabular_and_text_pipeline(
    raw_dir: Union[str, Path] = "data/raw",
    out_dir: Union[str, Path] = "data/processed",
    min_year: int = 2017,
    max_year: int = 2024,
    allow_pre_cutoff_ifcorrect: bool = True,
) -> Dict[str, object]:
    """Run all 4 core cleaning & segmentation steps while asserting zero mutation of `raw_dir`."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    assert_output_not_in_raw(out_path, raw_path)
    snapshot = ReadOnlyDirSnapshot.capture(raw_path)

    fin_df = run_step01_financials(
        raw_path,
        out_path,
        min_year=min_year,
        max_year=max_year,
        allow_pre_cutoff_ifcorrect=allow_pre_cutoff_ifcorrect,
    )
    gov_df = run_step02_audit_governance(
        raw_path, out_path, fin_panel=fin_df, min_year=min_year, max_year=max_year
    )
    lbl_df = run_step03_labels(
        raw_path, out_path, fin_panel=fin_df, gov_panel=gov_df, min_year=min_year, max_year=max_year
    )
    txt_outputs = run_step04_text_segmentation(
        raw_path, out_path, fin_panel=fin_df, gov_panel=gov_df, min_year=min_year, max_year=max_year
    )

    # Merge master firm-year tabular panel (`01 + 02 + 03 + 04_summary`)
    gov_extra = [c for c in gov_df.columns if c not in fin_df.columns or c in {"Stkcd", "Year"}]
    lbl_extra = [c for c in lbl_df.columns if c not in fin_df.columns and c not in gov_df.columns or c in {"Stkcd", "Year"}]
    txt_sum = txt_outputs["text_summary"]
    txt_extra = [c for c in txt_sum.columns if c not in fin_df.columns and c not in gov_df.columns or c in {"Stkcd", "Year"}]

    master = (
        fin_df.merge(gov_df[gov_extra], on=["Stkcd", "Year"], how="inner")
        .merge(lbl_df[lbl_extra], on=["Stkcd", "Year"], how="inner")
        .merge(txt_sum[txt_extra], on=["Stkcd", "Year"], how="inner")
        .sort_values(["Stkcd", "Year"])
        .reset_index(drop=True)
    )
    master.to_parquet(out_path / "master_firm_year_panel.parquet", index=False)

    snapshot.assert_unchanged()
    return {
        "financials": fin_df,
        "governance": gov_df,
        "labels": lbl_df,
        "text": txt_outputs,
        "master": master,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 4-step CSMAR/CNRDS cleaning & segmentation pipeline.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--min-year", type=int, default=2017)
    parser.add_argument("--max-year", type=int, default=2024)
    parser.add_argument(
        "--strict-ifcorrect-zero",
        action="store_true",
        help="Drop all IfCorrect=1 rows unconditionally (strict robustness check).",
    )
    args = parser.parse_args()
    res = run_full_tabular_and_text_pipeline(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        min_year=args.min_year,
        max_year=args.max_year,
        allow_pre_cutoff_ifcorrect=not args.strict_ifcorrect_zero,
    )
    master: pd.DataFrame = res["master"]  # type: ignore[assignment]
    print(
        f"[Pipeline Complete] Master panel: {len(master)} firm-years across "
        f"{master['Stkcd'].nunique()} unique firms -> {Path(args.out_dir) / 'master_firm_year_panel.parquet'}"
    )


if __name__ == "__main__":
    main()
