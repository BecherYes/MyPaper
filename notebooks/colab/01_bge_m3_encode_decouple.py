"""Colab L4 / CLI entry script for offline FP16 BGE-M3 encoding, EB decoupling & dual export.

Usage (on Google Colab L4 with mounted Google Drive):
    python notebooks/colab/01_bge_m3_encode_decouple.py \
        --processed-dir /content/drive/MyDrive/MyPaper_SharedData/processed \
        --embeddings-dir /content/drive/MyDrive/MyPaper_SharedData/embeddings \
        --model BAAI/bge-m3 \
        --batch-size 128 \
        --checkpoint-every-firms 1000

Usage (local Mac CPU smoke test with deterministic synthetic encoder):
    .venv/bin/python notebooks/colab/01_bge_m3_encode_decouple.py \
        --processed-dir /tmp/mock_processed \
        --embeddings-dir /tmp/mock_embeddings \
        --mock-encoder
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repository root is importable when invoked as `python notebooks/colab/01_bge_m3_encode_decouple.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_pipeline.bge_m3_decouple import run_bge_m3_encode_and_decouple  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Colab L4 offline FP16 BGE-M3 encoding, Empirical Bayes decoupling & E1/C1-1 dual export."
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Directory containing master_firm_year_panel.parquet, 04_mda_segments.parquet, 04_kam_items.parquet.",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=str,
        default="data/embeddings",
        help="Target directory for shared_bge_m3_2017_2024.pt, checkpoints/, and mirrored panel_c1_div_mk.dta.",
    )
    parser.add_argument("--model", type=str, default="BAAI/bge-m3", help="HuggingFace model ID or local cache path.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (64 safe default; 128 when SDPA confirmed on L4 22.5GB).")
    parser.add_argument("--max-length", type=int, default=512, help="Max token length per MD&A paragraph / KAM item.")
    parser.add_argument(
        "--checkpoint-every-firms",
        type=int,
        default=500,
        help="Flush atomic Google Drive checkpoint every N unique companies (default: 500).",
    )
    parser.add_argument("--eb-m1", type=float, default=5.0, help="Stage-1 Empirical Bayes prior strength m1.")
    parser.add_argument("--eb-m2", type=float, default=5.0, help="Stage-2 Empirical Bayes prior strength m2.")
    parser.add_argument("--eb-eta", type=float, default=0.6, help="Stage-2 firm-vs-industry prior blend weight eta.")
    parser.add_argument(
        "--mock-encoder",
        action="store_true",
        help="Use deterministic CPU mock 1024-d encoder for instant smoke testing without downloading BGE-M3.",
    )
    args = parser.parse_args()

    res = run_bge_m3_encode_and_decouple(
        processed_dir=args.processed_dir,
        embeddings_dir=args.embeddings_dir,
        model_name_or_path=args.model,
        use_mock_encoder=args.mock_encoder,
        batch_size=args.batch_size,
        max_length=args.max_length,
        checkpoint_every_firms=args.checkpoint_every_firms,
        eb_m1=args.eb_m1,
        eb_m2=args.eb_m2,
        eb_eta=args.eb_eta,
    )
    c1_panel = res["c1_panel"]
    print("=" * 76)
    print("[BGE-M3 Encode & Orthogonal Decouple Complete]")
    print(f"  Storage Backend    : {res['storage_backend']}")
    print(f"  Checkpoint Stats   : {res['checkpoint_stats']}")
    print(f"  Train Mean Meta    : {res['mu_train_meta']}")
    print(f"  E1 Tensor Bundle   : {res['pt_path']}")
    print(f"  C1-1 Parquet Panel : {res['c1_parquet_path']} (N={len(c1_panel)})")
    print(f"  C1-1 Stata Panel   : {res['c1_dta_path']} (valid Div_MK={int(c1_panel['Div_MK'].notna().sum())})")
    print("=" * 76)


if __name__ == "__main__":
    main()
