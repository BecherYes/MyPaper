"""CLI entry script for offline BGE-M3 encoding (or loading precomputed raw vectors), EB decoupling & dual export.

Recommended Decoupled Workflow (Colab Free T4 -> Local Mac/PC CPU):
    1. Run `notebooks/colab/01_bge_m3_encode_decouple.ipynb` on Colab T4 to produce
       `raw_mda_embs.npy` and `raw_kam_embs.npy`.
    2. Download them into `data/embeddings/` and run locally in seconds (zero GPU cost):
       python notebooks/colab/01_bge_m3_encode_decouple.py \
           --processed-dir data/processed \
           --embeddings-dir data/embeddings \
           --precomputed-raw-dir data/embeddings

Usage (all-in-one adaptive GPU/MPS/CPU encoding + decoupling):
    python notebooks/colab/01_bge_m3_encode_decouple.py \
        --processed-dir data/processed \
        --embeddings-dir data/embeddings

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
        description="Offline BGE-M3 encoding (or precomputed raw vector loading), EB decoupling & E1/C1-1 dual export."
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
    parser.add_argument(
        "--precomputed-raw-dir",
        type=str,
        default=None,
        help="Directory containing precomputed `raw_mda_embs.npy` and `raw_kam_embs.npy` from Colab Notebook (skips GPU encoding).",
    )
    parser.add_argument("--model", type=str, default="BAAI/bge-m3", help="HuggingFace model ID or local cache path.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (default: auto-selected by VRAM: 128 L4, 64 T4, 32 8GB/MPS, 16 4GB/CPU).",
    )
    parser.add_argument("--max-length", type=int, default=512, help="Max token length per MD&A paragraph / KAM item.")
    parser.add_argument(
        "--checkpoint-every-firms",
        type=int,
        default=500,
        help="Flush atomic checkpoint every N unique companies when encoding on-the-fly (default: 500).",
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
        precomputed_raw_dir=args.precomputed_raw_dir,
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
