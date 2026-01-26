"""
main.py
Phase 1 (Step 1): "Hello" CLI to confirm project wiring works.

Later steps will add:
- PDF extraction
- chunking
- embeddings
- ranking
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="pdf_retrieval_ranker_v2 (Phase 1: Retrieval CLI)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--hello", action="store_true", help="Run a hello test and exit")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    cfg = load_config(args.config)

    pdf_path = Path(cfg.pdf_path)

    if args.hello:
        print("✅ Hello test passed.")
        print(f"Config loaded from: {args.config}")
        print(f"PDF path in config: {cfg.pdf_path}")
        print(f"PDF exists? {pdf_path.exists()}")
        return

    # Default behavior for Step 1 (until we implement retrieval)
    print("This is Phase 1 Step 1 only.")
    print("Run: python -m src.main --hello")


if __name__ == "__main__":
    main()
