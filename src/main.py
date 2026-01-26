"""
main.py
Phase 1 - Step 2:
- Add PDF extraction CLI to confirm we can read and extract text correctly.

Next steps will add:
- semantic chunking
- embeddings
- ranking
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.pdf_loader import load_pdf_pages


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="pdf-retrieval-ranker-v2x (Retrieval-first)")
    p.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")

    # Step 1
    p.add_argument("--hello", action="store_true", help="Run a hello test and exit")

    # Step 2
    p.add_argument("--extract", action="store_true", help="Extract text from PDF and print a summary")
    p.add_argument("--show-pages", type=int, default=3, help="How many extracted pages to preview (default: 3)")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = load_config(args.config)

    pdf_path = Path(cfg.pdf_path)

    if args.hello:
        print("✅ Hello test passed")
        print(f"Config loaded from: {args.config}")
        print(f"PDF path from config: {cfg.pdf_path}")
        print(f"PDF exists? {pdf_path.exists()}")
        return

    if args.extract:
        pages = load_pdf_pages(cfg.pdf_path)

        print("✅ PDF extraction complete")
        print(f"PDF: {cfg.pdf_path}")
        print(f"Extracted pages (non-empty): {len(pages)}")

        # Preview first N pages
        preview_n = max(0, args.show_pages)
        for i, pt in enumerate(pages[:preview_n], start=1):
            snippet = pt.text[:300].replace("\n", " ")
            print(f"\n--- Preview {i} ---")
            print(f"(page {pt.page_number}) {snippet}...")
        return

    # Default message for now
    print("Phase 1 in progress.")
    print("Try:")
    print("  python -m src.main --hello")
    print("  python -m src.main --extract --show-pages 3")


if __name__ == "__main__":
    main()
