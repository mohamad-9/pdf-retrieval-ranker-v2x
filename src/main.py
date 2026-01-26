# =========================
# FILE: src/main.py  (FULL)
# =========================
"""
main.py
Phase 1 - Retrieval-first RAG (CLI)

Capabilities:
- --hello               : sanity check config + PDF path
- --extract             : extract PDF text page-by-page
- --chunk               : run semantic chunking + previews
- --debug-boundaries    : explain WHY chunk boundaries happened
- --question            : rank ALL chunks against a question
- --top-k               : display-only (0 = show all)
- --show-full           : print full text for result N (0 = off)
- --find                : search for evidence substring in pages/base_units/chunks (debug tool)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.pdf_loader import load_pdf_pages
from src.chunker import build_base_units, semantic_chunk_with_debug
from src.ranker import rank_chunks


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="pdf-retrieval-ranker-v2x (Retrieval-first CLI)"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to config YAML",
    )

    # Step 1
    parser.add_argument("--hello", action="store_true")

    # Step 2
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--show-pages", type=int, default=3)

    # Step 3
    parser.add_argument("--chunk", action="store_true")
    parser.add_argument("--show-chunks", type=int, default=3)

    # Step 3.3 diagnostics
    parser.add_argument("--debug-boundaries", action="store_true")
    parser.add_argument("--max-boundaries", type=int, default=20)

    # Step 4 ranking
    parser.add_argument("--question", type=str, default="")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--show-full", type=int, default=0, help="Show full text for result N (0 = off)")

    # Step 5.3 evidence finder
    parser.add_argument("--find", type=str, default="", help="Search substring in pages/base_units/chunks")
    parser.add_argument("--find-limit", type=int, default=20, help="Max matches to print")

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = load_config(args.config)

    pdf_path = Path(cfg.pdf_path)

    # -------------------------
    # Step 1: sanity check
    # -------------------------
    if args.hello:
        print("✅ Hello test passed")
        print(f"Config path: {args.config}")
        print(f"PDF path: {cfg.pdf_path}")
        print(f"PDF exists? {pdf_path.exists()}")
        return

    # -------------------------
    # Step 2: PDF extraction
    # -------------------------
    if args.extract:
        pages = load_pdf_pages(cfg.pdf_path)

        print("✅ PDF extraction complete")
        print(f"Extracted pages (non-empty): {len(pages)}")

        for pt in pages[: max(0, args.show_pages)]:
            clean_text = pt.text[:300].replace("\n", " ")
            print(f"\n(page {pt.page_number}) {clean_text}...")

        return

    # -------------------------
    # Load PDF once (used by chunking & ranking)
    # -------------------------
    pages = load_pdf_pages(cfg.pdf_path)
    page_pairs = [(p.page_number, p.text) for p in pages]
    base_units = build_base_units(page_pairs)

    ch_cfg = cfg.raw["chunking"]
    e_cfg = cfg.raw["embeddings"]
    r_cfg = cfg.raw["retrieval"]

    # -------------------------
    # Step 3: semantic chunking (+ debug)
    # -------------------------
    chunks, events = semantic_chunk_with_debug(
        base_units=base_units,
        model_name=e_cfg["model_name"],
        threshold=ch_cfg["semantic_threshold"],
        chunk_size_words=ch_cfg["chunk_size_words"],
        min_chunk_words=ch_cfg["min_chunk_words"],
        lookback_window=ch_cfg["lookback_window"],
        normalize_embeddings=e_cfg["normalize_embeddings"],
    )

    # -------------------------
    # Step 5.3: Find evidence inside pipeline
    # -------------------------
    if args.find.strip():
        needle = args.find.strip().lower()
        limit = max(1, args.find_limit)

        print(f"\n🔎 Searching for: '{needle}' (limit {limit})")

        # 1) Search extracted pages
        page_hits = 0
        for p in pages:
            if needle in p.text.lower():
                page_hits += 1
                before = p.text.lower().split(needle, 1)[0]
                snippet = before[-80:].replace("\n", " ")
                print(f"- [PAGE HIT] page {p.page_number} ...{snippet}{needle}...")
                if page_hits >= limit:
                    break

        # 2) Search base units (sentences)
        unit_hits = 0
        for u in base_units:
            if needle in u.text.lower():
                unit_hits += 1
                print(f"- [UNIT HIT] page {u.page_number}: {u.text}")
                if unit_hits >= limit:
                    break

        # 3) Search chunks
        chunk_hits = 0
        for c in chunks:
            if needle in c.text.lower():
                chunk_hits += 1
                preview = c.text[:300].replace("\n", " ")
                print(f"- [CHUNK HIT] {c.chunk_id} page {c.page_number} (words {c.word_count})")
                print(f"  {preview}...")
                if chunk_hits >= limit:
                    break

        if page_hits == 0 and unit_hits == 0 and chunk_hits == 0:
            print("❌ No matches found in pages, base units, or chunks.")
        return

    # -------------------------
    # If user asked to chunk, print chunk info and exit
    # -------------------------
    if args.chunk:
        print("✅ Semantic chunking complete")
        print(f"Base units: {len(base_units)}")
        print(f"Chunks: {len(chunks)}")
        print(f"Threshold: {ch_cfg['semantic_threshold']}, lookback_window: {ch_cfg['lookback_window']}")
        print(f"Chunk size words: {ch_cfg['chunk_size_words']}, min_chunk_words: {ch_cfg['min_chunk_words']}")

        for i, c in enumerate(chunks[: max(0, args.show_chunks)], start=1):
            snippet = c.text[:300].replace("\n", " ")
            print(f"\n--- Chunk Preview {i} ---")
            print(f"{c.chunk_id} (page {c.page_number}, words {c.word_count})")
            print(f"{snippet}...")

        if args.debug_boundaries:
            print("\n=== Boundary events (why new chunks started) ===")
            for ev in events[: max(0, args.max_boundaries)]:
                if ev.reason == "semantic_drop":
                    print(f"- [semantic_drop] page={ev.page_number} sim={ev.similarity:.3f} next='{ev.preview_next_text}...'")
                else:
                    print(f"- [{ev.reason}] page={ev.page_number} next='{ev.preview_next_text}...'")
        return

    # -------------------------
    # Ranking (core retrieval + hybrid rerank bonus)
    # -------------------------
    if args.question.strip():
        ranked = rank_chunks(
            question=args.question.strip(),
            chunks=chunks,
            model_name=e_cfg["model_name"],
            metric=r_cfg["similarity_metric"],
            normalize_embeddings=e_cfg["normalize_embeddings"],
            batch_size=e_cfg["batch_size"],
            device=e_cfg["device"],
            normalize_to_percent=r_cfg["normalize_to_percent"],
        )

        print(f"\nQuestion: {args.question.strip()}")
        print(f"Chunks ranked: {len(ranked)}")

        # Display only
        top_k = args.top_k
        display = ranked if top_k == 0 else ranked[: max(0, top_k)]

        for i, rc in enumerate(display, start=1):
            c = rc.chunk
            snippet = c.text[:300].replace("\n", " ")
            print(f"\n{i}) {rc.score_percent:.0f}% — (page {c.page_number}) [{c.chunk_id}]")
            print(f"{snippet}...")

            if args.show_full == i:
                print("\n--- FULL CHUNK TEXT ---")
                print(c.text)
                print("--- END FULL TEXT ---")

        return

    # -------------------------
    # Default help
    # -------------------------
    print("Nothing to do. Try:")
    print("  python -m src.main --hello")
    print("  python -m src.main --extract --show-pages 3")
    print("  python -m src.main --chunk --show-chunks 3")
    print('  python -m src.main --find "February 1991" --find-limit 10')
    print('  python -m src.main --question "What is Python?" --top-k 5 --show-full 1')


if __name__ == "__main__":
    main()
