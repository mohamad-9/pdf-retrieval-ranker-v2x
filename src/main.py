# =========================
# FILE: src/main.py  (FULL)
# =========================
"""
main.py
Phase 1 - Retrieval-first RAG (CLI)

Key rule:
- Retrieval ranks ALL chunks always.
- top_k affects DISPLAY and EVAL SAVING only.

Modes:
- --hello
- --extract
- --chunk (+ --debug-boundaries)
- --find
- --question (single question ranking)
- --eval (batch questions -> outputs/eval_results.json with FULL top-k chunks)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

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

    # Step 5 evidence finder
    parser.add_argument("--find", type=str, default="", help="Search substring in pages/base_units/chunks")
    parser.add_argument("--find-limit", type=int, default=20, help="Max matches to print")

    # Step 6 evaluation (batch)
    parser.add_argument("--eval", action="store_true", help="Run batch retrieval and save top-k FULL chunks")
    parser.add_argument("--questions", type=str, default="tests/questions.json", help="Path to questions.json")
    parser.add_argument("--save", type=str, default="outputs/eval_results.json", help="Where to save eval JSON")

    return parser


def _load_questions_simple(path: str) -> List[str]:
    """
    Accepts:
    [
      {"question": "..."},
      {"question": "..."}
    ]
    Or:
    ["...", "..."]   (we also allow this)
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Questions file not found: {path}")

    data = json.loads(p.read_text(encoding="utf-8"))

    questions: List[str] = []
    if isinstance(data, list):
        for i, item in enumerate(data, start=1):
            if isinstance(item, str):
                questions.append(item.strip())
            elif isinstance(item, dict) and "question" in item:
                questions.append(str(item["question"]).strip())
            else:
                raise ValueError(
                    f"Invalid questions.json item at index {i-1}. Must be a string or an object with 'question'."
                )
    else:
        raise ValueError("questions.json must be a JSON array (list).")

    questions = [q for q in questions if q]
    if not questions:
        raise ValueError("questions.json contains no valid questions.")
    return questions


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
    # Load PDF once (used by chunking & ranking & eval)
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
    # Step 5: Find evidence inside pipeline
    # -------------------------
    if args.find.strip():
        needle = args.find.strip().lower()
        limit = max(1, args.find_limit)

        print(f"\n🔎 Searching for: '{needle}' (limit {limit})")

        page_hits = 0
        for p in pages:
            if needle in p.text.lower():
                page_hits += 1
                before = p.text.lower().split(needle, 1)[0]
                snippet = before[-80:].replace("\n", " ")
                print(f"- [PAGE HIT] page {p.page_number} ...{snippet}{needle}...")
                if page_hits >= limit:
                    break

        unit_hits = 0
        for u in base_units:
            if needle in u.text.lower():
                unit_hits += 1
                print(f"- [UNIT HIT] page {u.page_number}: {u.text}")
                if unit_hits >= limit:
                    break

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
    # Step 3 output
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
    # Step 6: Evaluation mode (batch -> save FULL top-k)
    # -------------------------
    if args.eval:
        questions = _load_questions_simple(args.questions)
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        top_k = args.top_k if args.top_k and args.top_k > 0 else 10

        print(f"🧪 Running batch retrieval: {args.questions}")
        print(f"Questions: {len(questions)}")
        print(f"Saving FULL top-{top_k} chunks to: {save_path}")

        all_results: List[Dict[str, Any]] = []

        for idx, q in enumerate(questions, start=1):
            ranked = rank_chunks(
                question=q,
                chunks=chunks,
                model_name=e_cfg["model_name"],
                metric=r_cfg["similarity_metric"],
                normalize_embeddings=e_cfg["normalize_embeddings"],
                batch_size=e_cfg["batch_size"],
                device=e_cfg["device"],
                normalize_to_percent=r_cfg["normalize_to_percent"],
            )

            top_list = ranked[:top_k]

            print(f"\n[{idx}/{len(questions)}] Q: {q}")
            if top_list:
                top1 = top_list[0]
                print(f"Top-1: {top1.score_percent:.0f}% — (page {top1.chunk.page_number}) [{top1.chunk.chunk_id}]")
            else:
                print("Top-1: (no chunks)")

            # Save FULL text for each of top-k
            saved_top_k: List[Dict[str, Any]] = []
            for r_i, rc in enumerate(top_list, start=1):
                saved_top_k.append(
                    {
                        "rank": r_i,
                        "score_percent": rc.score_percent,
                        "page": rc.chunk.page_number,
                        "chunk_id": rc.chunk.chunk_id,
                        "text": rc.chunk.text,  # FULL TEXT
                    }
                )

            all_results.append(
                {
                    "question": q,
                    "chunks_ranked_total": len(ranked),
                    "top_k": top_k,
                    "top_results": saved_top_k,
                }
            )

        output = {
            "config": {
                "pdf_path": cfg.pdf_path,
                "embedding_model": e_cfg["model_name"],
                "chunking": {
                    "threshold": ch_cfg["semantic_threshold"],
                    "chunk_size_words": ch_cfg["chunk_size_words"],
                    "min_chunk_words": ch_cfg["min_chunk_words"],
                    "lookback_window": ch_cfg["lookback_window"],
                },
                "retrieval": {
                    "metric": r_cfg["similarity_metric"],
                    "normalize_embeddings": e_cfg["normalize_embeddings"],
                    "normalize_to_percent": r_cfg["normalize_to_percent"],
                },
            },
            "results": all_results,
        }

        save_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n==============================")
        print(f"✅ Batch retrieval done. Saved: {save_path}")
        print("==============================")
        return

    # -------------------------
    # Step 4: single question ranking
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
    print('  python -m src.main --eval --questions tests/questions.json --top-k 10 --save outputs/eval_results.json')
    print('  python -m src.main --question "What is Python?" --top-k 10 --show-full 1')


if __name__ == "__main__":
    main()
