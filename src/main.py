# ==================
# FILE: src/main.py
# ==================

from __future__ import annotations

import argparse
from src.eval_runner import run_eval
from src.retrieval_service import build_index as build_index_service
from src.retrieval_service import query_index


# ---------- core actions ----------

def build_index(config_path: str) -> None:
    result = build_index_service(config_path=config_path)

    print("✅ Index built successfully")
    print(f"- chunks: {result['chunks']}")
    print(f"- embeddings shape: {tuple(result['embeddings_shape'])}")


def answer_question(config_path: str, question: str, top_k: int, show_full: int) -> None:
    payload = query_index(
        config_path=config_path,
        question=question,
        top_k=top_k,
        show_full_first_n=show_full,
    )

    print(f"\nQuestion: {question}")
    print(f"Chunks ranked: {payload['chunks_ranked_total']}\n")

    for r in payload["top_results"]:
        i = r["rank"]
        print(
            f"{i}) {r['score_percent']:.0f}% — "
            f"(pdf_page {r['pdf_page']}, printed_page {r['printed_page']}) "
            f"[{r['chunk_id']}]"
        )

        text = r["text"]
        preview = text[:240].replace("\n", " ")
        print(preview + ("..." if len(text) > 240 else ""))
        print()

        if show_full > 0 and i <= show_full:
            print("--- FULL CHUNK TEXT ---")
            print(text)
            print("--- END FULL TEXT ---\n")


# ---------- CLI ----------

def main() -> None:
    p = argparse.ArgumentParser("pdf-retrieval-ranker-v2x")
    p.add_argument("--config", default="configs/config.yaml")

    p.add_argument("--build-index", action="store_true")
    p.add_argument("--eval", action="store_true")

    p.add_argument("--questions-file", default="data/questions.json")
    p.add_argument("--eval-out", default="outputs/eval_results.json")

    p.add_argument("--question", type=str)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--show-full", type=int, default=0)

    args = p.parse_args()

    if args.build_index:
        try:
            build_index(args.config)
        except (FileNotFoundError, ValueError) as exc:
            print(f"❌ {exc}")
        return

    if args.eval:
        try:
            run_eval(
                config_path=args.config,
                questions_path=args.questions_file,
                out_path=args.eval_out,
                top_k=args.top_k,
            )
            print(f"✅ Eval done -> {args.eval_out}")
        except (FileNotFoundError, ValueError) as exc:
            print(f"❌ {exc}")
        return

    if args.question:
        try:
            answer_question(args.config, args.question, args.top_k, args.show_full)
        except (FileNotFoundError, ValueError) as exc:
            print(f"❌ {exc}")
        return

    print("Nothing to do. Try:")
    print("  --build-index")
    print("  --question \"...\"")
    print("  --eval")


if __name__ == "__main__":
    main()
