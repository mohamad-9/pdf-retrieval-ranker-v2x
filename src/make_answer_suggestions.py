from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from src.answer_service import answer_question


def _load_questions(path: str) -> List[Dict[str, str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("questions file must be a JSON list")

    out: List[Dict[str, str]] = []
    for idx, item in enumerate(data, start=1):
        if isinstance(item, str):
            out.append({"id": f"Q{idx}", "question": item})
        elif isinstance(item, dict) and "question" in item:
            out.append(
                {
                    "id": str(item.get("id", f"Q{idx}")),
                    "question": str(item["question"]),
                }
            )
        else:
            raise ValueError("each question must be a string or object with a 'question' field")
    return out


def _save_json(path: str, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def make_answer_suggestions(
    config_path: str,
    questions_path: str,
    out_path: str,
    top_k: int,
) -> Dict[str, Any]:
    questions = _load_questions(questions_path)

    suggestions: List[Dict[str, Any]] = []
    for q in questions:
        ans = answer_question(
            config_path=config_path,
            question=q["question"],
            top_k=top_k,
        )
        suggestions.append(
            {
                "id": q["id"],
                "question": q["question"],
                "suggested_answer": ans["answer"],
                "citations": ans["citations"],
                "confidence": ans["confidence"],
            }
        )

    payload = {
        "config_path": config_path,
        "questions_path": questions_path,
        "top_k": top_k,
        "count": len(suggestions),
        "results": suggestions,
    }
    _save_json(out_path, payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate answer suggestions without running FastAPI")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--questions", default="data/questions.json")
    ap.add_argument("--out", default="outputs/answer_suggestions.json")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    if args.top_k < 1:
        raise ValueError("--top-k must be >= 1")

    payload = make_answer_suggestions(
        config_path=args.config,
        questions_path=args.questions,
        out_path=args.out,
        top_k=args.top_k,
    )
    print(f"saved: {args.out} ({payload['count']} suggestions)")


if __name__ == "__main__":
    main()
