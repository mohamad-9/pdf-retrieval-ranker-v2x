from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.answer_builder import build_answer


_COMMAND_QUESTION_KEYS = ("command", "run", "terminal", "type", "enter", "exact command")
_COMMAND_PATTERNS = [
    re.compile(r"\bconda\s+create\b", re.IGNORECASE),
    re.compile(r"\bpip\s+install\b", re.IGNORECASE),
    re.compile(r"\bpython\s+-m\b", re.IGNORECASE),
    re.compile(r"\buvicorn\b", re.IGNORECASE),
]
_COMMAND_CUTOFF_PATTERNS = (
    re.compile(r"\s+\d+\.\s"),
    re.compile(r"\s+When\s"),
    re.compile(r"\s+To\s"),
    re.compile(r"\.\s+[A-Z]"),
    re.compile(r"\n"),
)


def _load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save_json(path: str, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_number_spacing(text: str) -> str:
    out = text
    prev = None
    while prev != out:
        prev = out
        out = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", out)
    return out


def normalize_answer(text: str) -> str:
    """
    Normalization used by EM/contains:
    - lowercase
    - collapse whitespace
    - strip punctuation except command-relevant /-_.=:
    """
    s = _normalize_number_spacing(text or "").lower()
    s = re.sub(r"[^a-z0-9\s/\-_.=:]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _load_questions(path: str) -> List[Dict[str, str]]:
    data = _load_json(path)
    if not isinstance(data, list):
        raise ValueError("questions file must be a JSON list")
    out: List[Dict[str, str]] = []
    for idx, item in enumerate(data, start=1):
        if isinstance(item, str):
            out.append({"id": f"Q{idx}", "question": item})
            continue
        if isinstance(item, dict) and "question" in item:
            out.append({"id": str(item.get("id", f"Q{idx}")), "question": str(item["question"])})
            continue
        raise ValueError("each question must be a string or object with a 'question' field")
    return out


def _is_command_question(question: str) -> bool:
    q = question.lower()
    return any(k in q for k in _COMMAND_QUESTION_KEYS) or bool(re.search(r"['\"][^'\"]+['\"]", question))


def _extract_command_from_text(text: str, window_size: int = 180) -> str:
    if not text:
        return ""
    text_norm = _normalize_number_spacing(text)
    best_start = None
    best_candidate = ""
    for pat in _COMMAND_PATTERNS:
        m = pat.search(text_norm)
        if not m:
            continue
        start = m.start()
        window = text_norm[start:start + window_size]
        stop = len(window)
        for cutoff in _COMMAND_CUTOFF_PATTERNS:
            cm = cutoff.search(window)
            if cm:
                stop = min(stop, cm.start())
        candidate = re.sub(r"\s+", " ", window[:stop]).strip().rstrip(" .;:")
        if not candidate:
            continue
        if best_start is None or start < best_start:
            best_start = start
            best_candidate = candidate
    return best_candidate


def make_answer_key(
    questions_path: str,
    answer_key_path: str,
    eval_path: str = "outputs/eval_results.json",
    overwrite: bool = False,
) -> bool:
    """
    Create answer-key skeleton. Returns True if written, False if skipped.
    """
    out_path = Path(answer_key_path)
    if out_path.exists() and not overwrite:
        return False

    questions = _load_questions(questions_path)
    eval_payload = _load_json(eval_path) if Path(eval_path).exists() else {"results": []}
    eval_results = eval_payload.get("results", []) if isinstance(eval_payload, dict) else []

    by_id: Dict[str, Dict[str, Any]] = {}
    by_question: Dict[str, Dict[str, Any]] = {}
    if isinstance(eval_results, list):
        for row in eval_results:
            if not isinstance(row, dict):
                continue
            qid = str(row.get("id", "") or "")
            qtext = str(row.get("question", "") or "")
            if qid:
                by_id[qid] = row
            if qtext:
                by_question[qtext] = row

    items: List[Dict[str, str]] = []
    for q in questions:
        qid = q["id"]
        qtext = q["question"]
        expected = ""
        match_type = "contains"
        notes = "TODO: fill manually"

        if _is_command_question(qtext):
            row = by_id.get(qid) or by_question.get(qtext) or {}
            top_results = row.get("top_results", []) if isinstance(row, dict) else []
            top_text = ""
            if isinstance(top_results, list) and top_results:
                first = top_results[0]
                if isinstance(first, dict):
                    top_text = str(first.get("text", ""))
            cmd = _extract_command_from_text(top_text)
            if cmd:
                expected = cmd
                match_type = "exact"
                notes = "auto-filled from top-ranked chunk command"

        items.append(
            {
                "id": qid,
                "question": qtext,
                "expected_answer": expected,
                "match_type": match_type,
                "notes": notes,
            }
        )

    _save_json(answer_key_path, items)
    return True


def _load_answer_key(path: str) -> Dict[str, Dict[str, str]]:
    data = _load_json(path)
    if not isinstance(data, list):
        raise ValueError("answer_key must be a JSON list")
    out: Dict[str, Dict[str, str]] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        qid = str(item.get("id", "") or "")
        if not qid:
            continue
        out[qid] = {
            "question": str(item.get("question", "") or ""),
            "expected_answer": str(item.get("expected_answer", "") or ""),
            "match_type": str(item.get("match_type", "contains") or "contains"),
            "notes": str(item.get("notes", "") or ""),
        }
    return out


def _predict_answer(config_path: str, question: str, k: int) -> Dict[str, Any]:
    # Import here so `--make-answer-key` works even when full runtime deps are absent.
    from src.retrieval_service import query_index

    retrieval = query_index(
        config_path=config_path,
        question=question,
        top_k=k,
        show_full_first_n=0,
    )
    built = build_answer(question, retrieval.get("top_results", []), max_citations=2)
    return {
        "question": question,
        "answer": built.get("answer", ""),
        "citations": built.get("citations", []),
        "confidence": built.get("confidence", "low"),
        "top_k": k,
        "top_results": retrieval.get("top_results", []),
    }


def _evaluate_for_k(
    config_path: str,
    questions: List[Dict[str, str]],
    answer_key: Dict[str, Dict[str, str]],
    k: int,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    total = len(questions)
    scored_total = 0
    em_hits = 0
    contains_hits = 0
    missing_citations = 0
    front_matter_hits = 0
    rel_total = 0
    rel_hits = 0

    for q in questions:
        qid = q["id"]
        qtext = q["question"]
        pred = _predict_answer(config_path=config_path, question=qtext, k=k)
        key = answer_key.get(qid, {})
        expected = key.get("expected_answer", "")
        match_type = key.get("match_type", "contains")

        pred_norm = normalize_answer(str(pred.get("answer", "")))
        exp_norm = normalize_answer(expected)
        exact = False
        contains = False
        if exp_norm:
            scored_total += 1
            exact = pred_norm == exp_norm
            contains = exp_norm in pred_norm
            if exact:
                em_hits += 1
            if contains:
                contains_hits += 1

        citations = pred.get("citations", [])
        has_citation = isinstance(citations, list) and len(citations) >= 1
        if not has_citation:
            missing_citations += 1

        top1_front = False
        if has_citation:
            first = citations[0]
            if isinstance(first, dict):
                top1_front = int(first.get("printed_page", 0)) < 1
        if top1_front:
            front_matter_hits += 1

        expected_in_cited_text: Optional[bool] = None
        if exp_norm and has_citation:
            chunk_text_by_id: Dict[str, str] = {}
            for tr in pred.get("top_results", []):
                if isinstance(tr, dict):
                    cid = str(tr.get("chunk_id", ""))
                    if cid:
                        chunk_text_by_id[cid] = str(tr.get("text", ""))

            cited_texts: List[str] = []
            for c in citations:
                if isinstance(c, dict):
                    cid = str(c.get("chunk_id", ""))
                    if cid in chunk_text_by_id:
                        cited_texts.append(chunk_text_by_id[cid])

            if cited_texts:
                rel_total += 1
                expected_in_cited_text = any(exp_norm in normalize_answer(t) for t in cited_texts)
                if expected_in_cited_text:
                    rel_hits += 1

        rows.append(
            {
                "id": qid,
                "question": qtext,
                "expected_answer": expected,
                "match_type": match_type,
                "predicted_answer": pred.get("answer", ""),
                "confidence": pred.get("confidence", "low"),
                "exact_match": exact if exp_norm else None,
                "contains_match": contains if exp_norm else None,
                "has_citation": has_citation,
                "top1_is_front_matter": top1_front,
                "expected_in_cited_text": expected_in_cited_text,
                "citations": citations,
            }
        )

    return {
        "k": k,
        "questions_total": total,
        "scored_questions": scored_total,
        "exact_match_rate": (em_hits / scored_total) if scored_total else 0.0,
        "contains_match_rate": (contains_hits / scored_total) if scored_total else 0.0,
        "missing_citation_rate": (missing_citations / total) if total else 0.0,
        "top1_front_matter_rate": (front_matter_hits / total) if total else 0.0,
        "expected_in_cited_text_rate": (rel_hits / rel_total) if rel_total else None,
        "rows": rows,
    }


def _print_console_report(per_k: List[Dict[str, Any]], k_values: List[int], total_questions: int) -> None:
    print("=== Answer Metrics ===")
    print(f"questions_total: {total_questions}")
    print(f"k_values: {k_values}")
    print("")
    for summary in per_k:
        print(f"K={summary['k']}")
        print(f"scored_questions: {summary['scored_questions']}")
        print(f"exact_match_rate: {summary['exact_match_rate']:.4f}")
        print(f"contains_match_rate: {summary['contains_match_rate']:.4f}")
        print(f"missing_citation_rate: {summary['missing_citation_rate']:.4f}")
        print(f"top1_front_matter_rate: {summary['top1_front_matter_rate']:.4f}")
        if summary["expected_in_cited_text_rate"] is not None:
            print(f"expected_in_cited_text_rate: {summary['expected_in_cited_text_rate']:.4f}")
        print("")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate deterministic /answer behavior")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--questions", default="data/questions.json")
    ap.add_argument("--answer-key", default="data/answer_key.json")
    ap.add_argument("--k", nargs="+", type=int, default=[5])
    ap.add_argument("--out", default="outputs/answer_eval_summary.json")
    ap.add_argument("--make-answer-key", action="store_true")
    ap.add_argument("--overwrite-answer-key", action="store_true")
    args = ap.parse_args()

    if args.make_answer_key:
        written = make_answer_key(
            questions_path=args.questions,
            answer_key_path=args.answer_key,
            overwrite=args.overwrite_answer_key,
        )
        if written:
            print(f"answer key written: {args.answer_key}")
        else:
            print(f"answer key exists, skipped: {args.answer_key}")
        return

    if not Path(args.answer_key).exists():
        raise FileNotFoundError(
            f"answer key not found: {args.answer_key}. Run with --make-answer-key to generate a skeleton."
        )

    questions = _load_questions(args.questions)
    answer_key = _load_answer_key(args.answer_key)
    k_values = sorted(set(int(k) for k in args.k if int(k) >= 1))
    if not k_values:
        raise ValueError("--k must contain at least one positive integer")

    per_k = [_evaluate_for_k(args.config, questions, answer_key, k) for k in k_values]
    payload = {
        "config_path": args.config,
        "questions_path": args.questions,
        "answer_key_path": args.answer_key,
        "k_values": k_values,
        "questions_total": len(questions),
        "results": per_k,
    }
    _save_json(args.out, payload)
    _print_console_report(per_k, k_values, len(questions))
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
