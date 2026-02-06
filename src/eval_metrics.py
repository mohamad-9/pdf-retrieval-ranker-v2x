from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class AnswerKeyItem:
    id: str
    expected_chunk_ids: List[str]
    must_include_any: List[str]
    must_include_all: List[str]
    regex_any: List[str]


def _load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def load_answer_key(path: str) -> Dict[str, AnswerKeyItem]:
    data = _load_json(path)
    if not isinstance(data, list):
        raise ValueError("answer_key.json must be a JSON list of objects")

    out: Dict[str, AnswerKeyItem] = {}
    for item in data:
        if not isinstance(item, dict) or "id" not in item:
            raise ValueError("Each answer key item must be an object with an 'id'")

        qid = str(item["id"])
        out[qid] = AnswerKeyItem(
            id=qid,
            expected_chunk_ids=list(item.get("expected_chunk_ids", [])),
            must_include_any=list(item.get("must_include_any", [])),
            must_include_all=list(item.get("must_include_all", [])),
            regex_any=list(item.get("regex_any", [])),
        )
    return out


def _chunk_matches_key(chunk: Dict[str, Any], key: AnswerKeyItem) -> bool:
    chunk_id = str(chunk.get("chunk_id", ""))
    text = str(chunk.get("text", ""))

    if key.expected_chunk_ids and chunk_id in set(key.expected_chunk_ids):
        return True

    t = _norm(text)
    if key.must_include_all and all(_norm(x) in t for x in key.must_include_all):
        return True

    if key.must_include_any and any(_norm(x) in t for x in key.must_include_any):
        return True

    if key.regex_any:
        for pat in key.regex_any:
            if re.search(pat, text, flags=re.IGNORECASE):
                return True

    return False


def _hit_at_k(top_results: List[Dict[str, Any]], key: AnswerKeyItem, k: int) -> bool:
    k = max(1, k)
    for chunk in top_results[:k]:
        if _chunk_matches_key(chunk, key):
            return True
    return False


def _diagnostics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(results)
    if n == 0:
        return {}

    top1_front = 0
    top1_pdf_pages: List[int] = []
    top1_printed_pages: List[int] = []
    avg_gap = 0.0
    gap_count = 0

    for r in results:
        top = r.get("top_results", [])
        if not top:
            continue

        t1 = top[0]
        pp = int(t1.get("printed_page", 0))
        pdfp = int(t1.get("pdf_page", 0))

        top1_pdf_pages.append(pdfp)
        top1_printed_pages.append(pp)

        if pp < 1:
            top1_front += 1

        if len(top) >= 2:
            s1 = float(top[0].get("score_percent", 0.0))
            s2 = float(top[1].get("score_percent", 0.0))
            avg_gap += (s1 - s2)
            gap_count += 1

    def _avg(xs: List[int]) -> float:
        return sum(xs) / max(1, len(xs))

    return {
        "questions_total": n,
        "top1_front_matter_rate": top1_front / max(1, n),
        "top1_avg_pdf_page": _avg(top1_pdf_pages) if top1_pdf_pages else 0.0,
        "top1_avg_printed_page": _avg(top1_printed_pages) if top1_printed_pages else 0.0,
        "avg_top1_minus_top2_score_gap": (avg_gap / gap_count) if gap_count else 0.0,
    }


def compute_diagnostics(eval_path: str = "outputs/eval_results.json") -> Dict[str, Any]:
    """
    Deterministic diagnostics reader used by CLI and API.

    - Returns a dictionary of summary metrics.
    - Raises FileNotFoundError if the eval file is missing.
    - Raises ValueError if the structure is invalid.
    """
    path = Path(eval_path)
    if not path.exists():
        raise FileNotFoundError(f"Eval file not found: {eval_path}")

    payload = _load_json(eval_path)
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError("eval_results.json missing 'results' list")

    return _diagnostics(results)


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize retrieval eval_results.json")
    ap.add_argument("--eval", required=True, help="Path to outputs/eval_results.json")
    ap.add_argument("--answer-key", default="", help="Optional path to data/answer_key.json")
    ap.add_argument("--k", nargs="+", type=int, default=[1, 3, 5], help="K values for hit@k")
    args = ap.parse_args()

    payload = _load_json(args.eval)
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError("eval_results.json missing 'results' list")

    diag = _diagnostics(results)
    print("\n=== Diagnostics (works without answer key) ===")
    for k, v in diag.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    if not args.answer_key:
        print("\n(no answer key provided, so Hit@K is skipped)\n")
        return

    key = load_answer_key(args.answer_key)
    ks = sorted(set(int(x) for x in args.k if int(x) >= 1))
    hits = {k: 0 for k in ks}
    covered = 0
    missing_ids: List[str] = []

    for r in results:
        qid = str(r.get("id", "") or "")
        if not qid:
            continue

        if qid not in key:
            missing_ids.append(qid)
            continue

        covered += 1
        top = r.get("top_results", [])
        for k_val in ks:
            if _hit_at_k(top, key[qid], k_val):
                hits[k_val] += 1

    print("\n=== Accuracy (requires answer key) ===")
    print(f"covered_questions: {covered}/{len(results)}")
    for k_val in ks:
        rate = hits[k_val] / max(1, covered)
        print(f"hit@{k_val}: {hits[k_val]}/{covered} = {rate:.4f}")

    if missing_ids:
        uniq = sorted(set(missing_ids))
        print("\n(note) missing answer_key entries for ids:")
        print(", ".join(uniq[:30]) + (" ..." if len(uniq) > 30 else ""))
    print("")


if __name__ == "__main__":
    main()
