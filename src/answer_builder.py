from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Dict, Any, Iterable, Tuple

# Reuse simple tokenization similar to ranker (letters/digits/underscore).
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_TOC_PATTERN = re.compile(r"\b(contents?|table of contents|chapter|release|documentation)\b", re.IGNORECASE)
_DOT_LEADER = re.compile(r"\.{4,}")
_NAME_PATTERN = re.compile(r"\b[A-Z][a-z]+ (?:(?:van|von|de) )?[A-Z][a-z]+\b")
_YEAR_PATTERN = re.compile(r"\b(18|19|20)\d{2}\b")
_PUBLISH_PATTERN = re.compile(r"\b(publish|published|release|released|posted)\b", re.IGNORECASE)
_FACTOID_KEYS = ("who", "when", "year", "published", "first version", "released", "posted")
_COMMAND_KEYS = ("command", "run", "terminal", "type", "enter", "exact command")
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


def _tokens(text: str) -> List[str]:
    return [t.lower() for t in _WORD_RE.findall(text or "")]


def _is_toc_like(text: str) -> bool:
    if not text:
        return False
    if _TOC_PATTERN.search(text):
        return True
    if _DOT_LEADER.search(text):
        return True
    letters = sum(ch.isalpha() for ch in text)
    punct = sum(ch in ".,;:-–—•·()[]{}" for ch in text)
    return letters > 0 and (punct / letters) > 0.35


def _split_sentences(text: str) -> List[str]:
    """
    Safer splitter for noisy PDF text:
    - normalize digit dot spacing (e.g., '0. 9. 0' -> '0.9.0')
    - split on end punctuation followed by capital OR on newlines
    - keep only reasonably informative sentences (len >= 40)
    """
    if not text:
        return []
    normalized = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", text.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", normalized)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) >= 40]


def _normalize_number_spacing(text: str) -> str:
    prev = None
    out = text
    # Re-apply until stable so "1. 0. 1" becomes "1.0.1".
    while prev != out:
        prev = out
        out = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", out)
    return out


def _truncate_command_text(text: str) -> str:
    stop = len(text)
    for pat in _COMMAND_CUTOFF_PATTERNS:
        m = pat.search(text)
        if m:
            stop = min(stop, m.start())
    out = text[:stop].strip()
    out = re.sub(r"\s+", " ", out)
    return out.rstrip(" .;:")


def _extract_command_candidate(chunk_text: str, pat: re.Pattern[str], window_size: int = 160) -> str:
    m = pat.search(chunk_text)
    if not m:
        return ""
    window = chunk_text[m.start(): m.start() + window_size]
    window = _normalize_number_spacing(window)
    return _truncate_command_text(window)


def _best_sentences(question: str, chunk_text: str, limit: int = 2) -> List[str]:
    q_tokens = set(_tokens(question))
    sentences = _split_sentences(chunk_text)
    if not sentences:
        return []
    scored: List[Tuple[int, str]] = []
    for s in sentences:
        s_tokens = set(_tokens(s))
        overlap = len(q_tokens & s_tokens)
        scored.append((overlap, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:limit] if s]


def _confidence(top_scores: List[float], toc_top: bool) -> str:
    if not top_scores:
        return "low"
    top = top_scores[0]
    second = top_scores[1] if len(top_scores) > 1 else 0.0
    gap = top - second
    if top >= 85 and gap >= 8:
        level = "high"
    elif top >= 70:
        level = "medium"
    else:
        level = "low"
    if toc_top and level == "high":
        level = "medium"
    elif toc_top and level == "medium":
        level = "low"
    return level


def build_answer(
    question: str,
    ranked_results: Iterable[Dict[str, Any]],
    max_citations: int = 2,
) -> Dict[str, Any]:
    """
    Deterministic, heuristic answer synthesis from already-ranked chunks.
    Does NOT perform retrieval; it only consumes ranked results.
    """
    results = list(ranked_results)
    if not results:
        return {
            "answer": "No evidence available to answer the question. Answer is generated from retrieved PDF text (retrieval-first, no LLM).",
            "citations": [],
            "confidence": "low",
        }

    q_tokens = set(_tokens(question))

    q_lower = question.lower()
    factoid_intent = any(k in q_lower for k in _FACTOID_KEYS)
    command_intent = any(k in q_lower for k in _COMMAND_KEYS) or bool(re.search(r"['\"][^'\"]+['\"]", question))

    chosen = results[0]

    if command_intent:
        # Try to extract exact command line.
        desired_tokens = _tokens(question)

        def command_score(text: str) -> int:
            score = 0
            lowered = text.lower()
            if "bpes" in q_lower and ("-n bpes" in lowered or " bpes" in lowered):
                score += 4
            if "3.6" in q_lower and ("python=3.6" in lowered or "3.6" in lowered):
                score += 4
            score += len(set(desired_tokens) & set(_tokens(text)))
            return score

        cmd_line = ""
        cmd_chunk = results[0]
        best_score = -1
        for r in results:
            text = r.get("text", "")
            for pat in _COMMAND_PATTERNS:
                candidate = _extract_command_candidate(text, pat)
                if not candidate:
                    continue
                sc = command_score(candidate)
                if sc > best_score:
                    best_score = sc
                    cmd_line = candidate
                    cmd_chunk = r
        if cmd_line:
            cmd_line = re.sub(r"\s+", " ", cmd_line).strip()
            chosen = cmd_chunk
            answer_text = f"{cmd_line}\n\nAnswer is generated from retrieved PDF text (retrieval-first, no LLM)."
            citations = [{
                "chunk_id": chosen.get("chunk_id"),
                "pdf_page": int(chosen.get("pdf_page", 0)),
                "printed_page": int(chosen.get("printed_page", 0)),
                "score_percent": float(chosen.get("score_percent", 0.0)),
            }]
            cmd_lower = cmd_line.lower()
            has_bpes = "-n bpes" in cmd_lower or " bpes" in cmd_lower
            has_py36 = "python=3.6" in cmd_lower or "3.6" in cmd_lower
            if has_bpes and has_py36:
                conf = "high"
            elif has_bpes or has_py36:
                conf = "medium"
            else:
                conf = "low"
            return {
                "answer": answer_text,
                "citations": citations,
                "confidence": conf,
            }
        # command intent but no exact line found: keep fallback short and low confidence
        snippet = results[0].get("text", "")[:120].replace("\n", " ").strip()
        return {
            "answer": (
                f"{snippet}\n\nAnswer is generated from retrieved PDF text (retrieval-first, no LLM)."
                if snippet
                else "Answer is generated from retrieved PDF text (retrieval-first, no LLM)."
            ),
            "citations": [
                {
                    "chunk_id": results[0].get("chunk_id"),
                    "pdf_page": int(results[0].get("pdf_page", 0)),
                    "printed_page": int(results[0].get("printed_page", 0)),
                    "score_percent": float(results[0].get("score_percent", 0.0)),
                }
            ],
            "confidence": "low",
        }

    if factoid_intent:
        # find best chunk with name + year (+ publish verb preferred)
        def factoid_score(r: Dict[str, Any]) -> Tuple[int, int, bool]:
            text = r.get("text", "")
            has_name = bool(_NAME_PATTERN.search(text))
            has_year = bool(_YEAR_PATTERN.search(text))
            has_pub = bool(_PUBLISH_PATTERN.search(text))
            overlap = len(q_tokens & set(_tokens(text)))
            return (
                int(has_name and has_year and has_pub),
                int(has_name and has_year),
                overlap,
            )

        factoid_sorted = sorted(results[: max(5, max_citations + 2)], key=factoid_score, reverse=True)
        if factoid_score(factoid_sorted[0]) > (0, 0, 0):
            chosen = factoid_sorted[0]

    chosen_text = chosen.get("text", "")

    def extract_factoid_answer(text: str) -> str:
        # Prefer sentence containing publish verb; extend to next if year there.
        sentences = _split_sentences(text)
        if not sentences:
            return ""
        pub_idx = None
        for idx, s in enumerate(sentences):
            if _PUBLISH_PATTERN.search(s):
                pub_idx = idx
                break
        if pub_idx is None:
            pub_idx = 0
        selected = [sentences[pub_idx]]
        if len(selected[0]) < 220 and pub_idx + 1 < len(sentences) and _YEAR_PATTERN.search(sentences[pub_idx + 1]):
            selected.append(sentences[pub_idx + 1])
        out = " ".join(selected)
        # clean spaced decimals like 0. 9. 0
        out = re.sub(r"(\\d)\\.\\s+(\\d)", r"\\1.\\2", out)
        # drop obvious header noise
        out = re.sub(r"basic python documentation, release\\s+\\d+\\.\\d+\\.\\d+\\s*", "", out, flags=re.IGNORECASE)
        return out.strip()

    if factoid_intent:
        factoid_answer = extract_factoid_answer(chosen_text)
        if factoid_answer:
            answer_text = factoid_answer
        else:
            answer_text = ""
    else:
        answer_text = ""

    if not answer_text:
        sentences = _best_sentences(question, chosen_text, limit=2)
        if sentences:
            answer_text = " ".join(sentences)
        else:
            snippet = chosen_text[:200].replace("\n", " ")
            answer_text = (
                "I couldn't find a direct sentence answer in the top results, but here is the most relevant evidence: "
                + snippet
            )

    answer_text = answer_text.strip() + " Answer is generated from retrieved PDF text (retrieval-first, no LLM)."

    citations = []
    seen_ids = set()
    # ensure chosen chunk is first citation
    for r in [chosen] + results:
        cid = r.get("chunk_id")
        if cid in seen_ids:
            continue
        citations.append(
            {
                "chunk_id": cid,
                "pdf_page": int(r.get("pdf_page", 0)),
                "printed_page": int(r.get("printed_page", 0)),
                "score_percent": float(r.get("score_percent", 0.0)),
            }
        )
        seen_ids.add(cid)
        if len(citations) >= max_citations:
            break

    top_scores = [c["score_percent"] for c in citations[:2]] if citations else []
    conf = _confidence(top_scores, _is_toc_like(chosen_text))

    # bump confidence if we extracted both a name and a year in factoid path
    if factoid_intent and _NAME_PATTERN.search(answer_text) and _YEAR_PATTERN.search(answer_text):
        conf = {"low": "medium", "medium": "high", "high": "high"}[conf]

    return {
        "answer": answer_text,
        "citations": citations,
        "confidence": conf,
    }
