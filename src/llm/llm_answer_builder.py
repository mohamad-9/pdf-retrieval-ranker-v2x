from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from src.answer_builder import build_answer
from src.config import Settings
from src.llm.ollama_client import OllamaClientError, ollama_chat
from src.llm.prompting import build_messages


_YEAR_RE = re.compile(r"\b(18|19|20)\d{2}\b")
_NAME_RE = re.compile(r"\b[A-Z][a-z]+ (?:(?:van|von|de) )?[A-Z][a-z]+\b")
_COMMAND_RE = re.compile(r"\b(conda\s+create|pip\s+install|python\s+-m|uvicorn)\b[^\n]*", re.IGNORECASE)
_HEADING_LIKE_RE = re.compile(r"^\s*\d+(?:\s*\.\s*\d+)*\s+\w+")


def _citations_from_chunks(ranked_chunks: List[Dict[str, Any]], used_chunk_ids: List[str]) -> List[Dict[str, Any]]:
    used = set(used_chunk_ids)
    citations: List[Dict[str, Any]] = []
    for chunk in ranked_chunks:
        cid = str(chunk.get("chunk_id", ""))
        if used and cid not in used:
            continue
        citations.append(
            {
                "chunk_id": cid,
                "pdf_page": int(chunk.get("pdf_page", 0)),
                "printed_page": int(chunk.get("printed_page", 0)),
                "score_percent": float(chunk.get("score_percent", 0.0)),
            }
        )
    if not citations and ranked_chunks:
        top = ranked_chunks[0]
        citations.append(
            {
                "chunk_id": str(top.get("chunk_id", "")),
                "pdf_page": int(top.get("pdf_page", 0)),
                "printed_page": int(top.get("printed_page", 0)),
                "score_percent": float(top.get("score_percent", 0.0)),
            }
        )
    return citations


def _answer_has_key_factoid(answer: str, top_text: str) -> bool:
    answer_l = answer.lower()

    year_match = _YEAR_RE.search(top_text)
    if year_match:
        return year_match.group(0) in answer

    cmd_match = _COMMAND_RE.search(top_text)
    if cmd_match:
        cmd = re.sub(r"\s+", " ", cmd_match.group(0).strip().lower())
        return cmd[:40] in re.sub(r"\s+", " ", answer_l)

    name_match = _NAME_RE.search(top_text)
    if name_match:
        return name_match.group(0).lower() in answer_l

    return False


def _confidence(answer: str, ranked_chunks: List[Dict[str, Any]]) -> str:
    if not ranked_chunks:
        return "low"
    top_score = float(ranked_chunks[0].get("score_percent", 0.0))
    top_text = str(ranked_chunks[0].get("text", ""))

    if top_score >= 90.0 and _answer_has_key_factoid(answer, top_text):
        return "high"
    if top_score >= 75.0:
        return "medium"
    return "low"


def _is_who_year_question(question: str) -> bool:
    q = question.lower()
    return "who" in q and ("year" in q or "when" in q)


def _contains_key_factoid(text: str) -> bool:
    return bool(_YEAR_RE.search(text) or _NAME_RE.search(text) or _COMMAND_RE.search(text))


def _has_name_and_year(text: str) -> bool:
    return bool(_NAME_RE.search(text) and _YEAR_RE.search(text))


def _looks_like_heading(answer: str) -> bool:
    text = answer.strip()
    if not text or "\n" in text:
        return False
    return bool(_HEADING_LIKE_RE.match(text))


def _is_valid_llm_answer(question: str, answer: str, top_text: str) -> bool:
    cleaned = answer.strip()
    if len(cleaned) < 12 or _looks_like_heading(cleaned):
        return False

    if _contains_key_factoid(top_text) and not _answer_has_key_factoid(cleaned, top_text):
        return False

    # For who/year factoids, require both entities when the top evidence has both.
    if _is_who_year_question(question) and _has_name_and_year(top_text):
        if not _has_name_and_year(cleaned):
            return False

    return True


def _fallback_payload(question: str, ranked_chunks: List[Dict[str, Any]], cfg: Settings) -> Dict[str, Any]:
    fallback = build_answer(question, ranked_chunks, max_citations=2)
    return {
        "answer": fallback.get("answer", "Not found in the provided document."),
        "citations": fallback.get("citations", []),
        "confidence": "low",
        "llm": {"provider": cfg.llm_provider, "model": cfg.llm_model},
        "llm_used": False,
    }


def _extract_json_payload(text: str) -> Dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw:
        return None

    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.replace("json\n", "", 1).strip()

    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except ValueError:
        pass

    def _try_repair_json(candidate: str) -> Dict[str, Any] | None:
        repaired = candidate
        # Common malformed key pattern from local models: `, bullets":` (missing opening quote).
        repaired = re.sub(r'([,{]\s*)([A-Za-z_][A-Za-z0-9_]*)"\s*:', r'\1"\2":', repaired)
        # Unquoted object keys: confidence: "high"
        repaired = re.sub(r'([,{]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', repaired)
        # Remove trailing commas before closing braces/brackets.
        repaired = re.sub(r',\s*([}\]])', r'\1', repaired)
        try:
            payload = json.loads(repaired)
            return payload if isinstance(payload, dict) else None
        except ValueError:
            return None

    repaired_payload = _try_repair_json(raw)
    if repaired_payload is not None:
        return repaired_payload

    # Fallback: parse the first JSON object substring.
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        snippet = raw[start:end + 1]
        repaired_snippet = _try_repair_json(snippet)
        if repaired_snippet is not None:
            return repaired_snippet
        try:
            data = json.loads(snippet)
            return data if isinstance(data, dict) else None
        except ValueError:
            return None
    return None


def _normalize_confidence(conf: Any) -> str | None:
    if not isinstance(conf, str):
        return None
    c = conf.strip().lower()
    if c in {"high", "medium", "low"}:
        return c
    return None


def _compose_answer_text(payload: Dict[str, Any]) -> str:
    bullets = payload.get("bullets", [])
    if isinstance(bullets, list):
        clean_bullets = [str(b).strip() for b in bullets if str(b).strip()]
        if clean_bullets:
            return "\n".join(clean_bullets)
    answer = str(payload.get("answer", "")).strip()
    return answer if answer else "Not found in the provided document."


def build_llm_answer(question: str, ranked_chunks: List[Dict[str, Any]], cfg: Settings) -> Dict[str, Any]:
    """
    Optional LLM-based answer synthesis.
    Falls back to deterministic answer if LLM is disabled or unavailable.
    """
    if not ranked_chunks:
        return {
            "answer": "Not found in the provided document.",
            "citations": [],
            "confidence": "low",
            "llm": {"provider": cfg.llm_provider, "model": cfg.llm_model},
            "llm_used": False,
        }

    if not cfg.llm_enabled or cfg.llm_provider.lower() != "ollama":
        return _fallback_payload(question, ranked_chunks, cfg)

    try:
        messages, used_chunk_ids = build_messages(
            question=question,
            ranked_chunks=ranked_chunks,
            max_context_chars=cfg.llm_max_context_chars,
        )
        llm_text = ollama_chat(
            base_url=cfg.llm_base_url,
            model=cfg.llm_model,
            messages=messages,
            timeout_s=cfg.llm_timeout_s,
            temperature=cfg.llm_temperature,
        ).strip()
        parsed = _extract_json_payload(llm_text)
        if not parsed:
            return _fallback_payload(question, ranked_chunks, cfg)

        final_answer = _compose_answer_text(parsed)
        top_text = str(ranked_chunks[0].get("text", ""))
        if not _is_valid_llm_answer(question, final_answer, top_text):
            return _fallback_payload(question, ranked_chunks, cfg)

        citations = _citations_from_chunks(ranked_chunks, used_chunk_ids)
        conf = _normalize_confidence(parsed.get("confidence")) or _confidence(final_answer, ranked_chunks)
        return {
            "answer": final_answer,
            "citations": citations,
            "confidence": conf,
            "llm": {"provider": cfg.llm_provider, "model": cfg.llm_model},
            "llm_used": True,
        }
    except OllamaClientError:
        return _fallback_payload(question, ranked_chunks, cfg)
