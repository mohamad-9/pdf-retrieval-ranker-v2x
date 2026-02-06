from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple


def build_system_prompt() -> str:
    return (
        "You are a retrieval-grounded assistant. "
        "Use only the provided context blocks. "
        "If the answer is not present in the provided context, set answer to "
        "'Not found in the provided document.' "
        "Answer must be a complete sentence, not a section heading. "
        "For who/year questions: if context contains a person name and year, include both; "
        "otherwise set answer to 'Not found in the provided document.' and confidence to 'low'. "
        "Return STRICT JSON only with this schema: "
        "{\"answer\":\"<final answer>\",\"bullets\":[\"...\"],\"confidence\":\"high|medium|low\"}. "
        "Do not include markdown or extra text."
    )


def _format_context_block(chunk: Dict[str, object]) -> str:
    return (
        f"[chunk_id={chunk.get('chunk_id')}; printed_page={chunk.get('printed_page')}; pdf_page={chunk.get('pdf_page')}]\n"
        f"{chunk.get('text', '')}"
    )


def _requested_item_count(question: str) -> Optional[int]:
    q = question.lower()
    m = re.search(r"\b(\d+)\b\s+(items|advantages|reasons|steps|points|ways|things)\b", q)
    if m:
        return int(m.group(1))

    word_to_num = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    m2 = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\b\s+(items|advantages|reasons|steps|points|ways|things)\b", q)
    if m2:
        return word_to_num[m2.group(1)]
    return None


def _is_who_year_question(question: str) -> bool:
    q = question.lower()
    return "who" in q and ("year" in q or "when" in q)


def build_user_prompt(question: str, ranked_chunks: List[Dict[str, object]], max_context_chars: int) -> Tuple[str, List[str]]:
    """
    Build prompt with context truncation and return used chunk ids for tracing.
    """
    blocks: List[str] = []
    used_chunk_ids: List[str] = []
    total = 0

    for chunk in ranked_chunks:
        block = _format_context_block(chunk).strip()
        if not block:
            continue
        extra = len(block) + 2
        if blocks and total + extra > max_context_chars:
            break
        if not blocks and len(block) > max_context_chars:
            block = block[:max_context_chars]
        blocks.append(block)
        total += len(block) + 2
        used_chunk_ids.append(str(chunk.get("chunk_id", "")))

    ctx = "\n\n".join(blocks)
    n_items = _requested_item_count(question)
    if n_items is not None:
        item_instruction = (
            f"If the question asks for {n_items} items, return EXACTLY {n_items} bullets. "
            "Prefer items from numbered/bulleted lists in context. "
            "If fewer than requested are present, say so in answer and set confidence to low."
        )
    else:
        item_instruction = (
            "When the question asks for a list, prefer numbered/bulleted items from context. "
            "If requested items are missing, say so and lower confidence."
        )
    who_year_instruction = ""
    if _is_who_year_question(question):
        who_year_instruction = (
            "- This is a who/year factoid question. Include a person name and a year if present in context. "
            "If either is missing in context, answer must be Not found in the provided document. and confidence low.\n"
        )

    prompt = (
        f"Question:\n{question}\n\n"
        f"Context:\n{ctx}\n\n"
        f"Instructions:\n"
        f"- {item_instruction}\n"
        f"{who_year_instruction}"
        f"- Use only provided context.\n"
        f"- Output STRICT JSON only with keys: answer, bullets, confidence."
    )
    return prompt, used_chunk_ids


def build_messages(question: str, ranked_chunks: List[Dict[str, object]], max_context_chars: int) -> Tuple[List[Dict[str, str]], List[str]]:
    user_prompt, used_chunk_ids = build_user_prompt(
        question=question,
        ranked_chunks=ranked_chunks,
        max_context_chars=max_context_chars,
    )
    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": user_prompt},
    ]
    return messages, used_chunk_ids
