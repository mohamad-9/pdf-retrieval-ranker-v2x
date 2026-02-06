from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import requests


@dataclass
class OllamaClientError(Exception):
    message: str

    def __str__(self) -> str:
        return self.message


def ollama_chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    timeout_s: int,
    temperature: float = 0.0,
) -> str:
    """
    Minimal Ollama /api/chat wrapper.
    Raises OllamaClientError on connection/API/parsing failures.
    """
    url = base_url.rstrip("/") + "/api/chat"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": float(temperature)},
    }

    try:
        resp = requests.post(url, json=payload, timeout=timeout_s)
    except requests.RequestException as exc:
        raise OllamaClientError(f"Ollama connection error: {exc}") from exc

    if resp.status_code != 200:
        raise OllamaClientError(f"Ollama API error: status={resp.status_code}, body={resp.text[:300]}")

    try:
        data = resp.json()
    except ValueError as exc:
        raise OllamaClientError("Ollama API returned invalid JSON.") from exc

    content = (((data or {}).get("message") or {}).get("content") or "").strip()
    if not content:
        raise OllamaClientError("Ollama API response missing assistant content.")
    return content
