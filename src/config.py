"""
config.py
Loads YAML config + .env variables.

Phase 1:
- We only need YAML config for retrieval settings.
- .env exists for future DB / HF tokens (not used yet).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv


DEFAULT_CONFIG_PATH = "configs/config.yaml"


@dataclass(frozen=True)
class AppConfig:
    """Simple strongly-typed wrapper around our YAML dict."""
    raw: Dict[str, Any]

    @property
    def pdf_path(self) -> str:
        return self.raw["data"]["pdf_path"]


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> AppConfig:
    """
    Load .env first (for future use), then load YAML config.
    """
    load_dotenv()  # reads .env if present (LOCAL ONLY)
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError("config.yaml must load into a dictionary (mapping).")

    return AppConfig(raw=data)
