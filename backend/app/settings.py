"""Application settings and local secret loading."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")
load_dotenv(ROOT / ".env")


def get_groq_api_key() -> str | None:
    """Read the project's key, falling back to app-level and workspace-level .env."""
    load_dotenv(APP_DIR / ".env")
    load_dotenv(ROOT / ".env")
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    parent_values = dotenv_values(ROOT.parent / ".env")
    parent_key = parent_values.get("GROQ_API_KEY")
    if parent_key:
        os.environ.setdefault("GROQ_API_KEY", parent_key)
    return parent_key
