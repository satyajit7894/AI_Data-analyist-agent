"""Configuration and lightweight .env loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from a .env file without extra dependencies."""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the AI Data Analyst Agent."""

    gemini_api_key: str | None
    gemini_model: str
    max_tool_steps: int
    max_result_chars: int
    output_dir: Path
    charts_dir: Path
    reports_dir: Path
    sample_data_path: Path


def _get_secret(key: str, default: str = "") -> str:
    """Read a config value from env vars, falling back to Streamlit secrets if available."""
    val = os.getenv(key)
    if val is not None and val.strip():
        return val.strip()
    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass
    return default


def get_settings() -> Settings:
    """Build settings from environment variables (.env) or Streamlit secrets."""
    load_dotenv_file()
    output_dir = PROJECT_ROOT / "outputs"
    charts_dir = output_dir / "charts"
    reports_dir = output_dir / "reports"
    charts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_key = _get_secret("GEMINI_API_KEY", "")
    api_key = raw_key if raw_key and raw_key != "your_gemini_api_key_here" else None

    try:
        max_steps = int(_get_secret("MAX_TOOL_STEPS", "10"))
    except ValueError:
        max_steps = 10

    return Settings(
        gemini_api_key=api_key,
        gemini_model=_get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite",
        max_tool_steps=max(1, min(max_steps, 25)),
        max_result_chars=8000,
        output_dir=output_dir,
        charts_dir=charts_dir,
        reports_dir=reports_dir,
        sample_data_path=PROJECT_ROOT / "data" / "sample_sales.csv",
    )
