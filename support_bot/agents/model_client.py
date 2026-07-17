from __future__ import annotations

from functools import lru_cache
from typing import Any

from support_bot.config import get_settings


@lru_cache(maxsize=1)
def get_model_client() -> Any:
    settings = get_settings()
    if not settings.api_key:
        raise RuntimeError("ZAI_API_KEY is missing. Add it to .env before running the live agent.")

    try:
        from langfuse.openai import OpenAI
    except Exception:
        from openai import OpenAI

    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.api_base,
        timeout=settings.model_timeout_seconds,
        max_retries=settings.model_max_retries,
    )
