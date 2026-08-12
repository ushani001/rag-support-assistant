"""Thin wrapper around the Anthropic SDK client.

Kept as a single get_client() choke point so tests can monkeypatch it
without reaching into every module that needs to call Claude.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import settings


@lru_cache(maxsize=1)
def get_client():
    import anthropic

    return anthropic.Anthropic(api_key=settings.anthropic_api_key)
