"""Server configuration, overridable via environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Simulated per-token inference latency.
    token_delay_ms: int = 100
    # Default per-request cap on unacknowledged tokens (the sliding window).
    default_window: int = 16
    # Hard upper bound for a per-request window override.
    max_window: int = 1024
    # Hard upper bound for max_tokens per request.
    max_tokens_cap: int = 4096
    # Maximum number of concurrent generation sessions.
    max_sessions: int = 128
    # Maximum number of tokens retained per prompt in the shared cache.
    # Evicted positions are rebuilt deterministically on demand (recompute).
    prompt_cache_cap: int = 64

    @classmethod
    def from_env(cls) -> "Settings":
        def env_int(name: str, default: int) -> int:
            raw = os.getenv(name)
            return int(raw) if raw else default

        settings = cls(
            token_delay_ms=env_int("TOKEN_DELAY_MS", cls.token_delay_ms),
            default_window=env_int("DEFAULT_WINDOW", cls.default_window),
            max_window=env_int("MAX_WINDOW", cls.max_window),
            max_tokens_cap=env_int("MAX_TOKENS_CAP", cls.max_tokens_cap),
            max_sessions=env_int("MAX_SESSIONS", cls.max_sessions),
            prompt_cache_cap=env_int("PROMPT_CACHE_CAP", cls.prompt_cache_cap),
        )
        if settings.prompt_cache_cap < 1:
            raise ValueError(
                f"PROMPT_CACHE_CAP must be >= 1, got {settings.prompt_cache_cap}"
            )
        return settings
