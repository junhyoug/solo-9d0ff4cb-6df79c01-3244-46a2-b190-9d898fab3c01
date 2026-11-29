"""Request/response schemas for the resumable inference API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CreateGenerationRequest(BaseModel):
    # Client-supplied idempotency key.  Reconnecting clients re-attach by
    # posting the same request_id again.  If omitted the server mints one.
    request_id: str | None = Field(default=None, min_length=1, max_length=128)
    prompt: str = Field(min_length=1, max_length=8192)
    max_tokens: int = Field(ge=1, description="generation limit for this request")
    max_unacked: int | None = Field(
        default=None,
        ge=1,
        description="per-request cap on unacknowledged tokens; server default if omitted",
    )


class TokenOut(BaseModel):
    seq: int
    text: str


class SessionState(BaseModel):
    request_id: str
    status: Literal["running", "paused", "completed"]
    prompt: str
    max_tokens: int
    max_unacked: int
    generated_seq: int = Field(description="highest token generated so far")
    returned_seq: int = Field(description="highest token ever sent to a client")
    acked_seq: int = Field(description="cumulative client confirmation position")
    unacked: int
    done: bool
    model_steps: int = Field(
        description="real model advances charged to this session (incl. recompute)"
    )
    recompute_steps: int = Field(
        description="model advances spent rebuilding evicted cached tokens"
    )
    produced_steps: int = Field(
        description="tokens this session itself produced at the cache frontier"
    )
    cache_hits: int = Field(
        description="tokens served directly from the shared cache (zero model work)"
    )
    cache_head_seq: int = Field(
        description="highest sequence produced into the prompt's shared cache"
    )
    cache_base_seq: int = Field(
        description="sequence of the last position evicted from the shared cache"
    )
    cache_capacity: int = Field(description="configured token capacity of the cache")


class TokensResponse(BaseModel):
    request_id: str
    status: Literal["running", "paused", "completed"]
    done: bool
    start_seq: int = Field(description="first unacknowledged sequence number")
    end_seq: int = Field(description="highest sequence number in this response")
    tokens: list[TokenOut]
    model_steps: int
    recompute_steps: int
    produced_steps: int
    cache_hits: int


class AckRequest(BaseModel):
    upto_seq: int = Field(
        ge=0, description="cumulative ack: every token up to and including this seq"
    )


class AckResponse(BaseModel):
    request_id: str
    acked_seq: int
    status: Literal["running", "paused", "completed"]
    unacked: int
    done: bool


class PromptCacheStats(BaseModel):
    prompt: str
    active_sessions: int
    head_seq: int
    base_seq: int
    cached_tokens: int
    capacity: int
    produced_steps: int = Field(description="frontier model advances (one per distinct token)")
    recompute_steps: int = Field(description="model advances spent on eviction rebuilds")
    recompute_tokens: int = Field(description="number of evicted tokens that were rebuilt")
    cache_hits: int
    model_steps: int = Field(description="produced_steps + recompute_steps")


class CacheTotals(BaseModel):
    active_caches: int
    active_sessions: int
    produced_steps: int
    recompute_steps: int
    recompute_tokens: int
    cache_hits: int
    model_steps: int = Field(
        description="actual total model advances, including all recomputation"
    )


class CacheStatsResponse(BaseModel):
    caches: list[PromptCacheStats]
    total: CacheTotals
