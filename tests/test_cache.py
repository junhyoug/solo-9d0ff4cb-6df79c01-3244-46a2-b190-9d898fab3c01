"""Tests for the per-prompt shared token cache.

Covers the batch-summary requirements:

* identical prompts share one cache: cached tokens cost zero model work and
  concurrent sessions extend the model frontier only once per position;
* the cache is bounded; tokens evicted for a lagging session are recomputed
  deterministically so sequence numbers and text match an independent run;
* fast sessions keep generating while slow ones are parked on their ack
  window;
* the cache is released once the last session for its prompt finishes;
* /v1/cache-stats reports the real model step count, recomputation included.
"""

from __future__ import annotations

import asyncio
import functools
import time

from httpx import ASGITransport, AsyncClient

from app.main import create_app
from app.model import TinyMarkov
from app.settings import Settings

BASE = "/v1/generations"
PROMPT = "the system keeps a journal"


def asynctest(fn):
    @functools.wraps(fn)
    def wrapper():
        asyncio.run(fn())

    return wrapper


def make_client(**overrides) -> tuple[AsyncClient, object]:
    overrides.setdefault("token_delay_ms", 0)
    settings = Settings(**overrides)
    app = create_app(settings)
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    return client, app


def independent_tokens(prompt: str, n: int) -> list[str]:
    """What a standalone, uncached run would produce for this prompt."""
    stream = TinyMarkov().stream(prompt)
    return [stream.next_token() for _ in range(n)]


async def drain(client: AsyncClient, rid: str) -> list[dict]:
    """Read + cumulative-ack a session to completion; return all tokens."""
    seen: list[dict] = []
    while True:
        chunk = (
            await client.get(f"{BASE}/{rid}/tokens", params={"wait": 2})
        ).json()
        seen.extend(chunk["tokens"])
        if chunk["tokens"]:
            resp = await client.post(
                f"{BASE}/{rid}/ack", json={"upto_seq": chunk["end_seq"]}
            )
            assert resp.status_code == 200
        if chunk["done"]:
            return seen


async def wait_for(client: AsyncClient, rid: str, pred, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while True:
        state = (await client.get(f"{BASE}/{rid}")).json()
        if pred(state):
            return state
        assert time.monotonic() < deadline, f"timed out; last state: {state}"
        await asyncio.sleep(0.005)


def cache_for(stats: dict, prompt: str) -> dict | None:
    for cache in stats["caches"]:
        if cache["prompt"] == prompt:
            return cache
    return None


@asynctest
async def test_identical_prompts_share_one_frontier():
    client, app = make_client()
    try:
        # Two sessions, same prompt, different lengths.
        await client.post(
            BASE, json={"request_id": "a", "prompt": PROMPT, "max_tokens": 8}
        )
        await client.post(
            BASE, json={"request_id": "b", "prompt": PROMPT, "max_tokens": 10}
        )
        tokens_a = await drain(client, "a")
        tokens_b = await drain(client, "b")

        # Both streams are identical to an independent uncached run.
        assert [t["text"] for t in tokens_a] == independent_tokens(PROMPT, 8)
        assert [t["text"] for t in tokens_b] == independent_tokens(PROMPT, 10)
        # Shared sequence numbers line up position for position.
        assert [t["text"] for t in tokens_a] == [
            t["text"] for t in tokens_b[:8]
        ]

        stats = (await client.get("/v1/cache-stats")).json()
        total = stats["total"]
        # The frontier advanced only as far as the longest request: 10 model
        # steps for 18 delivered tokens -- the other 8 were pure cache hits.
        assert total["produced_steps"] == 10
        assert total["model_steps"] == 10
        assert total["recompute_steps"] == 0
        assert total["cache_hits"] >= 8

        state_a = (await client.get(f"{BASE}/a")).json()
        state_b = (await client.get(f"{BASE}/b")).json()
        # Who produced vs. hit depends on scheduling; the invariant is that
        # every delivered token is exactly one of: produced, hit, recomputed.
        delivered = 8 + 10
        assert (
            state_a["cache_hits"] + state_b["cache_hits"] == total["cache_hits"]
        )
        assert (
            total["produced_steps"]
            + total["cache_hits"]
            + total["recompute_tokens"]
            == delivered
        )
        assert (
            state_a["model_steps"] + state_b["model_steps"] == total["model_steps"]
        )
        # Frontier productions are partitioned across the two sessions, and
        # every session's tokens reconcile across its two sources (no eviction
        # happens in this scenario).
        assert state_a["produced_steps"] + state_b["produced_steps"] == 10
        for state, length in ((state_a, 8), (state_b, 10)):
            assert state["recompute_steps"] == 0
            assert state["produced_steps"] + state["cache_hits"] == length
            assert state["model_steps"] == state["produced_steps"]
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_concurrent_batch_advances_model_once_per_position():
    client, app = make_client()
    try:
        n_sessions, length = 5, 12
        for i in range(n_sessions):
            await client.post(
                BASE,
                json={
                    "request_id": f"s{i}",
                    "prompt": PROMPT,
                    "max_tokens": length,
                    "max_unacked": length,
                },
            )
        results = await asyncio.gather(
            *(drain(client, f"s{i}") for i in range(n_sessions))
        )
        expected = independent_tokens(PROMPT, length)
        for tokens in results:
            assert [t["text"] for t in tokens] == expected

        stats = (await client.get("/v1/cache-stats")).json()["total"]
        # 5 * 12 = 60 delivered tokens, but the model itself moved 12 times.
        assert stats["produced_steps"] == length
        assert stats["recompute_steps"] == 0
        assert stats["model_steps"] == length
        assert stats["produced_steps"] + stats["cache_hits"] == n_sessions * length
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_evicted_tokens_are_recomputed_with_matching_sequence():
    client, app = make_client(prompt_cache_cap=4)
    try:
        # Slow session: tiny window, parked almost immediately.
        await client.post(
            BASE,
            json={
                "request_id": "slow",
                "prompt": PROMPT,
                "max_tokens": 6,
                "max_unacked": 2,
            },
        )
        # Fast session: large window, races ahead and forces evictions.
        await client.post(
            BASE,
            json={
                "request_id": "fast",
                "prompt": PROMPT,
                "max_tokens": 10,
                "max_unacked": 10,
            },
        )

        # Slow reaches its window limit (2 unacked) and pauses.
        await wait_for(client, "slow", lambda s: s["status"] == "paused")
        slow_head = (await client.get(f"{BASE}/slow")).json()["generated_seq"]
        assert slow_head == 2

        # The fast session runs to completion; the 4-token cache now only
        # holds positions 7..10, so the slow session's next tokens (3..) were
        # evicted and must be rebuilt.
        await wait_for(client, "fast", lambda s: s["done"])
        stats = (await client.get("/v1/cache-stats")).json()
        cache = cache_for(stats, PROMPT)
        assert cache["base_seq"] == 6 and cache["cached_tokens"] == 4

        # Release the slow session: read + ack the first two tokens, then drain.
        head = (await client.get(f"{BASE}/slow/tokens")).json()["tokens"]
        assert [t["seq"] for t in head] == [1, 2]
        await client.post(f"{BASE}/slow/ack", json={"upto_seq": 2})
        rest = await drain(client, "slow")
        slow_tokens = head + rest

        # Full stream (incl. rebuilt positions) matches an independent run,
        # with contiguous 1-based sequence numbers.
        assert [t["seq"] for t in slow_tokens] == list(range(1, 7))
        assert [t["text"] for t in slow_tokens] == independent_tokens(PROMPT, 6)

        slow = (await client.get(f"{BASE}/slow")).json()
        # Positions 3-6 were evicted and rebuilt, each recompute walking a
        # fresh stream from position 1.  Positions 1-2 were either produced
        # by this session or taken as hits, depending on scheduling.
        assert slow["recompute_steps"] == 3 + 4 + 5 + 6
        assert slow["produced_steps"] + slow["cache_hits"] == 2
        assert slow["model_steps"] == slow["recompute_steps"] + slow["produced_steps"]

        stats = (await client.get("/v1/cache-stats")).json()["total"]
        assert stats["recompute_steps"] == 3 + 4 + 5 + 6
        # Recomputation is counted as real model work in the grand total.
        assert stats["model_steps"] == stats["produced_steps"] + stats[
            "recompute_steps"
        ]
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_fast_session_not_blocked_by_paused_slow_session():
    client, app = make_client(prompt_cache_cap=3)
    try:
        await client.post(
            BASE,
            json={
                "request_id": "slow2",
                "prompt": PROMPT,
                "max_tokens": 8,
                "max_unacked": 1,
            },
        )
        await client.post(
            BASE,
            json={
                "request_id": "fast2",
                "prompt": PROMPT,
                "max_tokens": 8,
                "max_unacked": 8,
            },
        )
        await wait_for(client, "slow2", lambda s: s["status"] == "paused")
        # The fast session completes while the slow one is still parked.
        fast = await wait_for(client, "fast2", lambda s: s["done"])
        slow = (await client.get(f"{BASE}/slow2")).json()
        assert fast["generated_seq"] == 8
        assert slow["status"] == "paused" and slow["generated_seq"] == 1

        # Unblock and finish the slow session; content still matches.
        head = (await client.get(f"{BASE}/slow2/tokens")).json()["tokens"]
        assert [t["seq"] for t in head] == [1]
        await client.post(f"{BASE}/slow2/ack", json={"upto_seq": 1})
        rest = await drain(client, "slow2")
        slow_tokens = head + rest
        assert [t["text"] for t in slow_tokens] == independent_tokens(PROMPT, 8)
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_cache_retained_while_sessions_exist_and_released_on_delete():
    client, app = make_client(prompt_cache_cap=4)
    try:
        await client.post(
            BASE, json={"request_id": "x1", "prompt": PROMPT, "max_tokens": 5}
        )
        await client.post(
            BASE, json={"request_id": "x2", "prompt": PROMPT, "max_tokens": 5}
        )
        await drain(client, "x1")
        # x1 completed but still exists: the cache must survive for x2.
        stats = (await client.get("/v1/cache-stats")).json()
        cache = cache_for(stats, PROMPT)
        assert cache is not None and cache["active_sessions"] == 2
        await drain(client, "x2")
        # Both completed but not deleted: cache retained.
        stats = (await client.get("/v1/cache-stats")).json()
        cache = cache_for(stats, PROMPT)
        assert cache is not None and cache["active_sessions"] == 2

        # Deleting one leaves the cache alive for the other...
        assert (await client.delete(f"{BASE}/x1")).status_code == 204
        stats = (await client.get("/v1/cache-stats")).json()
        cache = cache_for(stats, PROMPT)
        assert cache is not None and cache["active_sessions"] == 1

        # ...deleting the last session releases it and folds in accounting.
        assert (await client.delete(f"{BASE}/x2")).status_code == 204
        stats = (await client.get("/v1/cache-stats")).json()
        assert cache_for(stats, PROMPT) is None
        assert stats["total"]["active_caches"] == 0
        # Every delivered token is a frontier production, a hit or a recompute.
        assert stats["total"]["produced_steps"] == 5
        delivered = 5 + 5
        assert (
            stats["total"]["produced_steps"]
            + stats["total"]["cache_hits"]
            + stats["total"]["recompute_tokens"]
            == delivered
        )

        # A brand-new session for the prompt starts a fresh cache and again
        # produces exactly the same deterministic sequence.
        await client.post(
            BASE, json={"request_id": "x3", "prompt": PROMPT, "max_tokens": 5}
        )
        tokens = await drain(client, "x3")
        assert [t["text"] for t in tokens] == independent_tokens(PROMPT, 5)
        stats = (await client.get("/v1/cache-stats")).json()
        cache = cache_for(stats, PROMPT)
        assert cache is not None and cache["head_seq"] == 5
        # cap=4 and length=5: the oldest position was evicted.
        assert cache["base_seq"] == 1 and cache["cached_tokens"] == 4
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_delete_session_detaches_from_shared_cache():
    client, app = make_client()
    try:
        await client.post(
            BASE,
            json={
                "request_id": "keep",
                "prompt": PROMPT,
                "max_tokens": 20,
                "max_unacked": 20,
            },
        )
        await client.post(
            BASE,
            json={
                "request_id": "drop",
                "prompt": PROMPT,
                "max_tokens": 20,
                "max_unacked": 2,
            },
        )
        await wait_for(client, "drop", lambda s: s["status"] == "paused")
        assert (await client.delete(f"{BASE}/drop")).status_code == 204

        # The surviving session keeps the cache alive and finishes normally.
        tokens = await drain(client, "keep")
        assert [t["text"] for t in tokens] == independent_tokens(PROMPT, 20)
        stats = (await client.get("/v1/cache-stats")).json()
        # "keep" completed but still exists: cache retained until it is deleted.
        cache = cache_for(stats, PROMPT)
        assert cache is not None and cache["active_sessions"] == 1
        assert (await client.delete(f"{BASE}/keep")).status_code == 204
        stats = (await client.get("/v1/cache-stats")).json()
        assert cache_for(stats, PROMPT) is None
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_different_prompts_use_independent_caches():
    client, app = make_client()
    try:
        await client.post(
            BASE, json={"request_id": "p1", "prompt": "first prompt here", "max_tokens": 4}
        )
        await client.post(
            BASE, json={"request_id": "p2", "prompt": "second prompt there", "max_tokens": 6}
        )
        await drain(client, "p1")
        await drain(client, "p2")
        stats = (await client.get("/v1/cache-stats")).json()
        # Completed-but-not-deleted sessions keep their independent caches.
        assert {c["prompt"] for c in stats["caches"]} == {
            "first prompt here",
            "second prompt there",
        }
        assert stats["total"]["produced_steps"] == 4 + 6
        assert stats["total"]["cache_hits"] == 0

        # Two more prompts mean two additional, distinct caches.
        await client.post(
            BASE, json={"request_id": "q1", "prompt": "alpha alpha", "max_tokens": 3}
        )
        await client.post(
            BASE, json={"request_id": "q2", "prompt": "beta beta", "max_tokens": 3}
        )
        stats = (await client.get("/v1/cache-stats")).json()
        assert len(stats["caches"]) == 4
        assert {"alpha alpha", "beta beta"} <= {c["prompt"] for c in stats["caches"]}
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_recompute_saves_real_model_work_under_shared_delay():
    # End-to-end timing sanity: a batch on one prompt costs roughly one
    # stream's worth of simulated inference, not N independent streams.
    client, app = make_client(token_delay_ms=20, prompt_cache_cap=8)
    try:
        n_sessions, length = 4, 10
        started = time.monotonic()
        for i in range(n_sessions):
            await client.post(
                BASE,
                json={
                    "request_id": f"t{i}",
                    "prompt": PROMPT,
                    "max_tokens": length,
                    "max_unacked": length,
                },
            )
        await asyncio.gather(*(drain(client, f"t{i}") for i in range(n_sessions)))
        elapsed = time.monotonic() - started

        stats = (await client.get("/v1/cache-stats")).json()["total"]
        assert stats["model_steps"] == length  # 40 tokens, 10 real advances
        # Independent runs would need ~40 delays; sharing needs ~10. Allow a
        # wide margin for CI scheduling noise.
        assert elapsed < (n_sessions * length * 0.02) / 2
    finally:
        await client.aclose()
        await app.state.manager.shutdown()
