"""Generation session: ordered token buffer + cumulative-ack sliding window.

State machine per session:

    running  --(unacked == window)-->  paused  --(ack frees space)-->  running
    running  --(generated == max_tokens)-->  completed

Sequence numbers are 1-based.  For each session we track:

    generated_seq  highest token produced for this session (== len(buffer))
    returned_seq   highest token ever included in a read response
    acked_seq      cumulative position confirmed by the client

Invariants:  acked_seq <= returned_seq <= generated_seq <= max_tokens
             generated_seq - acked_seq <= window   (enforced by pausing)

Sessions do not own a model stream.  They ask the per-prompt
:class:`~app.cache.PromptCache` for the token at their next sequence
position, so identical prompts share model work.  Each session keeps its
own full buffer (including tokens evicted from the shared cache) and its
own counters: ``model_steps`` (real advances charged to it, including
recomputes), ``recompute_steps`` and ``cache_hits``.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .cache import CachePool


class AckOutOfRange(Exception):
    """Client tried to acknowledge beyond what has been returned."""

    def __init__(self, upto_seq: int, returned_seq: int) -> None:
        self.upto_seq = upto_seq
        self.returned_seq = returned_seq
        super().__init__(
            f"cannot ack up to {upto_seq}: only {returned_seq} tokens returned so far"
        )


class Session:
    def __init__(
        self,
        request_id: str,
        prompt: str,
        max_tokens: int,
        window: int,
        pool: CachePool,
    ) -> None:
        self.request_id = request_id
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.window = window
        self.created_at = time.time()
        self._tokens: list[str] = []  # seq = index + 1
        self._acked = 0
        self._returned = 0
        self._done = False
        self._pool = pool
        self._cache = pool.acquire(prompt, self)
        self._released = False
        # Work actually charged to this session.
        self.model_steps = 0
        self.recompute_steps = 0
        self.produced_steps = 0
        self.cache_hits = 0
        self._cond = asyncio.Condition()
        self._task = asyncio.create_task(self._generate(), name=f"gen:{request_id}")

    # ---- derived state -------------------------------------------------

    @property
    def generated_seq(self) -> int:
        return len(self._tokens)

    @property
    def returned_seq(self) -> int:
        return self._returned

    @property
    def acked_seq(self) -> int:
        return self._acked

    @property
    def unacked(self) -> int:
        return self.generated_seq - self._acked

    @property
    def done(self) -> bool:
        return self._done

    @property
    def cache_head_seq(self) -> int:
        return self._cache.head_seq

    @property
    def cache_base_seq(self) -> int:
        return self._cache.base_seq

    @property
    def cache_capacity(self) -> int:
        return self._cache.capacity

    @property
    def status(self) -> str:
        if self._done:
            return "completed"
        if self.unacked >= self.window:
            return "paused"
        return "running"

    def state(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "max_unacked": self.window,
            "generated_seq": self.generated_seq,
            "returned_seq": self.returned_seq,
            "acked_seq": self.acked_seq,
            "unacked": self.unacked,
            "done": self.done,
            "model_steps": self.model_steps,
            "recompute_steps": self.recompute_steps,
            "produced_steps": self.produced_steps,
            "cache_hits": self.cache_hits,
            "cache_head_seq": self.cache_head_seq,
            "cache_base_seq": self.cache_base_seq,
            "cache_capacity": self.cache_capacity,
        }

    def _release_cache(self, pool: CachePool) -> None:
        if not self._released:
            self._released = True
            pool.release(self.prompt, self)

    # ---- generation loop ------------------------------------------------

    async def _generate(self) -> None:
        try:
            while self.generated_seq < self.max_tokens:
                async with self._cond:
                    # Pause this request while its window is full; other
                    # sessions have their own tasks and keep progressing.
                    await self._cond.wait_for(lambda: self.unacked < self.window)
                    pos = self.generated_seq + 1
                token, source, charged = await self._cache.get_token(pos)
                async with self._cond:
                    self._tokens.append(token)
                    self.model_steps += charged
                    if source == "recompute":
                        self.recompute_steps += charged
                    elif source == "produced":
                        self.produced_steps += 1
                    else:
                        self.cache_hits += 1
                    self._cond.notify_all()
            async with self._cond:
                self._done = True
                self._cond.notify_all()
            # Note: a *completed* session stays attached to the shared cache.
            # The cache is retained while any session for the prompt exists and
            # is only released when every session is deleted (or at shutdown).
        except asyncio.CancelledError:
            raise

    # ---- client operations ----------------------------------------------

    async def read(self, wait: float = 0.0) -> dict[str, Any]:
        """Return tokens from the first unacknowledged position.

        With wait > 0, long-poll until at least one unacknowledged token is
        available (or generation finished), up to `wait` seconds.
        """
        async with self._cond:
            if wait > 0 and self.generated_seq == self._acked and not self._done:
                try:
                    await asyncio.wait_for(
                        self._cond.wait_for(
                            lambda: self.generated_seq > self._acked or self._done
                        ),
                        timeout=wait,
                    )
                except TimeoutError:
                    pass
            start = self._acked + 1
            end = self.generated_seq
            if end > self._returned:
                self._returned = end
            tokens = [
                {"seq": seq, "text": self._tokens[seq - 1]}
                for seq in range(start, end + 1)
            ]
            return {
                "request_id": self.request_id,
                "status": self.status,
                "done": self._done,
                "start_seq": start,
                "end_seq": end,
                "tokens": tokens,
                "model_steps": self.model_steps,
                "recompute_steps": self.recompute_steps,
                "produced_steps": self.produced_steps,
                "cache_hits": self.cache_hits,
            }

    async def ack(self, upto_seq: int) -> dict[str, Any]:
        """Cumulatively acknowledge all tokens up to `upto_seq`.

        Duplicate or stale acks are accepted as no-ops; acks beyond the
        returned range are rejected with AckOutOfRange.
        """
        async with self._cond:
            if upto_seq > self._returned:
                raise AckOutOfRange(upto_seq, self._returned)
            if upto_seq > self._acked:
                self._acked = upto_seq
                self._cond.notify_all()  # wake the generator if it was paused
            return {
                "request_id": self.request_id,
                "acked_seq": self._acked,
                "status": self.status,
                "unacked": self.unacked,
                "done": self._done,
            }

    async def close(self, pool: CachePool) -> None:
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._release_cache(pool)


class SessionManager:
    def __init__(
        self,
        pool: CachePool,
        default_window: int,
        max_sessions: int,
    ) -> None:
        self._pool = pool
        self._default_window = default_window
        self._max_sessions = max_sessions
        self._sessions: dict[str, Session] = {}

    def __len__(self) -> int:
        return len(self._sessions)

    def get(self, request_id: str) -> Session | None:
        return self._sessions.get(request_id)

    def create(
        self, request_id: str, prompt: str, max_tokens: int, window: int | None
    ) -> tuple[Session, bool]:
        """Idempotent create: same request_id + same params returns the
        existing session so a reconnecting client can re-attach."""
        existing = self._sessions.get(request_id)
        if existing is not None:
            return existing, False
        session = Session(
            request_id=request_id,
            prompt=prompt,
            max_tokens=max_tokens,
            window=window or self._default_window,
            pool=self._pool,
        )
        self._sessions[request_id] = session
        return session, True

    @property
    def full(self) -> bool:
        return len(self._sessions) >= self._max_sessions

    async def delete(self, request_id: str) -> bool:
        session = self._sessions.pop(request_id, None)
        if session is None:
            return False
        await session.close(self._pool)
        return True

    async def shutdown(self) -> None:
        sessions = list(self._sessions.values())
        self._sessions.clear()
        for session in sessions:
            await session.close(self._pool)
