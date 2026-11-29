"""Per-prompt shared token cache.

Sessions created with the same prompt draw their tokens from one
:class:`PromptCache`, so a batch of identical prompts advances the model only
once per distinct sequence position:

* a token already present in the cache is handed over with **zero** model
  work (a cache *hit*);
* when several sessions concurrently need the same next token, the cache lock
  serializes them: exactly one caller advances the model and the others take
  the cached result;
* the cache retains at most ``capacity`` tokens.  Once the frontier moves past
  the capacity the oldest tokens are evicted.  A lagging session that needs an
  evicted position rebuilds it deterministically (a *recompute*) from a fresh
  model stream.  Because the stream is a pure function of the prompt, the
  recomputed text and sequence number match an independent run exactly.

All cache state is guarded by one :class:`asyncio.Lock`.  The simulated
per-token inference delay is paid *outside* the lock, by the single session
that actually extends the frontier, so sessions hitting the cache never wait
for the model.
"""

from __future__ import annotations

import asyncio

from .model import TinyMarkov, TokenStream


class PromptCache:
    """Shared deterministic token stream for one prompt, bounded in size."""

    def __init__(
        self,
        prompt: str,
        model: TinyMarkov,
        capacity: int,
        token_delay: float,
    ) -> None:
        self.prompt = prompt
        self.capacity = capacity
        self._model = model
        self._token_delay = token_delay
        # Frontier stream: advanced in order, one step per produced token.
        self._stream: TokenStream = model.stream(prompt)
        self._lock = asyncio.Lock()
        # Cached texts for sequence positions [_base + 1 .. _head].
        self._tokens: list[str] = []
        self._base = 0  # seq of the last evicted position (0 == nothing evicted)
        self._head = 0  # highest seq ever produced into this cache
        self._sessions: set[object] = set()
        # Accounting: model advances that extended the frontier ...
        self.produced_steps = 0
        # ... model advances spent rebuilding evicted positions ...
        self.recompute_steps = 0
        # ... number of evicted tokens that had to be rebuilt ...
        self.recompute_tokens = 0
        # ... tokens served without any model work.
        self.cache_hits = 0

    # ---- session lifecycle ---------------------------------------------

    def attach(self, session: object) -> None:
        self._sessions.add(session)

    def detach(self, session: object) -> None:
        self._sessions.discard(session)

    @property
    def active_sessions(self) -> int:
        return len(self._sessions)

    # ---- cache geometry -------------------------------------------------

    @property
    def head_seq(self) -> int:
        return self._head

    @property
    def base_seq(self) -> int:
        return self._base

    @property
    def cached_tokens(self) -> int:
        return len(self._tokens)

    @property
    def model_steps(self) -> int:
        """Total real model advances charged to this cache (incl. recompute)."""
        return self.produced_steps + self.recompute_steps

    def contains(self, pos: int) -> bool:
        return self._base < pos <= self._head

    # ---- core access ----------------------------------------------------

    def _recompute_locked(self, pos: int) -> tuple[str, int]:
        """Rebuild position ``pos`` from a fresh, prompt-seeded stream.

        Costs exactly ``pos`` deterministic model advances and never touches
        the shared frontier.
        """
        stream = self._model.stream(self.prompt)
        token = ""
        for _ in range(pos):
            token = stream.next_token()
        self.recompute_steps += pos
        self.recompute_tokens += 1
        return token, pos

    async def get_token(self, pos: int) -> tuple[str, str, int]:
        """Return ``(text, source, charged_steps)`` for 1-based ``pos``.

        ``source`` is one of:

        * ``"hit"``      -- the token was already cached (0 model advances);
        * ``"produced"`` -- the caller extended the frontier (1 advance);
        * ``"recompute"``-- the position was evicted and rebuilt
          (``pos`` advances on a fresh deterministic stream).

        ``charged_steps`` is the number of real model advances attributed to
        the caller for this token.
        """
        async with self._lock:
            if pos > self._head:
                # No one has produced this position yet: the caller is the
                # single designated producer.  The frontier is updated under
                # the lock *before* the simulated inference delay, so any
                # concurrent caller observes the token as a cache hit.
                token = self._stream.next_token()
                self._head += 1
                self._tokens.append(token)
                if len(self._tokens) > self.capacity:
                    dropped = len(self._tokens) - self.capacity
                    del self._tokens[:dropped]
                    self._base += dropped
                self.produced_steps += 1
            elif pos > self._base:
                self.cache_hits += 1
                return self._tokens[pos - self._base - 1], "hit", 0
            else:
                token, steps = self._recompute_locked(pos)
                return token, "recompute", steps

        # Producer branch: pay the simulated model cost outside the lock so
        # other sessions can keep consuming cached tokens in parallel.  With
        # zero configured latency we do not add an extra yield here: the
        # session's own loop keeps the same scheduling points as a plain
        # in-process model (the session condition lock still yields when it
        # has to wait on the ack window).
        if self._token_delay:
            await asyncio.sleep(self._token_delay)
        return token, "produced", 1

    def snapshot(self) -> dict[str, object]:
        return {
            "prompt": self.prompt,
            "active_sessions": self.active_sessions,
            "head_seq": self._head,
            "base_seq": self._base,
            "cached_tokens": len(self._tokens),
            "capacity": self.capacity,
            "produced_steps": self.produced_steps,
            "recompute_steps": self.recompute_steps,
            "recompute_tokens": self.recompute_tokens,
            "cache_hits": self.cache_hits,
            "model_steps": self.model_steps,
        }


class CachePool:
    """Registry of live :class:`PromptCache` instances, keyed by prompt.

    A cache stays live while at least one session (running, paused or already
    completed) references its prompt.  It is released only once the last such
    session is deleted -- or at shutdown -- and its accounting is then folded
    into the pool-wide totals.
    """

    def __init__(
        self,
        model: TinyMarkov,
        capacity: int,
        token_delay: float,
    ) -> None:
        self._model = model
        self._capacity = capacity
        self._token_delay = token_delay
        self._caches: dict[str, PromptCache] = {}
        # Cumulative accounting for caches that have already been released.
        self.total_hits = 0
        self.total_produced = 0
        self.total_recompute = 0
        self.total_recompute_tokens = 0

    def acquire(self, prompt: str, session: object) -> PromptCache:
        cache = self._caches.get(prompt)
        if cache is None:
            cache = PromptCache(
                prompt, self._model, self._capacity, self._token_delay
            )
            self._caches[prompt] = cache
        cache.attach(session)
        return cache

    def release(self, prompt: str, session: object) -> None:
        cache = self._caches.get(prompt)
        if cache is None:
            return
        cache.detach(session)
        if cache.active_sessions == 0:
            del self._caches[prompt]
            self.total_hits += cache.cache_hits
            self.total_produced += cache.produced_steps
            self.total_recompute += cache.recompute_steps
            self.total_recompute_tokens += cache.recompute_tokens

    def __len__(self) -> int:
        return len(self._caches)

    def stats(self) -> dict[str, object]:
        live = [cache.snapshot() for cache in self._caches.values()]
        live_produced = sum(cache.produced_steps for cache in self._caches.values())
        live_recompute = sum(cache.recompute_steps for cache in self._caches.values())
        live_recompute_tokens = sum(
            cache.recompute_tokens for cache in self._caches.values()
        )
        live_hits = sum(cache.cache_hits for cache in self._caches.values())
        active_sessions = sum(cache.active_sessions for cache in self._caches.values())
        total = {
            "active_caches": len(self._caches),
            "active_sessions": active_sessions,
            "produced_steps": self.total_produced + live_produced,
            "recompute_steps": self.total_recompute + live_recompute,
            "recompute_tokens": self.total_recompute_tokens + live_recompute_tokens,
            "cache_hits": self.total_hits + live_hits,
            "model_steps": (
                self.total_produced
                + self.total_recompute
                + live_produced
                + live_recompute
            ),
        }
        return {"caches": live, "total": total}
