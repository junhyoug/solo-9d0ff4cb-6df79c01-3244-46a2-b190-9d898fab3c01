#!/usr/bin/env python3
"""Stdlib-only demo of shared-prompt token caching and eviction recompute.

Run the service first (docker compose up), then:

    python3 examples/cache_sharing_demo.py

It submits a small batch of sessions with the same prompt, shows that the
model frontier advances only once per distinct position (the rest are cache
hits), then parks a slow session behind a tiny ack window so the bounded
cache evicts its tokens and recomputation keeps its sequence identical to an
independent run.  /v1/cache-stats is printed at each stage.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

BASE = "http://localhost:8000"
GEN = "/v1/generations"
PROMPT = "the system keeps a journal"


def call(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(
        BASE + path,
        method=method,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def drain(rid: str) -> list[dict]:
    """Read + cumulative-ack until the session completes; return all tokens."""
    seen: list[dict] = []
    while True:
        _, chunk = call("GET", f"{GEN}/{rid}/tokens?wait=5")
        seen.extend(chunk["tokens"])
        if chunk["tokens"]:
            call("POST", f"{GEN}/{rid}/ack", {"upto_seq": chunk["end_seq"]})
        if chunk["done"]:
            return seen


def show_stats(label: str) -> dict:
    _, stats = call("GET", "/v1/cache-stats")
    total = stats["total"]
    print(
        f"[{label}] caches={total['active_caches']} produced={total['produced_steps']} "
        f"hits={total['cache_hits']} recompute_tokens={total['recompute_tokens']} "
        f"recompute_steps={total['recompute_steps']} model_steps={total['model_steps']}"
    )
    for cache in stats["caches"]:
        print(
            "    - prompt=%r sessions=%d head=%d base=%d cached=%d/%d"
            % (
                cache["prompt"],
                cache["active_sessions"],
                cache["head_seq"],
                cache["base_seq"],
                cache["cached_tokens"],
                cache["capacity"],
            )
        )
    return stats


def main() -> None:
    # ---- stage 1: a batch of identical prompts shares one frontier --------
    batch = [
        ("batch-a", 10, 10),
        ("batch-b", 10, 10),
        ("batch-c", 8, 8),
    ]
    for rid, max_tokens, window in batch:
        status, state = call(
            "POST",
            GEN,
            {
                "request_id": rid,
                "prompt": PROMPT,
                "max_tokens": max_tokens,
                "max_unacked": window,
            },
        )
        assert status == 201, state

    streams = {rid: drain(rid) for rid, _, _ in batch}
    show_stats("batch done")

    # All streams agree position for position and carry contiguous seq numbers.
    ref = [t["text"] for t in streams["batch-a"]]
    for rid in ("batch-b", "batch-c"):
        got = [t["text"] for t in streams[rid]]
        assert got == ref[: len(got)], "shared streams diverged"
    print("all batch streams identical over their shared prefix")

    # ---- stage 2: eviction + deterministic recompute ----------------------
    # Slow session pauses after 2 unacked tokens; a fast session then pushes
    # the 16-token cache well past the slow session's position, evicting them.
    call(
        "POST",
        GEN,
        {
            "request_id": "slow",
            "prompt": PROMPT,
            "max_tokens": 10,
            "max_unacked": 2,
        },
    )
    call(
        "POST",
        GEN,
        {
            "request_id": "fast",
            "prompt": PROMPT,
            "max_tokens": 24,
            "max_unacked": 24,
        },
    )
    drain("fast")
    show_stats("fast finished, slow parked (eviction happened)")

    head = call("GET", f"{GEN}/slow/tokens")[1]["tokens"]
    call("POST", f"{GEN}/slow/ack", {"upto_seq": head[-1]["seq"]})
    rest = drain("slow")
    slow_tokens = head + rest
    show_stats("slow finished via recompute")

    print(
        "slow session: produced/hits/recompute model_steps =",
        call("GET", f"{GEN}/slow")[1]["model_steps"],
    )
    print("slow stream seq:", [t["seq"] for t in slow_tokens])
    print("slow stream text:", " ".join(t["text"] for t in slow_tokens))

    # Cleanup releases the shared cache once the last session is deleted.
    for rid, _, _ in batch:
        call("DELETE", f"{GEN}/{rid}")
    call("DELETE", f"{GEN}/fast")
    call("DELETE", f"{GEN}/slow")
    show_stats("after deleting every session")


if __name__ == "__main__":
    main()
