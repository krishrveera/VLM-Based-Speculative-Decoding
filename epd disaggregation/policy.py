"""CPU reference for D. No engine hooks, transport, or simulated performance."""

from collections import Counter
from itertools import count
from math import isfinite
from typing import NamedTuple


class Prefix(NamedTuple):
    request: str
    generation: int
    length: int


def bucket(size):
    if size < 1:
        raise ValueError("Expected a nonempty decode batch")
    return "1" if size == 1 else "2-4" if size <= 4 else "5+"


class Policy:
    def __init__(self):
        self.current, self.synced = {}, set()
        self.generations = count()
        self.ar, self.remote, self.probed = {}, {}, set()
        self.reasons, self.stale = Counter(), 0

    def begin(self, request, length):
        if request in self.current or length < 0:
            raise ValueError("Invalid request start")
        self.current[request] = Prefix(request, next(self.generations), length)
        return self.current[request]

    def acknowledge(self, tag):
        """Call only after actual prefill, extension or catch-up to this prefix."""
        if self.current.get(tag.request) != tag:
            return False
        self.synced.add(tag)
        return True

    def can_verify(self, request, tag):
        valid = self.current.get(request) == tag and tag in self.synced
        self.stale += int(not valid)
        return valid

    def commit(self, request, tokens):
        """Every target commit, including ordinary decode, invalidates old drafts."""
        if tokens < 1:
            raise ValueError("Expected positive committed token count")
        old = self.current[request]
        self.synced.discard(old)
        self.current[request] = old._replace(length=old.length + tokens)
        return self.current[request]

    def finish(self, request):
        self.synced.discard(self.current.pop(request, None))

    def observe(self, size, ms, *, committed=None):
        """Record an AR step or a complete remote round including sync and transfer.

        For remote rounds, committed is the batch total including correction/bonus.
        Use cumulative means within each active-size bucket.
        """
        key = bucket(size)
        if not isfinite(ms) or ms <= 0 or (committed is not None and not size <= committed <= 4 * size):
            raise ValueError("Invalid observation for the four-token verification budget")
        counts = self.ar if committed is None else self.remote
        n, elapsed, tokens = counts.get(key, (0, 0, 0))
        counts[key] = n + 1, elapsed + ms, tokens + (committed or 0) / size

    def admit(self, batch, *, encoding=False, waiting=0):
        key = bucket(len(batch))
        if encoding:
            reason = "encoding"
        elif waiting:
            reason = "queued"
        elif any(self.current.get(r) not in self.synced for r in batch):
            reason = "invalid_state"
        elif key not in self.remote and key not in self.probed:
            self.probed.add(key)
            reason = "probe"
        elif key not in self.ar or key not in self.remote:
            reason = "missing_cost"
        else:
            ar_n, ar_ms, _ = self.ar[key]
            remote_n, remote_ms, tokens = self.remote[key]
            gain = (tokens / remote_n) * (ar_ms / ar_n)
            reason = "remote" if gain > 1.10 * (remote_ms / remote_n) else "cost"
        self.reasons[reason] += 1
        return reason in ("probe", "remote")
