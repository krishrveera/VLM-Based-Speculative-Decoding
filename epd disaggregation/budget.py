"""Per-pilot reservation, including failed starts. Costs use Modal's hourly rates."""
from math import isfinite

HOURLY = 3 * 2.69 + 12 * .0473 + 96 * .008
RESERVE = 1.0  # CPU preflight, storage during pilot, egress and rounding
STARTUP = 180
SHUTDOWN = 90
TIMEOUT = 1020
SLOT = STARTUP + TIMEOUT + SHUTDOWN


def reservation(credits, previous):
    if not isfinite(credits) or credits <= 0:
        raise ValueError("Supply verified uncommitted Modal credits")
    if len(previous) >= 2:
        raise ValueError("Both launches already reserved")
    spent_seconds = sum(x["reserved_s"] for x in previous)
    remaining = min(2700 - spent_seconds,
                    int((min(15, credits) - RESERVE) * 3600 / HOURLY) - spent_seconds)
    seconds = min(SLOT, remaining)
    if seconds < STARTUP + SHUTDOWN + 300:
        raise ValueError("Insufficient remaining time or credit for startup and cleanup")
    return dict(reserved_s=seconds, deadline_s=seconds - STARTUP - SHUTDOWN - 60,
                cumulative_estimate_usd=round(RESERVE + (spent_seconds + seconds) * HOURLY / 3600, 3))
