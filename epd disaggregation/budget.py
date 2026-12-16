"""Per-pilot reservation, including failed starts. Costs use Modal's hourly rates."""
from math import ceil, isfinite

HOURLY = 3 * 2.69 + 12 * .0473 + 96 * .008
RESERVE = 1.0  # CPU preflight, storage during pilot, egress and rounding
STARTUP = 180
SHUTDOWN = 90
TIMEOUT = 1020
SLOT = STARTUP + TIMEOUT + SHUTDOWN


def accounted_seconds(entry, apps):
    """Release unused time only for a stopped, metered three-device allocation."""
    app = apps.get(entry.get("app_id"), {})
    costs = app.get("metered_usd", {})
    seconds = sum(3600 * costs.get(gpu, 0) / (3 * rate)
                  for gpu, rate in (("A100-80GB", 2.69), ("L40S", 1.99)))
    if app.get("state") == "stopped" and seconds > 0:
        # Include a minute per stopped container for delayed meter updates.
        return ceil(max(seconds, entry.get("duration_s", 0))) + 60
    return entry["reserved_s"]


def reservation(credits, previous, apps=None):
    if not isfinite(credits) or credits <= 0:
        raise ValueError("Supply verified uncommitted Modal credits")
    spent_seconds = sum(accounted_seconds(x, apps or {}) for x in previous)
    remaining = min(2700 - spent_seconds,
                    int((min(15, credits) - RESERVE) * 3600 / HOURLY) - spent_seconds)
    seconds = min(SLOT, remaining)
    if seconds < STARTUP + SHUTDOWN + 300:
        raise ValueError("Insufficient remaining time or credit for startup and cleanup")
    return dict(reserved_s=seconds, prior_accounted_s=spent_seconds,
                deadline_s=seconds - STARTUP - SHUTDOWN - 60,
                cumulative_estimate_usd=round(RESERVE + (spent_seconds + seconds) * HOURLY / 3600, 3))
