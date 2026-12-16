"""Caption traces adapted from serving_bench/client.py for native SGLang 1.0."""

import asyncio
import base64
import json
import math
import time
from pathlib import Path
from statistics import median


SYSTEM = (
    "A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions."
)
CAP = 128
SPEC = ("spec_verify_ct", "spec_num_proposed_drafts", "spec_num_correct_drafts")


def preload(root, model_path):
    """Render prompts, load PNGs and serialize all requests before the clock starts."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    root = Path(root)
    prepared = []
    for row in json.loads((root / "requests.json").read_text(encoding="utf-8")):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["prompt"]}]},
        ]
        image = base64.b64encode((root / row["image"]).read_bytes()).decode("ascii")
        payload = {
            "text": processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False),
            "image_data": "data:image/png;base64," + image,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": CAP},
            "stream": True,
        }
        prepared.append((row["id"], json.dumps(payload).encode()))
    if not 3 <= len(prepared) <= 34 or len({x[0] for x in prepared}) != len(prepared):
        raise ValueError("Expected two disjoint warmups and 1 to 32 unique captions")
    return prepared


async def _consume(lines, row):
    # The pinned server's default stream contains cumulative IDs. Count growth
    # even if the detokenizer has held back text (e.g. an incomplete word).
    ids = row["token_ids"]
    async for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        now = time.perf_counter()
        obj = json.loads(data)
        if "error" in obj:
            raise RuntimeError(str(obj["error"])[:300])
        new = obj["output_ids"]
        if new[:len(ids)] != ids:
            raise ValueError("Non-cumulative or changed output IDs")
        if len(new) > len(ids):
            row["bundled"] |= len(new) - len(ids) > 1
            row.setdefault("first", now)
            row["last"] = now
            ids.extend(new[len(ids):])
        row["text"] = obj.get("text") or ""
        meta = obj["meta_info"]
        row["finish_reason"] = meta.get("finish_reason")
        for key in (*SPEC, "prompt_tokens", "image_tokens", "cached_tokens"):
            row[key] = meta.get(key)
    else:
        raise ValueError("Interrupted stream")
    reason = row.get("finish_reason") or {}
    if reason.get("type") not in ("stop", "length") or not row["text"].strip():
        raise ValueError("Missing, aborted or empty caption")
    if not 1 <= len(ids) <= CAP or meta.get("completion_tokens") != len(ids):
        raise ValueError("Invalid output token count")


async def _request(http, url, prepared, wave=None, scheduled=None):
    qid, payload = prepared
    row = dict(id=qid, wave=wave, scheduled_s=scheduled, bundled=False, token_ids=[])
    row["start"] = time.perf_counter()
    try:
        async with http.post(url, data=payload) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:300]}")
            await _consume(response.content, row)
    except Exception as exc:
        row["error"] = repr(exc)[:400]
    row["finish"] = time.perf_counter()
    row["tokens"] = n = len(row["token_ids"])
    row["e2e_ms"] = 1000 * (row["finish"] - row["start"])
    row["ttft_ms"] = 1000 * (row["first"] - row["start"]) if n else None
    row["tpot_ms"] = 1000 * (row["last"] - row["first"]) / (n - 1) if n > 1 else None
    return row


async def _drive(http, url, prepared, trace, T):
    warm, measured = prepared[:2], prepared[2:]

    async def closed(rows, limit):
        queue = iter(enumerate(rows))
        results = [None] * len(rows)

        async def worker():
            for i, item in queue:
                results[i] = await _request(http, url, item)

        await asyncio.gather(*(worker() for _ in range(limit)))
        return results

    if trace == "warmup":
        first = await closed(warm[:1], 1)
        if "error" in first[0]:
            return first
        return first + await closed(warm[1:], 1) + await closed(warm, 2)
    if trace == "light":
        return await closed(measured[:8], 1)
    if trace == "busy":
        return await closed(measured[:32], 8)
    if trace != "burst" or not T or not math.isfinite(T) or T <= 0:
        raise ValueError("Expected a supported trace and a positive A-light median for burst")

    # Schedule waves independently of completions. Do not gate on a semaphore.
    origin = time.perf_counter()
    tasks = []
    for wave, (items, offset) in enumerate(
        ((measured[:4], 0.0), (measured[4:12], 0.25 * T), (measured[12:16], 0.65 * T)), 1
    ):
        if items:
            await asyncio.sleep(max(0, origin + offset - time.perf_counter()))
            tasks.extend(asyncio.create_task(_request(http, url, item, wave, offset)) for item in items)
    return await asyncio.gather(*tasks)


def run(url, prepared, trace, T=None):
    import aiohttp

    async def serve():
        # The first disjoint request may pay kernel compilation on a cold host.
        timeout = aiohttp.ClientTimeout(total=180 if trace == "warmup" else 90, connect=5,
                                        sock_read=150 if trace == "warmup" else 60)
        async with aiohttp.ClientSession(timeout=timeout, headers={"Content-Type": "application/json"}) as http:
            return await _drive(http, url.rstrip("/") + "/generate", prepared, trace, T)

    rows = asyncio.run(serve())
    return {"trace": trace, "requests": rows, "summary": summarize(rows, trace)}


def _median(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return median(values) if values else None


def summarize(rows, trace):
    good = [r for r in rows if "error" not in r]
    start = min(r["start"] for r in rows)
    finish = max(r["finish"] for r in rows)
    for row in rows:
        row["offset_s"] = row["start"] - start
    tokens = sum(r["tokens"] for r in rows)
    summary = dict(
        start=start, finish=finish, elapsed_s=finish - start,
        successful=len(good), failed=len(rows) - len(good),
        tokens=tokens, tokens_s=tokens / (finish - start) if finish > start else None,
        partial_tokens=tokens - sum(r["tokens"] for r in good),
        ttft_ms=_median(good, "ttft_ms"), tpot_ms=_median(good, "tpot_ms"),
        e2e_ms=_median(good, "e2e_ms"), bundled=sum(r["bundled"] for r in good),
        cap_fraction=sum(r["tokens"] == CAP for r in good) / len(good) if good else None,
    )
    for key in SPEC:
        counts = [r[key] for r in good if r.get(key) is not None]
        summary[key] = sum(counts) if counts else None
    if trace == "warmup":
        summary["distinct"] = len(good) == 4 and all(
            rows[i]["text"].strip() != rows[i + 1]["text"].strip() for i in (0, 2)
        )
        pair = compare({"requests": rows[:2]}, {"requests": rows[2:]})
        summary.update(pair_match=pair["match"], pair_divergence=pair["first_divergence"])
    if trace == "burst":
        waves = []
        for wave in sorted({r["wave"] for r in rows}):
            group = [r for r in rows if r["wave"] == wave]
            ok = [r for r in group if "error" not in r]
            prior = [r for r in good if r["wave"] < wave]
            overlap = sum(any(p["first"] <= r["start"] < p["last"] for p in prior) for r in group)
            waves.append(dict(
                wave=wave, scheduled_s=group[0]["scheduled_s"], successful=len(ok),
                ttft_ms=_median(ok, "ttft_ms"), max_ttft_ms=max((r["ttft_ms"] for r in ok), default=None),
                overlap=overlap,
            ))
        summary.update(waves=waves, overlap=sum(w["overlap"] for w in waves))
    return summary


def compare(baseline, candidate):
    """Compare the original private records in submission order, including repeated warmups."""
    left, right = baseline["requests"], candidate["requests"]
    paired = bool(left) and len(left) == len(right)
    checked = changed = 0
    first = None
    for a, b in zip(left, right):
        if a["id"] != b["id"] or a.get("wave") != b.get("wave") or "error" in a or "error" in b:
            paired = False
            continue
        checked += 1
        x, y = a["token_ids"], b["token_ids"]
        if x != y or a["finish_reason"] != b["finish_reason"]:
            changed += 1
            if first is None:
                i = next((j for j, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), min(len(x), len(y)))
                first = dict(
                    id=a["id"], index=i if x != y else None, lengths=[len(x), len(y)],
                    token_ids=[ids[i] if i < len(ids) else None for ids in (x, y)],
                    finish_reasons=[a["finish_reason"], b["finish_reason"]],
                )
    return dict(match=paired and not changed, checked=checked, changed=changed, level="token_ids",
                paired=paired, first_divergence=first)


def compact(cell):
    """Exclude captions, raw output sequences and private server errors from Git."""
    public = []
    for r in cell["requests"]:
        item = {k: v for k, v in r.items() if k not in ("text", "token_ids", "error")}
        if "error" in r:
            item["error"] = True
        public.append(item)
    return {**cell, "requests": public}


def public_checkpoint(state):
    """Preserve divergence indices, lengths and reasons. Keep token values on the Volume."""
    if isinstance(state, dict):
        return {k: public_checkpoint(v) for k, v in state.items()
                if k not in ("token_ids", "text")}
    if isinstance(state, list):
        return [public_checkpoint(v) for v in state]
    return state


def target_check(left, right, events_a, events_b):
    """At the first changed token, inspect only logits conditioned on the emitted prefix.

    A one-branch EAGLE verify call can score several positions past a rejection.
    Exclude any proposed prefix that differs from the already-committed tokens.
    """
    def find(row, index, events):
        prefix = row["token_ids"][:index]
        for event in events:
            if not row["start"] <= event["t"] <= row["finish"]:
                continue
            offset = event["positions"][0] - row["prompt_tokens"]
            j = index - 1 - offset
            if offset < 0 or not 0 <= j < len(event["argmax"]):
                continue
            if event["inputs"][:j+1] != prefix[offset:]:
                continue
            scores = event["values"][j]
            pos = event["positions"][j]
            if pos != row["prompt_tokens"] + index - 1:
                continue
            coords = [axis[j] for axis in event.get("mrope", [])]
            return event["argmax"][j], event["top2"][j], scores[0] - scores[1], coords

    checks = []
    for a, b in zip(left[:2], right[:2]):
        if a["id"] != b["id"] or "error" in a or "error" in b:
            continue
        x, y = a["token_ids"], b["token_ids"]
        index = next((i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), None)
        info = dict(id=a["id"], first_index=index, token_match=x == y)
        checks.append(info)
        if not index:
            continue  # Logits for the first generated token are produced on P.
        first, second = find(a, index, events_a), find(b, index, events_b)
        if first and second:
            info.update(argmax_emitted=[first[0] == x[index], second[0] == y[index]],
                        same_target_argmax=first[0] == second[0],
                        same_top_two=set(first[1]) == set(second[1]),
                        top_two_margins=[first[2], second[2]],
                        equal_mrope=first[3] == second[3] if first[3] and second[3] else None)
    return checks
