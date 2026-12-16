"""C and D share an encoder FIFO and a single round-robin target decoder."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty
from threading import Lock
from time import perf_counter as clock, sleep
from statistics import median


def commit_tokens(choices, proposal, eos, remaining):
    first = choices[0]
    accepted = proposal is not None and proposal[2] == first
    if accepted and remaining >= 2 and first not in eos:
        return [first, choices[1]], True
    return [first], accepted


def admit(mode, pending_images):
    if mode == "greedy":
        return False
    if mode not in ("C", "D"):
        raise ValueError(mode)
    return mode == "C" or pending_images < 2


def run(model, mode, items, offsets, deadline, concurrency=None):
    import traces
    outstanding = 0
    lock = Lock()
    ready = Queue()
    finished = Queue()
    active = deque()
    records, raw, decisions = {}, {}, []

    def encode(item):
        nonlocal outstanding
        try:
            return model.encode(item)
        finally:
            with lock:
                outstanding -= 1

    def submit():
        nonlocal outstanding
        for i, (item, offset) in enumerate(zip(items, offsets, strict=True)):
            if concurrency and i >= concurrency:
                finished.get(timeout=max(.1, deadline - clock()))
            delay = origin + offset - clock()
            if delay > 0:
                sleep(delay)
            now = clock()
            qid = item[0]
            records[qid] = dict(id=qid, submitted=now, scheduled_s=offset)
            with lock:
                outstanding += 1
                vision = encoder.submit(encode, item)
            future = prefill.submit(lambda args=item, image=vision: model.prefill(args, image.result()))
            future.add_done_callback(ready.put)

    with (ThreadPoolExecutor(1) as encoder, ThreadPoolExecutor(1) as prefill,
          ThreadPoolExecutor(1) as client):
        origin = clock()
        producer = client.submit(submit)
        try:
            while len(raw) < len(items):
                if clock() > deadline:
                    raise TimeoutError("trace deadline")
                if producer.done():
                    producer.result()
                try:
                    while True:
                        f = ready.get(timeout=0 if active else .05)
                        active.append(f.result())
                except Empty:
                    pass
                if not active:
                    continue
                state = active.popleft()
                if state.tokens[-1] not in model.eos:
                    version = len(state.tokens)
                    with lock:
                        images = outstanding
                        start = clock()
                        job = encoder.submit(model.draft, state) if admit(mode, images) else None
                    proposal = None
                    row = dict(id=state.qid, prefix=version, images=images, draft=job is not None)
                    if job:
                        proposal, begin, end = job.result()
                        row.update(queue_ms=1000*(begin-start), draft_ms=1000*(end-begin),
                                   feature_rows=proposal[3])
                    row["accepted"] = model.step(state, proposal)
                    row.update(round_ms=1000*(clock()-start), emitted=len(state.tokens)-version)
                    decisions.append(row)
                if state.tokens[-1] not in model.eos and len(state.tokens) < traces.CAP:
                    active.append(state)
                    continue
                qid = state.qid
                raw[qid] = state.tokens
                r = records[qid]
                r.update(offset_s=r["submitted"]-origin, tokens=len(state.tokens),
                         ttft_ms=1000*(state.first-r["submitted"]),
                         e2e_ms=1000*(state.last-r["submitted"]),
                         first_s=state.first-origin, last_s=state.last-origin,
                         queue_ms=1000*(state.enc_begin-r["submitted"]),
                         encode_ms=1000*(state.enc_end-state.enc_begin),
                         stop="eos" if state.tokens[-1] in model.eos else "length")
                del r["submitted"]
                finished.put(True)
            producer.result()
        finally:
            for _ in items:
                finished.put(False)

    rows = list(records.values())
    elapsed = max(x["last_s"] for x in rows) - min(x["offset_s"] for x in rows)
    draft = [d for d in decisions if d["draft"]]
    skipped = [d for d in decisions if not d["draft"]]
    tokens = sum(x["tokens"] for x in rows)
    summary = dict(successful=len(rows), failed=0, tokens=tokens, seconds=elapsed,
                   tokens_s=tokens/elapsed, drafts=len(draft), skips=len(skipped),
                   accepted=sum(d["accepted"] for d in draft),
                   image_backlog=sum(d["images"] > 0 for d in decisions),
                   at_threshold=sum(d["images"] >= 2 for d in decisions),
                   one_pending_drafts=sum(d["images"] == 1 for d in draft),
                   draft_queue_ms=sum(d["queue_ms"] for d in draft),
                   draft_compute_ms=sum(d["draft_ms"] for d in draft))
    skipped_prefixes = set()
    resumed = 0
    for d in decisions:
        if not d["draft"]:
            skipped_prefixes.add(d["id"])
        elif d["id"] in skipped_prefixes:
            skipped_prefixes.remove(d["id"])
            resumed += 1
    summary["resumed"] = resumed
    summary["tpot_ms"] = median(1000*(x["last_s"]-x["first_s"])/(x["tokens"]-1)
                                 for x in rows if x["tokens"] > 1) if any(x["tokens"] > 1 for x in rows) else None
    for key in ("ttft_ms", "e2e_ms", "queue_ms", "encode_ms"):
        summary[key] = median(x[key] for x in rows)
    summary["waves"] = []
    for offset in sorted(set(offsets)):
        group = [x for x in rows if x["scheduled_s"] == offset]
        earlier = [x for x in rows if x["scheduled_s"] < offset]
        summary["waves"].append(dict(offset_s=offset, size=len(group),
            ttft_ms=median(x["ttft_ms"] for x in group), max_ttft_ms=max(x["ttft_ms"] for x in group),
            overlap=sum(any(y["first_s"] <= x["offset_s"] < y["last_s"] for y in earlier) for x in group)))
    return dict(summary=summary, requests=rows), dict(ids=raw, decisions=decisions)
