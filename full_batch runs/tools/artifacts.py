"""Atomic cohort checkpoints and reproducible workload accounting."""
import hashlib
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@contextmanager
def gpu_lock(path):
    """OS lock releases on process death; stale PID text does not block recovery."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


class RunStore:
    def __init__(self, directory, identity, cohorts):
        self.directory = Path(directory)
        self.identity = identity
        self.cohorts = cohorts
        flat = [q for cohort in cohorts for q in cohort]
        if not flat or len(flat) != len(set(flat)):
            raise ValueError("The cohort plan must contain unique question IDs")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.plan = {"identity": identity, "cohorts": cohorts}
        path = self.directory / "plan.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != self.plan:
                raise ValueError("Existing run identity or cohort ordering differs; use a new run directory")
        else:
            atomic_json(path, self.plan)

    def validate(self, index, record):
        if record["identity_hash"] != digest(self.identity):
            raise ValueError("Checkpoint configuration mismatch")
        rows = record["questions"]
        if [r["question_id"] for r in rows] != self.cohorts[index]:
            raise ValueError("Checkpoint question IDs do not match its original cohort")
        elapsed = record["elapsed_s"]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid workload duration")
        for row in rows:
            if type(row.get("expected_turns")) is not int or row["expected_turns"] < 1:
                raise ValueError("Invalid expected turn count")
            if not row["turns"] or len(row["turns"]) != row["expected_turns"]:
                raise ValueError("Incomplete multi-turn question")
            for turn_index, turn in enumerate(row["turns"]):
                if type(turn.get("turn_index")) is not int or turn["turn_index"] != turn_index:
                    raise ValueError("Turn indices must appear exactly once in sequential order")
                if turn.get("request_id") != row["question_id"]:
                    raise ValueError("Turn request ID does not match its question ID")
                if turn["new_tokens"] != len(turn["token_ids"]) or turn["new_tokens"] < 1:
                    raise ValueError("Token count mismatch")
                if turn["finish_reason"] is None:
                    raise ValueError("Unfinished request")

    def completed(self):
        records = {}
        for path in sorted(self.directory.glob("cohort_*.json")):
            index = int(path.stem.split("_")[-1])
            if index not in range(len(self.cohorts)):
                raise ValueError("Unexpected cohort checkpoint")
            record = json.loads(path.read_text(encoding="utf-8"))
            self.validate(index, record)
            records[index] = record
        return records

    def save(self, index, record):
        self.validate(index, record)
        path = self.directory / f"cohort_{index:04d}.json"
        if path.exists():
            raise ValueError("Refusing to overwrite a completed cohort")
        atomic_json(path, record)

    def status(self, state, **fields):
        if state not in {"unattempted", "running", "completed", "failed", "blocked"}:
            raise ValueError(state)
        atomic_json(self.directory / "status.json", {"status": state, **fields})


def summarize(records):
    """Sequential cohort elapsed times are additive; request latencies are not."""
    records = list(records)
    questions = [q for r in records for q in r["questions"]]
    ids = [q["question_id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate completed question")
    turns = [t for q in questions for t in q["turns"]]
    elapsed = sum(r["elapsed_s"] for r in records)
    tokens = sum(t["new_tokens"] for t in turns)
    accepted = [t["accepted_draft_tokens"] for t in turns]
    rounds = [t["verification_rounds"] for t in turns]
    acceptance = (sum(accepted) / sum(rounds) if rounds and all(x is not None for x in rounds)
                  and all(x is not None for x in accepted) and sum(rounds) else None)
    histogram = {}
    for r in records:
        for count, forwards in r["active_requests_per_decode_forward"].items():
            histogram[str(count)] = histogram.get(str(count), 0) + forwards
    forwards = sum(histogram.values())
    return {"completed_questions": len(questions), "completed_turns": len(turns),
            "generated_tokens": tokens, "elapsed_s": elapsed,
            "tokens_per_second": tokens / elapsed if elapsed else None,
            "accepted_draft_tokens_per_round": acceptance,
            "active_requests_per_decode_forward": histogram,
            "mean_active_requests_per_decode_forward":
                sum(int(k) * v for k, v in histogram.items()) / forwards if forwards else None,
            "peak_gpu_allocated_bytes": max((r.get("peak_gpu_allocated_bytes", 0) for r in records), default=0),
            "peak_gpu_reserved_bytes": max((r.get("peak_gpu_reserved_bytes", 0) for r in records), default=0)}
