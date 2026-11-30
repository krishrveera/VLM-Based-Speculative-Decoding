import json

from artifacts import RunStore, atomic_json, digest
from analyze import collect


def write_run(root, method, elapsed, hardware="same", status="completed"):
    directory = root / "batch_2" / hardware / "full" / method
    identity = {"method": method, "batch_size": 2, "hardware": hardware, "dataset_sha256": "fixed"}
    store = RunStore(directory, identity, [["a", "b"]])
    record = {"identity_hash": digest(identity), "elapsed_s": elapsed,
              "active_requests_per_decode_forward": {"2": 1}, "questions": []}
    for q in ["a", "b"]:
        record["questions"].append({"question_id": q, "expected_turns": 1, "turns": [
            {"turn_index": 0, "token_ids": [1, 2], "new_tokens": 2, "text": "ok",
             "finish_reason": "length", "accepted_draft_tokens": None if method == "greedy" else 1,
             "verification_rounds": None if method == "greedy" else 1,
             "latency_s": elapsed, "ttft_s": 0.1, "tpot_s": elapsed - 0.1}]})
    store.save(0, record)
    store.status(status)
    return directory


def test_comparison_requires_same_hardware_and_uses_workload_time(tmp_path):
    write_run(tmp_path, "greedy", 4)
    write_run(tmp_path, "pld", 2)
    write_run(tmp_path, "pld", 1, hardware="different")
    write_run(tmp_path, "greedy", 1, hardware="unfinished", status="failed")
    rows = collect(tmp_path)
    assert len(rows) == 3
    matched = next(r for r in rows if r["method"] == "pld" and r["hardware_config_id"] == "same")
    assert matched["speedup_vs_same_batch_greedy"] == 2
    assert matched["output_length_ratio"] == 1
    assert matched["exact_token_match_turn_fraction"] == 1
    other = next(r for r in rows if r["hardware_config_id"] == "different")
    assert other["speedup_vs_same_batch_greedy"] is None
