import json

import pytest

from artifacts import RunStore, digest, summarize


def record(identity, ids, elapsed=2):
    return {"identity_hash": digest(identity), "elapsed_s": elapsed,
            "active_requests_per_decode_forward": {str(len(ids)): 2},
            "questions": [{"question_id": q, "expected_turns": 1,
                           "turns": [{"token_ids": [1, 2, 3], "new_tokens": 3,
                                      "finish_reason": "length", "latency_s": elapsed,
                                      "accepted_draft_tokens": 1, "verification_rounds": 2}]} for q in ids]}


def test_resume_preserves_cohorts_and_ignores_partial_write(tmp_path):
    identity = {"model": "fixed", "batch": 2}
    store = RunStore(tmp_path, identity, [["a", "b"], ["c"]])
    store.save(0, record(identity, ["a", "b"]))
    (tmp_path / "cohort_0001.json.99.tmp").write_text('{"partial":')
    assert list(RunStore(tmp_path, identity, [["a", "b"], ["c"]]).completed()) == [0]
    with pytest.raises(ValueError):
        RunStore(tmp_path, identity, [["a", "c"], ["b"]])
    with pytest.raises(ValueError):
        store.save(0, record(identity, ["a", "b"]))


def test_throughput_does_not_sum_overlapping_latencies():
    result = summarize([record({}, ["a", "b"], 2), record({}, ["c"], 1)])
    assert result["generated_tokens"] == 9
    assert result["elapsed_s"] == 3
    assert result["tokens_per_second"] == 3
    assert result["accepted_draft_tokens_per_round"] == 0.5
    assert result["mean_active_requests_per_decode_forward"] == 1.5


def test_wrong_ids_config_turn_count_and_duplicates_fail(tmp_path):
    store = RunStore(tmp_path, {}, [["a", "b"]])
    with pytest.raises(ValueError):
        store.save(0, record({}, ["b", "a"]))
    with pytest.raises(ValueError):
        store.save(0, record({"changed": True}, ["a", "b"]))
    r = record({}, ["a", "b"])
    r["questions"][0]["expected_turns"] = 2
    with pytest.raises(ValueError):
        store.save(0, r)
    with pytest.raises(ValueError):
        summarize([record({}, ["a"]), record({}, ["a"])])
