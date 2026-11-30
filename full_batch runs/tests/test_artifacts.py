import json
import copy

import pytest

from artifacts import RunStore, atomic_json, digest, summarize


def record(identity, ids, elapsed=2):
    return {"identity_hash": digest(identity), "elapsed_s": elapsed,
            "active_requests_per_decode_forward": {str(len(ids)): 2},
            "questions": [{"question_id": q, "expected_turns": 1,
                           "turns": [{"request_id": q, "turn_index": 0,
                                      "token_ids": [1, 2, 3], "new_tokens": 3,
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


def test_multiturn_checkpoint_counts_and_resume_validate_each_turn(tmp_path):
    store = RunStore(tmp_path, {}, [["a", "b"]])
    value = record({}, ["a", "b"])
    question = value["questions"][0]
    question["expected_turns"] = 2
    question["turns"].append({**copy.deepcopy(question["turns"][0]), "turn_index": 1})
    store.save(0, value)
    completed = store.completed()
    assert summarize(completed.values())["completed_turns"] == 3
    # A duplicate index introduced in a saved file must fail resume, even
    # though its question count, turn count and token totals still look valid.
    value["questions"][0]["turns"][1]["turn_index"] = 0
    atomic_json(tmp_path / "cohort_0000.json", value)
    with pytest.raises(ValueError, match="exactly once"):
        store.completed()


@pytest.mark.parametrize("indices", [[0, 0], [1, 0], [0, 2], [None, 1], [False, 1]])
def test_duplicate_reordered_missing_and_noninteger_turn_indices_are_rejected(tmp_path, indices):
    store = RunStore(tmp_path, {}, [["a"]])
    value = record({}, ["a"])
    question = value["questions"][0]
    question["expected_turns"] = 2
    template = question["turns"][0]
    question["turns"] = [{**copy.deepcopy(template), "turn_index": index} for index in indices]
    with pytest.raises(ValueError, match="sequential"):
        store.save(0, value)
    assert not (tmp_path / "cohort_0000.json").exists()


@pytest.mark.parametrize("request_id", ["b", None])
def test_cross_request_or_missing_turn_identity_cannot_be_saved(tmp_path, request_id):
    store = RunStore(tmp_path, {}, [["a", "b"]])
    value = record({}, ["a", "b"])
    if request_id is None:
        del value["questions"][0]["turns"][0]["request_id"]
    else:
        value["questions"][0]["turns"][0]["request_id"] = request_id
    with pytest.raises(ValueError, match="request ID"):
        store.save(0, value)
