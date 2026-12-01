"""Pure saved-evidence replay with adversarially altered audit/trace records."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from lookahead_evidence import verify_lookahead_audit


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _cache(length, tag):
    return [[{"shape": [1, 2, length, 4], "dtype": "torch.bfloat16", "sha256": _hash([tag, layer, kind])}
             for kind in range(2)] for layer in range(2)]


def fixture_bundle(question_ids=("a", "b"), second_turn=True):
    """Valid two-request fixture; first retires early and optionally has turn 2.

    Returns (audit, raw_cohort_record). Request IDs are caller-selected so real
    certificate fixture builders can create three disjoint six-question cohorts.
    """
    a, b = question_ids
    events, trace = [], []
    scope = "lookahead_batch_cohort_0000"
    prompts = {a: [1, 2], b: [3, 4, 5]}
    contexts = {a: prompts[a] + [7], b: prompts[b] + [8]}
    caches = {key: _cache(len(prompt), f"prefill-{key}") for key, prompt in prompts.items()}

    def emit(kind, generation=0, **data):
        value = {"kind": kind, "scope": scope, "generation": generation, "diagnostic_only": True, **data}
        events.append(value)
        return value

    def prefill(ids, generation, lengths):
        trace.append({"turn_index": generation, "phase": "prefill", "request_ids": ids,
                      "active_sequence_count": len(ids), "input_shape": [len(ids), max(lengths)],
                      "prompt_lengths": lengths})
        for row, key in enumerate(ids):
            emit("prefill_source", generation, request_id=key, batch_row=row,
                 prompt_tokens=len(prompts[key]), prompt_token_ids=prompts[key],
                 prompt_sha256=_hash(prompts[key]), next_position=len(prompts[key]),
                 expected_cache_layers=caches[key])

    def verification(rows):
        ids = [row[0] for row in rows]
        width = max(len(row[2]) for row in rows)
        past_width = max(len(contexts[key]) - 1 for key in ids)
        geometry = {"input_shape": [len(ids), width], "attention_shape": [len(ids), 1, width, past_width + width],
                    "position_shape": [3, len(ids), width]}
        raw = {"turn_index": 0, "phase": "verify", "request_ids": ids,
               "active_sequence_count": len(ids), "requests": [], **geometry}
        trace.append(raw)
        for row, (key, round_index, tokens, predictions, accepted, emitted, finished) in enumerate(rows):
            emit("cache_check", request_id=key, round_index=round_index, batch_row=row,
                 past_tokens=len(contexts[key]) - 1, past_width=past_width, source_round_index=round_index - 1,
                 comparison="all_layers_packed_logical_kv_vs_source_prefix_and_kept_queries",
                 expected_cache_layers=caches[key], observed_cache_layers=copy.deepcopy(caches[key]), bitwise_equal=True)
        for row, (key, round_index, tokens, predictions, accepted, emitted, finished) in enumerate(rows):
            count = len(tokens)
            selected = list(range(len(emitted)))
            next_cache = None if finished else _cache(len(contexts[key]) - 1 + len(emitted), f"gather-{key}-{round_index}")
            public = {"request_id": key, "round_index": round_index, "batch_row": row,
                      "past_tokens": len(contexts[key]) - 1, "past_width": past_width, "query_tokens": count,
                      "tree_tokens": tokens, "tree_mask": [[int(col <= row) for col in range(count)] for row in range(count)],
                      "tree_depths": list(range(count)), "tree_parents": list(range(-1, count - 1)),
                      "retrieve_indices": [list(range(count))], "predictions": predictions,
                      "emitted_tokens": emitted, "accepted_draft_tokens": accepted, "selected_path": selected,
                      "cached_path": selected, "committed_tokens": emitted, "finished": finished,
                      "context_length": len(contexts[key]), "context_sha256": _hash(contexts[key]),
                      "ancestry_valid": True, "target_geometry_matches_proposal": True,
                      "cache_status": "retired_no_gather" if finished else "awaiting_next_forward_check",
                      "expected_cache_layers": next_cache,
                      **{f"target_{key}": value for key, value in geometry.items()}}
            emit("verification", **public)
            raw["requests"].append({name: public[name] for name in (
                "request_id", "batch_row", "past_tokens", "query_tokens", "tree_tokens", "tree_depths", "selected_path", "cached_path")})
            raw["requests"][-1].update(proposed=count - 1, accepted=accepted, committed=emitted,
                                       finish_reason="length" if finished else None)
            contexts[key] += emitted
            caches[key] = next_cache

    prefill([a, b], 0, [2, 3])
    verification([(a, 0, [7, 10], [10, 20], 1, [10, 20], True),
                  (b, 0, [8, 99], [11, 77], 0, [11], False)])
    verification([(b, 1, [11, 12], [12, 13], 1, [12, 13], True)])
    emit("generation_completed", request_ids=[a, b])

    def output(key, turn, tokens, accepted, proposed):
        return {"request_id": key, "turn_index": turn, "token_ids": tokens, "new_tokens": len(tokens),
                "finish_reason": "length", "verification_rounds": len(accepted), "acceptance_lengths": accepted,
                "proposed_lengths": proposed, "accepted_draft_tokens": sum(accepted)}

    questions = [{"question_id": a, "expected_turns": 2 if second_turn else 1,
                  "turns": [output(a, 0, [7, 10, 20], [1], [1])]},
                 {"question_id": b, "expected_turns": 1, "turns": [output(b, 0, [8, 11, 12, 13], [0, 1], [1, 1])]}]
    if second_turn:
        prompts[a] = [1, 2, 7, 10, 20, 9]
        caches[a] = _cache(6, "prefill-a-turn1")
        prefill([a], 1, [6])
        emit("prefill_retired_no_verification", 1, request_id=a)
        emit("generation_completed", 1, request_ids=[a])
        questions[0]["turns"].append(output(a, 1, [14], [], []))
    audit = {"schema_version": 1, "audit": "lookahead_ancestry_and_logical_kv", "scope": scope,
             "passed": True, "status": "completed", "observer_status": "completed", "algorithm_changed": False,
             "diagnostic_only": True, "request_ids": [a, b],
             "expected_turns_by_question": {a: 2 if second_turn else 1, b: 1},
             "completed_generations": 2 if second_turn else 1, "verification_rounds": 3, "cache_checks": 3,
             "event_count": len(events), "events": events}
    return audit, {"questions": questions, "trace": trace}


def _event(audit, kind, key=None, round_index=None):
    return next(event for event in audit["events"] if event["kind"] == kind
                and (key is None or event.get("request_id") == key)
                and (round_index is None or event.get("round_index") == round_index))


def test_valid_ragged_two_turn_fixture_counts_actual_gathers_without_fabricating_retired_cache():
    audit, record = fixture_bundle()
    result = verify_lookahead_audit(audit, record)
    assert result["passed"], result["reasons"]
    assert result["details"] == {"questions": 2, "turns": 3, "generations": 2, "verification_rounds": 3,
                                 "cache_checks": 3, "observed_post_gather_checks": 1,
                                 "explicit_retirements_without_gather": 3, "target_cache_layers": 2,
                                 "events": len(audit["events"])}


@pytest.mark.parametrize("kind", ["prefill_source", "cache_check", "verification", "generation_completed"])
def test_missing_event_cannot_be_hidden_by_adjusting_summary_counts(kind):
    audit, record = fixture_bundle()
    audit["events"].remove(_event(audit, kind))
    audit["event_count"] -= 1
    assert not verify_lookahead_audit(audit, record)["passed"]


@pytest.mark.parametrize("field,value", [
    ("batch_row", 1), ("round_index", 2), ("source_round_index", -1),
    ("bitwise_equal", False), ("past_tokens", 3), ("past_width", 5),
])
def test_cache_check_requires_correct_source_and_physical_row(field, value):
    audit, record = fixture_bundle()
    _event(audit, "cache_check", "b", 1)[field] = value
    assert not verify_lookahead_audit(audit, record)["passed"]


@pytest.mark.parametrize("mutation", ["hash", "drop_layer", "wrong_dtype", "wrong_length", "missing_key"])
def test_all_layer_cache_comparison_is_recomputed_not_trusted(mutation):
    audit, record = fixture_bundle()
    value = _event(audit, "cache_check", "b", 1)["observed_cache_layers"]
    if mutation == "hash":
        value[-1][-1]["sha256"] = "f" * 64
    elif mutation == "drop_layer":
        value.pop()
    elif mutation == "wrong_dtype":
        value[0][0]["dtype"] = "torch.float32"
    elif mutation == "wrong_length":
        value[0][0]["shape"][2] -= 1
    else:
        value[0].pop()
    result = verify_lookahead_audit(audit, record)
    assert not result["passed"]


def test_both_equal_current_hashes_still_must_match_previous_source():
    audit, record = fixture_bundle()
    event = _event(audit, "cache_check", "b", 1)
    event["expected_cache_layers"] = copy.deepcopy(event["expected_cache_layers"])
    event["expected_cache_layers"][-1][-1]["sha256"] = "f" * 64
    event["observed_cache_layers"][-1][-1]["sha256"] = "f" * 64
    assert not verify_lookahead_audit(audit, record)["passed"]


@pytest.mark.parametrize("mutation", ["retired_gather", "continuing_no_gather", "context", "output", "accepted", "finished", "predictions", "retrieval"])
def test_trace_or_context_or_retirement_mutations_fail(mutation):
    audit, record = fixture_bundle()
    event = _event(audit, "verification", "b", 0)
    if mutation == "retired_gather":
        _event(audit, "verification", "a")["expected_cache_layers"] = _cache(4, "invented")
    elif mutation == "continuing_no_gather":
        event["cache_status"] = "retired_no_gather"
    elif mutation == "context":
        event["context_sha256"] = "0" * 64
    elif mutation == "output":
        record["questions"][1]["turns"][0]["token_ids"][1] = 22
    elif mutation == "accepted":
        record["questions"][1]["turns"][0]["accepted_draft_tokens"] += 1
    elif mutation == "finished":
        event["finished"] = True
    elif mutation == "predictions":
        event["predictions"][0] = 99
    else:
        event["retrieve_indices"] = [[0]]
    assert not verify_lookahead_audit(audit, record)["passed"]


def test_permanent_failure_is_not_erased_by_later_successful_generation():
    audit, record = fixture_bundle()
    audit["events"].insert(0, {"kind": "failure", "reason": "bad sibling"})
    audit["event_count"] += 1
    result = verify_lookahead_audit(audit, record)
    assert not result["passed"] and "Permanent" in result["reasons"][0]


def test_coherent_raw_and_audit_storage_order_sibling_still_fails_independent_ancestry():
    audit, record = fixture_bundle()
    event = _event(audit, "verification", "a")
    event.update(tree_tokens=[7, 10, 20], tree_mask=[[1, 0, 0], [1, 1, 0], [1, 0, 1]],
                 tree_depths=[0, 1, 1], tree_parents=[-1, 0, 0], retrieve_indices=[[0, 1], [0, 2]],
                 predictions=[10, 20, 99], emitted_tokens=[10, 20, 99], committed_tokens=[10, 20, 99],
                 selected_path=[0, 1, 2], cached_path=[0, 1, 2], accepted_draft_tokens=2, query_tokens=3)
    raw = record["questions"][0]["turns"][0]
    raw.update(token_ids=[7, 10, 20, 99], new_tokens=4, acceptance_lengths=[2], proposed_lengths=[2], accepted_draft_tokens=2)
    call = record["trace"][1]
    call.update(input_shape=[2, 3], attention_shape=[2, 1, 3, 6], position_shape=[3, 2, 3])
    for key in ("a", "b"):
        target = _event(audit, "verification", key)
        for name in ("input_shape", "attention_shape", "position_shape"):
            target[f"target_{name}"] = call[name]
    target = call["requests"][0]
    for name in ("query_tokens", "tree_tokens", "tree_depths", "selected_path", "cached_path"):
        target[name] = event[name]
    target.update(proposed=2, accepted=2, committed=[10, 20, 99])
    result = verify_lookahead_audit(audit, record)
    assert not result["passed"] and "sibling" in result["reasons"][0]


def test_helper_imports_without_torch_or_other_inference_modules():
    tools = str(Path(__file__).resolve().parents[1] / "tools")
    script = "import sys; sys.path.insert(0, sys.argv[1]); import lookahead_evidence; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
    subprocess.run([sys.executable, "-c", script, tools], check=True)
