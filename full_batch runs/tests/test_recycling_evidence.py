"""Pure verifier tests use real adapter/observer events with synthetic logits."""
import copy
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from recycling_audit import RecyclingAudit
from recycling_evidence import verify_recycling_audit
from test_recycling_audit import make_adapter
from test_qwen_batch import model, text_inputs


def make_recycling_fixture(request_ids=("q0", "q1"), turn_counts=(1, 2), max_new_tokens=8,
                           dtype=torch.float32, scope="recycling:batch:cohort_0000", early_by_request=None,
                           prompt_prefix_by_request=None):
    """Real pinned-port lifecycle, synthetic deterministic target; no mock pass.

    Output depends on request ID, never its batch position. Even character sums
    finish early by an observed cycle escape; other requests reach the token cap
    (or the real inherited repetition guard for sufficiently long fixtures).
    """
    request_ids, turn_counts = list(request_ids), list(turn_counts)
    assert len(request_ids) == len(turn_counts)
    adapter, trace, questions = make_adapter(), [], []
    turns = {key: [] for key in request_ids}
    early = {key: (sum(map(ord, key)) % 2 == 0 if early_by_request is None else bool(early_by_request[key]))
             for key in request_ids}
    def scores(key, tokens):
        result = -torch.arange(64, dtype=dtype).expand(len(tokens), 64).clone()
        result[:, 63] = 50
        target = [(token % 3 + 1 if early[key] else (token + 1) % 62) for token in tokens]
        result.scatter_(1, torch.tensor(target).view(-1, 1), 100)
        return result
    with RecyclingAudit(adapter, scope=scope) as observer:
        for turn in range(max(turn_counts)):
            ids = [key for key, count in zip(request_ids, turn_counts) if turn < count]
            adapter.reset()
            prompts = {key: (list(prompt_prefix_by_request[key]) if prompt_prefix_by_request is not None
                             else [40 + sum(map(ord, key)) % 14]) + [30 + turn] +
                       ([1, 2, 3] if early[key] else [10, 11, 12, 13]) for key in ids}
            width = max(map(len, prompts.values()))
            input_ids = torch.tensor([[0] * (width - len(prompts[key])) + prompts[key] for key in ids])
            mask = torch.tensor([[0] * (width - len(prompts[key])) + [1] * len(prompts[key]) for key in ids])
            logits = torch.stack([scores(key, input_ids[index].tolist()) for index, key in enumerate(ids)])
            observer._forward(None, (), {"input_ids": input_ids, "attention_mask": mask}, SimpleNamespace(logits=logits))
            trace.append({"phase": "prefill", "turn_index": turn, "request_ids": ids,
                          "active_sequence_count": len(ids), "input_shape": list(input_ids.shape),
                          "prompt_lengths": [len(prompts[key]) for key in ids], "projection_check": None,
                          "image_token_counts": [0] * len(ids), "image_grid_thw": None})
            rows = {}
            for index, key in enumerate(ids):
                first = int(logits[index, -1].argmax())
                rows[key] = {"request_id": key, "turn_index": turn, "token_ids": [first],
                             "finish_reason": "eos" if first == 63 else "length" if max_new_tokens == 1 else None,
                             "acceptance_lengths": [], "proposed_lengths": [], "raw_acceptance_lengths": [],
                             "cycle_escapes": [], "repetition_guard": None, "repetition_trim": None}
                if rows[key]["finish_reason"] is None:
                    adapter.seed(key, prompts[key], logits[index, width - len(prompts[key]):], first)
            active = [key for key in ids if rows[key]["finish_reason"] is None]
            while active:
                for key in active:
                    if adapter.should_stop(key):
                        rows[key]["finish_reason"] = "upstream_recycling_repetition_guard"
                        rows[key]["repetition_guard"] = {"generated_token_ids": list(rows[key]["token_ids"]),
                                                          "ngram_min": 1, "ngram_max": 64,
                                                          "min_repeats": 5, "min_generated_tokens": 50}
                        adapter.release(key)
                active = [key for key in active if rows[key]["finish_reason"] is None]
                if not active:
                    break
                proposals = {key: adapter.propose(key) for key in active}
                details = []
                for batch_row, key in enumerate(active):
                    row, draft = rows[key], proposals[key]
                    before = list(row["token_ids"])
                    verified = adapter.verify(key, draft, scores(key, [before[-1]] + draft))
                    emitted = []
                    for token in verified.tokens:
                        emitted.append(token)
                        if token == 63:
                            row["finish_reason"] = "eos"
                        elif len(before) + len(emitted) >= max_new_tokens:
                            row["finish_reason"] = "length"
                        if row["finish_reason"]:
                            break
                    adapter.commit(key, emitted)
                    escape = verified.cycle_escape
                    if escape and escape["output_offset"] < len(emitted):
                        offset = escape["output_offset"]
                        escape = {**escape, "round_index": len(row["acceptance_lengths"]),
                                  "output_token_index": len(before) + offset,
                                  "generated_prefix_before_escape": before + verified.tokens[:offset],
                                  "substituted_token_ids": [escape["replacement_token"]]}
                        row["cycle_escapes"].append(escape)
                    else:
                        escape = None
                    accepted = min(verified.accepted_draft_tokens, len(emitted))
                    row["token_ids"].extend(emitted)
                    row["acceptance_lengths"].append(accepted)
                    row["proposed_lengths"].append(len(draft))
                    row["raw_acceptance_lengths"].append(verified.raw_accepted_draft_tokens)
                    details.append({"request_id": key, "batch_row": batch_row, "query_tokens": len(draft) + 1,
                                    "proposed": draft, "accepted": accepted, "committed": emitted,
                                    "raw_accepted": verified.raw_accepted_draft_tokens,
                                    "finish_reason": row["finish_reason"], "cycle_escape": escape})
                    if row["finish_reason"]:
                        adapter.release(key)
                trace.append({"phase": "verify", "turn_index": turn, "request_ids": list(active),
                              "active_sequence_count": len(active),
                              "input_shape": [len(active), max(len(value) + 1 for value in proposals.values())],
                              "requests": details})
                active = [key for key in active if rows[key]["finish_reason"] is None]
            for key in ids:
                row = rows[key]
                row.update(new_tokens=len(row["token_ids"]), accepted_draft_tokens=sum(row["acceptance_lengths"]),
                           raw_accepted_draft_tokens=sum(row["raw_acceptance_lengths"]),
                           verification_rounds=len(row["acceptance_lengths"]))
                turns[key].append(row)
        audit = observer.report()
    for key, count in zip(request_ids, turn_counts):
        questions.append({"question_id": key, "expected_turns": count, "turns": turns[key]})
    audit.update(status="completed", method="recycling", request_ids=request_ids,
                 expected_turns_by_question=dict(zip(request_ids, turn_counts)), max_new_tokens=max_new_tokens, stop_ids=[63])
    return audit, {"questions": questions, "trace": trace}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reconstructs_real_adapter_seed_escape_retirement_and_multiple_turns(dtype):
    audit, record = make_recycling_fixture(dtype=dtype)
    result = verify_recycling_audit(audit, record)
    assert result["passed"], result
    assert result["details"]["generations"] == 2
    assert result["details"]["escape_count"] > 0
    assert any(call["phase"] == "verify" and len(call["request_ids"]) == 1 for call in record["trace"])
    for question in record["questions"]:
        single_audit, single_record = make_recycling_fixture([question["question_id"]], [question["expected_turns"]], dtype=dtype)
        assert verify_recycling_audit(single_audit, single_record)["passed"]
        assert single_record["questions"][0]["turns"] == question["turns"]


def test_accepts_first_prefill_length_finish_without_seed():
    audit, record = make_recycling_fixture(max_new_tokens=1)
    result = verify_recycling_audit(audit, record)
    assert result["passed"], result
    assert result["details"]["seed_count"] == result["details"]["verification_count"] == 0


def test_full_cap_fixture_exercises_actual_inherited_repetition_guard():
    audit, record = make_recycling_fixture(["q0"], [1], max_new_tokens=1024)
    result = verify_recycling_audit(audit, record)
    assert result["passed"], result
    row = record["questions"][0]["turns"][0]
    assert row["finish_reason"] == "upstream_recycling_repetition_guard"
    assert row["repetition_guard"]["generated_token_ids"] == row["token_ids"]


@pytest.mark.parametrize("batch", [2, 16, 32])
def test_offload_fixture_builds_a_real_replayed_requested_batch_certificate(tmp_path, batch):
    import json
    from offload_recycling_fixture import recycling_resident_fixture
    result = recycling_resident_fixture(tmp_path, batch)
    report = json.loads(result["report_path"].read_text())
    expected = max(6, batch)
    assert report["smoke_workload"]["expected_questions"] == expected
    assert report["smoke_workload"]["expected_turns"] == expected + 3
    assert report["methods"]["recycling"]["runs"]["batch"]["completed_questions"] == expected
    assert result["certificate"]["method"] == "recycling"
    assert result["certificate"]["batch_sizes"] == [batch]
    # build_certificate, called by the helper, independently replayed every
    # actual observer event and both precisions; no mocked pass is involved.
    assert result["validation"]["early_request_retirement_observed"]


def test_replays_actual_tiny_qwen_two_image_engine_trace(model):
    from engine import BatchedTarget
    torch.manual_seed(19)
    prompts = [[10, 251, 250, 252] + list(range(1, 250)),
               [20, 251, 250, 250, 250, 250, 252] + list(range(249, 0, -1)) + [21, 22]]
    inputs = {**text_inputs(prompts), "pixel_values": torch.randn(20, 12),
              "image_grid_thw": torch.tensor([[1, 2, 2], [1, 4, 4]])}
    adapter = make_adapter(vocab=256)
    engine = BatchedTarget(model, 0, {255}, 250, adapter)
    ids = ["image-one", "image-two"]
    with RecyclingAudit(adapter, model=model, scope="real-tiny") as observer:
        generated = engine.generate(inputs, ids, 12, "recycling", True)
    record = {"questions": [{"question_id": key, "expected_turns": 1,
                              "turns": [{**row, "turn_index": 0}]} for key, row in zip(ids, generated["requests"])],
              "trace": [{**call, "turn_index": 0} for call in generated["trace"]]}
    audit = observer.report()
    audit.update(status="completed", method="recycling", request_ids=ids,
                 expected_turns_by_question=dict.fromkeys(ids, 1), max_new_tokens=12, stop_ids=[255])
    result = verify_recycling_audit(audit, record)
    assert result["passed"], result


@pytest.mark.parametrize("change", ["prompt_shape", "topk", "storage_alias", "suppression", "rank_boundary",
                                    "commit", "raw_tokens", "generation", "missing_release", "finite"])
def test_rejects_tampered_raw_evidence_even_when_summary_claims_pass(change):
    audit, record = make_recycling_fixture()
    seeds = [event for event in audit["events"] if event["operation"] == "seed"]
    escape = next(event for event in audit["events"] if event["operation"] == "verify" and event["result"]["cycle_escape"])
    if change == "prompt_shape":
        seeds[0]["logits_shape"][0] = 1
    elif change == "topk":
        seeds[0]["adjacency_update"]["rows"][0]["topk_token_ids"].reverse()
    elif change == "storage_alias":
        snapshot = seeds[1]["isolation"]["after"]
        keys = list(snapshot)
        snapshot[keys[1]]["adjacency_storage_identity"] = snapshot[keys[0]]["adjacency_storage_identity"]
    elif change == "suppression":
        escape["result"]["cycle_escape"]["suppressed_token_ids"] = []
    elif change == "rank_boundary":
        escape["escape_logits"]["omitted_boundary"]["max_score"] = 1000
    elif change == "commit":
        next(event for event in audit["events"] if event["operation"] == "commit")["emitted_token_ids"].append(9)
    elif change == "raw_tokens":
        record["questions"][0]["turns"][0]["token_ids"][-1] = 9
    elif change == "generation":
        seeds[0]["generation"] += 1
    elif change == "missing_release":
        index = next(i for i, event in enumerate(audit["events"]) if event["operation"] == "release")
        del audit["events"][index]
        audit["event_count"] -= 1
        for i, event in enumerate(audit["events"]):
            event["event_index"] = i
    else:
        seeds[0]["all_logits_finite"] = False
    audit["passed"] = True
    result = verify_recycling_audit(audit, record)
    assert not result["passed"] and result["reasons"], change


def test_does_not_use_cached_computed_pass_booleans():
    audit, record = make_recycling_fixture()
    for event in audit["events"]:
        if "adjacency_update" in event:
            event["adjacency_update"]["passed"] = False
        if "independent_replay" in event:
            event["independent_replay"]["passed"] = False
        if "isolation" in event:
            event["isolation"]["other_requests_unchanged"] = False
            event["isolation"]["distinct_live_states_and_adjacency_storage"] = False
    assert verify_recycling_audit(audit, record)["passed"]


def test_import_has_no_torch_dependency():
    source = Path(__file__).resolve().parents[1] / "tools"
    script = """import builtins, sys
original = builtins.__import__
def checked(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise RuntimeError('Torch import forbidden')
    return original(name, *args, **kwargs)
builtins.__import__ = checked
import recycling_evidence
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], env={**os.environ, "PYTHONPATH": str(source)}, check=True)
