from types import SimpleNamespace
import copy

import torch
import pytest

from artifacts import RunStore, atomic_json, digest
from run_cell import (compare_outputs, messages, require_complete, run_cohort,
                      selected_gpu_record, smoke_samples, unexplained_greedy_differences,
                      preserve_original_validation, finish_smoke_validation, smoke_validation)


def test_torch_bare_uuid_matches_only_its_canonical_nvidia_device():
    uuid = "cd21fd2b-9ed8-2a78-cf5a-0e9e77af2d43"
    rows = ["GPU-other, NVIDIA RTX A6000, 49140 MiB, 570.86.15",
            f"GPU-{uuid}, NVIDIA RTX A6000, 49140 MiB, 570.86.15"]
    expected = [f"GPU-{uuid}", "NVIDIA RTX A6000", "49140 MiB", "570.86.15"]
    assert selected_gpu_record(uuid, rows) == selected_gpu_record("GPU-" + uuid, rows) == expected
    with pytest.raises(RuntimeError, match="uniquely match"):
        selected_gpu_record("missing", rows)
    with pytest.raises(RuntimeError, match="uniquely match"):
        selected_gpu_record(uuid, rows + [rows[1]])


def test_sam_greedy_exception_requires_verified_repetition_prefix():
    sample = {"question_id": "q", "turns": [
        {"token_ids": [1, 2, 1, 2], "finish_reason": "upstream_sam_repetition_guard",
         "repetition_trim": {"before_trim_token_ids": [1, 2, 1, 2, 1, 2], "trim_tail_tokens": 2}},
        {"token_ids": [7], "finish_reason": "eos"}]}
    reference = {"question_id": "q", "turns": [
        {"token_ids": [1, 2, 1, 2, 1, 2, 1, 2], "finish_reason": "length"},
        {"token_ids": [8], "finish_reason": "eos"}]}
    serial, greedy = [{"questions": [sample]}], [{"questions": [reference]}]
    differences = compare_outputs(serial, greedy)
    assert len(differences) == 2
    assert not unexplained_greedy_differences("sam", serial, greedy, differences)
    assert unexplained_greedy_differences("vispec", serial, greedy, differences) == differences
    reference["turns"][0]["token_ids"][0] = 99
    assert unexplained_greedy_differences("sam", serial, greedy, differences) == differences


def _greedy_comparison(actual, reference, *, later_turn=False):
    actual_turns, reference_turns = [actual], [reference]
    if later_turn:
        actual_turns.append({"token_ids": [70], "finish_reason": "eos"})
        reference_turns.append({"token_ids": [80], "finish_reason": "eos"})
    serial = [{"questions": [{"question_id": "q", "turns": actual_turns}]}]
    greedy = [{"questions": [{"question_id": "q", "turns": reference_turns}]}]
    return serial, greedy, compare_outputs(serial, greedy)


def test_pld_guard_allows_only_verified_prefix_and_its_later_history():
    actual = {"token_ids": [1] * 64, "finish_reason": "upstream_pld_repetition_guard"}
    reference = {"token_ids": [1] * 80 + [2], "finish_reason": "length"}
    serial, greedy, differences = _greedy_comparison(actual, reference, later_turn=True)
    serial[0]["questions"].append({"question_id": "unrelated", "turns": [
        {"token_ids": [4], "finish_reason": "eos"}]})
    greedy[0]["questions"].append({"question_id": "unrelated", "turns": [
        {"token_ids": [5], "finish_reason": "eos"}]})
    differences = compare_outputs(serial, greedy)
    unexplained = unexplained_greedy_differences("pld", serial, greedy, differences)
    assert [(item["question_id"], item["turn"]) for item in unexplained] == [("unrelated", 0)]


@pytest.mark.parametrize("fault", ["wrong_stop", "different_prefix", "not_repeated", "too_short", "sam_spoof"])
def test_pld_never_waives_unverified_divergence(fault):
    actual = {"token_ids": [1] * 64, "finish_reason": "upstream_pld_repetition_guard"}
    reference = {"token_ids": [1] * 80 + [2], "finish_reason": "length"}
    if fault == "wrong_stop":
        actual["finish_reason"] = "length"
    elif fault == "different_prefix":
        reference["token_ids"][0] = 99
    elif fault == "not_repeated":
        actual["token_ids"] = list(range(64))
        reference["token_ids"] = list(range(65))
    elif fault == "too_short":
        actual["token_ids"] = [1] * 63
    else:
        actual = {"token_ids": [1, 2] * 2, "finish_reason": "upstream_sam_repetition_guard",
                  "repetition_trim": {"before_trim_token_ids": [1, 2] * 3, "trim_tail_tokens": 2}}
        reference["token_ids"] = [1, 2] * 4
    serial, greedy, differences = _greedy_comparison(actual, reference, later_turn=True)
    assert unexplained_greedy_differences("pld", serial, greedy, differences) == differences


def _recycling_escape():
    prefix = [3, 1, 2, 3, 1]
    event = {"phase": "post_acceptance", "round_index": 1, "output_offset": 2,
             "generated_prefix_before_escape": prefix, "output_token_index": len(prefix),
             "original_token": 2, "replacement_token": 9, "substituted_token_ids": [9],
             "suppressed_token_ids": [2]}
    return ({"token_ids": prefix + [9, 10], "finish_reason": "length", "cycle_escapes": [event]},
            {"token_ids": prefix + [2, 3, 1], "finish_reason": "length"})


def test_recycling_escape_at_token_five_explains_turn_zero_and_changed_history():
    actual, reference = _recycling_escape()
    serial, greedy, differences = _greedy_comparison(actual, reference, later_turn=True)
    assert [d["turn"] for d in differences] == [0, 1]
    assert not unexplained_greedy_differences("recycling", serial, greedy, differences)
    assert unexplained_greedy_differences("medusa", serial, greedy, differences) == differences


@pytest.mark.parametrize("fault", ["prefix", "index", "original", "replacement", "not_cyclic",
                                  "no_actual_change", "substitution_record", "no_suppression", "missing_event"])
def test_recycling_escape_requires_a_real_witnessed_change(fault):
    actual, reference = copy.deepcopy(_recycling_escape())
    event = actual["cycle_escapes"][0]
    if fault == "prefix":
        event["generated_prefix_before_escape"][0] = 88
    elif fault == "index":
        event["output_token_index"] -= 1
    elif fault == "original":
        event["original_token"] = 7
    elif fault == "replacement":
        event["replacement_token"] = 8
    elif fault == "not_cyclic":
        prefix = [1, 2, 3, 4, 5]
        event.update(generated_prefix_before_escape=prefix, original_token=6, suppressed_token_ids=[6])
        actual["token_ids"] = prefix + [9, 10]
        reference["token_ids"] = prefix + [6, 7, 8]
    elif fault == "no_actual_change":
        event.update(replacement_token=2, substituted_token_ids=[2])
        actual["token_ids"][5] = 2
    elif fault == "substitution_record":
        event["substituted_token_ids"] = [77]
    elif fault == "no_suppression":
        event["suppressed_token_ids"] = []
    else:
        actual["cycle_escapes"] = []
    serial, greedy, differences = _greedy_comparison(actual, reference, later_turn=True)
    assert unexplained_greedy_differences("recycling", serial, greedy, differences) == differences


@pytest.mark.parametrize("fault", [None, "missing_evidence", "wrong_history", "wrong_stop", "too_short", "not_repeated"])
def test_recycling_terminal_guard_is_verified(fault):
    tokens = [1, 2] * 25
    actual = {"token_ids": tokens, "finish_reason": "upstream_recycling_repetition_guard",
              "repetition_guard": {"generated_token_ids": list(tokens), "ngram_min": 1, "ngram_max": 64,
                                   "min_repeats": 5, "min_generated_tokens": 50}}
    reference = {"token_ids": tokens + [1, 2, 3], "finish_reason": "length"}
    if fault == "missing_evidence":
        actual["repetition_guard"] = None
    elif fault == "wrong_history":
        actual["repetition_guard"]["generated_token_ids"][0] = 88
    elif fault == "wrong_stop":
        actual["finish_reason"] = "length"
    elif fault == "too_short":
        actual["token_ids"] = [1] * 49
        actual["repetition_guard"]["generated_token_ids"] = [1] * 49
        reference["token_ids"] = [1] * 55
    elif fault == "not_repeated":
        actual["token_ids"] = list(range(50))
        actual["repetition_guard"]["generated_token_ids"] = list(range(50))
        reference["token_ids"] = list(range(60))
    serial, greedy, differences = _greedy_comparison(actual, reference, later_turn=True)
    unexplained = unexplained_greedy_differences("recycling", serial, greedy, differences)
    assert unexplained == (differences if fault else [])


def test_gate_rejects_stale_dataset_and_incomplete_evidence(tmp_path):
    identity = {"stage": "smoke", "dataset_sha256": "current", "batch_size": 1, "method": "greedy"}
    plan = [["a"]]
    store = RunStore(tmp_path, identity, plan)
    store.status("completed")
    with pytest.raises(ValueError, match="identity"):
        require_complete(tmp_path, {**identity, "dataset_sha256": "changed"}, plan)
    with pytest.raises(ValueError, match="missing completed"):
        require_complete(tmp_path, identity, plan)
    record = {"identity_hash": digest(identity), "elapsed_s": 1,
              "active_requests_per_decode_forward": {"1": 1},
              "trace": [{"phase": "prefill", "turn_index": 0, "request_ids": ["a"], "prompt_lengths": [2],
                         "projection_check": {"checked": True, "passed": True}}],
              "questions": [{"question_id": "a", "image_sha256": "image", "expected_turns": 1, "turns": [
                  {"request_id": "a", "turn_index": 0,
                   "accepted_draft_tokens": None, "verification_rounds": None,
                   "new_tokens": 1, "token_ids": [1], "finish_reason": "length"}]}]}
    store.save(0, record)
    with pytest.raises(ValueError, match="correctness"):
        require_complete(tmp_path, identity, plan)
    preserve_original_validation(store, smoke_validation(identity, [record], [record], [record]))
    finish_smoke_validation(store)
    require_complete(tmp_path, identity, plan)


def test_smoke_uses_requested_number_and_includes_multiturn():
    samples = [{"id": str(i), "turns": ["x" * (i + 1)] * (2 if i == 5 else 1),
                "image": SimpleNamespace(width=i + 1, height=1)} for i in range(100)]
    chosen = smoke_samples(samples, 64)
    assert len(chosen) == len({s["id"] for s in chosen}) == 64
    assert any(len(s["turns"]) > 1 for s in chosen)
    assert {"0", "99"}.issubset({s["id"] for s in chosen})


def test_messages_keep_image_once_and_histories_separate():
    a = messages({"turns": ["a1", "a2"]}, ["answer a"], 1)
    b = messages({"turns": ["b1", "b2"]}, ["answer b"], 1)
    assert a[2]["content"][0]["text"] == "answer a"
    assert b[2]["content"][0]["text"] == "answer b"
    assert sum(c["type"] == "image" for msg in a for c in msg["content"]) == 1


def test_multiturn_cohort_retires_short_conversation():
    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def __init__(self):
            self.calls = []
            self.tokenizer = SimpleNamespace(decode=lambda ids, **kw: str(ids[0]), special_tokens_map={})

        def apply_chat_template(self, msgs, **kwargs):
            return msgs

        def __call__(self, images, text, **kwargs):
            self.calls.append(text)
            return Inputs(input_ids=torch.tensor([[i + 10] for i in range(len(text))]))

    class Engine:
        model = torch.nn.Linear(1, 1)

        def synchronize(self):
            pass

        def generate(self, inputs, ids, limit, **kwargs):
            return {"active_requests_per_decode_forward": {len(ids): 1}, "trace": [],
                    "requests": [{"request_id": q, "token_ids": [10 + i], "new_tokens": 1,
                                  "finish_reason": "length", "accepted_draft_tokens": None,
                                  "verification_rounds": None, "ttft_generate_s": 0.1,
                                  "latency_generate_s": 0.2, "tpot_s": None} for i, q in enumerate(ids)]}

    processor = Processor()
    result = run_cohort(Engine(), processor, [
        {"id": "a", "turns": ["a1", "a2"], "image": None},
        {"id": "b", "turns": ["b1"], "image": None}], {"max_new_tokens": 1}, "greedy")
    assert [len(c) for c in processor.calls] == [2, 1]
    assert processor.calls[1][0][2]["content"][0]["text"] == "10"
    assert [len(q["turns"]) for q in result["questions"]] == [2, 1]
    assert result["active_requests_per_decode_forward"] == {2: 1, 1: 1}
    assert compare_outputs([result], [result]) == []
