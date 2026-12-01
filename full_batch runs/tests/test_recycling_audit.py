"""Diagnostic observation preserves execution and catches evidence/state defects."""
import copy
import json
from types import SimpleNamespace

import pytest
import torch

from engine import BatchedTarget
from recycling_adapter import UpstreamRecyclingAdapter
from recycling_audit import (RecyclingAudit, _ranked_argmax, all_logits_finite,
                             ranked_logit_proof, replay_verification)
from test_qwen_batch import model, text_inputs


def make_adapter(cls=UpstreamRecyclingAdapter, vocab=64):
    # Tests exercise the real adapter methods without a pinned upstream checkout.
    adapter = cls.__new__(cls)
    adapter.vocab_size, adapter.matrix_top_k, adapter.draft_len = vocab, 8, 10
    adapter.image_token_id, adapter._requests = vocab - 6, {}
    adapter.metadata = {"upstream_commit": "290486861eabd746075ca776adb66175636c1fc0"}
    return adapter


def logits(targets, vocab=64):
    value = -torch.arange(vocab).float().expand(len(targets), vocab).clone()
    value[:, 50] = 10
    value.scatter_(1, torch.tensor(targets).view(-1, 1), 100)
    return value


@pytest.mark.parametrize("draft,targets", [([], [1]), ([3, 1], [3, 1, 2])])
def test_raw_escape_replay_and_tokens_preserved(draft, targets):
    adapter = make_adapter()
    adapter.seed("a", [5, 6], logits([6, 1]), 1)
    adapter.commit("a", [2, 3, 1, 2])
    expected = adapter.verify("a", draft, logits(targets))
    adapter = make_adapter()
    with RecyclingAudit(adapter) as audit:
        adapter.seed("a", [5, 6], logits([6, 1]), 1)
        adapter.commit("a", [2, 3, 1, 2])
        actual = adapter.verify("a", draft, logits(targets))
    assert actual == expected
    event = next(item for item in audit.events if item["operation"] == "verify")
    assert event["independent_replay"]["passed"]
    if draft:
        assert event["result"]["cycle_escape"]["phase"] == "post_acceptance"
    else:
        # Force a fallback cycle using the last token that completes 1,2,3 twice.
        assert event["result"]["cycle_escape"] is None
    json.dumps(audit.report(), allow_nan=False)


def test_fallback_escape_and_evidence_tampering():
    adapter = make_adapter()
    with RecyclingAudit(adapter) as audit:
        adapter.seed("a", [5], logits([1]), 1)
        adapter.commit("a", [2, 3, 1, 2])
        adapter.verify("a", [], logits([3]))
    event = audit.events[-1]
    assert event["independent_replay"]["passed"]
    assert event["result"]["cycle_escape"]["suppressed_token_ids"] == [3]
    assert event["result"]["tokens"] == [50]
    for key, replacement in [("suppressed_token_ids", [50]), ("replacement_token", 4)]:
        changed = copy.deepcopy(event)
        changed["result"]["cycle_escape"][key] = replacement
        assert not replay_verification(changed)["passed"]
    changed = copy.deepcopy(event)
    changed["generated_prefix_before_escape"][0] = 9
    assert not replay_verification(changed)["passed"]


def test_rank_proof_keeps_twenty_first_and_lowest_id_tie():
    row = torch.ones(150528)
    proof = ranked_logit_proof(row)
    assert [item["token_id"] for item in proof["candidates"]] == list(range(21))
    assert proof["omitted_boundary"] == {"max_score": 1.0, "lowest_token_id_at_max": 21}
    assert _ranked_argmax(proof, list(range(20))) == 20
    altered = copy.deepcopy(proof)
    altered["omitted_boundary"]["max_score"] = 2
    with pytest.raises(ValueError, match="omitted"):
        _ranked_argmax(altered, [])
    altered = copy.deepcopy(proof)
    altered["candidates"][0], altered["candidates"][1] = altered["candidates"][1], altered["candidates"][0]
    with pytest.raises(ValueError, match="ordering"):
        _ranked_argmax(altered, [])


def test_seed_records_duplicate_last_position_and_isolation():
    adapter = make_adapter()
    with RecyclingAudit(adapter) as audit:
        adapter.seed("a", [7, 8, 7], logits([1, 2, 3]), 3)
        adapter.seed("b", [9], logits([4]), 4)
        adapter.verify("a", [11, 12], logits([5, 6, 7]))
        adapter.commit("a", [5])
    seed = audit.events[0]
    assert seed["logits_shape"] == [3, 64] and seed["prompt_token_count"] == 3
    assert seed["logits_numel"] == 192 and seed["all_logits_finite"]
    assert seed["adjacency_update"]["passed"]
    row = next(row for row in seed["adjacency_update"]["rows"] if row["token_id"] == 7)
    assert row["last_input_position"] == 2 and row["topk_token_ids"][0] == 3
    assert audit.report()["checks"]["request_isolation_passed"]
    assert audit.report()["parameters"] == {"vocab_size": 64, "matrix_top_k": 8, "draft_len": 10,
                                             "image_token_id": 58}
    assert not audit.report()["checks"]["prefill_alignment_passed"]  # No model observer was supplied.
    assert adapter._requests["b"].generated == [4]


def test_nonfinite_seed_logits_are_visible_without_changing_algorithm():
    adapter = make_adapter()
    raw = logits([2])
    raw[0, 3] = float("inf")
    with RecyclingAudit(adapter) as audit:
        adapter.seed("a", [1], raw, 3)
    assert not audit.events[0]["all_logits_finite"]
    assert audit.events[0]["input_logits_unchanged"]
    assert not audit.report()["checks"]["raw_logits_finite"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("nonfinite", [None, float("nan"), float("inf"), -float("inf")])
def test_bounded_finiteness_matches_original_for_strided_logits(monkeypatch, dtype, nonfinite):
    raw = torch.arange(2 * 17 * 19, dtype=dtype).reshape(2, 17, 19).transpose(1, 2)
    if nonfinite is not None:
        raw[-1, -1, -1] = nonfinite
    before = raw.clone()
    original = torch.isfinite
    expected = bool(original(raw).all())
    seen = []

    def bounded(value):
        assert value.numel() <= 31
        assert value.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
        seen.append(value.numel())
        return original(value)

    monkeypatch.setattr(torch, "isfinite", bounded)
    assert all_logits_finite(raw, max_elements=31) == expected
    assert len(seen) > 1
    torch.testing.assert_close(raw, before, rtol=0, atol=0, equal_nan=True)


def test_bounded_finiteness_handles_empty_scalar_and_invalid_limits():
    assert all_logits_finite(torch.empty(0, 7), max_elements=1)
    assert all_logits_finite(torch.tensor(1.0), max_elements=1)
    assert not all_logits_finite(torch.tensor(float("nan")), max_elements=1)
    for limit in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive element bound"):
            all_logits_finite(torch.ones(2), max_elements=limit)


def test_prefill_observer_bounds_finite_temporary_without_changing_logits(monkeypatch):
    raw = torch.ones(3, 513, 1024)
    original = torch.isfinite
    seen = []

    def bounded(value):
        assert value.numel() <= 1 << 20
        seen.append(value.numel())
        return original(value)

    monkeypatch.setattr(torch, "isfinite", bounded)
    observer = RecyclingAudit(make_adapter())
    observer._forward(None, (), {"input_ids": torch.ones(3, 513, dtype=torch.long),
                                  "attention_mask": torch.ones(3, 513, dtype=torch.long)},
                      SimpleNamespace(logits=raw))
    assert len(seen) > 1
    assert observer.events[-1]["all_logits_finite"] is True
    assert observer.events[-1]["logits_numel"] == raw.numel()
    assert torch.equal(raw, torch.ones_like(raw))


def test_detects_other_request_state_corruption():
    class Broken(UpstreamRecyclingAdapter):
        def commit(self, request_id, emitted_tokens):
            super().commit(request_id, emitted_tokens)
            self._requests["b"].adjacency[0, 0] = 7
    adapter = make_adapter(Broken)
    with RecyclingAudit(adapter) as audit:
        adapter.seed("a", [1], logits([2]), 2)
        adapter.seed("b", [3], logits([4]), 4)
        adapter.commit("a", [5])
    assert not audit.events[-1]["isolation"]["other_requests_unchanged"]
    assert not audit.report()["checks"]["request_isolation_passed"]


def test_context_restores_methods_and_model_hook_on_error():
    adapter, target = make_adapter(), torch.nn.Linear(2, 2)
    original = adapter.seed.__func__
    with pytest.raises(RuntimeError, match="interrupted"):
        with RecyclingAudit(adapter, model=target) as audit:
            assert target._forward_hooks
            raise RuntimeError("interrupted")
    assert adapter.seed.__func__ is original and not target._forward_hooks
    assert all(name not in adapter.__dict__ for name in audit.METHODS)


def test_real_ragged_image_prefill_and_engine_results_unchanged(model):
    torch.manual_seed(39)
    prompts = [[10, 251, 250, 252] + list(range(1, 250)),
               [20, 251, 250, 250, 250, 250, 252] + list(range(249, 0, -1)) + [21, 22]]
    inputs = {**text_inputs(prompts), "pixel_values": torch.randn(20, 12),
              "image_grid_thw": torch.tensor([[1, 2, 2], [1, 4, 4]])}
    adapter = make_adapter(vocab=256)
    engine = BatchedTarget(model, 0, {255}, 250, adapter)
    expected = engine.generate(inputs, ["short", "long"], 12, "recycling", True)
    persisted = []
    with RecyclingAudit(adapter, model=model, scope="cohort-0", sink=persisted.append) as audit:
        actual = engine.generate(inputs, ["short", "long"], 12, "recycling", True)
    for left, right in zip(expected["requests"], actual["requests"]):
        for field in ("token_ids", "finish_reason", "cycle_escapes", "acceptance_lengths", "proposed_lengths"):
            assert left[field] == right[field]
    seeds = [event for event in audit.events if event["operation"] == "seed"]
    assert [event["prefill_alignment"]["unpadded_offset"] for event in seeds] == [5, 0]
    assert [event["logits_shape"] for event in seeds] == [[253, 256], [258, 256]]
    report = audit.report()
    for field in ("prefill_alignment_passed", "adjacency_updates_passed", "request_isolation_passed",
                  "verification_replay_passed", "input_logits_unchanged"):
        assert report["checks"][field], field
    assert persisted == audit.events and not adapter._requests
    assert report["diagnostic_only"] and not report["performance_measurements"]
    assert not model._forward_hooks


def test_identical_prompt_alignment_is_explicitly_ambiguous():
    adapter = make_adapter()
    audit = RecyclingAudit(adapter)
    audit._forward(None, (), {"input_ids": torch.tensor([[1, 2], [1, 2]]),
                             "attention_mask": torch.ones(2, 2)},
                   SimpleNamespace(logits=torch.zeros(2, 2, 64)))
    result = audit._seed_alignment([1, 2], torch.zeros(2, 64))
    assert result["candidate_rows"] == [0, 1] and not result["passed"]
