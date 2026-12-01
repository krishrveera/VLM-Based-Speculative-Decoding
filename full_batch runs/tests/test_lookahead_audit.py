"""Observe released Lookahead without changing its verifier or KV operations."""
import copy
import json

import pytest
import torch

from engine import BatchedTarget
from lookahead_adapter import LookaheadAdapter
from lookahead_audit import (
    LookaheadAudit, LookaheadAuditError, cache_manifest, derive_parents,
    validate_committed_path,
)
from tree_engine import BatchedTreeTarget, TreeProposal, gather_path_cache
import tree_engine as tree_module
from test_lookahead_adapter import adapter
from test_qwen_batch import model, text_inputs


TOKENS = [7, 10, 20, 30]
MASK = [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 1, 1]]
DEPTHS = [0, 1, 1, 2]
PREDICTIONS = [10, 20, 99, 40]


def test_pinned_storage_order_sibling_is_rejected_even_with_equal_token_values(adapter):
    tree = TreeProposal(torch.tensor(TOKENS), [[0, 1], [0, 2, 3]],
                        torch.tensor(MASK).bool(), torch.tensor(DEPTHS))
    emitted, accepted, selected = adapter.verify(tree, PREDICTIONS)
    assert (emitted, accepted, selected) == ([10, 20, 99], 2, [0, 1, 2])
    assert derive_parents(TOKENS, MASK, DEPTHS) == [-1, 0, 0, 2]
    with pytest.raises(ValueError, match="expected committed chain"):
        validate_committed_path(TOKENS, MASK, DEPTHS, PREDICTIONS, selected, emitted)
    # Token equality cannot hide traversal between siblings.
    with pytest.raises(ValueError, match="expected committed chain"):
        validate_committed_path([7, 10, 10, 30], MASK, DEPTHS,
                                [10, 10, 99, 40], selected, [10, 10, 99])


def test_only_actual_eos_or_cap_truncated_prefix_is_audited():
    assert validate_committed_path(TOKENS, MASK, DEPTHS, PREDICTIONS,
                                   [0, 1, 2], [10, 20]) == [0, 1]
    changed = copy.deepcopy(MASK)
    changed[3][1] = 1
    with pytest.raises(ValueError, match="unique root-to-node"):
        derive_parents(TOKENS, changed, DEPTHS)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_all_layer_hashes_match_real_gather_and_notice_one_last_layer_value(dtype):
    torch.manual_seed(5)
    cache = tuple(tuple(torch.randn(2, 2, 9, 4).to(dtype) for _ in range(2)) for _ in range(3))
    # A ragged request has two masked left-pad positions, five valid old tokens,
    # and deliberately nonconsecutive selected query nodes.
    expected = cache_manifest(cache, 1, 2, 7, [0, 1])
    gathered = gather_path_cache(cache, 1, 7, 5, [0, 1])
    assert expected == cache_manifest(gathered, 0, 0, 7)
    gathered[-1][-1][0, 1, 6, 3] += 1
    actual = cache_manifest(gathered, 0, 0, 7)
    assert actual[:-1] == expected[:-1]
    assert actual[-1][0] == expected[-1][0]
    assert actual[-1][1] != expected[-1][1]


def image_inputs():
    torch.manual_seed(23)
    prompts = [[10, 251, 250, 252, 13, 10, 13, 10, 13],
               [20, 251, 250, 250, 250, 250, 252, 21, 22]]
    return {**text_inputs(prompts), "pixel_values": torch.cat([torch.randn(4, 12), torch.randn(16, 12)]),
            "image_grid_thw": torch.tensor([[1, 2, 2], [1, 4, 4]])}


def test_real_two_image_audit_preserves_outputs_restores_instances_and_checks_every_layer(adapter, model):
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter)
    inputs = image_inputs()
    baseline = engine.generate(inputs, ["small", "large"], 10, method="lookahead", diagnostic=True)
    before_engine, before_adapter = set(engine.__dict__), set(adapter.__dict__)
    sink = []
    with LookaheadAudit(adapter, engine=engine, scope="batch/cohort-0", sink=sink.append) as audit:
        result = engine.generate(inputs, ["small", "large"], 10, method="lookahead", diagnostic=True)
        # A second generation resets request state but retains audit history.
        again = engine.generate(inputs, ["small", "large"], 10, method="lookahead", diagnostic=True)
    assert set(engine.__dict__) == before_engine
    assert set(adapter.__dict__) == before_adapter
    assert audit.current_cache is None
    assert [r["token_ids"] for r in result["requests"]] == [r["token_ids"] for r in baseline["requests"]]
    assert [r["token_ids"] for r in again["requests"]] == [r["token_ids"] for r in baseline["requests"]]
    report = audit.report()
    assert report["passed"] and report["completed_generations"] == 2
    assert report["events"] == sink and report["algorithm_changed"] is False
    checks = [event for event in sink if event["kind"] == "cache_check"]
    assert len(checks) == report["verification_rounds"]
    assert all(event["bitwise_equal"] and len(event["observed_cache_layers"]) == 2 for event in checks)
    verifies = [event for event in sink if event["kind"] == "verification"]
    assert all(event["ancestry_valid"] and event["target_geometry_matches_proposal"] for event in verifies)
    assert len([event for event in verifies if event["cache_status"] == "retired_no_gather"]) == 4
    assert {event["generation"] for event in verifies} == {0, 1}
    json.dumps(report)


def test_one_corrupted_post_gather_value_fails_before_next_target_call_and_restores(adapter, model, monkeypatch):
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter)
    original = tree_module.gather_path_cache
    count = {"calls": 0}

    def corrupt_once(*args, **kwargs):
        result = original(*args, **kwargs)
        count["calls"] += 1
        if count["calls"] == 1:
            result[-1][-1][0, -1, -1, -1] += 1
        return result

    monkeypatch.setattr(tree_module, "gather_path_cache", corrupt_once)
    with LookaheadAudit(adapter, engine=engine, scope="corrupt") as audit:
        with pytest.raises(LookaheadAuditError, match="Packed logical KV"):
            engine.generate(image_inputs(), ["small", "large"], 10, method="lookahead")
    report = audit.report()
    assert not report["passed"]
    mismatch = next(event for event in report["events"] if event["kind"] == "cache_check" and not event["bitwise_equal"])
    assert mismatch["source_round_index"] == 0 and mismatch["request_id"] == "small"
    assert mismatch["expected_cache_layers"][:-1] == mismatch["observed_cache_layers"][:-1]
    assert not hasattr(engine, "_lookahead_audit_active")
    assert "generate" not in engine.__dict__ and "verify" not in adapter.__dict__
    assert audit.current_cache is None


class PrescribedLookahead:
    """Controlled proposals, with the actual released storage-order verifier."""
    method = "lookahead"
    metadata = {"test_only": True}
    verify = LookaheadAdapter.verify

    def reset(self):
        pass

    def release(self, request_id):
        pass

    def commit(self, request_id, tokens, finished):
        pass

    def propose(self, request_id, hidden, full_ids, **kwargs):
        return (torch.tensor([TOKENS]), torch.tensor([[0, 1, -1], [0, 2, 3]]),
                torch.tensor(MASK).reshape(1, 1, 4, 4), torch.tensor(DEPTHS))


def scripted_engine(model, monkeypatch):
    adapter = PrescribedLookahead()
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter)
    original = engine._forward

    def prescribed_logits(**kwargs):
        output, hidden, embeds = original(**kwargs)
        desired = PREDICTIONS if kwargs["attention_mask"].ndim == 4 else [7] * output.logits.shape[1]
        output.logits.fill_(-100)
        for offset, token in enumerate(desired):
            output.logits[:, offset, token] = 100
        return output, hidden, embeds

    monkeypatch.setattr(engine, "_forward", prescribed_logits)
    return adapter, engine


def test_full_engine_sibling_failure_retains_minimal_reproduction_and_never_recovers(model, monkeypatch):
    adapter, engine = scripted_engine(model, monkeypatch)
    with LookaheadAudit(adapter, engine=engine, scope="bad-branch") as audit:
        with pytest.raises(LookaheadAuditError, match="expected committed chain") as failure:
            engine.generate(text_inputs([[11, 12, 13]]), ["request"], 4, method="lookahead")
        reproduction = failure.value.reproduction
        assert reproduction["tree_mask"] == MASK and reproduction["tree_tokens"] == TOKENS
        assert reproduction["predictions"] == PREDICTIONS
        assert reproduction["committed_tokens"] == [10, 20, 99]
        assert reproduction["cached_path"] == [0, 1, 2]
        assert reproduction["context_token_ids"] == [11, 12, 13, 7]
        # A later matching short output never erases an earlier invalid branch.
        result = engine.generate(text_inputs([[11, 12, 13]]), ["request"], 3, method="lookahead")
        assert result["requests"][0]["token_ids"] == [7, 10, 20]
    assert audit.report()["completed_generations"] == 1
    assert not audit.report()["passed"]
    json.dumps(audit.report())


def test_cap_truncation_does_not_claim_unperformed_gather(model, monkeypatch):
    adapter, engine = scripted_engine(model, monkeypatch)
    with LookaheadAudit(adapter, engine=engine, scope="cap-truncated") as audit:
        engine.generate(text_inputs([[11, 12, 13]]), ["request"], 3, method="lookahead")
    report = audit.report()
    assert report["passed"]
    event = next(event for event in report["events"] if event["kind"] == "verification")
    assert event["selected_path"] == [0, 1, 2] and event["cached_path"] == [0, 1]
    assert event["cache_status"] == "retired_no_gather" and event["expected_cache_layers"] is None


def test_prefill_only_retirement_is_explicit_and_does_not_invent_verification(adapter, model):
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter)
    with LookaheadAudit(adapter, engine=engine, scope="prefill-only") as audit:
        engine.generate(text_inputs([[11, 12, 13]]), ["request"], 1, method="lookahead")
    report = audit.report()
    assert report["passed"] and report["verification_rounds"] == 0 and report["cache_checks"] == 0
    assert any(event["kind"] == "prefill_retired_no_verification" for event in report["events"])


def test_ragged_image_paths_different_acceptance_and_retirement_keep_exact_logical_cache(model):
    torch.manual_seed(23)
    prompts = {"small": [10, 251, 250, 252, 13],
               "large": [20, 251, 250, 250, 250, 250, 252, 21, 22]}
    pixels = {"small": torch.randn(4, 12), "large": torch.randn(16, 12)}
    grids = {"small": [1, 2, 2], "large": [1, 4, 4]}
    expected = {}
    for key, prompt in prompts.items():
        inputs = {**text_inputs([prompt]), "pixel_values": pixels[key],
                  "image_grid_thw": torch.tensor([grids[key]])}
        expected[key] = BatchedTarget(model, 0, set(), 250).generate(inputs, [key], 32)["requests"][0]["token_ids"]
    stop_index = next(index for index in range(9, 16)
                      if expected["small"][index] not in expected["small"][:index]
                      and expected["small"][index] not in expected["large"][:24])

    class LinearLookahead(PrescribedLookahead):
        def propose(self, request_id, hidden, full_ids, **kwargs):
            generated = full_ids.shape[1] - len(prompts[request_id])
            depth = 3 if request_id == "small" else 1
            draft = expected[request_id][generated:generated + depth]
            if request_id == "large" and generated == 1:
                draft = [(draft[0] + 1) % 240]
            tokens = [int(full_ids[0, -1])] + draft
            count = len(tokens)
            return (full_ids.new_tensor([tokens]), full_ids.new_tensor([list(range(count))]),
                    torch.ones(1, 1, count, count, dtype=torch.long).tril(), full_ids.new_tensor(list(range(count))))

    adapter = LinearLookahead()
    engine = BatchedTreeTarget(model, 0, {expected["small"][stop_index]}, 250, adapter)
    inputs = {**text_inputs(list(prompts.values())), "pixel_values": torch.cat(list(pixels.values())),
              "image_grid_thw": torch.tensor(list(grids.values()))}
    with LookaheadAudit(adapter, engine=engine, scope="ragged-retire") as audit:
        result = engine.generate(inputs, list(prompts), 24, method="lookahead", diagnostic=True)
    assert result["requests"][0]["token_ids"] == expected["small"][:stop_index + 1]
    assert result["requests"][1]["token_ids"] == expected["large"][:24]
    report = audit.report()
    assert report["passed"]
    verifies = [event for event in report["events"] if event["kind"] == "verification"]
    first = [event for event in verifies if event["round_index"] == 0]
    assert [event["accepted_draft_tokens"] for event in first] == [3, 0]
    assert [event["query_tokens"] for event in first] == [4, 2]
    assert any(event["request_id"] == "large" and event["batch_row"] == 0 for event in verifies)
    assert any(event["past_tokens"] < event["past_width"] for event in verifies)
    assert all(event["bitwise_equal"] for event in report["events"] if event["kind"] == "cache_check")
