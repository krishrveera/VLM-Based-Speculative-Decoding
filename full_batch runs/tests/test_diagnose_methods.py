from types import SimpleNamespace

import pytest
import torch

from diagnose_methods import (UPSTREAM_COMMIT, batching_proof, compare_requests, error_record,
                              make_engine, parse_args, pinned_checkpoint, run, run_engine, verify_upstream)
from test_qwen_batch import model, text_inputs
from test_tree_engine import ControlledAdapter


def test_defaults_preserve_priority_pair_and_bounded_diagnostic():
    args = parse_args(["campaign", "source"])
    assert args.methods == ["vispec", "eagle"]
    assert args.question_ids == ["mmspec_401", "mmspec_236"]
    assert args.max_new_tokens == 64 and args.dtype == "bfloat16"
    assert not args.strict_accumulation


@pytest.mark.parametrize("change", ["revision", "repository", "snapshot", "not_ready"])
def test_checkpoint_pin_rejects_mismatched_assets(tmp_path, change):
    revision = "a" * 40
    path = tmp_path / revision
    path.mkdir()
    entry = {"status": "ready", "repo_id": "owner/model", "revision": revision, "snapshot_path": str(path)}
    mapping = {"eagle": "owner/model"}
    assert pinned_checkpoint({"eagle": entry}, mapping, "eagle") == entry
    if change == "revision":
        entry["revision"] = "main"
    elif change == "repository":
        entry["repo_id"] = "owner/wrong-architecture"
    elif change == "snapshot":
        entry["snapshot_path"] = str(tmp_path)
    else:
        entry["status"] = "downloading"
    with pytest.raises(ValueError, match="eagle"):
        pinned_checkpoint({"eagle": entry}, mapping, "eagle")


def test_upstream_requires_exact_revision_and_clean_method_source(monkeypatch, tmp_path):
    import diagnose_methods
    responses = iter([UPSTREAM_COMMIT + "\n", ""])
    monkeypatch.setattr(diagnose_methods.subprocess, "check_output", lambda *a, **k: next(responses))
    assert verify_upstream(tmp_path)["method_source_clean"]
    responses = iter(["b" * 40])
    with pytest.raises(ValueError, match="revision"):
        verify_upstream(tmp_path)
    responses = iter([UPSTREAM_COMMIT, "?? method/eagle/injected.py\n"])
    with pytest.raises(ValueError, match="untracked"):
        verify_upstream(tmp_path)


def test_comparison_aligns_ids_and_reports_tokens_and_finish_reasons_separately():
    left = [{"request_id": "a", "token_ids": [1, 2, 3], "finish_reason": "eos"},
            {"request_id": "b", "token_ids": [4], "finish_reason": "length"}]
    right = [{"request_id": "b", "token_ids": [4], "finish_reason": "eos"},
             {"request_id": "a", "token_ids": [1, 9], "finish_reason": "length"}]
    result = compare_requests(left, right)
    assert result["a"]["first_difference_token"] == 1
    assert result["a"]["identical_prefix_token_ids"] == [1]
    assert result["b"]["exact_tokens"] and not result["b"]["same_finish_reason"]
    with pytest.raises(ValueError, match="unique request IDs"):
        compare_requests(left, [right[0], right[0]])


def test_real_tiny_target_method_trace_compares_batched_tree_and_greedy(model, monkeypatch):
    # CPU test only; run() still rejects production use outside Slurm/CUDA.
    from tree_engine import BatchedTreeTarget
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    torch.manual_seed(23)
    prompts = {"small": [10, 251, 250, 252, 13],
               "large": [20, 251, 250, 250, 250, 250, 252, 21, 22]}
    pixels, grids = [torch.randn(4, 12), torch.randn(16, 12)], [[1, 2, 2], [1, 4, 4]]
    inputs = {**text_inputs(list(prompts.values())), "pixel_values": torch.cat(pixels),
              "image_grid_thw": torch.tensor(grids)}
    greedy, adapter = make_engine("greedy", model, 0, set(), "unused")
    assert adapter is None and greedy.model is model
    reference = run_engine(greedy, inputs, list(prompts), 8, "greedy")
    expected = {row["request_id"]: row["token_ids"] for row in reference["requests"]}
    controlled = ControlledAdapter(prompts, expected, reject_first=["large"])
    tree = BatchedTreeTarget(model, 0, set(), 250, controlled)
    batched = run_engine(tree, inputs, list(prompts), 8, "vispec")
    comparison = compare_requests(batched["requests"], reference["requests"])
    assert all(row["exact_tokens"] and row["same_finish_reason"] for row in comparison.values())
    proof = batching_proof(batched, {"small": "image-a", "large": "image-b"})
    assert proof["shared_speculative_verification"] and proof["distinct_images_in_shared_forward"]
    assert proof["unequal_prompt_lengths"] and proof["unequal_acceptance_in_shared_forward"]
    for row, (key, prompt) in enumerate(prompts.items()):
        single = {**text_inputs([prompt]), "pixel_values": pixels[row],
                  "image_grid_thw": torch.tensor([grids[row]])}
        serial = run_engine(tree, single, [key], 8, "vispec")
        assert serial["requests"][0]["token_ids"] == expected[key]
    assert batched["diagnostic_only"] and batched["peak_allocated_bytes"] == 0


@pytest.mark.parametrize("method", ["vispec", "eagle", "eagle2"])
def test_learned_factory_passes_same_target_and_mapped_snapshot(model, monkeypatch, method):
    import drafter_adapter
    calls = []
    def fake_adapter(actual_method, target, path, upstream):
        calls.append((actual_method, target, path, upstream))
        return SimpleNamespace(method=actual_method)
    monkeypatch.setattr(drafter_adapter, "UpstreamDrafterAdapter", fake_adapter)
    engine, adapter = make_engine(method, model, 0, {255}, "pinned-upstream", {"snapshot_path": "pinned-drafter"})
    assert engine.model is model and engine.adapter is adapter
    assert calls == [(method, model, "pinned-drafter", "pinned-upstream")]


def test_oom_status_retains_phase_and_unallocated_execution_is_rejected(monkeypatch):
    try:
        raise torch.cuda.OutOfMemoryError("diagnostic fixture")
    except torch.cuda.OutOfMemoryError as error:
        record = error_record(error, SimpleNamespace(last_operation={"phase": "verify", "input_shape": [2, 31]}))
    assert record["status"] == "observed_oom" and record["last_operation"]["input_shape"] == [2, 31]
    assert "OutOfMemoryError" in record["error"]["traceback"]
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="Slurm allocation"):
        run(SimpleNamespace())
