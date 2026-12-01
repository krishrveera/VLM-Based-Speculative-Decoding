from types import SimpleNamespace

import pytest
import torch

from diagnose_batch import (compare_output, configure_backend, engine_run, first_difference,
                            hf_run, isolation_checks, perturb_second_image, prepare_processor_inputs,
                            processor_alignment, replay_prefixes, run, tensor_delta, trim_at_stop)
from test_qwen_batch import model, text_inputs


def test_token_boundaries_and_identical_prefix_margin():
    assert first_difference([1, 2], [1, 2]) is None
    assert first_difference([1], [1, 2]) == 1
    assert trim_at_stop([1, 9, 0, 0], {9}) == [1, 9]
    first = torch.tensor([0.0, 5.0, 1.0, 2.0])
    left = [first, torch.tensor([0.0, 1.0, 5.0, 4.9])]
    right = [first, torch.tensor([0.0, 1.0, 4.8, 5.0])]
    report = compare_output([1, 2], [1, 3], left, right)
    assert report["first_difference_token"] == 1
    divergence = report["identical_prefix_first_divergence"]
    assert divergence["prefix_token_ids"] == [1]
    assert divergence["left"]["top1_top2_margin"] == pytest.approx(0.1, abs=1e-6)
    assert divergence["right"]["top1_top2_margin"] == pytest.approx(0.2, abs=1e-6)
    assert report["first_step"]["logit_delta"]["equal"]


def test_tensor_comparison_handles_shapes_and_nonfinite_values():
    assert not tensor_delta(torch.zeros(2), torch.zeros(3))["equal"]
    result = tensor_delta(torch.tensor([1.0, float("inf")]), torch.tensor([1.5, float("inf")]))
    assert result["max_abs_delta"] == 0.5 and result["nonfinite_mismatches"] == 0


@pytest.mark.parametrize("dtype,strict,tf32,bf16", [
    ("bfloat16", False, True, True), ("bfloat16", True, False, False), ("float32", False, False, True)])
def test_backend_policy_is_explicit_and_baseline_is_unchanged(dtype, strict, tf32, bf16):
    fake = SimpleNamespace(backends=SimpleNamespace(
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True, allow_bf16_reduced_precision_reduction=True)),
        cudnn=SimpleNamespace(allow_tf32=True)),
        get_float32_matmul_precision=lambda: "high", are_deterministic_algorithms_enabled=lambda: False)
    report = configure_backend(fake, dtype, strict)
    assert report["before"]["cuda_matmul.allow_tf32"] is True
    assert report["effective"]["cuda_matmul.allow_tf32"] is tf32
    assert report["effective"]["cudnn.allow_tf32"] is tf32
    assert report["effective"]["cuda_matmul.allow_bf16_reduced_precision_reduction"] is bf16


def image_inputs():
    torch.manual_seed(23)
    prompts = [[10, 251, 250, 252, 13], [20, 251, 250, 250, 250, 250, 252, 21, 22]]
    pixels = [torch.randn(4, 12), torch.randn(16, 12)]
    grids = [[1, 2, 2], [1, 4, 4]]
    batch = {**text_inputs(prompts), "pixel_values": torch.cat(pixels), "image_grid_thw": torch.tensor(grids)}
    singles = [{**text_inputs([prompt]), "pixel_values": pixels[row], "image_grid_thw": torch.tensor([grids[row]])}
               for row, prompt in enumerate(prompts)]
    return batch, singles


def test_processor_comparison_uses_request_image_and_unpadded_mrope(model):
    batch, singles = image_inputs()
    report = processor_alignment(model, batch, singles, ["small", "large"])
    assert all(row[field]["equal"] for row in report
               for field in ("input_ids", "pixel_values", "image_grid_thw", "position_ids"))
    assert report[0]["batch_padding_tokens"] == 4
    altered = dict(batch)
    altered["pixel_values"] = batch["pixel_values"].roll(1, dims=0)
    report = processor_alignment(model, altered, singles, ["small", "large"])
    assert not report[0]["pixel_values"]["equal"]


def test_real_tiny_target_captures_engine_and_hf_scores_without_changing_outputs(model, monkeypatch):
    # Actual model execution is CPU-only here; production run() requires CUDA/Slurm.
    for field in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, field, lambda: None)
    for field in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, field, lambda: 0)
    batch, _ = image_inputs()
    ids = ["small", "large"]
    engine, engine_scores = engine_run(model, batch, ids, 4, 0, {255})
    hf, hf_scores = hf_run(model, batch, ids, 4, 0, {255})
    assert [r["token_ids"] for r in engine["requests"]] == [r["token_ids"] for r in hf["requests"]]
    for row in engine["requests"]:
        key = row["request_id"]
        assert len(engine_scores[key]) == len(hf_scores[key]) == row["new_tokens"]
    assert len(engine["trace"][0]["request_ids"]) == 2


def test_diagnostic_refuses_unallocated_execution(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="Slurm allocation"):
        run(SimpleNamespace())


def test_processor_text_mutation_does_not_contaminate_serial_prompts():
    calls = []
    def processor(*, text, images, **kwargs):
        calls.append(list(text))
        for index in range(len(text)):
            text[index] = text[index].replace("<image>", "<image><image>")
        return {"text": text}
    original = ["A <image>", "B <image>"]
    batch, singles = prepare_processor_inputs(processor, original, ["a", "b"])
    assert original == ["A <image>", "B <image>"]
    assert calls == [original, [original[0]], [original[1]]]
    assert [single["text"][0] for single in singles] == batch["text"]


def test_second_image_perturbation_preserves_shapes_and_first_image():
    batch, singles = image_inputs()
    changed, evidence = perturb_second_image(batch, singles)
    assert changed["pixel_values"].shape == batch["pixel_values"].shape
    assert evidence["first_image_unchanged"]["equal"]
    assert evidence["input_ids_unchanged"]["equal"]
    assert not evidence["second_image_change"]["equal"]
    torch.testing.assert_close(batch["pixel_values"][:4], singles[0]["pixel_values"], rtol=0, atol=0)


def mock_cuda_diagnostic(monkeypatch):
    for field in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, field, lambda: None)
    for field in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, field, lambda: 0)


def test_image_isolation_and_row_swap_use_logical_request_ids(model, monkeypatch):
    mock_cuda_diagnostic(monkeypatch)
    batch, singles = image_inputs()
    ids = ["small", "large"]
    baseline, scores = engine_run(model, batch, ids, 4, 0, {255})
    swapped = {"input_ids": batch["input_ids"].flip(0), "attention_mask": batch["attention_mask"].flip(0),
               "pixel_values": torch.cat((singles[1]["pixel_values"], singles[0]["pixel_values"])),
               "image_grid_thw": batch["image_grid_thw"].flip(0)}
    report = isolation_checks(model, batch, singles, swapped, ids, 4, 0, {255}, baseline, scores)
    assert report["unchanged_first_request"]["exact_tokens"]
    assert report["unchanged_first_request"]["steps"][0]["forward_geometry"]["left"]["request_ids"] == ids
    assert report["perturbed_processor_alignment"][0]["position_ids"]["equal"]
    assert report["perturbed_processor_alignment"][0]["pixel_values"]["equal"]
    assert all(step["logit_delta"]["max_abs_delta"] < 1e-5 for step in report["unchanged_first_request"]["steps"])
    assert all(report["row_swap"][key]["exact_tokens"] for key in ids)
    assert all(row["position_ids"]["equal"] and row["pixel_values"]["equal"]
               for row in report["swapped_processor_alignment"])


def test_cached_prefix_replay_reuses_actual_vision_and_checks_kv_tail(model, monkeypatch):
    mock_cuda_diagnostic(monkeypatch)
    batch, _ = image_inputs()
    ids, capture = ["small", "large"], {}
    baseline, scores = engine_run(model, batch, ids, 4, 0, {255}, replay_capture=capture, replay_steps=[0, 2])
    assert capture["prefill_embeds"].device.type == "cpu"
    def no_vision(*args, **kwargs):
        raise AssertionError("Replay must reuse captured vision embeddings")
    monkeypatch.setattr(model.visual, "forward", no_vision)
    tokens = {row["request_id"]: row["token_ids"] for row in baseline["requests"]}
    replay = replay_prefixes(model, batch, ids, tokens, scores, capture, [0, 2, 100], 0)
    assert replay["steps"][-1]["status"] == "not_active"
    for step in replay["steps"][:2]:
        assert step["cached_forward"]["last_logical_positions"] == step["batched_recompute"]["last_logical_positions"]
        assert step["cached_forward"]["valid_key_counts"] == step["batched_recompute"]["valid_key_counts"]
        for row in step["requests"].values():
            assert row["cached_vs_batched_logits"]["max_abs_delta"] < 1e-5
            assert row["cached_vs_serial_logits"]["max_abs_delta"] < 1e-5
            for layer in row["kv_tail_samples"].values():
                for sample in layer.values():
                    assert sample["cached_vs_batched"]["max_abs_delta"] < 1e-5
    assert "not a whole-cache" in replay["kv_evidence_scope"]


def test_replay_tracks_surviving_request_after_other_row_retires(model, monkeypatch):
    mock_cuda_diagnostic(monkeypatch)
    batch = text_inputs([[11, 12, 13, 14], [21, 22, 23]])
    ids, capture = ["early", "survivor"], {}
    probe, _ = engine_run(model, batch, ids, 1, 0, set())
    stop = probe["requests"][0]["token_ids"][0]
    assert stop != probe["requests"][1]["token_ids"][0]
    baseline, scores = engine_run(model, batch, ids, 4, 0, {stop}, replay_capture=capture, replay_steps=[0, 2])
    tokens = {row["request_id"]: row["token_ids"] for row in baseline["requests"]}
    replay = replay_prefixes(model, batch, ids, tokens, scores, capture, [2], 0)
    assert replay["steps"][0]["active_request_ids"] == ["survivor"]
    assert replay["steps"][0]["requests"]["survivor"]["cached_vs_batched_logits"]["max_abs_delta"] < 1e-5
