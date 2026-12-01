"""CPU hook-lifecycle checks with real tiny Qwen and pinned Accelerate 1.6.0.

These tests establish no GPU capacity or reference-admission result.
"""
import copy

import accelerate
import pytest
import torch
from transformers import Qwen2_5_VLForConditionalGeneration

from engine import BatchedTarget
from offload_runtime import DecoderWeightOffload, ForwardWitness, layer_indices, tensor_witness
from test_qwen_batch import model, text_inputs


@pytest.fixture
def target(model):
    config = copy.deepcopy(model.config)
    config.num_hidden_layers = 4
    torch.manual_seed(73)
    return Qwen2_5_VLForConditionalGeneration(config).eval()


def image_inputs():
    torch.manual_seed(91)
    return {**text_inputs([[10, 251, 250, 252, 13], [20, 251, 250, 250, 250, 250, 252, 21, 22]]),
            "pixel_values": torch.randn(20, 12), "image_grid_thw": torch.tensor([[1, 2, 2], [1, 4, 4]])}


def test_decoder_only_offload_preserves_every_logit_and_kv_layer(target):
    inputs = image_inputs()
    engine = BatchedTarget(target, 0, {255}, 250)
    with ForwardWitness(target) as resident:
        expected = engine.generate(inputs, ["image_a", "image_b"], 5, diagnostic=True)
    first = next(target.parameters())
    head = target.get_output_embeddings().weight
    offload = DecoderWeightOffload(target, [2, 3], execution_device="cpu").install()
    assert next(target.parameters()) is first
    assert target.get_output_embeddings().weight is head
    assert all(value.device.type == "meta" for value in target.model.layers[2].parameters())
    try:
        with ForwardWitness(target) as changed:
            actual = engine.generate(inputs, ["image_a", "image_b"], 5, diagnostic=True)
        assert resident.calls == changed.calls
        assert len(resident.calls) > 1
        assert all(len(call["cache"]) == 4 for call in changed.calls)
        assert [r["token_ids"] for r in actual["requests"]] == [r["token_ids"] for r in expected["requests"]]
        assert [r["finish_reason"] for r in actual["requests"]] == [r["finish_reason"] for r in expected["requests"]]
        checks = offload.report(check_weights=True)
        assert checks["passed"] and checks["cpu_backing_weights_unchanged"]
        assert not checks["failures"]
        for layer in checks["layers"].values():
            assert layer["calls"] == layer["offloaded_after_calls"] == len(changed.calls)
            assert layer["input_shapes"] == layer["output_shapes"]
    finally:
        offload.restore()
    assert all(value.device.type == "cpu" for value in target.parameters())
    assert all(not hasattr(layer, "_hf_hook") for layer in target.model.layers)


def test_materialization_guard_rejects_wrong_activation_dtype(target):
    offload = DecoderWeightOffload(target, [2], execution_device="cpu").install()
    try:
        with pytest.raises(ValueError, match="inputs changed device or FP32"):
            target.model.layers[2](hidden_states=torch.zeros(1, 1, 32, dtype=torch.float16))
        assert offload.failures
        assert not offload.report()["passed"]
    finally:
        offload.restore()


def test_batch_offload_then_resident_serial_restores_exact_weights_and_counts(target):
    inputs = image_inputs()
    engine = BatchedTarget(target, 0, {255}, 250)
    offload = DecoderWeightOffload(target, [2, 3], execution_device="cpu")
    with offload.phase("greedy_batch", "greedy", "batch", "offloaded"):
        with ForwardWitness(target) as first:
            expected = engine.generate(inputs, ["a", "b"], 3, diagnostic=True)
    with offload.phase("greedy_serial", "greedy", "serial", "resident"):
        with ForwardWitness(target) as second:
            actual = engine.generate(inputs, ["a", "b"], 3, diagnostic=True)
    assert first.calls == second.calls
    assert [r["token_ids"] for r in expected["requests"]] == [r["token_ids"] for r in actual["requests"]]
    assert not offload.installed
    batch, serial = offload.report(check_weights=True)["phases"]
    assert batch["target_calls"] == serial["target_calls"] == len(first.calls)
    assert batch["entry_checks"]["selected_parameter_devices"] == ["meta"]
    assert serial["entry_checks"]["selected_parameter_devices"] == ["cpu"]
    for phase in (batch, serial):
        assert phase["status"] == "completed"
        assert phase["entry_checks"]["selected_weight_bytes_verified"]
        assert phase["exit_checks"]["selected_weight_bytes_verified"]
    assert serial["start_layer_calls"] == serial["end_layer_calls"] == batch["end_layer_calls"]
    assert all(n == len(first.calls) for n in batch["end_layer_calls"].values())
    with offload.phase("vispec_batch", "vispec", "batch", "offloaded"):
        engine.generate(inputs, ["a", "b"], 3, diagnostic=True)
    offload.restore()
    assert offload.report(check_weights=True)["passed"]


def test_phase_transition_rejects_mutated_backing(target):
    offload = DecoderWeightOffload(target, [2], execution_device="cpu")
    first = next(iter(offload.backing[2].values()))
    first.view(-1)[0] += 1
    with pytest.raises(ValueError, match="changed selected weights"):
        with offload.phase("greedy_serial", "greedy", "serial", "resident"):
            pass


def test_forward_observer_restores_hooks_after_model_error(target):
    with pytest.raises(ValueError, match="named target inputs"):
        with ForwardWitness(target):
            target(torch.ones(1, 2, dtype=torch.long))
    assert not target._forward_hooks and not target._forward_pre_hooks


def test_tensor_witness_is_exact_and_does_not_change_strided_input():
    value = torch.arange(12).reshape(3, 4).T
    before = value.clone()
    first = tensor_witness(value)
    assert first["shape"] == [4, 3] and first["stride"] == [1, 4]
    assert first["sha256"] == tensor_witness(value.contiguous())["sha256"]
    assert torch.equal(value, before)
    value[0, 0] = 9
    assert first["sha256"] != tensor_witness(value)["sha256"]


@pytest.mark.parametrize("selection", [[], [0], [1], [2, 2], [3, 2], [4], [-1], [True]])
def test_layer_selection_rejects_invalid_or_early_blocks(selection):
    with pytest.raises(ValueError, match="unique sorted decoder"):
        layer_indices(selection, 4)


def test_helper_rejects_unpinned_accelerate(target, monkeypatch):
    monkeypatch.setattr(accelerate, "__version__", "unreviewed")
    with pytest.raises(ValueError, match="Accelerate 1.6.0"):
        DecoderWeightOffload(target, [2], execution_device="cpu")
