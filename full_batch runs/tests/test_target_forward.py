"""Last-prefill-logit projection preserves the actual tiny Qwen decoder."""
import pytest
import torch

from engine import legacy
from target_forward import last_token_logits
from test_qwen_batch import model, text_inputs


def test_final_logits_hidden_states_and_kv_match_full_qwen_prefill(model):
    inputs = {
        **text_inputs([[10, 251, 250, 252, 13], [20, 251, 250, 250, 250, 250, 252, 21, 22]]),
        "pixel_values": torch.randn(20, 12),
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 4, 4]]),
    }
    with torch.inference_mode():
        positions, _ = model.get_rope_index(
            inputs["input_ids"], image_grid_thw=inputs["image_grid_thw"],
            attention_mask=inputs["attention_mask"],
        )
        full = model(**inputs, position_ids=positions, use_cache=True, output_hidden_states=True)
        with last_token_logits(model):
            reduced = model(**inputs, position_ids=positions, use_cache=True, output_hidden_states=True)
    assert full.logits.shape == (2, 9, 256)
    assert reduced.logits.shape == (2, 1, 256)
    torch.testing.assert_close(reduced.logits, full.logits[:, -1:], rtol=1e-6, atol=1e-7)
    assert torch.equal(reduced.logits.argmax(-1), full.logits[:, -1:].argmax(-1))
    for actual, expected in zip(reduced.hidden_states, full.hidden_states):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(legacy(reduced.past_key_values), legacy(full.past_key_values)):
        for actual_tensor, expected_tensor in zip(actual, expected):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
    assert not model.lm_head._forward_pre_hooks


def test_disabled_policy_keeps_every_logit_row(model):
    inputs = text_inputs([[11, 12, 13]])
    with torch.inference_mode(), last_token_logits(model, enabled=False):
        output = model(**inputs)
    assert output.logits.shape == (1, 3, 256)
    assert not model.lm_head._forward_pre_hooks


def test_hook_removed_when_model_forward_raises(model, monkeypatch):
    initial = dict(model.lm_head._forward_pre_hooks)
    initial_after = dict(model.lm_head._forward_hooks)
    check = {}

    def fail(*args, **kwargs):
        assert len(model.lm_head._forward_pre_hooks) == len(initial) + 1
        raise RuntimeError("injected target forward failure")
    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="injected target forward failure"):
        with last_token_logits(model, check=check):
            model(**text_inputs([[11, 12, 13]]))
    assert dict(model.lm_head._forward_pre_hooks) == initial
    assert dict(model.lm_head._forward_hooks) == initial_after
    assert not check["passed"] and not check["checked"]
    assert check["error"]["type"] == "RuntimeError"


def test_scripted_target_without_output_head_is_unchanged():
    scripted = object()
    with last_token_logits(scripted):
        assert scripted is not None


def test_optional_full_head_audit_records_per_row_checks(model):
    check = {}
    with torch.inference_mode(), last_token_logits(model, check=check):
        output = model(**text_inputs([[11, 12, 13, 14], [21, 22]]))
    assert output.logits.shape == (2, 1, 256)
    assert check["checked"] and check["passed"]
    assert len(check["calls"]) == 1
    call = check["calls"][0]
    assert call["input_shape"] == [2, 4, 32]
    assert call["full_logits_shape"] == [2, 4, 256]
    assert call["reduced_logits_shape"] == [2, 1, 256]
    assert call["last_argmax_equal"] == [True, True]
    assert call["full_last_argmax"] == call["reduced_last_argmax"]
    assert call["max_abs_delta"] == max(call["max_abs_delta_per_row"])
    assert call["max_abs_delta"] < 1e-6
    assert not model.lm_head._forward_pre_hooks and not model.lm_head._forward_hooks


def test_audit_detects_changed_argmax_and_preserves_other_hooks():
    target = torch.nn.Module()
    target.lm_head = torch.nn.Linear(3, 4, bias=False)
    with torch.no_grad():
        target.lm_head.weight.copy_(torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0., 0., 0.]]))

    def alter_reduced(module, args, output):
        changed = output.clone()
        changed[..., 3] = 100
        return changed
    preexisting = target.lm_head.register_forward_hook(alter_reduced)
    check = {}
    try:
        with last_token_logits(target, check=check):
            target.lm_head(torch.tensor([[[0., 1., 0.], [1., 0., 0.]]]))
        assert check["checked"] and not check["passed"]
        assert check["calls"][0]["last_argmax_equal"] == [False]
        assert check["calls"][0]["full_last_argmax"] == [0]
        assert check["calls"][0]["reduced_last_argmax"] == [3]
        assert len(target.lm_head._forward_hooks) == 1
    finally:
        preexisting.remove()


def test_full_head_diagnostics_cannot_allocate_a_large_batch(model):
    check = {}
    with pytest.raises(ValueError, match="restricted to batch <= 2"):
        with last_token_logits(model, check=check):
            model.lm_head(torch.randn(3, 4, 32))
    assert not check["passed"] and not check["checked"]
    assert not model.lm_head._forward_pre_hooks and not model.lm_head._forward_hooks
