"""SAM shared-target tests: tiny Qwen and real upstream automata, no GPU claims."""
import pytest
import torch

from engine import BatchedTarget
from test_qwen_batch import model, text_inputs
from test_sam_adapter import adapter


def image_inputs(prompts, pixels, grids):
    return {**text_inputs(prompts), "pixel_values": torch.cat(pixels),
            "image_grid_thw": torch.tensor(grids)}


def test_two_images_have_real_shared_sam_verification_and_serial_parity(model, adapter):
    torch.manual_seed(91)
    prompts = [[10, 251, 250, 252] + list(range(1, 250)),
               [20, 251, 250, 250, 250, 250, 252] + list(range(249, 0, -1)) + [21, 22]]
    pixels, grids = [torch.randn(4, 12), torch.randn(16, 12)], [[1, 2, 2], [1, 4, 4]]
    engine = BatchedTarget(model, 0, {255}, 250, adapter=adapter)
    batch = engine.generate(image_inputs(prompts, pixels, grids), ["small", "large"], 16, "sam", True)
    shared = [t for t in batch["trace"] if t["phase"] == "verify" and t["active_sequence_count"] == 2]
    assert shared and all(t["input_shape"][0] == 2 for t in shared)
    assert any(any(r["proposed"] for r in t["requests"]) for t in shared)
    assert not adapter._requests, "Finished request automata must be released"
    for i, prompt in enumerate(prompts):
        single_inputs = image_inputs([prompt], [pixels[i]], [grids[i]])
        single = engine.generate(single_inputs, [str(i)], 16, "sam")["requests"][0]
        for key in ["token_ids", "finish_reason", "acceptance_lengths", "proposed_lengths"]:
            assert batch["requests"][i][key] == single[key]
        greedy = engine.generate(single_inputs, [str(i)], 16, "greedy")["requests"][0]
        assert single["token_ids"] == greedy["token_ids"][:single["new_tokens"]]


def test_sam_trim_retires_only_its_row_and_reconciles_acceptance(model, adapter, monkeypatch):
    # Controlled logits exercise the released anti-repeat behavior, while the
    # actual Qwen forward and request-local SAM proposal/verification still run.
    original_forward = model.forward

    def cyclic_and_linear_forward(*args, **kwargs):
        output = original_forward(*args, **kwargs)
        ids = kwargs["input_ids"]
        targets = torch.where(ids <= 4, ids % 4 + 1, (ids + 1) % 240)
        targets = targets[:, -output.logits.shape[1]:]
        output.logits.fill_(-100)
        output.logits.scatter_(-1, targets.unsqueeze(-1), 100)
        return output

    monkeypatch.setattr(model, "forward", cyclic_and_linear_forward)
    original_propose = adapter.propose
    monkeypatch.setattr(adapter, "propose", lambda request_id: original_propose(request_id)[:1])
    prompts = [[1, 2, 3, 4] * 4, [20, 21, 22, 23, 24, 25, 26, 27, 28, 20]]
    engine = BatchedTarget(model, 0, set(), 250, adapter=adapter)
    batch = engine.generate(text_inputs(prompts), ["repeat", "continue"], 20, "sam", True)
    first, second = batch["requests"]
    assert first["finish_reason"] == "upstream_sam_repetition_guard"
    trim = first["repetition_trim"]
    assert first["token_ids"] == trim["before_trim_token_ids"][:-trim["trim_tail_tokens"]]
    assert first["new_tokens"] == len(first["token_ids"])
    assert first["accepted_draft_tokens"] == sum(first["acceptance_lengths"])
    assert any(int(round_index) < trim["round_index"] for round_index in trim["trimmed_accepted_by_round"])
    assert any(t["request_ids"] == ["continue"] for t in batch["trace"])
    assert second["new_tokens"] == 20
    assert not adapter._requests
    serial = engine.generate(text_inputs([prompts[1]]), ["continue"], 20, "sam")["requests"][0]
    assert second["token_ids"] == serial["token_ids"]
    assert second["acceptance_lengths"] == serial["acceptance_lengths"]


def test_sam_requires_matching_adapter(model):
    with pytest.raises(ValueError, match="matching"):
        BatchedTarget(model, 0, {255}, 250).generate(text_inputs([[11, 12]]), ["a"], 2, "sam")
