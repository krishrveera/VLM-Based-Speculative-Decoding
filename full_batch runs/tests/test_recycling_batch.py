"""Real tiny Qwen shared Recycling verification, with explicit escape evidence."""
import os
from pathlib import Path

import pytest
import torch

from engine import BatchedTarget
from recycling_adapter import UpstreamRecyclingAdapter
from test_qwen_batch import model, text_inputs


UPSTREAM = Path(os.environ.get(
    "MMSPEC_UPSTREAM_ROOT", str(Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"),
))


@pytest.fixture
def adapter():
    if not (UPSTREAM / "method/recycling/spec_model_recycling.py").is_file():
        pytest.skip("Pinned MMSPEC_UPSTREAM_ROOT required")
    return UpstreamRecyclingAdapter(UPSTREAM, 256, image_token_id=250)


def test_real_two_image_recycling_matches_independent_requests(model, adapter):
    torch.manual_seed(92)
    prompts = [[10, 251, 250, 252] + list(range(1, 250)),
               [20, 251, 250, 250, 250, 250, 252] + list(range(249, 0, -1)) + [21, 22]]
    pixels, grids = [torch.randn(4, 12), torch.randn(16, 12)], [[1, 2, 2], [1, 4, 4]]
    engine = BatchedTarget(model, 0, {255}, 250, adapter)
    batch_inputs = {**text_inputs(prompts), "pixel_values": torch.cat(pixels),
                    "image_grid_thw": torch.tensor(grids)}
    batch = engine.generate(batch_inputs, ["small", "large"], 16, "recycling", True)
    shared = [t for t in batch["trace"] if t["phase"] == "verify" and t["active_sequence_count"] == 2]
    assert shared and all(t["input_shape"][0] == 2 for t in shared)
    assert any(any(r["proposed"] for r in t["requests"]) for t in shared)
    assert not adapter._requests
    for i, prompt in enumerate(prompts):
        single_inputs = {**text_inputs([prompt]), "pixel_values": pixels[i],
                         "image_grid_thw": torch.tensor([grids[i]])}
        single = engine.generate(single_inputs, [str(i)], 16, "recycling")["requests"][0]
        for field in ["token_ids", "finish_reason", "acceptance_lengths", "proposed_lengths",
                      "cycle_escapes", "raw_acceptance_lengths"]:
            assert batch["requests"][i][field] == single[field]


def test_cycle_escape_evidence_is_exact_and_other_row_survives(model, adapter, monkeypatch):
    original = model.forward

    def controlled(*args, **kwargs):
        output = original(*args, **kwargs)
        ids = kwargs["input_ids"]
        # First request follows 1->2->3->1 until an anti-cycle escape to EOS;
        # second follows 20->21->22... and must continue after the first retires.
        targets = torch.where(ids <= 3, ids % 3 + 1, (ids + 1) % 240)
        output.logits.fill_(-100)
        output.logits[..., 254] = 50
        output.logits.scatter_(-1, targets.unsqueeze(-1), 100)
        return output

    monkeypatch.setattr(model, "forward", controlled)
    prompts = [[1, 2, 3] * 4, list(range(20, 50)) + [20]]
    engine = BatchedTarget(model, 0, {254}, 250, adapter)
    batch = engine.generate(text_inputs(prompts), ["escape", "continue"], 18, "recycling", True)
    first, second = batch["requests"]
    assert first["finish_reason"] == "eos" and first["cycle_escapes"]
    for event in first["cycle_escapes"]:
        index = event["output_token_index"]
        assert event["generated_prefix_before_escape"] == first["token_ids"][:index]
        assert event["substituted_token_ids"] == [first["token_ids"][index]]
        assert event["replacement_token"] == 254
        unsafe = event["generated_prefix_before_escape"] + [event["original_token"]]
        assert any(len(unsafe) >= 2 * n and unsafe[-n:] == unsafe[-2 * n:-n] for n in range(2, 21))
    assert first["accepted_draft_tokens"] == sum(first["acceptance_lengths"])
    assert first["accepted_draft_tokens"] <= first["raw_accepted_draft_tokens"]
    assert second["new_tokens"] == 18 and not second["cycle_escapes"]
    assert any(t["request_ids"] == ["continue"] for t in batch["trace"])
    assert not adapter._requests
    for i, request_id in enumerate(["escape", "continue"]):
        single = engine.generate(text_inputs([prompts[i]]), [request_id], 18, "recycling")["requests"][0]
        for field in ["token_ids", "acceptance_lengths", "cycle_escapes"]:
            assert batch["requests"][i][field] == single[field]


def test_recycling_terminal_guard_has_replayable_evidence(model, adapter, monkeypatch):
    original = model.forward

    def all_same(*args, **kwargs):
        output = original(*args, **kwargs)
        output.logits.fill_(-100)
        output.logits[..., 1] = 100
        return output

    monkeypatch.setattr(model, "forward", all_same)
    # This isolates the terminal guard: disable only escapes/proposals, retain
    # real per-request history and should_stop, and run actual target forwards.
    monkeypatch.setattr(adapter, "propose", lambda request_id: [])
    from recycling_adapter import RecyclingVerification
    monkeypatch.setattr(adapter, "verify", lambda request_id, draft, logits: RecyclingVerification([1], 0, 0))
    row = BatchedTarget(model, 0, set(), 250, adapter).generate(
        text_inputs([[11, 12]]), ["repeat"], 60, "recycling")["requests"][0]
    assert row["finish_reason"] == "upstream_recycling_repetition_guard"
    assert row["new_tokens"] == 50
    assert row["repetition_guard"]["generated_token_ids"] == row["token_ids"]
    assert row["repetition_guard"]["min_repeats"] == 5
    assert not adapter._requests
