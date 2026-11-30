"""Real pinned MSD drafter and tiny Qwen with the published Qwen token IDs."""
import copy
import json
import os
from pathlib import Path

import pytest
import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from engine import BatchedTarget
from msd_adapter import MSDDrafterAdapter, _upstream_msd_classes
from test_qwen_batch import text_inputs
from tree_engine import BatchedTreeTarget, normalize_tree


UPSTREAM = Path(os.environ.get(
    "MMSPEC_UPSTREAM_ROOT", Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"))


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(2)
    torch.manual_seed(14)
    config = Qwen2_5_VLConfig(
        vocab_size=152064, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        image_token_id=151655, vision_start_token_id=151652, vision_end_token_id=151653,
        video_token_id=151656, pad_token_id=0, eos_token_id=151645,
        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                       "num_heads": 4, "patch_size": 2, "spatial_merge_size": 2,
                       "temporal_patch_size": 1, "in_channels": 3, "out_hidden_size": 32,
                       "fullatt_block_indexes": [0], "window_size": 8})
    config._attn_implementation = "sdpa"
    return Qwen2_5_VLForConditionalGeneration(config).eval()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    if not (UPSTREAM / "method" / "msd" / "cnets.py").is_file():
        pytest.skip("Pinned MMSPEC_UPSTREAM_ROOT required for upstream integration tests")
    Model, Config, _ = _upstream_msd_classes(UPSTREAM)
    raw = dict(model_type="qwen2_vl", vocab_size=152064, hidden_size=32, intermediate_size=64,
               num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
               max_position_embeddings=2048, pad_token_id=0,
               vision_start_token_id=151652, image_token_id=151655,
               rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]})
    directory = tmp_path_factory.mktemp("msd")
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    torch.manual_seed(72)
    layer = Model(Config.from_dict(raw), total_tokens=7, depth=2, top_k=2)
    torch.save(layer.state_dict(), directory / "pytorch_model.bin")
    return directory


@pytest.fixture
def adapter(model, checkpoint):
    return MSDDrafterAdapter(model, checkpoint, UPSTREAM, total_tokens=7, depth=2, top_k=2)


def request(image_tokens):
    prompt = [10, 151652] + [151655] * image_tokens + [151653, 12, 13]
    hidden = torch.randn(1, len(prompt), 32)
    embeds = torch.randn_like(hidden)
    ids = torch.tensor([prompt + [7]])
    return hidden, ids, embeds, ids[:, :-1] == 151655


def reference_proposal(adapter, reference, hidden, ids, embeds=None):
    saved = adapter._mode.use_msd
    adapter._mode.use_msd = True
    try:
        with torch.inference_mode():
            return reference.topK_genrate(hidden, ids, adapter.head, None, inputs_embeds=embeds)
    finally:
        adapter._mode.use_msd = saved


def test_interleaved_visual_kv_matches_independent_upstream(adapter):
    references = {key: copy.deepcopy(adapter.spec_layer) for key in ("small", "large")}
    inputs = {"small": request(1), "large": request(4)}
    for key in ("small", "large"):
        hidden, ids, embeds, mask = inputs[key]
        original_hidden, original_embeds = hidden.clone(), embeds.clone()
        actual = adapter.propose(key, hidden, ids, embeds, mask)
        expected = reference_proposal(adapter, references[key], hidden, ids, embeds)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        normalize_tree(actual, int(ids[0, -1]), ids.device)
        torch.testing.assert_close(hidden, original_hidden, rtol=0, atol=0)
        torch.testing.assert_close(embeds, original_embeds, rtol=0, atol=0)
    assert adapter._states["small"]["stable_kv"][0][0].shape[-2] != adapter._states["large"]["stable_kv"][0][0].shape[-2]
    for key, advance in (("large", 1), ("small", 3), ("large", 2)):
        previous = inputs[key][1]
        hidden = torch.randn(1, advance, 32)
        ids = torch.cat((previous, torch.randint(1, 250, (1, advance))), dim=1)
        actual = adapter.propose(key, hidden, ids)
        expected = reference_proposal(adapter, references[key], hidden, ids)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        inputs[key] = (hidden, ids, None, None)
    assert adapter.spec_layer.stable_kv is None and adapter.spec_layer.tree_mask is None
    adapter.release("small")
    assert "small" not in adapter._states and "large" in adapter._states
    adapter.reset()
    assert not adapter._states


def test_msd_visual_features_bypass_hidden_fusion(adapter):
    hidden, ids, embeds, mask = request(4)
    captured = []

    def capture(module, args):
        if not captured:
            captured.append(args[0].clone())

    hook = adapter.spec_layer.layers[0].register_forward_pre_hook(capture)
    try:
        adapter.propose("image", hidden, ids, embeds, mask)
    finally:
        hook.remove()
    # Upstream shifts input IDs/embeddings left by one before fusing features.
    # Its MSD mode explicitly replaces the visual span after fusion with raw
    # merged visual features; this distinguishes MSD from an EAGLE-style path.
    torch.testing.assert_close(captured[0][:, 1:5], embeds[:, 2:6], rtol=0, atol=0)


@pytest.mark.parametrize("initial_mode", [False, True])
def test_global_msd_mode_restored_on_success_and_failure(adapter, monkeypatch, initial_mode):
    adapter._mode.use_msd = initial_mode
    hidden, ids, embeds, mask = request(1)
    adapter.propose("ok", hidden, ids, embeds, mask)
    assert adapter._mode.use_msd is initial_mode

    def fail(*args, **kwargs):
        assert adapter._mode.use_msd is True
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(adapter.spec_layer, "topK_genrate", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        adapter.propose("bad", hidden, ids, embeds, mask)
    assert adapter._mode.use_msd is initial_mode
    assert "bad" not in adapter._states
    assert adapter.spec_layer.stable_kv is None
    adapter._mode.use_msd = False


def test_reject_misaligned_or_multiple_image_spans(adapter):
    hidden, ids, embeds, mask = request(4)
    with pytest.raises(ValueError, match="Image mask"):
        adapter.propose("bad", hidden, ids, embeds, ~mask)
    with pytest.raises(ValueError, match="merged embeddings"):
        adapter.propose("bad", hidden, ids)
    ids[0, -3] = 151652
    with pytest.raises(ValueError, match="one image span"):
        adapter.propose("bad", hidden, ids, embeds, mask)


def image_inputs():
    torch.manual_seed(23)
    prompts = [[10, 151652, 151655, 151653, 13],
               [20, 151652, 151655, 151655, 151655, 151655, 151653, 21, 22]]
    pixels = [torch.randn(4, 12), torch.randn(16, 12)]
    grids = [[1, 2, 2], [1, 4, 4]]
    inputs = {**text_inputs(prompts), "pixel_values": torch.cat(pixels), "image_grid_thw": torch.tensor(grids)}
    return inputs, prompts, pixels, grids


def test_real_msd_batch_matches_serial_and_shared_greedy(adapter, model):
    inputs, prompts, pixels, grids = image_inputs()
    engine = BatchedTreeTarget(model, 0, set(), 151655, adapter)
    batch = engine.generate(inputs, ["small", "large"], 6, "msd", True)
    greedy = BatchedTarget(model, 0, set(), 151655).generate(inputs, ["small", "large"], 6)
    assert [r["token_ids"] for r in batch["requests"]] == [r["token_ids"] for r in greedy["requests"]]
    assert any(t["phase"] == "verify" and t["active_sequence_count"] == 2 for t in batch["trace"])
    for row, prompt in enumerate(prompts):
        single = {**text_inputs([prompt]), "pixel_values": pixels[row], "image_grid_thw": torch.tensor([grids[row]])}
        serial = engine.generate(single, [str(row)], 6, "msd")
        assert serial["requests"][0]["token_ids"] == batch["requests"][row]["token_ids"]


def test_historical_flat_positions_are_explicitly_different(adapter, model):
    _, prompts, pixels, grids = image_inputs()
    single = {**text_inputs([prompts[1]]), "pixel_values": pixels[1], "image_grid_thw": torch.tensor([grids[1]])}
    with torch.inference_mode():
        positions, _ = model.get_rope_index(single["input_ids"], image_grid_thw=single["image_grid_thw"],
                                            attention_mask=single["attention_mask"])
        common = model(**single, position_ids=positions)
        flat_positions = torch.arange(len(prompts[1]))[None, None].expand(3, 1, -1)
        historical_position_policy = model(**single, position_ids=flat_positions)
    assert not torch.equal(positions, flat_positions)
    assert not torch.allclose(common.logits, historical_position_policy.logits, rtol=1e-6, atol=1e-7)
    assert "Historical batch-one output identity is not asserted" in adapter.metadata["historical_target_difference"]
