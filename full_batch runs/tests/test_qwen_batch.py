"""Real tiny random Qwen2.5-VL on CPU; no checkpoint downloads or GPU claims."""
import pytest
import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from engine import BatchedTarget, pack_caches


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(2)
    torch.manual_seed(14)
    config = Qwen2_5_VLConfig(
        vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        image_token_id=250, vision_start_token_id=251, vision_end_token_id=252,
        video_token_id=253, pad_token_id=0, eos_token_id=255,
        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                       "num_heads": 4, "patch_size": 2, "spatial_merge_size": 2,
                       "temporal_patch_size": 1, "in_channels": 3, "out_hidden_size": 32,
                       "fullatt_block_indexes": [0], "window_size": 8})
    config._attn_implementation = "sdpa"
    return Qwen2_5_VLForConditionalGeneration(config).eval()


def text_inputs(rows):
    width = max(map(len, rows))
    return {"input_ids": torch.tensor([[0] * (width - len(r)) + r for r in rows]),
            "attention_mask": torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows])}


@pytest.mark.parametrize("method", ["greedy", "pld"])
def test_ragged_text_matches_serial_and_hf(model, method):
    prompts = [[11, 12, 13, 14, 11, 12, 13, 14], [21, 22, 23]]
    engine = BatchedTarget(model, 0, {255}, 250)
    batch = engine.generate(text_inputs(prompts), ["long", "short"], 8, method, True)
    serial = [engine.generate(text_inputs([p]), [str(i)], 8, method)["requests"][0]["token_ids"]
              for i, p in enumerate(prompts)]
    assert [r["token_ids"] for r in batch["requests"]] == serial
    assert any(len(t["request_ids"]) == 2 and t["phase"] != "prefill" for t in batch["trace"])
    for prompt, actual in zip(prompts, serial):
        with torch.inference_mode():
            expected = model.generate(**text_inputs([prompt]), max_new_tokens=8, do_sample=False,
                                      repetition_penalty=1.0, pad_token_id=0, eos_token_id=255)
        assert actual == expected[0, len(prompt):].tolist()


def test_different_images_and_mrope_match_serial(model):
    torch.manual_seed(23)
    prompts = [[10, 251, 250, 252, 13], [20, 251, 250, 250, 250, 250, 252, 21, 22]]
    pixels = [torch.randn(4, 12), torch.randn(16, 12)]
    grids = [[1, 2, 2], [1, 4, 4]]
    engine = BatchedTarget(model, 0, {255}, 250)
    batch_inputs = {**text_inputs(prompts), "pixel_values": torch.cat(pixels),
                    "image_grid_thw": torch.tensor(grids)}
    batch = engine.generate(batch_inputs, ["small_image", "large_image"], 6, diagnostic=True)
    for i, prompt in enumerate(prompts):
        single = {**text_inputs([prompt]), "pixel_values": pixels[i],
                  "image_grid_thw": torch.tensor([grids[i]])}
        serial = engine.generate(single, [str(i)], 6)
        assert batch["requests"][i]["token_ids"] == serial["requests"][0]["token_ids"]
        with torch.inference_mode():
            reference = model.generate(**single, max_new_tokens=6, do_sample=False,
                                       repetition_penalty=1.0, pad_token_id=0, eos_token_id=255)
        assert serial["requests"][0]["token_ids"] == reference[0, len(prompt):].tolist()


def test_cache_packing_never_shares_request_storage():
    a = ((torch.ones(1, 2, 3, 4), torch.full((1, 2, 3, 4), 2.0)),)
    b = ((torch.full((1, 2, 1, 4), 9.0), torch.full((1, 2, 1, 4), 8.0)),)
    cache, lengths, width = pack_caches([a, b])
    assert lengths == [3, 1] and width == 3
    assert torch.all(cache.key_cache[0][1, :, :2] == 0)
    assert torch.all(cache.key_cache[0][1, :, 2] == 9)
    cache.key_cache[0][0].zero_()
    assert torch.all(a[0][0] == 1) and torch.all(b[0][0] == 9)


def test_different_acceptance_lengths_share_one_verification(model, monkeypatch):
    import engine as engine_module
    prompts = [[11, 12, 13, 14], [21, 22, 23]]
    engine = BatchedTarget(model, 0, {255}, 250)
    expected = [engine.generate(text_inputs([p]), [str(i)], 10)["requests"][0]["token_ids"]
                for i, p in enumerate(prompts)]

    def controlled_draft(ids, image_token_id):
        i = 0 if ids[:len(prompts[0])] == prompts[0] else 1
        generated = len(ids) - len(prompts[i])
        proposal = expected[i][generated:generated + 3]
        if i == 1 and generated == 1:
            proposal = [(proposal[0] + 1) % 250] + proposal[1:]
        return proposal

    monkeypatch.setattr(engine_module, "prompt_lookup", controlled_draft)
    result = engine.generate(text_inputs(prompts), ["accept", "reject"], 10, "pld", True)
    assert [r["token_ids"] for r in result["requests"]] == expected
    first = next(t for t in result["trace"] if t["phase"] == "verify")
    assert first["input_shape"][0] == 2
    assert [r["accepted"] for r in first["requests"]] == [3, 0]
    second = [t for t in result["trace"] if t["phase"] == "verify"][1]
    # Different accept lengths create different cache cursors for the next shared forward.
    assert second["requests"][0]["past_tokens"] != second["requests"][1]["past_tokens"]


def test_finishing_one_request_does_not_change_other(model):
    prompts = [[11, 12, 13, 14], [21, 22, 23]]
    probe = BatchedTarget(model, 0, set(), 250)
    first = probe.generate(text_inputs(prompts), ["a", "b"], 1)
    a_token, b_token = [r["token_ids"][0] for r in first["requests"]]
    assert a_token != b_token, "Test seed must produce distinct first tokens"
    engine = BatchedTarget(model, 0, {a_token}, 250)
    batch = engine.generate(text_inputs(prompts), ["a", "b"], 8, diagnostic=True)
    serial = engine.generate(text_inputs([prompts[1]]), ["b"], 8)
    assert batch["requests"][0]["token_ids"] == [a_token]
    assert batch["requests"][1]["token_ids"] == serial["requests"][0]["token_ids"]
    assert all(t["request_ids"] == ["b"] for t in batch["trace"] if t["phase"] != "prefill")
