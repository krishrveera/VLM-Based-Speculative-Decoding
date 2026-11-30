"""Real pinned EAGLE-3 proposal checks with tiny synthetic weights on CPU."""
import copy
import json
import os
from pathlib import Path

import pytest
import torch

from eagle3_adapter import Eagle3DrafterAdapter, _eagle3_classes, eagle3_features
from engine import BatchedTarget
from tree_engine import BatchedTreeTarget
from test_qwen_batch import model, text_inputs


UPSTREAM = Path(os.environ.get(
    "MMSPEC_UPSTREAM_ROOT", Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"
))


class TinyTarget(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeds = torch.nn.Embedding(29, 16)
        self.lm_head = torch.nn.Linear(16, 29, bias=False)

    def get_input_embeddings(self):
        return self.embeds

    def get_output_embeddings(self):
        return self.lm_head


@pytest.fixture
def make_adapter(tmp_path):
    if not (UPSTREAM / "method" / "eagle3" / "cnets.py").is_file():
        pytest.skip("Pinned MMSpec checkout required for EAGLE-3 integration tests")
    torch.manual_seed(301)
    torch.set_num_threads(1)

    def make(*, mutate=None, include_embedding=False):
        Model, Config = _eagle3_classes(UPSTREAM)
        raw = dict(
            vocab_size=29, draft_vocab_size=13, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, max_position_embeddings=64, pad_token_id=0,
            model_type="qwen2_vl",
        )
        layer = Model(Config.from_dict(raw), total_tokens=7, depth=2, top_k=2)
        state = layer.state_dict()
        state["d2t"] = torch.arange(13, dtype=torch.long)
        state["t2d"] = torch.zeros(29, dtype=torch.bool)
        state["t2d"][torch.arange(13) * 2] = True
        if not include_embedding:
            del state["embed_tokens.weight"]
        if mutate:
            state = mutate(state)
        (tmp_path / "config.json").write_text(json.dumps(raw))
        torch.save(state, tmp_path / "pytorch_model.bin")
        target = TinyTarget()
        adapter = Eagle3DrafterAdapter(
            target, tmp_path, UPSTREAM, image_token_id=28, pad_id=0,
            total_tokens=7, depth=2, top_k=2,
        )
        return adapter, target
    return make


def request(length):
    ids = torch.randint(1, 28, (1, length + 1))
    ids[:, 2:4] = 28
    hs = [torch.randn(1, length, 16) for _ in range(3)]
    features = eagle3_features(*hs, ids[:, :-1], 28)
    return features, ids, hs[0], ids[:, :-1] == 28


def assert_proposals_equal(actual, expected):
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_feature_convention_is_first_three_and_zero_images():
    hs = [torch.full((2, 4, 3), float(i + 1)) for i in range(3)]
    ids = torch.tensor([[1, 28, 2, 3], [28, 4, 5, 6]])
    features = eagle3_features(*hs, ids, 28)
    assert features.shape == (2, 4, 9)
    assert torch.equal(features[ids == 28], torch.zeros(2, 9))
    assert features[0, 0].tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert hs[0][0, 1].tolist() == [1, 1, 1]
    with pytest.raises(ValueError, match="three aligned"):
        eagle3_features(hs[0], hs[1][:, :2], hs[2], ids, 28)


def test_missing_embedding_reuses_target_and_preserves_draft_head(make_adapter):
    adapter, target = make_adapter()
    assert adapter.spec_layer.embed_tokens.weight is target.embeds.weight
    assert adapter.spec_layer.lm_head is not target.lm_head
    assert adapter.metadata["embedding_source"] == "shared_target_input_embeddings"
    assert adapter.metadata["target_feature_indices"] == [0, 1, 2]
    assert adapter.metadata["checkpoint_model_type"] == "qwen2_vl"
    assert adapter.metadata["config_parser_model_type"] == "llama"
    hidden, ids, embeds, mask = request(8)
    first = adapter.propose("a", hidden, ids, inputs_embeds=embeds, image_mask=mask)
    assert all(int(token) in set(range(0, 26, 2)) for token in first[0][0, 1:])
    adapter.reset()
    with torch.no_grad():
        target.lm_head.weight.zero_()
    second = adapter.propose("a", hidden, ids, inputs_embeds=embeds, image_mask=mask)
    assert_proposals_equal(first, second)


def test_interleaved_eagle3_matches_independent_pinned_algorithm(make_adapter):
    adapter, target = make_adapter()
    independent = {key: copy.deepcopy(adapter.spec_layer) for key in ("short", "long")}
    inputs = {"short": request(7), "long": request(12)}
    for key in ("short", "long"):
        hidden, ids, embeds, mask = inputs[key]
        actual = adapter.propose(key, hidden, ids, inputs_embeds=embeds, image_mask=mask)
        spec_ids = ids.clone()
        spec_ids[spec_ids == 28] = 0
        expected = independent[key].topK_genrate(hidden, spec_ids, target.lm_head, None)
        assert_proposals_equal(actual, expected)
    for key, count in (("short", 2), ("long", 1), ("short", 3)):
        _, ids, _, _ = inputs[key]
        ids = torch.cat((ids, torch.randint(1, 28, (1, count))), dim=1)
        hs = [torch.randn(1, count, 16) for _ in range(3)]
        hidden = eagle3_features(*hs, ids[:, -count - 1:-1], 28)
        inputs[key] = hidden, ids, None, None
        actual = adapter.propose(key, hidden, ids)
        expected = independent[key].topK_genrate(hidden, ids, target.lm_head, None)
        assert_proposals_equal(actual, expected)
        for got, want in zip(adapter._states[key]["stable_kv"][0], independent[key].stable_kv[0]):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert adapter.spec_layer.stable_kv is None
    adapter.release("short")
    assert set(adapter._states) == {"long"}
    adapter.reset()
    assert not adapter._states


def test_explicit_checkpoint_embedding_is_kept(make_adapter):
    adapter, target = make_adapter(include_embedding=True)
    assert adapter.spec_layer.embed_tokens.weight is not target.embeds.weight
    assert adapter.metadata["embedding_source"] == "checkpoint"


def test_pinned_checkpoint_aliases_are_normalized(make_adapter):
    def rename(state):
        return {"module.model." + name.replace("midlayer.", "layers.0."): value
                for name, value in state.items()}
    adapter, _ = make_adapter(mutate=rename)
    assert adapter.metadata["normalized_checkpoint_keys"][
        "module.model.layers.0.self_attn.q_proj.weight"
    ] == "midlayer.self_attn.q_proj.weight"


@pytest.mark.parametrize("problem", ["missing", "shape", "collision", "mapping", "mapping_dtype"])
def test_checkpoint_problems_fail_explicitly(make_adapter, problem):
    def mutate(state):
        if problem == "missing":
            del state["fc.weight"]
        elif problem == "shape":
            state["fc.weight"] = torch.zeros(16, 32)
        elif problem == "collision":
            state["module.fc.weight"] = state["fc.weight"]
        elif problem == "mapping":
            state["d2t"] = torch.full((13,), 100, dtype=torch.long)
        else:
            state["d2t"] = state["d2t"].float()
        return state
    with pytest.raises(ValueError):
        make_adapter(mutate=mutate)


def test_single_final_hidden_state_is_rejected(make_adapter):
    adapter, _ = make_adapter()
    with pytest.raises(ValueError, match="concatenated hs"):
        adapter.propose("a", torch.randn(1, 7, 16), torch.ones(1, 8, dtype=torch.long))


@pytest.mark.parametrize("num_layers", [2, 3])
def test_qwen_target_hooks_match_hf_hidden_tuple_with_images(model, num_layers):
    if num_layers == 3:
        config = copy.deepcopy(model.config)
        config.num_hidden_layers = 3
        model = type(model)(config).eval()
    adapter = type("FeatureContract", (), {"target_feature_mode": "eagle3_first_three"})()
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter)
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
        _, features, embeds = engine._forward(**inputs, position_ids=positions)
        reference = model(**inputs, position_ids=positions, output_hidden_states=True)
    expected = eagle3_features(*reference.hidden_states[:3], inputs["input_ids"], 250)
    torch.testing.assert_close(features, expected, rtol=0, atol=0)
    torch.testing.assert_close(embeds, reference.hidden_states[0], rtol=0, atol=0)
    assert features.shape[-1] == 96 and embeds.shape[-1] == 32
    assert not model.model._forward_hooks and not model.model._forward_pre_hooks
    assert all(not layer._forward_hooks for layer in model.model.layers)


def test_real_eagle3_two_image_pipeline_matches_serial_and_greedy(model, tmp_path):
    if not (UPSTREAM / "method" / "eagle3" / "cnets.py").is_file():
        pytest.skip("Pinned MMSpec checkout required for EAGLE-3 integration tests")
    Model, Config = _eagle3_classes(UPSTREAM)
    raw = dict(
        vocab_size=256, draft_vocab_size=64, hidden_size=32,
        intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=128, pad_token_id=0,
        model_type="qwen2_vl",
    )
    layer = Model(Config.from_dict(raw), total_tokens=7, depth=2, top_k=2)
    state = layer.state_dict()
    del state["embed_tokens.weight"]
    state["t2d"][:64] = True
    (tmp_path / "config.json").write_text(json.dumps(raw))
    torch.save(state, tmp_path / "pytorch_model.bin")
    adapter = Eagle3DrafterAdapter(
        model, tmp_path, UPSTREAM, image_token_id=250, pad_id=0,
        total_tokens=7, depth=2, top_k=2,
    )
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter)
    prompts = [[10, 251, 250, 252, 13], [20, 251, 250, 250, 250, 250, 252, 21, 22]]
    pixels = [torch.randn(4, 12), torch.randn(16, 12)]
    grids = [[1, 2, 2], [1, 4, 4]]
    inputs = {**text_inputs(prompts), "pixel_values": torch.cat(pixels),
              "image_grid_thw": torch.tensor(grids)}
    feedback = []
    original = adapter.propose

    def record(request_id, hidden, full_ids, inputs_embeds=None, image_mask=None):
        feedback.append((request_id, hidden.clone(), full_ids.clone()))
        return original(request_id, hidden, full_ids, inputs_embeds, image_mask)
    adapter.propose = record
    batch = engine.generate(inputs, ["small", "large"], 9, method="eagle3", diagnostic=True)
    batch_feedback = list(feedback)
    assert any(item["phase"] == "verify" and item["request_ids"] == ["small", "large"]
               for item in batch["trace"])
    greedy = BatchedTarget(model, 0, {255}, 250)
    for row, prompt in enumerate(prompts):
        single = {**text_inputs([prompt]), "pixel_values": pixels[row],
                  "image_grid_thw": torch.tensor([grids[row]])}
        serial = engine.generate(single, ["serial"], 9, method="eagle3")
        reference = greedy.generate(single, ["greedy"], 9)
        assert batch["requests"][row]["token_ids"] == serial["requests"][0]["token_ids"]
        assert serial["requests"][0]["token_ids"] == reference["requests"][0]["token_ids"]
    for request_id, hidden, full_ids in batch_feedback:
        row = ["small", "large"].index(request_id)
        single = {**text_inputs([full_ids[0, :-1].tolist()]), "pixel_values": pixels[row],
                  "image_grid_thw": torch.tensor([grids[row]])}
        with torch.inference_mode():
            positions, _ = model.get_rope_index(
                single["input_ids"], image_grid_thw=single["image_grid_thw"],
                attention_mask=single["attention_mask"],
            )
            output = model(**single, position_ids=positions, output_hidden_states=True)
        expected = eagle3_features(*output.hidden_states[:3], single["input_ids"], 250)
        torch.testing.assert_close(hidden, expected[:, -hidden.shape[1]:], rtol=2e-5, atol=2e-6)
