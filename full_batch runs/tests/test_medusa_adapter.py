"""Actual pinned Medusa heads and tiny Qwen tests, with synthetic local weights."""
import copy
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from engine import BatchedTarget
from medusa_adapter import MedusaDrafterAdapter, _medusa_checkpoint, _upstream_medusa_classes
from tree_engine import BatchedTreeTarget, normalize_tree
from test_qwen_batch import model, text_inputs


UPSTREAM = Path(os.environ.get(
    "MMSPEC_UPSTREAM_ROOT", Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"))


@pytest.fixture
def make_adapter(tmp_path, model):
    if not (UPSTREAM / "method" / "medusa" / "cnets_medusa.py").is_file():
        pytest.skip("Pinned MMSPEC_UPSTREAM_ROOT checkout required for upstream integration tests")
    Model, Config = _upstream_medusa_classes(UPSTREAM)

    def make(filename="pytorch_model_fsdp.bin", nested=False, split=False, mutate=None):
        torch.manual_seed(71)
        raw = dict(vocab_size=model.config.vocab_size, hidden_size=model.config.hidden_size,
                   intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                   num_key_value_heads=2, max_position_embeddings=2048, pad_token_id=0)
        root = tmp_path / (filename + str(nested) + str(split))
        directory = root / "state_19" if nested else root
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
        layer = Model(Config.from_dict(raw), total_tokens=7, depth=3, top_k=2)
        # Exercise actual learned residual transformations, not identity heads.
        with torch.no_grad():
            for parameter in layer.medusa_head.parameters():
                parameter.normal_(std=0.03)
        state = layer.state_dict()
        if mutate is not None:
            mutate(state)
        if filename.endswith(".safetensors"):
            if split:
                names = list(state)
                save_file({key: state[key] for key in names[:3]}, str(directory / filename))
                save_file({key: state[key] for key in names[3:]}, str(directory / "model_1.safetensors"))
            else:
                save_file(state, str(directory / filename))
        else:
            torch.save(state, directory / filename)
        adapter = MedusaDrafterAdapter(model, root, UPSTREAM, total_tokens=7, top_k=2)
        return adapter, state, root
    return make


@pytest.mark.parametrize("filename,nested,split", [
    ("pytorch_model_fsdp.bin", False, False),
    ("pytorch_model.bin", True, False),
    ("model.safetensors", False, False),
    ("model.safetensors", True, True),
])
def test_strict_loading_supported_upstream_layouts(make_adapter, filename, nested, split):
    adapter, state, root = make_adapter(filename, nested, split)
    assert adapter.method == "medusa"
    assert len(adapter.metadata["checkpoint_paths"]) == (2 if split else 1)
    assert adapter.metadata["head_count"] == 3
    for key, parameter in adapter.spec_layer.state_dict().items():
        torch.testing.assert_close(parameter, state[key], rtol=0, atol=0)


def test_interleaved_proposals_equal_unmodified_upstream_heads(make_adapter):
    adapter, _, _ = make_adapter()
    references = {key: copy.deepcopy(adapter.spec_layer) for key in ("small", "large")}
    inputs = {}
    for key, length in (("small", 4), ("large", 9)):
        hidden = torch.randn(1, length, adapter.head.weight.shape[1])
        full_ids = torch.randint(1, adapter.head.weight.shape[0], (1, length + 1))
        embeds = torch.randn_like(hidden)
        image_mask = torch.zeros(1, length, dtype=torch.bool)
        image_mask[:, 1:length // 2 + 1] = True
        inputs[key] = (hidden, full_ids)
        actual = adapter.propose(key, hidden, full_ids, embeds, image_mask)
        expected = references[key].topK_genrate(hidden, full_ids, adapter.head, None,
                                              inputs_embeds=embeds, image_mask=image_mask)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        normalize_tree(actual, int(full_ids[0, -1]), full_ids.device)
    for key, advance in (("large", 1), ("small", 3), ("large", 2)):
        previous = inputs[key][1]
        hidden = torch.randn(1, advance, adapter.head.weight.shape[1])
        full_ids = torch.cat((previous, torch.randint(1, adapter.head.weight.shape[0], (1, advance))), dim=1)
        actual = adapter.propose(key, hidden, full_ids)
        expected = references[key].topK_genrate(hidden, full_ids, adapter.head, None)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        inputs[key] = (hidden, full_ids)
    assert adapter.spec_layer.stable_kv is None and adapter.spec_layer.tree_mask is None
    assert all(isinstance(value, int) for value in adapter._lengths.values())
    adapter.release("small")
    assert "small" not in adapter._lengths and "large" in adapter._lengths
    adapter.reset()
    assert not adapter._lengths


@pytest.mark.parametrize("failure", ["missing_head", "shape", "unexpected"])
def test_checkpoint_errors_cannot_leave_random_heads(make_adapter, failure):
    def mutate(state):
        if failure == "missing_head":
            del state["medusa_head.1.0.linear.weight"]
        elif failure == "shape":
            state["medusa_head.2.0.linear.bias"] = torch.zeros(3)
        else:
            state["unrelated_tensor"] = torch.zeros(1)
    with pytest.raises(ValueError, match="architecture mismatch"):
        make_adapter(mutate=mutate)


def test_numbered_shards_reject_missing_and_duplicate_tensors(tmp_path):
    save_file({"x": torch.ones(2)}, str(tmp_path / "model.safetensors"))
    save_file({"y": torch.zeros(2)}, str(tmp_path / "model_2.safetensors"))
    with pytest.raises(ValueError, match="contiguous"):
        _medusa_checkpoint(tmp_path)
    save_file({"x": torch.zeros(2)}, str(tmp_path / "model_1.safetensors"))
    with pytest.raises(ValueError, match="Duplicate"):
        _medusa_checkpoint(tmp_path)


def test_feedback_contract_rejects_mixed_requests(make_adapter):
    adapter, _, _ = make_adapter()
    hidden = torch.randn(1, 4, adapter.head.weight.shape[1])
    ids = torch.tensor([[3, 5, 7, 8, 9]])
    adapter.propose("a", hidden, ids)
    with pytest.raises(ValueError, match="newly committed"):
        adapter.propose("a", hidden, ids)
    with pytest.raises(ValueError, match="one unpadded"):
        adapter.propose("b", hidden.expand(2, -1, -1), ids.expand(2, -1))
    with pytest.raises(ValueError, match="only supplied"):
        adapter.propose("a", hidden[:, :1], torch.cat((ids, ids[:, -1:]), dim=1),
                        inputs_embeds=hidden[:, :1])


def test_real_heads_batch_matches_serial_with_different_images(make_adapter, model):
    adapter, _, _ = make_adapter()
    torch.manual_seed(23)
    prompts = [[10, 251, 250, 252, 13], [20, 251, 250, 250, 250, 250, 252, 21, 22]]
    pixels = [torch.randn(4, 12), torch.randn(16, 12)]
    grids = [[1, 2, 2], [1, 4, 4]]
    inputs = {**text_inputs(prompts), "pixel_values": torch.cat(pixels), "image_grid_thw": torch.tensor(grids)}
    engine = BatchedTreeTarget(model, 0, set(), 250, adapter)
    batch = engine.generate(inputs, ["small", "large"], 10, "medusa", True)
    greedy = BatchedTarget(model, 0, set(), 250).generate(inputs, ["small", "large"], 10)
    assert [r["token_ids"] for r in batch["requests"]] == [r["token_ids"] for r in greedy["requests"]]
    assert any(t["phase"] == "verify" and t["active_sequence_count"] == 2 for t in batch["trace"])
    for row, prompt in enumerate(prompts):
        single = {**text_inputs([prompt]), "pixel_values": pixels[row], "image_grid_thw": torch.tensor([grids[row]])}
        serial = engine.generate(single, [str(row)], 10, "medusa")
        assert serial["requests"][0]["token_ids"] == batch["requests"][row]["token_ids"]
