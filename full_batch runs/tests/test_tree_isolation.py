"""Adversarial FP32 checks for ragged multimodal tree attention and KV gathering."""
import copy
from collections import Counter

import pytest
import torch

from engine import BatchedTarget, legacy
from tree_engine import BatchedTreeTarget, normalize_tree
import tree_engine as tree_engine_module
from test_qwen_batch import model, text_inputs
from test_tree_engine import branch_tree


class RaggedTrees:
    """Known valid branches, unequal widths, and a deliberately rejected prefix."""

    def __init__(self, prompts, expected):
        self.prompts = prompts
        self.expected = expected
        self.pending = []

    def reset(self):
        self.pending.clear()

    def release(self, request_id):
        pass

    def propose(self, request_id, hidden, full_ids, inputs_embeds=None, image_mask=None):
        generated = full_ids.shape[1] - len(self.prompts[request_id])
        depth = 3 if request_id == "small" else 1
        correct = self.expected[request_id][generated:generated + depth]
        assert len(correct) == depth
        reject = request_id == "large" and generated == 1
        proposal = branch_tree(int(full_ids[0, -1]), correct, reject, full_ids.device)
        tree = normalize_tree(proposal, int(full_ids[0, -1]), full_ids.device)
        self.pending.append({"request_id": request_id, "full_ids": full_ids[0].tolist(), "tree": tree})
        return proposal


def assert_cache_close(actual, expected):
    assert len(actual) == len(expected)
    for actual_layer, expected_layer in zip(actual, expected):
        for got, want in zip(actual_layer, expected_layer):
            assert got.shape == want.shape
            torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("poison", [False, True], ids=["clean", "poisoned_kv"])
def test_ragged_image_trees_isolate_padding_siblings_and_retired_rows(model, monkeypatch, poison):
    torch.manual_seed(23)
    target = copy.deepcopy(model).eval()
    reference_model = copy.deepcopy(model).eval()
    assert next(target.parameters()).dtype == torch.float32
    prompts = {
        "small": [10, 251, 250, 252, 13],
        "large": [20, 251, 250, 250, 250, 250, 252, 21, 22],
    }
    pixels = {"small": torch.randn(4, 12), "large": torch.randn(16, 12)}
    grids = {"small": [1, 2, 2], "large": [1, 4, 4]}
    batch_inputs = {**text_inputs(list(prompts.values())),
                    "pixel_values": torch.cat(list(pixels.values())),
                    "image_grid_thw": torch.tensor(list(grids.values()))}
    expected = {}
    for key, prompt in prompts.items():
        inputs = {**text_inputs([prompt]), "pixel_values": pixels[key],
                  "image_grid_thw": torch.tensor([grids[key]])}
        expected[key] = BatchedTarget(reference_model, 0, set(), 250).generate(
            inputs, [key], 32)["requests"][0]["token_ids"]
    # Select a real target token which retires the small-image row only after
    # multiple verification rounds; the large row must continue after remapping
    # from batch row 1 to row 0. The choice is deterministic for the tiny fixture.
    stop_candidates = [index for index in range(9, 16)
                       if expected["small"][index] not in expected["small"][:index]
                       and expected["small"][index] not in expected["large"][:24]]
    assert stop_candidates, "Tiny fixture must provide a distinct late EOS token"
    stop_index = stop_candidates[0]
    stop = expected["small"][stop_index]
    adapter = RaggedTrees(prompts, expected)
    engine = BatchedTreeTarget(target, 0, {stop}, 250, adapter)
    current = {"active": None, "last": None}
    counts = Counter()
    snapshots = []

    def independent(key, token_ids):
        inputs = {**text_inputs([token_ids]), "pixel_values": pixels[key],
                  "image_grid_thw": torch.tensor([grids[key]])}
        with torch.inference_mode():
            pos, _ = reference_model.get_rope_index(
                inputs["input_ids"], image_grid_thw=inputs["image_grid_thw"],
                attention_mask=inputs["attention_mask"],
            )
            output = reference_model(**inputs, position_ids=pos, use_cache=True, return_dict=True)
        return output, pos

    def poison_projection(kind, layer_index):
        def hook(module, args, output):
            records = current["active"]
            if not poison or records is None:
                return output
            changed = output.clone()
            for row, record in enumerate(records):
                # Nodes 1 and 3 form the deliberately rejected sibling branch.
                # Current-query padding must also never contribute valid-row KV.
                nodes = [1, 3] + list(range(record["tree"].tokens.numel(), output.shape[1]))
                changed[row, nodes] = (1000.0 if kind == "key" else -2000.0) * (layer_index + 1)
                counts["poisoned_projected_nodes"] += len(nodes)
            return changed
        return hook

    hooks = []
    for index, layer in enumerate(target.model.layers):
        hooks.append(layer.self_attn.k_proj.register_forward_hook(poison_projection("key", index)))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(poison_projection("value", index)))
    original_forward = engine._forward

    def checked_forward(**kwargs):
        if kwargs["attention_mask"].ndim != 4:
            return original_forward(**kwargs)
        records = list(adapter.pending)
        adapter.pending.clear()
        current["last"] = records
        mask = kwargs["attention_mask"]
        width = kwargs["input_ids"].shape[1]
        past_width = mask.shape[-1] - width
        cache = legacy(kwargs["past_key_values"])
        active_ids = [record["request_id"] for record in records]
        snapshots.append({"ids": active_ids, "widths": [record["tree"].tokens.numel() for record in records],
                          "past_lengths": [len(record["full_ids"]) - 1 for record in records]})
        for row, record in enumerate(records):
            key, tree = record["request_id"], record["tree"]
            prefix = record["full_ids"][:-1]
            baseline, positions = independent(key, prefix)
            pad = past_width - len(prefix)
            logical = tuple(tuple(t[row:row + 1, :, pad:past_width] for t in pair) for pair in cache)
            assert_cache_close(logical, legacy(baseline.past_key_values))
            n = tree.tokens.numel()
            assert bool((mask[row, 0, :n, :pad] < -1e20).all())
            assert bool((mask[row, 0, :n, past_width + n:] < -1e20).all())
            assert torch.equal(mask[row, 0, :n, past_width:past_width + n] == 0, tree.mask)
            expected_positions = tree.positions + int(positions.max()) + 1
            assert torch.equal(kwargs["position_ids"][:, row, :n], expected_positions.expand(3, -1))
            counts["logical_cache_checks"] += 1
            if poison and pad:
                for layer_index, pair in enumerate(cache):
                    for kind, tensor in enumerate(pair):
                        tensor[row, :, :pad] = (layer_index + 1) * (3000.0 if kind == 0 else -4000.0)
                counts["poisoned_past_padding"] += pad
                counts[f"past_padding_row_{key}"] += 1
        current["active"] = records
        try:
            output, hidden, embeds = original_forward(**kwargs)
        finally:
            current["active"] = None
        for row, record in enumerate(records):
            key, tree = record["request_id"], record["tree"]
            prefix = record["full_ids"][:-1]
            for path in tree.paths:
                reference, _ = independent(key, prefix + tree.tokens[path].tolist())
                for offset, node in enumerate(path):
                    actual = output.logits[row, node]
                    wanted = reference.logits[0, len(prefix) + offset]
                    if poison and node in {1, 3}:
                        counts["changed_poisoned_branch_logits"] += int(not torch.allclose(actual, wanted, rtol=2e-5, atol=2e-6))
                    else:
                        torch.testing.assert_close(actual, wanted, rtol=2e-5, atol=2e-6)
                        counts["independent_branch_logits"] += 1
        return output, hidden, embeds
    monkeypatch.setattr(engine, "_forward", checked_forward)
    original_gather = tree_engine_module.gather_path_cache

    def checked_gather(cache, row, past_width, past_length, selected):
        gathered = original_gather(cache, row, past_width, past_length, selected)
        record = current["last"][row]
        prefix = record["full_ids"][:-1] + record["tree"].tokens[selected].tolist()
        reference, _ = independent(record["request_id"], prefix)
        assert_cache_close(gathered, legacy(reference.past_key_values))
        # Final owned cache tensors must not retain or alias the batched storage.
        for own, batch in zip(gathered, legacy(cache)):
            for own_tensor, batch_tensor in zip(own, batch):
                assert own_tensor.untyped_storage().data_ptr() != batch_tensor.untyped_storage().data_ptr()
        counts["gathered_cache_checks"] += 1
        return gathered
    monkeypatch.setattr(tree_engine_module, "gather_path_cache", checked_gather)
    try:
        result = engine.generate(batch_inputs, list(prompts), 24, diagnostic=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert result["requests"][0]["token_ids"] == expected["small"][:stop_index + 1]
    assert result["requests"][0]["finish_reason"] == "eos"
    assert result["requests"][1]["token_ids"] == expected["large"][:24]
    assert result["requests"][1]["finish_reason"] == "length"
    verifies = [event for event in result["trace"] if event["phase"] == "verify"]
    assert [row["accepted"] for row in verifies[0]["requests"]] == [3, 0]
    assert snapshots[0]["widths"] == [6, 4]
    assert snapshots[1]["past_lengths"] == [9, 10]
    assert snapshots[2]["past_lengths"] == [13, 12]
    assert any(item["ids"] == ["large"] for item in snapshots)
    assert all(event["requests"][0]["batch_row"] == 0 for event in verifies if event["request_ids"] == ["large"])
    assert counts["logical_cache_checks"] > 4 and counts["gathered_cache_checks"] > 4
    assert counts["independent_branch_logits"] > 12
    if poison:
        assert counts["poisoned_past_padding"] > 0 and counts["poisoned_projected_nodes"] > 0
        assert counts["past_padding_row_small"] and counts["past_padding_row_large"]
        assert counts["changed_poisoned_branch_logits"] > 0
