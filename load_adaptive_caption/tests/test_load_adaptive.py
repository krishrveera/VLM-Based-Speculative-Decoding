"""Load-adaptive tree budget: policy arithmetic and lossless tiny-model integration."""
import json
import os
from pathlib import Path

import pytest
import torch

from load_adaptive import TreeBudgetPolicy, knee_width
from test_qwen_batch import model, text_inputs  # noqa: F401  (pytest fixture)


def test_even_split_shrinks_tree_with_load():
    policy = TreeBudgetPolicy(step_budget=64, max_nodes=29, min_nodes=1)
    assert policy.nodes_for(1) == 29          # capped at the fixed-tree size
    assert policy.nodes_for(2) == 29          # 64 // 2 - 1 = 31 -> cap
    assert policy.nodes_for(4) == 15
    assert policy.nodes_for(8) == 7
    assert policy.nodes_for(16) == 3
    assert policy.nodes_for(32) == 1          # 64 // 32 - 1 = 1
    assert policy.nodes_for(64) == 1          # floor; forward exceeds budget


@pytest.mark.parametrize("kwargs", [
    dict(step_budget=64, max_nodes=29, min_nodes=0),
    dict(step_budget=64, max_nodes=0, min_nodes=1),
    dict(step_budget=1, max_nodes=29, min_nodes=1),
])
def test_policy_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        TreeBudgetPolicy(**kwargs)


def test_policy_rejects_nonpositive_load():
    with pytest.raises(ValueError):
        TreeBudgetPolicy(step_budget=64, max_nodes=29).nodes_for(0)


def test_knee_is_widest_width_within_tolerance_of_reference():
    costs = {16: 10.0, 32: 10.4, 64: 10.9, 128: 13.0, 256: 22.0}
    assert knee_width(costs, epsilon=0.1) == 64
    assert knee_width(costs, epsilon=0.0) == 16
    assert knee_width(costs, epsilon=1.5) == 256
    with pytest.raises(ValueError):
        knee_width({32: 1.0}, epsilon=0.1)
    with pytest.raises(ValueError):
        knee_width(costs, epsilon=-0.1)


UPSTREAM = Path(os.environ.get(
    "MMSPEC_UPSTREAM_ROOT", Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"))


@pytest.mark.parametrize("method", ["eagle", "vispec", "eagle2"])
def test_budgeted_tree_is_lossless_and_sized_by_load(model, tmp_path, method):
    if not (UPSTREAM / "method" / method).is_dir():
        pytest.skip("Pinned MMSpec checkout is required for integration checks")
    from drafter_adapter import UpstreamDrafterAdapter, _upstream_model_class
    from engine import BatchedTarget
    from tree_engine import BatchedTreeTarget

    factory, config_class = _upstream_model_class(UPSTREAM, method)
    config = dict(hidden_size=32, vocab_size=256, intermediate_size=64,
                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=128, pad_token_id=0, qkv_bias=True, bias=True)
    (tmp_path / "config.json").write_text(json.dumps(config))
    draft_model = factory(config_class.from_dict(config), total_tokens=7, depth=2, top_k=2)
    torch.save(draft_model.state_dict(), tmp_path / "pytorch_model.bin")
    adapter = UpstreamDrafterAdapter(method, model, tmp_path, UPSTREAM,
                                     total_tokens=7, depth=2, top_k=2)
    assert adapter.tree_nodes() == 6
    # Budget 6 positions per forward: 1 request -> 5 nodes, 2 requests -> 2 nodes.
    policy = TreeBudgetPolicy(step_budget=6, max_nodes=6, min_nodes=1)
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter, tree_budget=policy)
    greedy = BatchedTarget(model, 0, {255}, 250)
    prompts = [[10, 251, 250, 252, 13], [20, 251, 250, 250, 250, 250, 252, 21, 22]]
    pixels = [torch.randn(4, 12), torch.randn(16, 12)]
    grids = [[1, 2, 2], [1, 4, 4]]
    inputs = {**text_inputs(prompts), "pixel_values": torch.cat(pixels),
              "image_grid_thw": torch.tensor(grids)}
    batch = engine.generate(inputs, ["red", "blue"], 8, method=method, diagnostic=True)
    assert adapter.tree_nodes() == 6, "fixed size must be restored after generate"

    for entry in (t for t in batch["trace"] if t["phase"] == "verify"):
        expected = policy.nodes_for(entry["active_sequence_count"])
        for request in entry["requests"]:
            proposed = request["query_tokens"] - 1
            if method == "eagle2":   # confidence pruning may keep fewer
                assert 1 <= proposed <= expected
            else:
                assert proposed == expected
    rounds = {(r["active_requests"], r["draft_nodes_per_request"])
              for r in batch["tree_budget"]["rounds"]}
    assert (2, 2) in rounds

    for i, prompt in enumerate(prompts):
        single = {**text_inputs([prompt]), "pixel_values": pixels[i],
                  "image_grid_thw": torch.tensor([grids[i]])}
        reference = greedy.generate(single, ["greedy"], 8)
        assert batch["requests"][i]["token_ids"] == reference["requests"][0]["token_ids"]


def test_budget_requires_resizable_adapter():
    from tree_engine import BatchedTreeTarget

    class Fixed:
        pass

    model = torch.nn.Linear(1, 1)
    model.config = type("C", (), {"_attn_implementation": "sdpa"})()
    with pytest.raises(ValueError):
        BatchedTreeTarget(model, 0, {1}, 2, Fixed(),
                          tree_budget=TreeBudgetPolicy(step_budget=8, max_nodes=3))


def test_table_policy_lookup_and_validation():
    from load_adaptive import TableTreePolicy
    p = TableTreePolicy(((1, 29), (4, 15), (16, 7)), max_nodes=29)
    assert [p.nodes_for(a) for a in (1, 3, 4, 15, 16, 40)] == [29, 29, 15, 15, 7, 7]
    assert TableTreePolicy.constant(3, 29).nodes_for(16) == 3
    for bad in [((2, 5),), ((1, 5), (1, 3)), ((1, 30),), ((1, 0),), ()]:
        with pytest.raises(ValueError):
            TableTreePolicy(bad, max_nodes=29)
