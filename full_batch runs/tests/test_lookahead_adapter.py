import os
from pathlib import Path

import pytest
import torch

from lookahead_adapter import LookaheadAdapter
from tree_engine import BatchedTreeTarget, TreeProposal, choose_path, normalize_tree
from test_qwen_batch import model, text_inputs


@pytest.fixture
def adapter():
    root = Path(os.environ.get("MMSPEC_UPSTREAM_ROOT",
                    Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"))
    if not (root / "method" / "lookahead").is_dir():
        pytest.skip("Pinned upstream checkout required")
    return LookaheadAdapter(root)


def test_interleaving_preserves_actual_upstream_cache_retrieval(adapter):
    histories = {"a": [1, 2, 3, 4, 1, 2, 5, 6, 1, 2], "b": [7, 8, 9, 7, 8, 10, 7, 8]}
    references = {}
    for key, ids in histories.items():
        cache = adapter.cache_class()
        cache.put(ids[:-1], branch_length=12, mode="input", idx=0)
        cache.stream_put(ids[-1:], branch_length=12, mode="output", idx=0)
        references[key] = cache
    for step in range(3):
        for key, ids in histories.items():
            proposal = adapter.propose(key, None, torch.tensor([ids]))
            tree = normalize_tree(proposal, ids[-1], torch.device("cpu"))
            expected, mask, _ = references[key].hier_get(ids, decoding_length=64, branch_length=12)
            assert tree.tokens.tolist() == [ids[-1]] + expected[1:]
            torch.testing.assert_close(tree.mask[1:, 1:], torch.as_tensor(mask[1:, 1:]).bool())
            emitted = [3 + step, 4 + step]
            adapter.commit(key, emitted, False)
            references[key].stream_put(emitted, branch_length=12, mode="output", idx=0)
            ids.extend(emitted)


def test_released_storage_order_verification_is_not_replaced_by_longest_path(adapter):
    tree = TreeProposal(torch.tensor([7, 10, 20, 30]), [[0, 1], [0, 2, 3]],
                        torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0],
                                      [1, 0, 1, 0], [1, 0, 1, 1]]).bool(), torch.tensor([0, 1, 1, 2]))
    predictions = [10, 20, 99, 40]
    assert adapter.verify(tree, predictions) == ([10, 20, 99], 2, [0, 1, 2])
    assert choose_path(tree, predictions) == ([10, 20], 1, [0, 1])


def test_real_lookahead_two_image_target_matches_same_method_serial(adapter, model):
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter)
    prompts = [[10, 251, 250, 252, 13, 10, 13, 10, 13],
               [20, 251, 250, 250, 250, 250, 252, 21, 22]]
    pixels = [torch.randn(4, 12), torch.randn(16, 12)]
    grids = [[1, 2, 2], [1, 4, 4]]
    result = engine.generate({**text_inputs(prompts), "pixel_values": torch.cat(pixels),
                              "image_grid_thw": torch.tensor(grids)}, ["a", "b"], 10,
                             method="lookahead", diagnostic=True)
    assert any(t["phase"] == "verify" and t["active_sequence_count"] == 2 for t in result["trace"])
    for i, prompt in enumerate(prompts):
        inputs = {**text_inputs([prompt]), "pixel_values": pixels[i], "image_grid_thw": torch.tensor([grids[i]])}
        serial = engine.generate(inputs, ["one"], 10, method="lookahead")
        assert result["requests"][i]["token_ids"] == serial["requests"][0]["token_ids"]
