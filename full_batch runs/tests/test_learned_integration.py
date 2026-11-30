"""Real pinned proposal code through the shared tiny multimodal target engine."""
import json
import os
from pathlib import Path

import pytest
import torch

from drafter_adapter import UpstreamDrafterAdapter, _upstream_model_class
from engine import BatchedTarget
from tree_engine import BatchedTreeTarget
from test_qwen_batch import model, text_inputs


@pytest.mark.parametrize("method", ["eagle", "vispec", "eagle2"])
def test_upstream_drafter_and_batched_target_match_serial_greedy(model, tmp_path, method):
    upstream = Path(os.environ.get("MMSPEC_UPSTREAM_ROOT",
                    Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"))
    if not (upstream / "method" / method).is_dir():
        pytest.skip("Pinned MMSpec checkout is required for integration checks")
    factory, config_class = _upstream_model_class(upstream, method)
    config = dict(hidden_size=32, vocab_size=256, intermediate_size=64,
                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=128, pad_token_id=0, qkv_bias=True, bias=True)
    (tmp_path / "config.json").write_text(json.dumps(config))
    draft_model = factory(config_class.from_dict(config), total_tokens=7, depth=2, top_k=2)
    torch.save(draft_model.state_dict(), tmp_path / "pytorch_model.bin")
    adapter = UpstreamDrafterAdapter(method, model, tmp_path, upstream,
                                     total_tokens=7, depth=2, top_k=2)
    engine = BatchedTreeTarget(model, 0, {255}, 250, adapter)
    greedy = BatchedTarget(model, 0, {255}, 250)
    prompts = [[10, 251, 250, 252, 13], [20, 251, 250, 250, 250, 250, 252, 21, 22]]
    pixels = [torch.randn(4, 12), torch.randn(16, 12)]
    grids = [[1, 2, 2], [1, 4, 4]]
    inputs = {**text_inputs(prompts), "pixel_values": torch.cat(pixels),
              "image_grid_thw": torch.tensor(grids)}
    batch = engine.generate(inputs, ["red", "blue"], 8, method=method, diagnostic=True)
    assert any(t["phase"] == "verify" and t["request_ids"] == ["red", "blue"]
               for t in batch["trace"])
    for i, prompt in enumerate(prompts):
        single = {**text_inputs([prompt]), "pixel_values": pixels[i],
                  "image_grid_thw": torch.tensor([grids[i]])}
        serial = engine.generate(single, ["serial"], 8, method=method)
        reference = greedy.generate(single, ["greedy"], 8)
        assert batch["requests"][i]["token_ids"] == serial["requests"][0]["token_ids"]
        assert serial["requests"][0]["token_ids"] == reference["requests"][0]["token_ids"]
