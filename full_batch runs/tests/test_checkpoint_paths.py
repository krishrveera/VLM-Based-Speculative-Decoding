"""HF snapshot symlink regressions without Windows symlink/admin requirements."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from drafter_adapter import UpstreamDrafterAdapter, _checkpoint_state, _upstream_model_class


UPSTREAM = Path(os.environ.get(
    "MMSPEC_UPSTREAM_ROOT", Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"
))


@pytest.fixture
def hf_snapshot(tmp_path, monkeypatch):
    """Emulate resolve(snapshot/name) -> blobs/digest while both paths are readable.

    Copying tiny fixture bytes to both names models OS symlink reads; mocking
    resolve models canonicalization. This runs without Windows symlink privilege.
    """
    original_resolve = Path.resolve
    links = {}

    def resolve(path, *args, **kwargs):
        logical = path.absolute()
        if logical in links:
            return links[logical]
        return original_resolve(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", resolve)

    def make(state, filename, config=None):
        # Short digest stand-ins avoid Windows MAX_PATH in sandbox temp roots.
        snapshot = tmp_path / "snapshots" / "revision"
        blobs = tmp_path / "blobs"
        snapshot.mkdir(parents=True, exist_ok=True)
        blobs.mkdir(exist_ok=True)
        blob = blobs / "blobhash"
        if filename.endswith(".safetensors"):
            save_file(state, str(blob))
        else:
            torch.save(state, blob)
        logical = snapshot / filename
        logical.write_bytes(blob.read_bytes())
        links[logical] = blob
        if config is not None:
            (snapshot / "config.json").write_text(json.dumps(config))
        return snapshot, logical, blob
    return make


@pytest.mark.parametrize("filename", ["model.safetensors", "pytorch_model.bin"])
@pytest.mark.parametrize("explicit_file", [False, True])
def test_shared_loader_uses_logical_format_before_resolving_hf_blob(hf_snapshot, filename, explicit_file):
    expected = {"weight": torch.arange(6).reshape(2, 3).float()}
    snapshot, logical, blob = hf_snapshot(expected, filename)
    assert logical.resolve() == blob and blob.suffix == ""
    actual, storage_path = _checkpoint_state(logical if explicit_file else snapshot)
    torch.testing.assert_close(actual["weight"], expected["weight"], rtol=0, atol=0)
    assert storage_path == blob


class TinyTarget(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeds = torch.nn.Embedding(29, 16)
        self.lm_head = torch.nn.Linear(16, 29, bias=False)
        self.config = SimpleNamespace(vision_start_token_id=151652, image_token_id=151655)

    def get_input_embeddings(self):
        return self.embeds

    def get_output_embeddings(self):
        return self.lm_head


@pytest.mark.parametrize("method", ["eagle", "eagle2", "vispec", "eagle3", "medusa", "msd"])
def test_explicit_hf_weight_file_keeps_snapshot_config_parent(hf_snapshot, method):
    if not (UPSTREAM / "method" / method).is_dir():
        pytest.skip("Pinned MMSpec checkout required for constructor regression tests")
    raw = dict(
        vocab_size=29, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=64, pad_token_id=0,
    )
    kwargs = dict(total_tokens=7, depth=2, top_k=2)
    target = TinyTarget()
    if method in {"eagle", "eagle2", "vispec"}:
        Model, Config = _upstream_model_class(UPSTREAM, method)
        factory = lambda path: UpstreamDrafterAdapter(method, target, path, UPSTREAM, **kwargs)
    elif method == "eagle3":
        from eagle3_adapter import Eagle3DrafterAdapter, _eagle3_classes
        raw["draft_vocab_size"] = 13
        Model, Config = _eagle3_classes(UPSTREAM)
        factory = lambda path: Eagle3DrafterAdapter(
            target, path, UPSTREAM, image_token_id=28, pad_id=0, **kwargs)
    elif method == "medusa":
        from medusa_adapter import MedusaDrafterAdapter, _upstream_medusa_classes
        Model, Config = _upstream_medusa_classes(UPSTREAM)
        factory = lambda path: MedusaDrafterAdapter(target, path, UPSTREAM, **kwargs)
    else:
        from msd_adapter import MSDDrafterAdapter, _upstream_msd_classes
        raw.update(model_type="qwen2_vl", rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]})
        Model, Config, _ = _upstream_msd_classes(UPSTREAM)
        factory = lambda path: MSDDrafterAdapter(target, path, UPSTREAM, **kwargs)
    state = Model(Config.from_dict(raw), **kwargs).state_dict()
    if method == "eagle3":
        del state["embed_tokens.weight"]
    snapshot, logical, blob = hf_snapshot(state, "model.safetensors", raw)
    adapter = factory(logical)
    assert Path(adapter.metadata["config_path"]) == snapshot / "config.json"
    for name, tensor in state.items():
        torch.testing.assert_close(adapter.spec_layer.state_dict()[name], tensor, rtol=0, atol=0)
