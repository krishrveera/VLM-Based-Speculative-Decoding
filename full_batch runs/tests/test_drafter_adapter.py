"""Tiny real upstream drafter checks; no checkpoint downloads or target loads."""
import copy
import json
import os
from pathlib import Path

import pytest
import torch

from drafter_adapter import UpstreamDrafterAdapter, _upstream_model_class


UPSTREAM = Path(os.environ.get(
    "MMSPEC_UPSTREAM_ROOT", Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"
))


@pytest.fixture
def make_adapter(tmp_path):
    if not (UPSTREAM / "method" / "vispec" / "cnets_ours.py").is_file():
        pytest.skip("Pinned third_party/MMSpec checkout is required for upstream integration tests")
    torch.manual_seed(70)
    torch.set_num_threads(1)

    def make(method="eagle", *, dynamic=False, mutate=None):
        model_class, config_class = _upstream_model_class(UPSTREAM, method)
        raw = dict(
            vocab_size=29, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=6 if dynamic else 64,
            pad_token_id=0, bias=True, qkv_bias=True,
            rope_scaling={"type": "dynamic", "factor": 2.0} if dynamic else None,
        )
        directory = tmp_path / f"{method}-{dynamic}"
        directory.mkdir(exist_ok=True)
        (directory / "config.json").write_text(json.dumps(raw))
        model = model_class(config_class.from_dict(raw), total_tokens=7, depth=2, top_k=2)
        state = model.state_dict()
        if mutate is not None:
            mutate(state)
        torch.save(state, directory / "pytorch_model.bin")
        target = torch.nn.Module()
        target.lm_head = torch.nn.Linear(16, 29, bias=False)
        return UpstreamDrafterAdapter(
            method, target, directory, UPSTREAM, total_tokens=7, depth=2, top_k=2,
        )
    return make


def request(length, *, image_start=2, image_stop=5):
    hidden = torch.randn(1, length, 16)
    embeds = torch.randn_like(hidden)
    ids = torch.randint(1, 29, (1, length + 1))
    image_mask = torch.zeros(1, length, dtype=torch.bool)
    image_mask[:, image_start:image_stop] = True
    return hidden, ids, embeds, image_mask


def assert_tensors_equal(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("method,dynamic", [
    ("eagle", False), ("vispec", False), ("eagle", True), ("eagle2", False),
])
def test_interleaved_requests_match_independent_upstream_calls(make_adapter, method, dynamic):
    adapter = make_adapter(method, dynamic=dynamic)
    independent = {key: copy.deepcopy(adapter.spec_layer) for key in ("short", "long")}
    inputs = {
        "short": request(8),
        "long": request(15, image_start=3, image_stop=9),
    }
    for key in ("short", "long"):
        hidden, ids, embeds, mask = inputs[key]
        got = adapter.propose(key, hidden, ids, inputs_embeds=embeds, image_mask=mask)
        want = independent[key].topK_genrate(
            hidden, ids, adapter.head, None, inputs_embeds=embeds, image_mask=mask,
        )
        assert_tensors_equal(got, want)
    if method == "vispec":
        assert not torch.equal(
            adapter._states["short"]["last_img_hidden"],
            adapter._states["long"]["last_img_hidden"],
        )
    # Unequal accepted prefixes produce unequal next hidden slices. The long
    # request also extends its rotary cache beyond the short request's length.
    for key, count in (("short", 2), ("long", 1), ("short", 3)):
        hidden, ids, _, _ = inputs[key]
        hidden = torch.randn(1, count, 16)
        ids = torch.cat((ids, torch.randint(1, 29, (1, count))), dim=1)
        inputs[key] = (hidden, ids, None, None)
        got = adapter.propose(key, hidden, ids)
        want = independent[key].topK_genrate(hidden, ids, adapter.head, None)
        assert_tensors_equal(got, want)
        for actual_layer, expected_layer in zip(
            adapter._states[key]["stable_kv"], independent[key].stable_kv
        ):
            for actual, expected in zip(actual_layer, expected_layer):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if method == "vispec":
            torch.testing.assert_close(
                adapter._states[key]["last_img_hidden"], independent[key].last_img_hidden,
                rtol=0, atol=0,
            )
        assert adapter.spec_layer.stable_kv is None
        assert adapter.spec_layer.tree_mask is None
    adapter.release("short")
    assert set(adapter._states) == {"long"}
    adapter.reset()
    assert not adapter._states


@pytest.mark.parametrize("mutation", ["missing", "unexpected", "shape"])
def test_checkpoint_mismatches_fail_instead_of_random_weights(make_adapter, mutation):
    def mutate(state):
        if mutation == "missing":
            del state["embed_tokens.weight"]
        elif mutation == "unexpected":
            state["unrecognized.weight"] = torch.zeros(1)
        else:
            state["fc.weight"] = torch.zeros(3, 3)
    with pytest.raises(ValueError, match="checkpoint architecture mismatch"):
        make_adapter(mutate=mutate)


def test_eagle3_is_not_silently_loaded_as_eagle1(make_adapter):
    with pytest.raises(ValueError, match="EAGLE-3 checkpoint cannot"):
        make_adapter(mutate=lambda state: state.update({"midlayer.weight": torch.zeros(1)}))


@pytest.mark.parametrize("method", ["eagle", "eagle2"])
def test_unused_bare_weight_does_not_change_eagle_proposals(make_adapter, method):
    seed = torch.random.get_rng_state()
    baseline = make_adapter(method)
    torch.random.set_rng_state(seed)
    adapter = make_adapter(method, mutate=lambda state: state.update({
        "weight": (state["embed_tokens.weight"] + 100).to(torch.bfloat16),
    }))
    assert adapter.metadata["ignored_checkpoint_keys"] == [
        "weight: unused bare weight discarded per pinned upstream",
    ]
    assert_tensors_equal(adapter.spec_layer.state_dict().values(), baseline.spec_layer.state_dict().values())
    assert_tensors_equal([adapter.head.weight], [baseline.head.weight])
    hidden, ids, embeds, mask = request(8)
    for count in (None, 2):
        if count is not None:
            hidden = torch.randn(1, count, 16)
            ids = torch.cat((ids, torch.randint(1, 29, (1, count))), dim=1)
            embeds, mask = None, None
        actual = adapter.propose("a", hidden, ids, inputs_embeds=embeds, image_mask=mask)
        expected = baseline.propose("a", hidden, ids, inputs_embeds=embeds, image_mask=mask)
        assert_tensors_equal(actual, expected)


@pytest.mark.parametrize("method", ["eagle", "eagle2"])
@pytest.mark.parametrize("fault", ["shape", "integer", "missing_embedding", "unexpected"])
def test_unused_bare_weight_exception_keeps_checkpoint_validation_strict(make_adapter, method, fault):
    def mutate(state):
        state["weight"] = state["embed_tokens.weight"] + 100
        if fault == "shape":
            state["weight"] = torch.zeros(1)
        elif fault == "integer":
            state["weight"] = state["weight"].long()
        elif fault == "missing_embedding":
            del state["embed_tokens.weight"]
        else:
            state["unrecognized.weight"] = torch.zeros(1)
    message = "unused bare weight" if fault in {"shape", "integer"} else "checkpoint architecture mismatch"
    with pytest.raises(ValueError, match=message):
        make_adapter(method, mutate=mutate)


def test_eagle2_uses_published_threshold_and_dynamic_tree(make_adapter):
    adapter = make_adapter("eagle2")
    assert adapter.metadata["threshold"] == 0.3
    assert adapter.spec_layer.__class__.__module__.endswith(".eagle2.cnets")
    # Uniform probabilities are all below 0.3, so EAGLE-2 stops early and keeps
    # only top_k proposals. EAGLE-1 would always retain total_tokens - 1.
    with torch.no_grad():
        adapter.head.weight.zero_()
    hidden, ids, embeds, mask = request(8)
    tokens, indices, tree_mask, positions = adapter.propose(
        "a", hidden, ids, inputs_embeds=embeds, image_mask=mask,
    )
    assert tokens.shape == (1, 3)
    assert tree_mask.shape == (1, 1, 3, 3)
    assert positions.shape == (3,)
    assert indices.min() >= -1


def test_bad_continuation_and_failed_proposal_do_not_leak_state(make_adapter, monkeypatch):
    adapter = make_adapter("vispec")
    hidden, ids, embeds, mask = request(8)
    adapter.propose("a", hidden, ids, inputs_embeds=embeds, image_mask=mask)
    with pytest.raises(ValueError, match="Hidden state length"):
        adapter.propose("a", hidden, ids)
    assert "a" in adapter._states
    next_ids = torch.cat((ids, ids[:, -1:]), dim=1)
    with pytest.raises(ValueError, match="only supplied on request prefill"):
        adapter.propose("a", hidden[:, :1], next_ids, image_mask=mask[:, :1])

    def fail(*args, **kwargs):
        adapter.spec_layer.stable_kv = "partially updated"
        raise RuntimeError("proposal failed")
    monkeypatch.setattr(adapter.spec_layer, "topK_genrate", fail)
    with pytest.raises(RuntimeError, match="proposal failed"):
        adapter.propose("a", hidden[:, :1], next_ids)
    assert "a" not in adapter._states
    assert adapter.spec_layer.stable_kv is None
    assert adapter.spec_layer.last_img_hidden is None


def test_request_validation_rejects_batch_dimension(make_adapter):
    adapter = make_adapter()
    with pytest.raises(ValueError, match="exactly one unpadded request"):
        adapter.propose("a", torch.zeros(2, 4, 16), torch.ones(2, 5, dtype=torch.long))


def test_vispec_reports_inherited_rotary_capacity_limit(make_adapter):
    adapter = make_adapter("vispec", dynamic=True)
    hidden, ids, embeds, mask = request(8)
    with pytest.raises(ValueError, match="pinned ViSpec rotary cache capacity"):
        adapter.propose("a", hidden, ids, inputs_embeds=embeds, image_mask=mask)
    # Establish this is a limitation of the unchanged upstream algorithm too.
    with pytest.raises(IndexError):
        adapter.spec_layer.topK_genrate(
            hidden, ids, adapter.head, None, inputs_embeds=embeds, image_mask=mask,
        )
