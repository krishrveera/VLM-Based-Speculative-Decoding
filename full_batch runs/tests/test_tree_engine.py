"""Tiny real Qwen target tests; controlled draft trees require no checkpoints."""
import pytest
import torch

from engine import BatchedTarget
from tree_engine import BatchedTreeTarget, normalize_tree
from test_qwen_batch import model, text_inputs


def branch_tree(root, correct, reject, device):
    wrong = (correct[0] + 1) % 250
    tokens = [root, wrong, (correct[0] + 2) % 250 if reject else correct[0], 42]
    good = [0, 2]
    for token in correct[1:]:
        good.append(len(tokens))
        tokens.append(token)
    paths = [[0, 1, 3], good]
    depths = [0] * len(tokens)
    mask = torch.zeros(len(tokens), len(tokens), dtype=torch.bool, device=device)
    for path in paths:
        for depth, node in enumerate(path):
            depths[node] = depth
            mask[node, path[:depth + 1]] = True
    width = max(map(len, paths))
    retrieve = [p + [-1] * (width - len(p)) for p in paths]
    return (torch.tensor([tokens], device=device), torch.tensor(retrieve, device=device),
            mask[None, None], torch.tensor(depths, device=device))


class ControlledAdapter:
    def __init__(self, prompts, expected, reject_first=()):
        self.prompts = prompts
        self.expected = expected
        self.reject_first = set(reject_first)
        self.calls = []
        self.released = []
        self.prefills = {}
        self.feedback = []

    def reset(self):
        self.calls.clear()
        self.released.clear()
        self.prefills.clear()
        self.feedback.clear()

    def release(self, request_id):
        self.released.append(request_id)

    def propose(self, request_id, hidden, full_ids, inputs_embeds=None, image_mask=None):
        prompt = self.prompts[request_id]
        generated = full_ids.shape[1] - len(prompt)
        assert full_ids[0, :len(prompt)].tolist() == prompt
        assert full_ids[0, len(prompt):].tolist() == self.expected[request_id][:generated]
        if generated == 1:
            assert hidden.shape[1] == len(prompt)
            assert inputs_embeds.shape == hidden.shape
            assert image_mask.shape == (1, len(prompt))
            self.prefills[request_id] = (hidden.clone(), inputs_embeds.clone(), image_mask.clone())
        else:
            assert inputs_embeds is None and image_mask is None
        self.calls.append((request_id, generated, hidden.shape[1]))
        self.feedback.append((request_id, hidden.clone(), full_ids.clone()))
        return branch_tree(int(full_ids[0, -1]), self.expected[request_id][generated:generated + 3],
                           request_id in self.reject_first and generated == 1, full_ids.device)


def expected_tokens(model, inputs, ids, limit):
    result = BatchedTarget(model, 0, set(), 250).generate(inputs, ids, limit)
    return {row["request_id"]: row["token_ids"] for row in result["requests"]}


def test_tree_batch_matches_serial_greedy_with_different_acceptance(model):
    prompts = {"accept": [11, 12, 13, 14], "reject": [21, 22, 23]}
    expected = expected_tokens(model, text_inputs(list(prompts.values())), list(prompts), 13)
    adapter = ControlledAdapter(prompts, expected, reject_first=["reject"])
    engine = BatchedTreeTarget(model, 0, set(), 250, adapter)
    result = engine.generate(text_inputs(list(prompts.values())), list(prompts), 13, diagnostic=True)
    assert {r["request_id"]: r["token_ids"] for r in result["requests"]} == expected
    verifies = [t for t in result["trace"] if t["phase"] == "verify"]
    assert verifies[0]["active_sequence_count"] == 2
    assert verifies[0]["input_shape"][0] == verifies[0]["attention_shape"][0] == 2
    assert [r["accepted"] for r in verifies[0]["requests"]] == [3, 0]
    assert verifies[0]["requests"][0]["cached_path"] == [0, 2, 4, 5]
    assert verifies[1]["requests"][0]["past_tokens"] != verifies[1]["requests"][1]["past_tokens"]
    assert result["draft_time_s"] > 0 and result["verification_time_s"] > 0
    assert set(adapter.released) == set(prompts)
    for key, feedback, full_ids in adapter.feedback:
        # Draft feedback must use the same accepted path as the target KV gather.
        serial_input = text_inputs([full_ids[0, :-1].tolist()])
        with torch.inference_mode():
            positions, _ = model.get_rope_index(**serial_input)
            reference = model(**serial_input, position_ids=positions, output_hidden_states=True)
        torch.testing.assert_close(feedback, reference.hidden_states[-1][:, -feedback.shape[1]:],
                                   rtol=2e-5, atol=2e-6)
    for key, prompt in prompts.items():
        serial = engine.generate(text_inputs([prompt]), [key], 13)
        assert serial["requests"][0]["token_ids"] == expected[key]


def test_every_tree_node_logit_matches_its_serial_branch(model):
    prompts = {"a": [11, 12, 13, 14], "b": [21, 22]}
    batch_inputs = text_inputs(list(prompts.values()))
    expected = expected_tokens(model, batch_inputs, list(prompts), 7)
    adapter = ControlledAdapter(prompts, expected)
    captures = []

    def capture(module, args, kwargs, output):
        if kwargs["attention_mask"].ndim == 4 and not captures:
            captures.append((kwargs["input_ids"].clone(), kwargs["attention_mask"].clone(),
                             output.logits.clone()))

    hook = model.register_forward_hook(capture, with_kwargs=True)
    try:
        BatchedTreeTarget(model, 0, set(), 250, adapter).generate(batch_inputs, list(prompts), 7)
    finally:
        hook.remove()
    tokens, mask, logits = captures[0]
    past_width = mask.shape[-1] - tokens.shape[-1]
    for row, (key, prompt) in enumerate(prompts.items()):
        tree = normalize_tree(branch_tree(expected[key][0], expected[key][1:4], False, tokens.device),
                              expected[key][0], tokens.device)
        # Every sibling branch is checked, including rejected paths. Comparing only
        # emitted argmax tokens would miss subtle cross-branch attention leakage.
        for path in tree.paths:
            complete = prompt + tree.tokens[path].tolist()
            serial_input = text_inputs([complete])
            with torch.inference_mode():
                positions, _ = model.get_rope_index(**serial_input)
                reference = model(**serial_input, position_ids=positions, return_dict=True)
            for offset, node in enumerate(path):
                torch.testing.assert_close(logits[row, node], reference.logits[0, len(prompt) + offset],
                                           rtol=2e-5, atol=2e-6)
        assert bool((mask[row, 0, :, :past_width - len(prompt)] < -1e20).all())
        assert mask[row, 0, 2, past_width + 1] < -1e20


def test_images_embeddings_and_mrope_stay_request_local(model):
    torch.manual_seed(23)
    prompts = {"small": [10, 251, 250, 252, 13],
               "large": [20, 251, 250, 250, 250, 250, 252, 21, 22]}
    pixels = [torch.randn(4, 12), torch.randn(16, 12)]
    grids = [[1, 2, 2], [1, 4, 4]]
    batch_inputs = {**text_inputs(list(prompts.values())), "pixel_values": torch.cat(pixels),
                    "image_grid_thw": torch.tensor(grids)}
    expected = expected_tokens(model, batch_inputs, list(prompts), 10)
    adapter = ControlledAdapter(prompts, expected, reject_first=["large"])
    engine = BatchedTreeTarget(model, 0, set(), 250, adapter)
    batch = engine.generate(batch_inputs, list(prompts), 10, diagnostic=True)
    batch_prefills = adapter.prefills.copy()
    assert [r["token_ids"] for r in batch["requests"]] == list(expected.values())
    assert [int(p[2].sum()) for p in batch_prefills.values()] == [1, 4]
    for row, (key, prompt) in enumerate(prompts.items()):
        single = {**text_inputs([prompt]), "pixel_values": pixels[row],
                  "image_grid_thw": torch.tensor([grids[row]])}
        serial = engine.generate(single, [key], 10)
        assert serial["requests"][0]["token_ids"] == expected[key]
        for actual, reference in zip(batch_prefills[key], adapter.prefills[key]):
            torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)
        image_positions = batch_prefills[key][2][0]
        with torch.inference_mode():
            text_embeddings = model.get_input_embeddings()(torch.tensor([prompt]))
            assert not torch.allclose(batch_prefills[key][1][0, image_positions], text_embeddings[0, image_positions])


@pytest.mark.parametrize("eos_index", [0, 2, 4])
def test_eos_in_prefill_accepted_path_or_bonus_is_per_request(model, eos_index):
    prompts = {"early": [11, 12, 13, 14], "other": [21, 22, 23]}
    batch_inputs = text_inputs(list(prompts.values()))
    expected = expected_tokens(model, batch_inputs, list(prompts), 12)
    stop = expected["early"][eos_index]
    # Confirm this seed exercises EOS at the intended slot, not an earlier repeat.
    assert stop not in expected["early"][:eos_index]
    adapter = ControlledAdapter(prompts, expected)
    engine = BatchedTreeTarget(model, 0, {stop}, 250, adapter)
    result = engine.generate(batch_inputs, list(prompts), 12, diagnostic=True)
    for row in result["requests"]:
        tokens = expected[row["request_id"]]
        end = tokens.index(stop) + 1 if stop in tokens else len(tokens)
        assert row["token_ids"] == tokens[:end]
        assert row["new_tokens"] == len(row["token_ids"])
    assert result["requests"][0]["finish_reason"] == "eos"
    first_verification = next(t for t in result["trace"] if t["phase"] == "verify")
    if eos_index == 0:
        assert first_verification["request_ids"] == ["other"]
    else:
        early = first_verification["requests"][0]
        assert early["accepted"] == min(3, eos_index)
        assert len(early["committed"]) == eos_index


def test_tree_validator_rejects_sibling_attention_and_internal_padding():
    proposal = branch_tree(7, [8, 9, 10], False, "cpu")
    proposal[2][0, 0, 2, 1] = True
    with pytest.raises(ValueError, match="ancestry"):
        normalize_tree(proposal, 7, "cpu")
    proposal = branch_tree(7, [8, 9, 10], False, "cpu")
    proposal[1][0] = torch.tensor([0, -1, 1, 3])
    with pytest.raises(ValueError, match="padding"):
        normalize_tree(proposal, 7, "cpu")


def test_engine_rejects_wrong_loaded_method(model):
    adapter = ControlledAdapter({}, {})
    adapter.method = "eagle"
    engine = BatchedTreeTarget(model, 0, set(), 250, adapter)
    with pytest.raises(ValueError, match="does not match"):
        engine.generate(text_inputs([[7, 8]]), ["a"], 4, "vispec")
    with pytest.raises(ValueError, match="No validated tree adapter"):
        engine.generate(text_inputs([[7, 8]]), ["a"], 4, "greedy")
