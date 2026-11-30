"""Compare the port against pinned SpecModel's full released decoding loop."""
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from recycling_adapter import UpstreamRecyclingAdapter


UPSTREAM = Path(os.environ.get(
    "MMSPEC_UPSTREAM_ROOT", str(Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"),
))


@pytest.fixture
def upstream(monkeypatch):
    if not (UPSTREAM / "method/recycling/spec_model_recycling.py").is_file():
        pytest.skip("Pinned MMSPEC_UPSTREAM_ROOT checkout required")
    monkeypatch.syspath_prepend(str(UPSTREAM))
    module = importlib.import_module("method.recycling.spec_model_recycling")
    assert Path(module.__file__).resolve().is_relative_to(UPSTREAM.resolve())
    monkeypatch.setattr(module, "initialize_past_key_values", lambda _: (None, [], torch.tensor([0])))
    return module


class ScriptedTarget(torch.nn.Module):
    def __init__(self, cyclic):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=64, architectures=["LlamaForCausalLM"])
        self.cyclic = cyclic
        self.queries = []

    def logits(self, ids):
        ids = torch.as_tensor(ids)
        logits = -torch.arange(64).float().expand(*ids.shape, 64).clone() / 100
        targets = ids % 3 + 1 if self.cyclic else (ids + 1) % 60 + 1
        logits.scatter_(-1, targets.unsqueeze(-1), 100)
        return logits

    def forward(self, input_ids, **kwargs):
        self.queries.append(input_ids[0].tolist())
        return SimpleNamespace(logits=self.logits(input_ids))


@pytest.mark.parametrize("cyclic", [False, True])
def test_port_matches_released_recycling_loop(upstream, cyclic):
    prompt = [1, 2, 3, 1, 2, 3, 5, 7, 9, 11, 1, 2]
    target = ScriptedTarget(cyclic)
    tokenizer = SimpleNamespace(eos_token_id=None, decode=lambda ids, **kwargs: str(ids))
    original = upstream.SpecModel(target, tokenizer)
    expected, expected_acceptance = original.specgenerate(
        torch.tensor([prompt]), max_new_tokens=64, max_length=200, return_acceptance_len=True,
    )
    adapter = UpstreamRecyclingAdapter(UPSTREAM, 64)
    logits = target.logits(torch.tensor(prompt))
    first = int(logits[-1].argmax())
    adapter.seed("a", prompt, logits, first)
    generated, raw_accepted, queries, escapes = [first], [], [], []
    while len(generated) < 64 and not adapter.should_stop("a"):
        proposal = adapter.propose("a")
        query = [generated[-1]] + proposal
        result = adapter.verify("a", proposal, target.logits(torch.tensor(query)))
        emitted = result.tokens[:64 - len(generated)]
        adapter.commit("a", emitted)
        generated.extend(emitted)
        queries.append(query)
        raw_accepted.append(result.raw_accepted_draft_tokens)
        if result.cycle_escape:
            escapes.append(result.cycle_escape)
    assert generated == expected[0, len(prompt):].tolist()
    assert raw_accepted == expected_acceptance
    assert queries == target.queries[1:]
    assert any(len(query) > 1 for query in queries), "Must exercise actual recycling proposals"
    if cyclic:
        assert escapes, "Must exercise the released non-greedy escape policy"


def test_rejected_positions_update_only_their_own_request(upstream):
    adapter = UpstreamRecyclingAdapter(UPSTREAM, 64)
    target = ScriptedTarget(False)
    prompt = [1, 2, 3]
    for key in ["a", "b"]:
        adapter.seed(key, prompt, target.logits(torch.tensor(prompt)), 4)
    before = adapter._requests["b"].adjacency.clone()
    logits = target.logits(torch.tensor([4, 9, 11]))
    result = adapter.verify("a", [9, 11], logits)
    assert result.raw_accepted_draft_tokens == 0
    assert int(adapter._requests["a"].adjacency[11, 0]) == int(logits[-1].argmax())
    torch.testing.assert_close(adapter._requests["b"].adjacency, before)
    adapter.commit("a", result.tokens)
    assert adapter._requests["b"].generated == [4]
    adapter.release("a")
    assert "a" not in adapter._requests


def test_duplicate_prefill_tokens_use_last_logits_and_tail_guard_is_preserved(upstream):
    adapter = UpstreamRecyclingAdapter(UPSTREAM, 64)
    logits = ScriptedTarget(False).logits(torch.tensor([1, 2, 3]))
    adapter.seed("a", [7, 8, 7], logits, 1)
    assert int(adapter._requests["a"].adjacency[7, 0]) == int(logits[-1].argmax())
    adapter.commit("a", [1] * 48)
    assert not adapter.should_stop("a")
    adapter.commit("a", [1])
    assert adapter.should_stop("a")
    assert upstream._has_repetitive_tail(torch.tensor(adapter._requests["a"].generated),
                                         1, 64, 5, 50)
