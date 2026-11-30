"""Real pinned suffix-automaton parity and request isolation, without a GPU."""
import os
from pathlib import Path

import pytest
import torch

from sam_adapter import UpstreamSamAdapter, _upstream_draft_class, repeated_phrase_length


UPSTREAM = Path(os.environ.get(
    "MMSPEC_UPSTREAM_ROOT", str(Path(__file__).resolve().parents[2] / "third_party" / "MMSpec"),
))


@pytest.fixture
def adapter():
    if not (UPSTREAM / "method/sam/samd/sam_draft.py").is_file():
        pytest.skip("Pinned MMSPEC_UPSTREAM_ROOT checkout is required for SAM integration tests")
    return UpstreamSamAdapter(UPSTREAM, device="cpu")


def test_interleaved_sam_requests_match_unmodified_upstream(adapter):
    original_class = _upstream_draft_class(UPSTREAM)
    cases = {"a": ([3, 7, 3, 7, 3, 7], 3), "b": ([9, 10, 11, 9, 10], 11)}
    originals = {}
    for key, (prompt, first) in cases.items():
        adapter.seed(key, prompt, first)
        original = original_class(device="cpu")
        original.reset()
        original.update(torch.tensor(prompt + [first], dtype=torch.long))
        originals[key] = original

    saw_proposal = False
    for key, tokens, accepted in [("a", [7, 5], 1), ("b", [9], 0),
                                   ("a", [3, 7, 6], 2), ("b", [10, 12], 1)]:
        state = adapter._requests[key]
        expected = originals[key].lookup(state.generated[-1])[1].tolist()
        actual = adapter.propose(key)
        assert actual == expected
        saw_proposal |= bool(actual)
        other = "b" if key == "a" else "a"
        before = list(adapter._requests[other].draft.sam_dyn.input_ids)
        result = adapter.commit(key, tokens, accepted)
        if accepted:
            originals[key].update(torch.tensor(tokens[:accepted]))
        if accepted < len(tokens):
            originals[key].update(torch.tensor(tokens[accepted:]))
        assert result.trim_tail_tokens == 0
        assert state.draft.sam_dyn.input_ids == originals[key].sam_dyn.input_ids
        assert state.draft.sam_dyn.states == originals[key].sam_dyn.states
        assert adapter._requests[other].draft.sam_dyn.input_ids == before
    assert saw_proposal, "Fixture must exercise real SAM proposals"
    assert adapter._requests["a"].draft is not adapter._requests["b"].draft


def test_sam_verifies_different_accept_lengths():
    assert UpstreamSamAdapter.verify([4, 5, 6], [4, 5, 8, 9]) == ([4, 5, 8], 2)
    assert UpstreamSamAdapter.verify([4, 5, 6], [8, 9, 10, 11]) == ([8], 0)
    assert UpstreamSamAdapter.verify([], [8]) == ([8], 0)


def test_repetition_trim_accounts_for_tokens_accepted_in_previous_round(adapter):
    adapter.seed("repeat", [8, 9], 1)
    adapter.seed("independent", [10, 11, 12], 13)
    first = adapter.commit("repeat", [2, 3, 4, 1, 2, 3, 4, 1, 2, 3], 9)
    assert not first.trim_tail_tokens
    before = adapter.propose("independent")
    result = adapter.commit("repeat", [4], 0)
    assert result.finish_reason == "upstream_sam_repetition_guard"
    assert result.trim_tail_tokens == 4
    assert result.trimmed_token_ids == (1, 2, 3, 4)
    assert result.generated_token_ids == (1, 2, 3, 4, 1, 2, 3, 4)
    assert result.trimmed_accepted_by_round == {0: 2}
    assert result.round_index == 1
    assert adapter.propose("independent") == before
    with pytest.raises(ValueError, match="already stopped"):
        adapter.propose("repeat")
    adapter.release("repeat")
    adapter.seed("repeat", [5, 6], 7)
    assert adapter._requests["repeat"].generated == [7]
    adapter.reset()
    assert not adapter._requests


def test_repetition_guard_preserves_upstream_shortest_phrase_rule():
    assert repeated_phrase_length([4, 5] * 3) == 2
    assert repeated_phrase_length([4] * 6) == 2  # Upstream excludes unigram checks.
    assert repeated_phrase_length([4] * 5) == 0
    assert repeated_phrase_length([4, 5, 6] * 2) == 0
    assert repeated_phrase_length(list(range(33)) * 3) == 0
