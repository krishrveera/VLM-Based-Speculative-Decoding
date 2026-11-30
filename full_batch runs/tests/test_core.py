from core import RequestState, prompt_lookup, repetitive_tail, verify_greedy


def test_independent_rejection_eos_and_length():
    a = RequestState("a", [1, 2], 10, {9})
    b = RequestState("b", [7], 3, {9})
    first, accepted_a = verify_greedy([3, 9, 5], [3, 9, 5, 7])
    second, accepted_b = verify_greedy([1, 2, 3], [8, 2, 3, 4])
    assert (accepted_a, accepted_b) == (3, 0)
    assert a.commit(first, 1.0) == 2
    assert b.commit(second, 1.0) == 1
    b.commit([4, 5, 6], 2.0)
    assert a.generated == [3, 9] and a.finish_reason == "eos"
    assert b.generated == [8, 4, 5] and b.finish_reason == "length"


def test_lookup_latest_nonoverlapping_match_and_image_exclusion():
    ids = [1, 2, 3, 4, 5, 1, 2, 3, 4, 6, 1, 2, 3, 4]
    assert prompt_lookup(ids, 999) == [6, 1, 2, 3, 4]
    assert prompt_lookup(ids, 6) == []
    assert prompt_lookup([1, 2, 3, 4], 999) == []
    assert prompt_lookup(ids, 4) == []


def test_bonus_excluded_and_repetitive_guard():
    assert verify_greedy([2, 3], [2, 3, 4]) == ([2, 3, 4], 2)
    assert verify_greedy([], [5]) == ([5], 0)
    assert not repetitive_tail([1] * 63)
    assert repetitive_tail([1] * 64)
    assert not repetitive_tail(list(range(100)))
