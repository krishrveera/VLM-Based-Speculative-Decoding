"""The diagnostic must use the actual full workload and never shrink a cohort."""
import pytest

from diagnose_full_capacity import execute_workload, full_groups, parse_args, run


def samples():
    return [{"id": str(i), "turns": ["q"] * (2 if i < 123 else 1)} for i in range(600)]


def config():
    return {"batch_sizes": [2, 4, 8, 16, 32, 64], "max_new_tokens": 1024, "splits": {"test": 600}}


def test_full_order_and_unsplit_final_cohort():
    rows = samples()
    groups = full_groups(rows, config(), 32)
    assert [len(group) for group in groups] == [32] * 18 + [24]
    assert [row for group in groups for row in group] == rows
    assert sum(len(row["turns"]) for group in groups for row in group) == 723


@pytest.mark.parametrize("change", ["duplicate", "missing", "turn", "limit"])
def test_workload_changes_are_rejected(change):
    rows, settings = samples(), config()
    if change == "duplicate": rows[-1]["id"] = rows[0]["id"]
    if change == "missing": rows.pop()
    if change == "turn": rows[0]["turns"].pop()
    if change == "limit": settings["max_new_tokens"] = 16
    with pytest.raises(ValueError): full_groups(rows, settings, 32)


def test_warmup_and_workload_match_runner_and_failure_never_shrinks_or_retries():
    groups = full_groups(samples(), config(), 32)
    calls, stored, phases = [], [], []
    def run(engine, processor, group, settings, method, diagnostic=False):
        calls.append((group, settings["max_new_tokens"], method, diagnostic))
        if len(calls) == 5:
            raise RuntimeError("simulated allocation failure")
        return {"questions": []}
    with pytest.raises(RuntimeError, match="allocation"):
        execute_workload(None, None, groups, config(), "greedy", run,
                         lambda index, record: stored.append(index),
                         lambda phase, index, group: phases.append((phase, index)))
    assert [c[1] for c in calls] == [16, 16, 16, 1024, 1024]
    assert all(c[0] == groups[0] for c in calls[:4]) and calls[4][0] == groups[1]
    assert all(c[2:] == ("greedy", False) for c in calls)
    assert stored == [0] and phases[-1] == ("workload", 1)


def test_scope_cannot_enable_retired_batch_or_held_lookahead():
    for extra in [["--batch-size", "64"], ["--method", "lookahead"]]:
        with pytest.raises(SystemExit): parse_args(["campaign", "source", "--method", "greedy", *extra])


def test_requires_slurm_before_loading_any_runtime(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="Slurm allocation"):
        run(parse_args(["campaign", "missing-source", "--method", "greedy"]))
