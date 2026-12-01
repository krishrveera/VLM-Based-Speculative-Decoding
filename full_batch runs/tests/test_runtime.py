from types import SimpleNamespace

import pytest

from runtime import configure_allocated_cpu_threads


def fake_torch(intra=32, inter=48):
    state = {"intra": intra, "inter": inter, "calls": []}
    def set_thread(kind, count):
        state[kind] = count
        state["calls"].append((kind, count))
    return SimpleNamespace(
        get_num_threads=lambda: state["intra"], get_num_interop_threads=lambda: state["inter"],
        set_num_threads=lambda count: set_thread("intra", count),
        set_num_interop_threads=lambda count: set_thread("inter", count)), state


def test_allocated_policy_normalizes_different_host_thread_defaults_once():
    torch, state = fake_torch()
    allocation = {"SLURM_JOB_ID": "123", "SLURM_CPUS_PER_TASK": "4"}
    configure_allocated_cpu_threads(torch, allocation)
    configure_allocated_cpu_threads(torch, allocation)
    assert (state["intra"], state["inter"]) == (4, 1)
    assert state["calls"] == [("intra", 4), ("inter", 1)]


def test_policy_does_not_change_unallocated_local_process():
    torch, state = fake_torch()
    configure_allocated_cpu_threads(torch, {})
    assert state["calls"] == []


def test_invalid_allocated_cpu_count_is_rejected_before_changes():
    torch, state = fake_torch()
    with pytest.raises(ValueError, match="positive"):
        configure_allocated_cpu_threads(torch, {"SLURM_JOB_ID": "123", "SLURM_CPUS_PER_TASK": "0"})
    assert state["calls"] == []
