"""Higher-batch diagnostics retain requested geometry and full conversation coverage."""
import json
from types import SimpleNamespace

import pytest
import torch

import diagnose_methods as dm
from test_diagnose_methods import CohortEngine, CohortProcessor


CONFIG = {"max_new_tokens": 1024, "batch_sizes": [1, 2, 4, 8, 16, 32, 64],
          "splits": {"testmini": 60, "test": 600}}


def population(count):
    return [{"id": f"q{index}", "image": SimpleNamespace(width=10 + index, height=10),
             "image_sha256": f"image-{index}",
             "turns": [f"q{index} turn {turn}" for turn in range(1 + index % 3)]}
            for index in range(count)]


@pytest.mark.parametrize("batch,split,sizes", [(4, "testmini", [4, 2]), (8, "testmini", [8]),
                                               (32, "testmini", [32]), (64, "test", [64])])
def test_requested_smoke_batches_persist_dynamic_counts_histories_and_comparisons(
        monkeypatch, tmp_path_factory, batch, split, sizes):
    directory = tmp_path_factory.mktemp("db")
    selected = dm.select_smoke_samples(population(CONFIG["splits"][split]), CONFIG, batch, split)
    monkeypatch.setattr(dm, "make_engine", lambda *args, **kw: (CohortEngine(), None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    args = SimpleNamespace(batch_size=batch, split=split, max_new_tokens=1024, dtype="float32", methods=["pld"])
    report = {"runs": {}, "methods": {}, "source_sha256": {"engine.py": "source"}, "environment": {},
              "backend_flags": {"effective": {}}, "target": {"repo_id": "target", "revision": "a" * 40},
              "dataset_sha256": "dataset", "processor_config": {"padding_side": "left", "use_fast": True}}
    def save(phase):
        report["phase"] = phase
        dm.atomic_json(directory / "report.json", report)
    dm.run_smoke_cohorts(args, None, CohortProcessor(), selected, CONFIG, {}, {},
                         "upstream", 0, {255}, directory, report, save)
    questions, turns = len(selected), sum(len(sample["turns"]) for sample in selected)
    assert report["status"] == "completed" and report["requested_batch_size"] == batch
    assert report["diagnostic_token_cap"] == 1024 and report["observed_max_active_sequences"] == batch
    workload = report["smoke_workload"]
    assert workload["split"] == split and workload["selection"] == f"run_cell.smoke_samples({split}, {batch})"
    assert [len(group) for group in workload["cohorts"]] == sizes
    assert workload["expected_questions"] == questions and workload["expected_turns"] == turns
    assert workload["short_final_batch_policy"] == dm.SHORT_FINAL_BATCH_POLICY
    assert report["greedy_batch_vs_serial"] == []
    assert all(value == [] for value in report["methods"]["pld"]["comparisons"].values())
    runs = [(report["runs"]["greedy_batch"], batch, sizes),
            (report["runs"]["greedy_serial"], 1, [1] * questions),
            (report["methods"]["pld"]["runs"]["batch"], batch, sizes),
            (report["methods"]["pld"]["runs"]["serial"], 1, [1] * questions)]
    for result, actual_batch, planned in runs:
        assert result["requested_batch_size"] == actual_batch and result["planned_cohort_sizes"] == planned
        assert result["completed_questions"] == questions and result["completed_turns"] == turns
        assert result["batching_proof"]["requested_batch_decode_or_verify_observed"]
        assert result["batching_proof"]["requested_batch_coverage_passed"]
        assert result["batching_proof"]["observed_max_decode_active_sequences"] == actual_batch
        plan = json.loads((directory / result["plan"]["path"]).read_text())
        assert plan["identity"]["batch_size"] == actual_batch
        assert [len(group) for group in plan["cohorts"]] == planned
        seen = []
        for reference in result["records"]:
            record = json.loads((directory / reference["path"]).read_text())
            for row in record["questions"]:
                seen += [(row["question_id"], turn["turn_index"]) for turn in row["turns"]]
        assert seen == [(sample["id"], index) for sample in selected for index in range(len(sample["turns"]))]


def test_cli_selects_full_test_for_b64_but_preserves_b2_defaults():
    pair = dm.parse_args(["campaign", "source"])
    smoke2 = dm.parse_args(["campaign", "source", "--smoke-cohorts"])
    smoke64 = dm.parse_args(["campaign", "source", "--smoke-cohorts", "--batch-size", "64"])
    assert pair.batch_size == smoke2.batch_size == 2 and pair.split == smoke2.split == "testmini"
    assert smoke64.batch_size == 64 and smoke64.split == "test"


@pytest.mark.parametrize("fault", ["wrong_split", "incomplete_split", "unconfigured_batch", "undersized_split"])
def test_selection_rejects_misleading_workload_configuration(fault):
    config, samples, split = dict(CONFIG), population(600), "test"
    if fault == "wrong_split":
        split = "testmini"
    elif fault == "incomplete_split":
        samples = samples[:60]
    elif fault == "unconfigured_batch":
        config["batch_sizes"] = [2, 4]
    else:
        config["splits"] = {"test": 60}
    with pytest.raises(ValueError):
        dm.select_smoke_samples(samples, config, 64, split)


def test_pair_mode_cannot_claim_a_higher_batch(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    args = dm.parse_args(["campaign", "source", "--batch-size", "4"])
    with pytest.raises(ValueError, match="pair mode"):
        dm.run(args)


@pytest.mark.parametrize("fault", ["serial_fallback", "candidate_dimension", "duplicate_request_ids", "wrong_active_count"])
def test_requested_occupancy_requires_real_target_rows(fault):
    hashes = {key: f"image-{key}" for key in "abcd"}
    call = {"phase": "verify", "turn_index": 0, "request_ids": list("abcd"), "input_shape": [4, 31],
            "active_sequence_count": 4, "requests": [{"proposed": 30, "accepted": index} for index in range(4)]}
    assert dm.cohort_proof([{"trace": [call]}], hashes, 4, "vispec")["requested_batch_coverage_passed"]
    if fault == "serial_fallback":
        call.update(request_ids=["a"], input_shape=[1, 31], active_sequence_count=1)
    elif fault == "candidate_dimension":
        call["input_shape"] = [1, 4]
    elif fault == "duplicate_request_ids":
        call["request_ids"] = ["a"] * 4
    else:
        call["active_sequence_count"] = 1
    proof = dm.cohort_proof([{"trace": [call]}], hashes, 4, "vispec")
    assert not proof["requested_batch_decode_or_verify_observed"]
    assert not proof["requested_batch_coverage_passed"]


def test_fp32_oom_remains_diagnostic_with_requested_shape_and_precision(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    class OomEngine(CohortEngine):
        def generate(self, inputs, ids, limit, method, diagnostic):
            self.last_operation = {"phase": "verify", "input_shape": [len(ids), 31], "active_sequence_count": len(ids)}
            raise torch.cuda.OutOfMemoryError("FP32 fixture capacity")
    samples = population(4)
    result = {}
    with pytest.raises(torch.cuda.OutOfMemoryError):
        dm.run_cohort_set(OomEngine(), CohortProcessor(), [samples], CONFIG, "greedy", "batch", tmp_path,
                          {"diagnostic_only": True, "dtype": "float32", "batch_size": 4}, result,
                          lambda phase: None, {sample["id"]: sample["image_sha256"] for sample in samples})
    assert result["status"] == "observed_oom" and result["diagnostic_only"] and result["dtype"] == "float32"
    assert result["requested_batch_size"] == 4 and result["last_operation"]["input_shape"] == [4, 31]
    status = json.loads((tmp_path / "records" / "greedy" / "batch" / "status.json").read_text())
    assert status["diagnostic_only"] and status["category"] == "diagnostic_oom" and status["dtype"] == "float32"
