from types import SimpleNamespace
import hashlib
import json

import pytest
import torch

from diagnose_methods import (UPSTREAM_COMMIT, batching_proof, compare_requests, error_record,
                              make_engine, parse_args, pinned_checkpoint, run, run_cohort_set,
                              run_engine, run_smoke_cohorts, verify_upstream)
from test_qwen_batch import model, text_inputs
from test_tree_engine import ControlledAdapter


def test_defaults_preserve_priority_pair_and_bounded_diagnostic():
    args = parse_args(["campaign", "source"])
    assert args.methods == ["vispec", "eagle"]
    assert args.question_ids == ["mmspec_401", "mmspec_236"]
    assert args.max_new_tokens == 64 and args.dtype == "bfloat16"
    assert not args.strict_accumulation
    assert not args.smoke_cohorts
    assert not args.audit_recycling and not args.audit_lookahead
    assert args.batch_size == 2 and args.split == "testmini"
    smoke = parse_args(["campaign", "source", "--smoke-cohorts", "--max-new-tokens", "1024"])
    assert smoke.smoke_cohorts and smoke.max_new_tokens == 1024


@pytest.mark.parametrize("change", ["revision", "repository", "snapshot", "not_ready"])
def test_checkpoint_pin_rejects_mismatched_assets(tmp_path, change):
    revision = "a" * 40
    path = tmp_path / revision
    path.mkdir()
    entry = {"status": "ready", "repo_id": "owner/model", "revision": revision, "snapshot_path": str(path)}
    mapping = {"eagle": "owner/model"}
    assert pinned_checkpoint({"eagle": entry}, mapping, "eagle") == entry
    if change == "revision":
        entry["revision"] = "main"
    elif change == "repository":
        entry["repo_id"] = "owner/wrong-architecture"
    elif change == "snapshot":
        entry["snapshot_path"] = str(tmp_path)
    else:
        entry["status"] = "downloading"
    with pytest.raises(ValueError, match="eagle"):
        pinned_checkpoint({"eagle": entry}, mapping, "eagle")


def test_upstream_requires_exact_revision_and_clean_method_source(monkeypatch, tmp_path):
    import diagnose_methods
    responses = iter([UPSTREAM_COMMIT + "\n", ""])
    monkeypatch.setattr(diagnose_methods.subprocess, "check_output", lambda *a, **k: next(responses))
    assert verify_upstream(tmp_path)["method_source_clean"]
    responses = iter(["b" * 40])
    with pytest.raises(ValueError, match="revision"):
        verify_upstream(tmp_path)
    responses = iter([UPSTREAM_COMMIT, "?? method/eagle/injected.py\n"])
    with pytest.raises(ValueError, match="untracked"):
        verify_upstream(tmp_path)


def test_comparison_aligns_ids_and_reports_tokens_and_finish_reasons_separately():
    left = [{"request_id": "a", "token_ids": [1, 2, 3], "finish_reason": "eos"},
            {"request_id": "b", "token_ids": [4], "finish_reason": "length"}]
    right = [{"request_id": "b", "token_ids": [4], "finish_reason": "eos"},
             {"request_id": "a", "token_ids": [1, 9], "finish_reason": "length"}]
    result = compare_requests(left, right)
    assert result["a"]["first_difference_token"] == 1
    assert result["a"]["identical_prefix_token_ids"] == [1]
    assert result["b"]["exact_tokens"] and not result["b"]["same_finish_reason"]
    with pytest.raises(ValueError, match="unique request IDs"):
        compare_requests(left, [right[0], right[0]])


def test_real_tiny_target_method_trace_compares_batched_tree_and_greedy(model, monkeypatch):
    # CPU test only; run() still rejects production use outside Slurm/CUDA.
    from tree_engine import BatchedTreeTarget
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    torch.manual_seed(23)
    prompts = {"small": [10, 251, 250, 252, 13],
               "large": [20, 251, 250, 250, 250, 250, 252, 21, 22]}
    pixels, grids = [torch.randn(4, 12), torch.randn(16, 12)], [[1, 2, 2], [1, 4, 4]]
    inputs = {**text_inputs(list(prompts.values())), "pixel_values": torch.cat(pixels),
              "image_grid_thw": torch.tensor(grids)}
    greedy, adapter = make_engine("greedy", model, 0, set(), "unused")
    assert adapter is None and greedy.model is model
    reference = run_engine(greedy, inputs, list(prompts), 8, "greedy")
    expected = {row["request_id"]: row["token_ids"] for row in reference["requests"]}
    controlled = ControlledAdapter(prompts, expected, reject_first=["large"])
    tree = BatchedTreeTarget(model, 0, set(), 250, controlled)
    batched = run_engine(tree, inputs, list(prompts), 8, "vispec")
    comparison = compare_requests(batched["requests"], reference["requests"])
    assert all(row["exact_tokens"] and row["same_finish_reason"] for row in comparison.values())
    proof = batching_proof(batched, {"small": "image-a", "large": "image-b"})
    assert proof["shared_speculative_verification"] and proof["distinct_images_in_shared_forward"]
    assert proof["unequal_prompt_lengths"] and proof["unequal_acceptance_in_shared_forward"]
    for row, (key, prompt) in enumerate(prompts.items()):
        single = {**text_inputs([prompt]), "pixel_values": pixels[row],
                  "image_grid_thw": torch.tensor([grids[row]])}
        serial = run_engine(tree, single, [key], 8, "vispec")
        assert serial["requests"][0]["token_ids"] == expected[key]
    assert batched["diagnostic_only"] and batched["peak_allocated_bytes"] == 0


@pytest.mark.parametrize("method", ["vispec", "eagle", "eagle2"])
def test_learned_factory_passes_same_target_and_mapped_snapshot(model, monkeypatch, method):
    import drafter_adapter
    calls = []
    def fake_adapter(actual_method, target, path, upstream):
        calls.append((actual_method, target, path, upstream))
        return SimpleNamespace(method=actual_method)
    monkeypatch.setattr(drafter_adapter, "UpstreamDrafterAdapter", fake_adapter)
    engine, adapter = make_engine(method, model, 0, {255}, "pinned-upstream", {"snapshot_path": "pinned-drafter"})
    assert engine.model is model and engine.adapter is adapter
    assert calls == [(method, model, "pinned-drafter", "pinned-upstream")]


def test_oom_status_retains_phase_and_unallocated_execution_is_rejected(monkeypatch):
    try:
        raise torch.cuda.OutOfMemoryError("diagnostic fixture")
    except torch.cuda.OutOfMemoryError as error:
        record = error_record(error, SimpleNamespace(last_operation={"phase": "verify", "input_shape": [2, 31]}))
    assert record["status"] == "observed_oom" and record["last_operation"]["input_shape"] == [2, 31]
    assert "OutOfMemoryError" in record["error"]["traceback"]
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="Slurm allocation"):
        run(SimpleNamespace())


class CohortProcessor:
    def __init__(self):
        self.histories = []
        self.tokenizer = SimpleNamespace(decode=lambda ids, **kw: str(ids[0]), special_tokens_map={})

    def apply_chat_template(self, messages, **kwargs):
        return messages

    def __call__(self, images, text, **kwargs):
        self.histories.append(text)
        class Inputs(dict):
            def to(self, device):
                return self
        return Inputs(messages=text)


class CohortEngine:
    model = torch.nn.Linear(1, 1)
    last_operation = None

    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def synchronize(self):
        pass

    def generate(self, inputs, ids, limit, method, diagnostic):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("interrupted fixture")
        assert diagnostic and limit == 1024
        rows = []
        for key, messages in zip(ids, inputs["messages"]):
            prior = [message for message in messages if message["role"] == "assistant"]
            token = 10 + int(key[1:]) + 20 * len(prior)
            if prior:
                assert prior[-1]["content"][0]["text"] == str(token - 20)
            rows.append({"request_id": key, "token_ids": [token], "new_tokens": 1,
                         "finish_reason": "eos", "accepted_draft_tokens": None, "verification_rounds": None,
                         "ttft_generate_s": 0.1, "latency_generate_s": 0.2, "tpot_s": None})
        return {"requests": rows, "active_requests_per_decode_forward": {len(ids): 1},
                "trace": [{"phase": "prefill", "request_ids": list(ids),
                           "active_sequence_count": len(ids), "input_shape": [len(ids), 10],
                           "prompt_lengths": list(range(5, 5 + len(ids))),
                           "projection_check": {"checked": True, "passed": True}},
                          {"phase": "decode", "request_ids": list(ids),
                           "active_sequence_count": len(ids), "input_shape": [len(ids), 1],
                           "requests": [{"proposed": [] if method == "greedy" else [9], "accepted": 0} for _ in ids]}]}


def smoke_fixture():
    return [{"id": f"q{index}", "image": SimpleNamespace(width=10 + index, height=10),
             "image_sha256": f"image-{index}", "turns": [f"q{index}-turn{turn}" for turn in range(count)]}
            for index, count in enumerate([1, 2, 3, 1, 1, 1])]


def test_full_smoke_uses_runner_histories_and_persists_every_cohort(monkeypatch, tmp_path):
    import diagnose_methods
    from run_cell import smoke_samples
    monkeypatch.setattr(diagnose_methods, "make_engine", lambda *a, **kw: (CohortEngine(), None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    args = SimpleNamespace(max_new_tokens=1024, dtype="float32", methods=["pld"])
    selected = smoke_samples(smoke_fixture(), 2)
    processor = CohortProcessor()
    report = {"runs": {}, "methods": {}, "source_sha256": {"engine.py": "source"}, "environment": {},
              "backend_flags": {"effective": {}}, "target": {"repo_id": "target", "revision": "a" * 40},
              "dataset_sha256": "dataset", "processor_config": {"padding_side": "left", "use_fast": True}}
    phases = []
    def save(phase):
        report["phase"] = phase
        phases.append(phase)
        diagnose_methods.atomic_json(tmp_path / "report.json", report)
    run_smoke_cohorts(args, None, processor, selected,
                      {"max_new_tokens": 1024, "batch_sizes": [2], "splits": {"testmini": 6}}, {}, {},
                      "upstream", 0, {255}, tmp_path, report, save)
    assert report["status"] == "completed"
    assert report["smoke_workload"]["expected_questions"] == 6
    assert report["smoke_workload"]["expected_turns"] == 9
    assert report["question_ids"] == [sample["id"] for sample in selected]
    assert report["greedy_batch_vs_serial"] == []
    assert all(value == [] for value in report["methods"]["pld"]["comparisons"].values())
    runs = [*report["runs"].values(), *report["methods"]["pld"]["runs"].values()]
    for result, expected_cohorts in zip(runs, [3, 6, 3, 6]):
        assert result["completed_questions"] == 6 and result["completed_turns"] == 9
        assert len(result["records"]) == expected_cohorts
        plan_path = tmp_path / result["plan"]["path"]
        assert hashlib.sha256(plan_path.read_bytes()).hexdigest() == result["plan"]["sha256"]
        plan = json.loads(plan_path.read_text())
        assert plan["identity"]["diagnostic_only"] and plan["identity"]["dtype"] == "float32"
        for artifact in result["records"]:
            path = tmp_path / artifact["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"]
            record = json.loads(path.read_text())
            assert record["diagnostic_only"]
            assert [q["question_id"] for q in record["questions"]] == artifact["question_ids"]
            assert all([turn["turn_index"] for turn in q["turns"]] == list(range(q["expected_turns"]))
                       for q in record["questions"])
    assert len([phase for phase in phases if phase.endswith("_saved") and "cohort" in phase]) == 18


def test_interrupted_smoke_retains_completed_cohort_and_can_continue(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    samples = smoke_fixture()[:2]
    groups, result = [[sample] for sample in samples], {}
    hashes = {sample["id"]: sample["image_sha256"] for sample in samples}
    identity = {"diagnostic_only": True, "method": "greedy", "max_new_tokens": 1024}
    with pytest.raises(RuntimeError, match="interrupted fixture"):
        run_cohort_set(CohortEngine(fail_on_call=2), CohortProcessor(), groups, {"max_new_tokens": 1024},
                       "greedy", "serial", tmp_path, identity, result, lambda phase: None, hashes)
    assert result["completed_questions"] == 1 and result["status"] == "failed"
    saved = tmp_path / result["records"][0]["path"]
    original = saved.read_bytes()
    resumed_engine = CohortEngine()
    records = run_cohort_set(resumed_engine, CohortProcessor(), groups, {"max_new_tokens": 1024},
                             "greedy", "serial", tmp_path, identity, result, lambda phase: None, hashes)
    assert saved.read_bytes() == original and resumed_engine.calls == 2
    assert len(records) == 2 and result["completed_turns"] == 3 and result["status"] == "completed"


def test_retirement_proof_does_not_confuse_conversation_turn_transition():
    trace = [{"phase": "prefill", "request_ids": ["a", "b"], "prompt_lengths": [5, 6], "turn_index": 0},
             {"phase": "decode", "request_ids": ["a", "b"], "requests": [], "turn_index": 0},
             {"phase": "prefill", "request_ids": ["a"], "prompt_lengths": [7], "turn_index": 1},
             {"phase": "decode", "request_ids": ["a"], "requests": [], "turn_index": 1}]
    assert not batching_proof({"trace": trace}, {"a": "one", "b": "two"})["early_retirement"]
    trace.insert(2, {"phase": "decode", "request_ids": ["a"], "requests": [], "turn_index": 0})
    assert batching_proof({"trace": trace}, {"a": "one", "b": "two"})["early_retirement"]


class AuditedCohortEngine(CohortEngine):
    def __init__(self, fail_on_call=None):
        super().__init__(fail_on_call)
        from test_recycling_audit import make_adapter
        self.adapter = make_adapter()

    def generate(self, inputs, ids, limit, method, diagnostic):
        from test_recycling_audit import logits
        self.adapter.reset()
        for key in ids:
            self.adapter.seed(key, [1, 2, 1], logits([2, 3, 4]), 4)
        for key in ids:
            verified = self.adapter.verify(key, [], logits([5]))
            self.adapter.commit(key, verified.tokens)
            self.adapter.release(key)
        return super().generate(inputs, ids, limit, method, diagnostic)


def test_opt_in_smoke_audit_sidecars_bind_every_batch_and_serial_cohort(monkeypatch, tmp_path):
    import diagnose_methods as dm
    monkeypatch.setattr(dm, "make_engine", lambda method, *a, **kw:
                        ((engine := AuditedCohortEngine()), engine.adapter) if method == "recycling"
                        else (CohortEngine(), None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    args = SimpleNamespace(max_new_tokens=1024, dtype="float32", methods=["recycling"], audit_recycling=True)
    selected = smoke_fixture()
    report = {"runs": {}, "methods": {}, "source_sha256": {"engine.py": "source"}, "environment": {},
              "backend_flags": {"effective": {}}, "target": {"repo_id": "target", "revision": "a" * 40},
              "dataset_sha256": "dataset", "processor_config": {"padding_side": "left", "use_fast": True}}
    def save(phase):
        report["phase"] = phase
        dm.atomic_json(tmp_path / "report.json", report)
    run_smoke_cohorts(args, None, CohortProcessor(), selected,
                      {"max_new_tokens": 1024, "batch_sizes": [2], "splits": {"testmini": 6}}, {}, {},
                      "upstream", 0, {255}, tmp_path, report, save)
    assert report["status"] == "completed"
    for result in report["runs"].values():
        assert "diagnostic_observers" not in result
        assert all("diagnostic_audit" not in record for record in result["records"])
    for label, result in report["methods"]["recycling"]["runs"].items():
        plan = json.loads((tmp_path / result["plan"]["path"]).read_text())
        assert plan["identity"]["diagnostic_observers"] == ["recycling"]
        assert len(result["audit_attempts"]) == (3 if label == "batch" else 6)
        for reference in result["records"]:
            record = json.loads((tmp_path / reference["path"]).read_text())
            assert record["diagnostic_audit"] == reference["diagnostic_audit"]
            group = [sample for sample in selected if sample["id"] in reference["question_ids"]]
            artifact = dm.validate_audit_reference(reference["diagnostic_audit"], tmp_path, plan["identity"],
                                                   "recycling", label, reference["index"], group)
            assert artifact["diagnostic_only"] and not artifact["performance_measurements"]
            assert artifact["event_count"] > 0
            assert {event["generation"] for event in artifact["events"]} == set(range(max(len(s["turns"]) for s in group)))
            assert all(event["scope"] == f"recycling:{label}:cohort_{reference['index']:04d}"
                       for event in artifact["events"])


def test_failed_audit_flushes_partial_evidence_and_retry_preserves_attempts(monkeypatch, tmp_path):
    import diagnose_methods as dm
    from recycling_audit import RecyclingAudit
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    samples = smoke_fixture()[:2]
    groups, result = [[sample] for sample in samples], {}
    hashes = {sample["id"]: sample["image_sha256"] for sample in samples}
    identity = {"diagnostic_only": True, "method": "recycling", "diagnostic_observers": ["recycling"]}
    with pytest.raises(RuntimeError, match="interrupted fixture"):
        run_cohort_set(AuditedCohortEngine(fail_on_call=2), CohortProcessor(), groups, {"max_new_tokens": 1024},
                       "recycling", "serial", tmp_path, identity, result, lambda phase: None, hashes,
                       observer_factory=RecyclingAudit)
    assert [attempt["status"] for attempt in result["audit_attempts"]] == ["completed", "failed"]
    failed_path = tmp_path / result["audit_attempts"][-1]["path"]
    failed_bytes = failed_path.read_bytes()
    failed = json.loads(failed_bytes)
    assert failed["error"]["type"] == "RuntimeError" and failed["event_count"] > 0
    assert (tmp_path / failed["events_journal"]["path"]).read_text().count("\n") == failed["event_count"]
    engine = AuditedCohortEngine()
    run_cohort_set(engine, CohortProcessor(), groups, {"max_new_tokens": 1024}, "recycling", "serial",
                   tmp_path, identity, result, lambda phase: None, hashes, observer_factory=RecyclingAudit)
    assert engine.calls == 2 and result["status"] == "completed"
    assert failed_path.read_bytes() == failed_bytes
    assert result["audit_attempts"][-1]["attempt"] == 2
    assert result["records"][1]["diagnostic_audit"]["path"].endswith("audit-0002.json")
    audit_path = tmp_path / result["records"][0]["diagnostic_audit"]["path"]
    audit_path.write_text(audit_path.read_text() + " ")
    with pytest.raises(ValueError, match="hash/size"):
        run_cohort_set(AuditedCohortEngine(), CohortProcessor(), groups, {"max_new_tokens": 1024},
                       "recycling", "serial", tmp_path, identity, {}, lambda phase: None, hashes,
                       observer_factory=RecyclingAudit)


@pytest.mark.parametrize("method", ["recycling", "lookahead"])
def test_audit_flags_require_matching_smoke_method_before_gpu_loading(monkeypatch, method):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    args = parse_args(["campaign", "source", f"--audit-{method}", "--methods", method])
    with pytest.raises(ValueError, match=f"--audit-{method} requires"):
        run(args)
    args = parse_args(["campaign", "source", "--smoke-cohorts", f"--audit-{method}", "--methods", "greedy"])
    with pytest.raises(ValueError, match=f"--audit-{method} requires"):
        run(args)


def test_lookahead_observer_factory_binds_actual_engine():
    import diagnose_methods as dm
    adapter = SimpleNamespace(method="lookahead")
    engine = SimpleNamespace(adapter=adapter)
    sink = []
    observer = dm.audit_factory("lookahead", True, engine)(adapter, model=None, scope="fixture", sink=sink.append)
    assert observer.adapter is adapter and observer.engine is engine
    assert observer.scope == "fixture" and observer.sink == sink.append
    assert dm.audit_factory("lookahead", False, engine) is None
