"""Whole certificates built from independently replayable synthetic observer data.

Recycling uses the actual adapter/observer with deterministic synthetic logits.
Lookahead uses the pure helper's explicit tree/KV fixture. Neither is GPU evidence.
"""
import copy
import functools
import hashlib
import json
from pathlib import Path

import pytest
import torch

import numerical_evidence as ne
from test_numerical_evidence import IDS, TURNS, PAIRS, fixture_bundle, oracle_report, write
from test_lookahead_evidence import fixture_bundle as lookahead_fixture
from test_recycling_evidence import make_recycling_fixture


def source_hash(name):
    return hashlib.sha256((Path(ne.__file__).parent / name).read_bytes()).hexdigest()


def lookahead_rows(ids):
    if len(ids) == 2:
        return lookahead_fixture(tuple(ids))
    key = ids[0]
    first = TURNS[key] == 2
    audit, raw = lookahead_fixture((key, "unused") if first else ("unused", key), second_turn=first)
    raw["questions"] = [q for q in raw["questions"] if q["question_id"] == key]
    trace = []
    for call in raw["trace"]:
        if key not in call["request_ids"]:
            continue
        offset = call["request_ids"].index(key)
        call["request_ids"], call["active_sequence_count"] = [key], 1
        if call["phase"] == "prefill":
            call["prompt_lengths"] = [call["prompt_lengths"][offset]]
            call["input_shape"] = [1, call["prompt_lengths"][0]]
        else:
            row = copy.deepcopy(call["requests"][offset])
            row["batch_row"] = 0
            call["requests"] = [row]
            width, past = row["query_tokens"], row["past_tokens"]
            call.update(input_shape=[1, width], attention_shape=[1, 1, width, past + width], position_shape=[3, 1, width])
        trace.append(call)
    raw["trace"] = trace
    events = []
    for event in audit["events"]:
        if event.get("request_id", key) != key:
            continue
        if "request_ids" in event:
            if key not in event["request_ids"]:
                continue
            event["request_ids"] = [key]
        if "batch_row" in event:
            event["batch_row"] = 0
        if "past_width" in event:
            event["past_width"] = event["past_tokens"]
        if event["kind"] == "verification":
            width, past = event["query_tokens"], event["past_tokens"]
            event.update(target_input_shape=[1, width], target_attention_shape=[1, 1, width, past + width],
                         target_position_shape=[3, 1, width])
        events.append(event)
    audit.update(events=events, event_count=len(events), request_ids=[key], expected_turns_by_question={key: TURNS[key]},
                 completed_generations=TURNS[key],
                 verification_rounds=sum(e["kind"] == "verification" for e in events),
                 cache_checks=sum(e["kind"] == "cache_check" for e in events))
    return audit, raw


@functools.lru_cache(maxsize=None)
def _observations(method, ids, dtype):
    if method == "recycling":
        audit, raw = make_recycling_fixture(ids, [TURNS[key] for key in ids], max_new_tokens=1024,
                                             dtype=getattr(torch, dtype))
        audit["adapter_metadata"].update(method=method, matrix_top_k=8, draft_len=10)
    else:
        audit, raw = lookahead_rows(list(ids))
        audit.update(adapter_metadata={"method": method, "upstream_commit": ne.UPSTREAM,
                                       "decoding_length": 64, "branch_length": 12},
                     source_sha256=source_hash("lookahead_audit.py"))
        for event in audit["events"]:
            for field in ("expected_cache_layers", "observed_cache_layers"):
                for pair in event.get(field) or []:
                    for item in pair:
                        item["dtype"] = f"torch.{dtype}"
        for question in raw["questions"]:
            for turn in question["turns"]:
                turn["finish_reason"] = "eos"
        for call in raw["trace"]:
            if call["phase"] == "prefill":
                call["projection_check"] = {"checked": True, "passed": True}
            else:
                for row in call["requests"]:
                    if row["finish_reason"]:
                        row["finish_reason"] = "eos"
    raw["elapsed_s"] = 1.
    for question in raw["questions"]:
        question["image_sha256"] = ne._digest(question["question_id"])
    return audit, raw


def observed(method, ids, dtype):
    return copy.deepcopy(_observations(method, tuple(ids), dtype))


def greedy_from(raw, method):
    raw = copy.deepcopy(raw)
    for question in raw["questions"]:
        for turn in question["turns"]:
            if method == "recycling":
                if turn["cycle_escapes"]:
                    escape = turn["cycle_escapes"][0]
                    turn["token_ids"] = escape["generated_prefix_before_escape"] + [escape["original_token"], 63]
                elif turn["finish_reason"] == "upstream_recycling_repetition_guard":
                    turn["token_ids"] += [63]
                turn["new_tokens"], turn["finish_reason"] = len(turn["token_ids"]), "eos"
            for field in list(turn):
                if field not in {"request_id", "turn_index", "token_ids", "new_tokens", "finish_reason"}:
                    del turn[field]
    for call in raw["trace"]:
        if call["phase"] == "prefill":
            call["projection_check"] = {"checked": True, "passed": True}
        else:
            call["phase"] = "decode"
            for row in call["requests"]:
                row.update(proposed=0, accepted=0)
    return raw


def observed_bundle(root, method="lookahead", batch=2, producer_hash=None):
    identity, _, _ = fixture_bundle(root, method, batch)
    identity["source"][f"{method}_adapter.py"] = source_hash(f"{method}_adapter.py")
    identity["source"][f"{method}_audit.py"] = source_hash(f"{method}_audit.py")
    template = json.loads((root / "fp32/report.json").read_text())
    template["source_sha256"] = {**identity["source"],
        f"{method}_audit.py": producer_hash or identity["source"][f"{method}_audit.py"]}
    stops = [63, 99] if method == "recycling" else [13, 14, 20, 99]
    template["stop_ids"] = stops
    singles = [[key] for key in IDS]
    groups = template["smoke_workload"]["cohorts"]
    production_groups = groups if batch > 1 else singles
    prod = [observed(method, group, "bfloat16")[1] for group in production_groups]
    serial = [observed(method, group, "bfloat16")[1] for group in singles]
    controls = [greedy_from(record, method) for record in serial]
    for record in prod:
        record["identity_hash"] = ne._digest(identity)
    differences = ne._differences(serial, controls)
    unexplained, _ = ne._inherited_differences(method, serial, controls, differences)
    validation = {**ne._observed_structure(prod, method, batch), "serial_records": serial,
                  "greedy_serial_records": controls, "token_differences": ne._differences(prod, serial),
                  "same_path_method_vs_greedy_differences": differences,
                  "unexplained_method_vs_greedy_differences": unexplained, "passed": False}
    plan = write(root / "production/plan.json", {"identity": identity, "cohorts": production_groups})
    production_records = [write(root / "production" / f"cohort_{i:04d}.json", row) for i, row in enumerate(prod)]

    def make_report(dtype):
        report = copy.deepcopy(template)
        report.update(dtype=dtype, target_parameter_dtypes=[f"torch.{dtype}"], diagnostic_observers=[method])
        report["backend_flags"]["effective"] = {**identity["backend_flags"]}
        if dtype == "float32":
            report["backend_flags"]["effective"].update({"cuda_matmul.allow_tf32": False, "cudnn.allow_tf32": False})
        directory = root / ("fp32" if dtype == "float32" else "bf16-method")
        path = directory / "report.json"
        adapter = observed(method, PAIRS[0], dtype)[0]["adapter_metadata"]
        report["methods"][method]["adapter"] = adapter
        all_records = {}
        def run(actual_method, label, groups):
            planned = {"diagnostic_only": True, "diagnostic_mode": "smoke_cohorts", "method": actual_method,
                       "batch_size": max(map(len, groups)), "config": identity["config"], "dtype": dtype,
                       "target": report["target"], "drafter_checkpoint": None, "upstream_commit": ne.UPSTREAM,
                       "dataset_sha256": identity["dataset_sha256"], "processor_config": ne._processor(identity),
                       "expected_turns_by_question": TURNS, "environment": report["environment"],
                       "source_sha256": report["source_sha256"], "backend_flags": report["backend_flags"]["effective"]}
            if actual_method == method:
                planned["diagnostic_observers"] = [method]
            folder = directory / actual_method / label
            planned_path = write(folder / "plan.json", {"identity": planned, "cohorts": groups})
            refs, records = [], []
            for index, group in enumerate(groups):
                audit, raw = observed(method, group, dtype)
                if actual_method == "greedy":
                    raw = greedy_from(raw, method)
                else:
                    scope = f"{method}:{label}:cohort_{index:04d}"
                    audit["audit_source_sha256" if method == "recycling" else "source_sha256"] = template["source_sha256"][f"{method}_audit.py"]
                    audit.update(status="completed", method=method, run_label=label, cohort_index=index,
                                 request_ids=group, scope=scope, identity_hash=ne._digest(planned), max_new_tokens=1024,
                                 stop_ids=stops, expected_turns_by_question={key: TURNS[key] for key in group})
                    for event in audit["events"]:
                        event["scope"] = scope
                    journal = folder / "audits" / f"cohort_{index:04d}.events.jsonl"
                    journal.parent.mkdir(parents=True, exist_ok=True)
                    journal.write_text("".join(json.dumps(event) + "\n" for event in audit["events"]), encoding="utf-8")
                    audit["events_journal"] = {**ne._reference(journal, directory), "bytes": journal.stat().st_size}
                    audit_path = write(folder / "audits" / f"cohort_{index:04d}.json", audit)
                    raw["diagnostic_audit"] = {**ne._reference(audit_path, directory), "bytes": audit_path.stat().st_size}
                raw["identity_hash"] = ne._digest(planned)
                raw_path = write(folder / f"cohort_{index:04d}.json", raw)
                ref = {**ne._reference(raw_path, directory), "index": index, "question_ids": group,
                       "completed_questions": len(group), "completed_turns": sum(TURNS[key] for key in group)}
                if actual_method == method:
                    ref["diagnostic_audit"] = raw["diagnostic_audit"]
                refs.append(ref)
                records.append(raw)
            result = {"status": "completed", "expected_questions": 6, "expected_turns": 9,
                      "completed_questions": 6, "completed_turns": 9,
                      "plan": ne._reference(planned_path, directory), "records": refs}
            if actual_method == method:
                result["diagnostic_observers"] = [method]
            if batch > 2:
                result.update(requested_batch_size=planned["batch_size"], max_new_tokens=1024,
                              short_final_batch_policy=ne.SHORT_FINAL_BATCH_POLICY,
                              batching_proof=ne._requested_batch_proof(records, actual_method, planned["batch_size"]))
            all_records[(actual_method, label)] = records
            return result
        report["runs"] = {"greedy_batch": run("greedy", "batch", groups), "greedy_serial": run("greedy", "serial", singles)}
        item = report["methods"][method]
        item["runs"] = {"batch": run(method, "batch", groups), "serial": run(method, "serial", singles)}
        item["comparisons"] = {name: ne._differences(all_records[left], all_records[right]) for name, left, right in (
            ("batch_vs_own_serial", (method, "batch"), (method, "serial")),
            ("batch_vs_greedy_batch", (method, "batch"), ("greedy", "batch")),
            ("own_serial_vs_greedy_serial", (method, "serial"), ("greedy", "serial")))}
        report["greedy_batch_vs_serial"] = ne._differences(all_records[("greedy", "batch")], all_records[("greedy", "serial")])
        return write(path, report)

    fp32, bf16 = make_report("float32"), make_report("bfloat16")
    bf16_oracles = [write(root / f"oracle{index}.json", oracle_report(template, group)) for index, group in enumerate(PAIRS[:2])]
    fp32_oracles = [write(root / f"fp32-oracle{index}.json", oracle_report(template, group, "float32"))
                    for index, group in enumerate(PAIRS[:2])]
    certificate = ne.build_certificate(identity, validation, root, production_plan=plan,
        production_records=production_records, fp32_smoke=fp32, bf16_oracles=bf16_oracles,
        fp32_oracles=fp32_oracles, bf16_method_smoke=bf16)
    return identity, validation, certificate


@pytest.mark.parametrize("method,batch", [("lookahead", 1), ("lookahead", 2), ("recycling", 1), ("recycling", 2), ("recycling", 4)])
def test_whole_audited_certificate_replays_both_precisions_and_original_outputs(tmp_path, method, batch):
    identity, validation, certificate = observed_bundle(tmp_path, method, batch)
    result = ne.verify_numerical_evidence(identity, validation, certificate, tmp_path)
    assert result["passed"], result
    assert result["observer_evidence"]["production_outputs_history_and_decisions_matched"]
    if method == "recycling":
        assert result["inherited_event_evidence"]["fp32"]["batch_vs_greedy_batch"]


@pytest.mark.parametrize("method", ["lookahead", "recycling"])
@pytest.mark.parametrize("checkout_eol", [b"\n", b"\r\n"], ids=["lf-checkout", "crlf-checkout"])
def test_whole_observer_certificate_accepts_only_checkout_eol_variants(tmp_path, monkeypatch, method, checkout_eol):
    producer = Path(ne.__file__).with_name(f"{method}_audit.py").resolve()
    original_read = Path.read_bytes
    lf = original_read(producer).replace(b"\r\n", b"\n")
    checkout = lf.replace(b"\n", checkout_eol)
    captured = lf.replace(b"\n", b"\r\n" if checkout_eol == b"\n" else b"\n")
    assert checkout != captured
    monkeypatch.setattr(Path, "read_bytes", lambda path: checkout if path.resolve() == producer else original_read(path))
    helpers_before = ne._observer_verifier_source(method)
    identity, original, certificate = observed_bundle(tmp_path, method,
        producer_hash=hashlib.sha256(captured).hexdigest())
    result = ne.verify_numerical_evidence(identity, original, certificate, tmp_path)
    assert result["passed"], result
    assert certificate["observer_verifier_sha256"] == helpers_before == ne._observer_verifier_source(method)


@pytest.mark.parametrize("method", ["lookahead", "recycling"])
def test_whole_observer_certificate_rejects_changed_producer_content_after_rebinding(tmp_path, method):
    producer = Path(ne.__file__).with_name(f"{method}_audit.py")
    changed = producer.read_bytes().replace(b"\r\n", b"\n") + b"# changed producer content\n"
    # Every report/plan/cohort/sidecar hash is coherently bound to this digest.
    # Rejection must come from reviewed source content, not a stale file hash.
    with pytest.raises(ValueError, match="Observer producer differs from the reviewed source"):
        observed_bundle(tmp_path, method, producer_hash=hashlib.sha256(changed).hexdigest())


@pytest.mark.parametrize("producer_hash", [
    "d51b3919ab784f88b491c7147b6bcad704abcc2020519d9f00a6b4b337c96604",
    "d8fb5167ed1fefa3e9e9e7c1ff7db7a9c022c742d0dff8016dfdf3c7b9406216",
    "69faa624a5419ce261b3004e6d64d0a03a77295643204d9563e35d6cfedfc412",
    "0cbb77903af6fe18babe38919e9254e9d793ada11f5cc843b44c896e78e8bf67",
], ids=["r15-lf", "r15-crlf", "bounded-lf", "bounded-crlf"])
def test_reviewed_recycling_observer_revisions_replay_complete_bundles(tmp_path, producer_hash):
    # Synthetic captured data has the shared observer schema. Both precisions,
    # original production outputs, and independently replayed events still pass
    # every normal gate; recognizing a producer never replaces those checks.
    helpers_before = ne._observer_verifier_source("recycling")
    identity, original, certificate = observed_bundle(tmp_path, "recycling", producer_hash=producer_hash)
    result = ne.verify_numerical_evidence(identity, original, certificate, tmp_path)
    assert result["passed"], result
    assert result["observer_evidence"]["production_outputs_history_and_decisions_matched"]
    assert certificate["observer_verifier_sha256"] == helpers_before


def test_recycling_observer_cannot_authorize_unreviewed_checkout_content(tmp_path, monkeypatch):
    producer = Path(ne.__file__).with_name("recycling_audit.py").resolve()
    original_read = Path.read_bytes
    changed = original_read(producer).replace(b"\r\n", b"\n") + b"# unreviewed third observer revision\n"
    monkeypatch.setattr(Path, "read_bytes", lambda path: changed if path.resolve() == producer else original_read(path))
    # Even replacing the local source and coherently rebinding every captured
    # report/plan/cohort/sidecar cannot extend the explicit reviewed hash set.
    with pytest.raises(ValueError, match="Observer producer differs from the reviewed source"):
        observed_bundle(tmp_path, "recycling", producer_hash=hashlib.sha256(changed).hexdigest())


def mutate_audit(root, certificate, method, mutate, role="fp32_smoke", sync_journal=True):
    report_path = root / certificate[role]["path"]
    report = json.loads(report_path.read_text())
    reference = report["methods"][method]["runs"]["batch"]["records"][0]
    record_path = report_path.parent / reference["path"]
    record = json.loads(record_path.read_text())
    audit_path = report_path.parent / reference["diagnostic_audit"]["path"]
    audit = json.loads(audit_path.read_text())
    mutate(audit)
    if sync_journal:
        journal = report_path.parent / audit["events_journal"]["path"]
        journal.write_text("".join(json.dumps(event) + "\n" for event in audit["events"]), encoding="utf-8")
        audit["events_journal"] = {**ne._reference(journal, report_path.parent), "bytes": journal.stat().st_size}
    write(audit_path, audit)
    bound = {**ne._reference(audit_path, report_path.parent), "bytes": audit_path.stat().st_size}
    record["diagnostic_audit"] = bound
    write(record_path, record)
    reference.update(ne._reference(record_path, report_path.parent), diagnostic_audit=bound)
    write(report_path, report)
    certificate[role] = ne._reference(report_path, root)


@pytest.mark.parametrize("method", ["lookahead", "recycling"])
@pytest.mark.parametrize("change,reason", [
    ("scope", "scope/identity/status"), ("journal", "journal differs"),
    ("producer", "producer source"), ("dtype", "tensor precision"),
    ("missing_bf16", "full BF16"), ("helper_source", "helper source"),
    ("production_output", "observed production outputs"), ("bf16_replay", "observer replay failed"),
])
def test_observer_approval_fails_closed_when_content_is_rehashed(tmp_path, method, change, reason):
    identity, original, certificate = observed_bundle(tmp_path, method)
    if change == "missing_bf16":
        certificate.pop("bf16_method_smoke")
    elif change == "helper_source":
        certificate["observer_verifier_sha256"][f"{method}_evidence.py"] = "a" * 64
    elif change == "production_output":
        reference = certificate["production_records"][0]
        path = tmp_path / reference["path"]
        record = json.loads(path.read_text())
        record["questions"][0]["turns"][0]["text"] = "altered output without changing token IDs"
        write(path, record)
        reference.update(ne._reference(path, tmp_path))
    else:
        def mutate(audit):
            if change == "scope":
                audit["request_ids"].reverse()
            elif change == "journal":
                audit["events"][0]["scope"] = "other-cohort"
            elif change == "producer":
                audit["audit_source_sha256" if method == "recycling" else "source_sha256"] = "f" * 64
            elif change == "dtype":
                for event in audit["events"]:
                    if "logits_dtype" in event:
                        event["logits_dtype"] = "torch.bfloat16"
                    for field in ("expected_cache_layers", "observed_cache_layers"):
                        for pair in event.get(field) or []:
                            for item in pair:
                                item["dtype"] = "torch.bfloat16"
            elif method == "recycling":
                next(event for event in audit["events"] if event["operation"] == "commit")["emitted_token_ids"].append(7)
            else:
                event = next(event for event in audit["events"] if event["kind"] == "verification")
                event["tree_mask"][1][0] = 0
        mutate_audit(tmp_path, certificate, method, mutate,
                     role="bf16_method_smoke" if change == "bf16_replay" else "fp32_smoke",
                     sync_journal=change != "journal")
    result = ne.verify_numerical_evidence(identity, original, certificate, tmp_path)
    assert not result["passed"] and reason in str(result), result


def test_create_cli_emits_only_a_verified_observed_certificate(tmp_path):
    from create_numerical_certificate import create, parse_args
    identity, original, certificate = observed_bundle(tmp_path, "lookahead")
    write(tmp_path / "production/original_validation.json", original)
    output = tmp_path / "certificate.json"
    args = parse_args(["--production-directory", str(tmp_path / "production"),
        "--evidence-root", str(tmp_path), "--fp32-smoke", str(tmp_path / certificate["fp32_smoke"]["path"]),
        "--bf16-oracles", *[str(tmp_path / ref["path"]) for ref in certificate["bf16_oracles"]],
        "--fp32-oracles", *[str(tmp_path / ref["path"]) for ref in certificate["fp32_oracles"]],
        "--bf16-method-smoke", str(tmp_path / certificate["bf16_method_smoke"]["path"]),
        "--output", str(output)])
    assert create(args) == output
    assert json.loads(output.read_text()) == certificate
    args.output = tmp_path / "must-not-exist.json"
    args.bf16_method_smoke = None
    with pytest.raises(ValueError, match="full BF16"):
        create(args)
    assert not args.output.exists()


def test_optional_cli_argument_preserves_first_three_certificate_schema(tmp_path):
    from create_numerical_certificate import create
    from types import SimpleNamespace
    identity, original, certificate = fixture_bundle(tmp_path, "vispec")
    write(tmp_path / "production/original_validation.json", original)
    args = SimpleNamespace(production_directory=tmp_path / "production", evidence_root=tmp_path,
        fp32_smoke=tmp_path / certificate["fp32_smoke"]["path"],
        bf16_oracles=[tmp_path / ref["path"] for ref in certificate["bf16_oracles"]],
        fp32_oracles=[tmp_path / ref["path"] for ref in certificate["fp32_oracles"]], output=tmp_path / "certificate.json")
    path = create(args)
    assert json.loads(path.read_text()) == certificate
    assert "bf16_method_smoke" not in certificate and "observer_verifier_sha256" not in certificate

