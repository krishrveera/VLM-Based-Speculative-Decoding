"""Synthetic whole-workload bundles with real Recycling adapter/observer replay.

These are test data, never GPU evidence. No verifier result is mocked: the
returned ordinary certificate has passed the complete numerical/observer gate.
"""
import copy
import functools
import hashlib
import json
from pathlib import Path

import torch

import numerical_evidence as ne
import offload_evidence as base
from test_numerical_evidence import fixture_bundle, oracle_report, write
from test_observer_numerical import greedy_from
from test_recycling_evidence import make_recycling_fixture


def source_hash(name):
    return hashlib.sha256(Path(ne.__file__).with_name(name).read_bytes()).hexdigest()


@functools.lru_cache(maxsize=128)
def _observed(ids, turn_counts, early, prefixes, dtype):
    audit, raw = make_recycling_fixture(ids, turn_counts, max_new_tokens=1024,
        dtype=getattr(torch, dtype), early_by_request=dict(zip(ids, early)),
        prompt_prefix_by_request=dict(zip(ids, prefixes)))
    audit["adapter_metadata"].update(method="recycling", matrix_top_k=8, draft_len=10)
    raw["elapsed_s"] = 1.
    for question in raw["questions"]:
        question["image_sha256"] = ne._digest(question["question_id"])
    return audit, raw


def recycling_resident_fixture(root, batch=2):
    root = Path(root).resolve()
    if batch not in {2, 16, 32}:
        raise ValueError("Fixture covers B2 calibration and B16/B32 references")
    identity, _, _ = fixture_bundle(root, "recycling", batch)
    ids = list(base.IDS) + [f"mmspec_extra_{i}" for i in range(max(6, batch) - 6)]
    turns = {key: base.TURNS.get(key, 1) for key in ids}
    early = {key: index % 2 == 0 for index, key in enumerate(ids)}
    # Unique full prompt rows let the real observer prove exact seed ownership
    # at B32; the original two-request helper's modulo14 prefix can collide.
    prefixes = {key: (40 + index // 14, 40 + index % 14) for index, key in enumerate(ids)}
    groups = [ids[index:index + batch] for index in range(0, len(ids), batch)]
    singles = [[key] for key in ids]
    for name in ("recycling_adapter.py", "recycling_audit.py"):
        identity["source"][name] = source_hash(name)
    template = ne._json(root / "fp32/report.json")
    template.update(source_sha256=identity["source"], stop_ids=[63, 99], question_ids=ids,
        methods_requested=["recycling"], requested_batch_size=batch, diagnostic_token_cap=1024,
        short_final_batch_policy=ne.SHORT_FINAL_BATCH_POLICY,
        smoke_workload={"batch_size": batch, "requested_batch_size": batch, "max_new_tokens": 1024,
            "split": "testmini", "short_final_batch_policy": ne.SHORT_FINAL_BATCH_POLICY,
            "cohorts": groups, "expected_questions": len(ids), "expected_turns": sum(turns.values()),
            "expected_turns_by_question": turns})

    def observed(group, dtype):
        return copy.deepcopy(_observed(tuple(group), tuple(turns[key] for key in group),
                                       tuple(early[key] for key in group), tuple(prefixes[key] for key in group), dtype))

    production = [observed(group, "bfloat16")[1] for group in groups]
    serial = [observed(group, "bfloat16")[1] for group in singles]
    controls = [greedy_from(record, "recycling") for record in serial]
    for record in production:
        record["identity_hash"] = ne._digest(identity)
    differences = ne._differences(serial, controls)
    unexplained, _ = ne._inherited_differences("recycling", serial, controls, differences)
    validation = {**ne._observed_structure(production, "recycling", batch), "serial_records": serial,
        "greedy_serial_records": controls, "token_differences": ne._differences(production, serial),
        "same_path_method_vs_greedy_differences": differences,
        "unexplained_method_vs_greedy_differences": unexplained, "passed": False}
    plan = write(root / "production/plan.json", {"identity": identity, "cohorts": groups})
    production_paths = [write(root / "production" / f"cohort_{i:04d}.json", row)
                        for i, row in enumerate(production)]
    write(root / "production/original_validation.json", validation)

    def make_report(dtype):
        report = copy.deepcopy(template)
        report.update(dtype=dtype, target_parameter_dtypes=[f"torch.{dtype}"], diagnostic_observers=["recycling"])
        report["backend_flags"]["effective"] = dict(identity["backend_flags"])
        if dtype == "float32":
            report["backend_flags"]["effective"].update({"cuda_matmul.allow_tf32": False, "cudnn.allow_tf32": False})
        directory = root / ("fp32" if dtype == "float32" else "bf16-method")
        report["methods"]["recycling"]["adapter"] = observed(groups[0], dtype)[0]["adapter_metadata"]
        all_records = {}

        def run(method, label, planned_groups):
            planned = {"diagnostic_only": True, "diagnostic_mode": "smoke_cohorts", "method": method,
                "batch_size": max(map(len, planned_groups)), "config": identity["config"], "dtype": dtype,
                "target": report["target"], "drafter_checkpoint": None, "upstream_commit": ne.UPSTREAM,
                "dataset_sha256": identity["dataset_sha256"], "processor_config": ne._processor(identity),
                "expected_turns_by_question": turns, "environment": report["environment"],
                "source_sha256": report["source_sha256"], "backend_flags": report["backend_flags"]["effective"]}
            if method == "recycling":
                planned["diagnostic_observers"] = [method]
            folder = directory / method / label
            planned_path = write(folder / "plan.json", {"identity": planned, "cohorts": planned_groups})
            refs, records = [], []
            for index, group in enumerate(planned_groups):
                audit, raw = observed(group, dtype)
                if method == "greedy":
                    raw = greedy_from(raw, "recycling")
                else:
                    scope = f"recycling:{label}:cohort_{index:04d}"
                    audit.update(status="completed", method=method, run_label=label, cohort_index=index,
                        request_ids=group, scope=scope, identity_hash=ne._digest(planned), max_new_tokens=1024,
                        stop_ids=report["stop_ids"], expected_turns_by_question={key: turns[key] for key in group})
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
                       "completed_questions": len(group), "completed_turns": sum(turns[key] for key in group)}
                if method == "recycling":
                    ref["diagnostic_audit"] = raw["diagnostic_audit"]
                refs.append(ref)
                records.append(raw)
            result = {"status": "completed", "expected_questions": len(ids), "expected_turns": sum(turns.values()),
                "completed_questions": len(ids), "completed_turns": sum(turns.values()),
                "plan": ne._reference(planned_path, directory), "records": refs,
                "requested_batch_size": planned["batch_size"], "max_new_tokens": 1024,
                "short_final_batch_policy": ne.SHORT_FINAL_BATCH_POLICY,
                "batching_proof": ne._requested_batch_proof(records, method, planned["batch_size"])}
            if method == "recycling":
                result["diagnostic_observers"] = [method]
            all_records[(method, label)] = records
            return result

        report["runs"] = {"greedy_batch": run("greedy", "batch", groups), "greedy_serial": run("greedy", "serial", singles)}
        item = report["methods"]["recycling"]
        item["runs"] = {"batch": run("recycling", "batch", groups), "serial": run("recycling", "serial", singles)}
        item["comparisons"] = {name: ne._differences(all_records[left], all_records[right]) for name, left, right in (
            ("batch_vs_own_serial", ("recycling", "batch"), ("recycling", "serial")),
            ("batch_vs_greedy_batch", ("recycling", "batch"), ("greedy", "batch")),
            ("own_serial_vs_greedy_serial", ("recycling", "serial"), ("greedy", "serial")))}
        report["greedy_batch_vs_serial"] = ne._differences(all_records[("greedy", "batch")], all_records[("greedy", "serial")])
        return write(directory / "report.json", report)

    fp32, bf16 = make_report("float32"), make_report("bfloat16")
    oracle_pairs = [base.IDS[:2], base.IDS[-2:]]
    bf16_oracles = [write(root / f"oracle{i}.json", oracle_report(template, pair)) for i, pair in enumerate(oracle_pairs)]
    fp32_oracles = [write(root / f"fp32-oracle{i}.json", oracle_report(template, pair, "float32"))
                   for i, pair in enumerate(oracle_pairs)]
    certificate = ne.build_certificate(identity, validation, root, production_plan=plan,
        production_records=production_paths, fp32_smoke=fp32, bf16_oracles=bf16_oracles,
        fp32_oracles=fp32_oracles, bf16_method_smoke=bf16)
    return {"report_path": fp32, "bf16_report_path": bf16, "identity": identity,
            "validation": validation, "certificate": certificate, "production_plan": plan,
            "production_records": production_paths, "bf16_oracles": bf16_oracles, "fp32_oracles": fp32_oracles}
