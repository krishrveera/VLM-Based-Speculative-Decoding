"""Fresh method-group offload calibrations; independent from frozen r2 proofs.

Every group repeats the short exact target test and its own full B2 method
paths. Reusing a target calibration from another producer/group is forbidden.
No diagnostic timing is eligible for the performance table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numerical_evidence as ne
import offload_evidence as base


POLICY = "decoder_offload_method_group_calibration_v1"
GROUPS = {"first3": ("vispec", "eagle"), "eagle23": ("eagle2", "eagle3"),
          "heads": ("medusa", "msd"), "lookup": ("pld", "sam"), "recycling": ("recycling",)}
ANCHORS = {
    **base.RESIDENT_ANCHORS,
    **{name: {"job_id": "14200375", "sha256": "e640df79687ab379f2b337516e7d70de2bee10e92a93d2959d56a1cdfeea5216"}
       for name in ("eagle2", "eagle3")},
    **{name: {"job_id": "14200376", "sha256": "70123076c3a8a32824ff4594bc4c9c522ac8f8517ad78787692faa1cd776f377"}
       for name in ("medusa", "msd")},
    **{name: {"job_id": "14200377", "sha256": "6ef3751fe72f06071a2e23c178f79779e3848d0e5576fd149eb56f5e342c3a6e"}
       for name in ("pld", "sam")},
    "recycling": {"job_id": "14201020", "sha256": "dc15478df5a749d0a9c374e20199b31895c3825f5fc111cba7fca0e25c684ff9"},
}
# Initial reviewed group producer, paired LF/CRLF representations. The old r2
# producer cannot produce these group-bound plans and is deliberately absent.
PRODUCERS = (
    {"diagnose_offload.py": "2bead555d0e9853b5ea8ce9c78e4524a81a9626e7c82970f32741b2b8e3fb3ab",
     "offload_runtime.py": "360826fe076347fa5091871a0907c195baf30649effec2c1cc4f67841e76e037"},
    {"diagnose_offload.py": "71a760b80c8a056b9ed86125ae422220b7f1fbd5a182ba6928581eb8ec0c0a52",
     "offload_runtime.py": "3171fc48c0e0792350928f6bffde961cfbe93d54ec9a0cedcae942559f9df018"},
)


def verifier_sources(group):
    result = base.verifier_sources()
    paths = [Path(__file__)]
    if group == "recycling":
        paths.append(Path(__file__).with_name("recycling_evidence.py"))
    result.update({path.name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for path in paths})
    return result


def _group_scope(report, group):
    base.require(group in GROUPS and report.get("calibration_group") == group,
                 "Missing or unsupported explicit calibration group")
    base.require(report.get("reference_sources") in PRODUCERS, "Method group requires its own reviewed producer tuple")
    observed = ["recycling"] if group == "recycling" else []
    base.require(report.get("diagnostic_observers") == observed, "Method group observer declaration differs")


def _semantic_events(value):
    if isinstance(value, list):
        return [_semantic_events(item) for item in value]
    if isinstance(value, dict):
        return {key: _semantic_events(item) for key, item in value.items()
                if key not in {"state_identity", "adjacency_storage_identity"}}
    return value


def _compare_observers(actual_run, actual_path, resident_run, resident_path, root):
    # Both observers have already passed _fp32 -> _diagnostic_run ->
    # _audit_cohort's full independent journal/state/score/ancestry replay.
    # Compare every captured semantic value including raw score hashes, top-k
    # adjacency updates, escape scores, suppression order and committed history.
    # Only opaque per-process object/storage identity labels differ legitimately.
    base.require(len(actual_run["records"]) == len(resident_run["records"]), "Observer cohort sets differ")
    for left, right in zip(actual_run["records"], resident_run["records"]):
        actual, _ = ne._load(left["diagnostic_audit"], root, actual_path.parent)
        resident, _ = ne._load(right["diagnostic_audit"], root, resident_path.parent)
        base.require(_semantic_events(actual["events"]) == _semantic_events(resident["events"]),
                     "Resident/offloaded observer semantic events differ")


def replay_calibration(proof, root):
    group = proof.get("calibration_group")
    base.require(proof.get("kind") == POLICY and group in GROUPS,
                 "A fresh explicit method-group calibration is required; r2 proof cannot transfer")
    report, path = ne._load(proof["calibration_report"], root)
    _group_scope(report, group)
    short, _ = ne._load(report["short_calibration"], root, path.parent)
    for key in ("calibration_group", "diagnostic_observers"):
        base.require(short.get(key) == report[key], f"Short method-group provenance differs: {key}")
    result = base._replay(proof, root, methods=GROUPS[group], anchors=ANCHORS, kind=POLICY, group=group,
                          accepted_verifiers=(verifier_sources(group),), audited_comparison=_compare_observers)
    return {**result, "calibration_group": group, "classification": "calibrated_method_group_reference_only"}


def verify_offload_calibration(proof_path, evidence_root):
    try:
        root, path = Path(evidence_root).resolve(), Path(proof_path).resolve()
        base.require(path.is_relative_to(root) and path.is_file(), "Group calibration proof missing or unconfined")
        return {"passed": True, "reasons": [], "details": replay_calibration(ne._json(path), root)}
    except (ValueError, KeyError, TypeError, OSError, IndexError, AttributeError, ImportError) as error:
        return {"passed": False, "reasons": [str(error)], "details": {"performance_eligible": False}}


def verify_offload_reference(report, report_path, root, identity, turns, cohorts, calibration_reference):
    try:
        group = report.get("calibration_group")
        _group_scope(report, group)
        return base._verify_reference(report, report_path, root, identity, turns, cohorts, calibration_reference,
                                       methods=GROUPS[group], batches=(16, 32), replay=replay_calibration, group=group)
    except (ValueError, KeyError, TypeError, OSError, IndexError, AttributeError, ImportError) as error:
        return {"passed": False, "reasons": [str(error)], "details": {
            "performance_eligible": False, "production_gates_still_required": True}}


def build_offload_calibration(offload_report, resident_reports, evidence_root, output):
    root, output, report_path = Path(evidence_root).resolve(), Path(output).resolve(), Path(offload_report).resolve()
    base.require(output.is_relative_to(root), "Output must remain inside evidence root")
    report = ne._json(report_path)
    group = report.get("calibration_group")
    _group_scope(report, group)
    paths = resident_reports
    if not isinstance(paths, dict):
        paths = {method: path for path in paths for method in GROUPS[group]
                 if method in ne._json(Path(path)).get("methods_requested", [])}
    base.require(set(paths) == set(GROUPS[group]), "Every group resident anchor is required")
    proof = {"schema_version": 1, "kind": POLICY, "calibration_group": group,
             "verifier_sources": verifier_sources(group), "calibration_report": ne._reference(report_path, root),
             "resident_reports": {method: ne._reference(paths[method], root) for method in GROUPS[group]}}
    proof["details"] = replay_calibration(proof, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, output)
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--offload-report", type=Path)
    parser.add_argument("--resident-reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if bool(args.offload_report) != bool(args.resident_reports):
        parser.error("Building requires an offload report and resident anchor reports")
    if args.offload_report:
        build_offload_calibration(args.offload_report, args.resident_reports, args.evidence_root, args.proof)
    result = verify_offload_calibration(args.proof, args.evidence_root)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
