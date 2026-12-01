"""Recount full-test performance and report every requested hardware-specific cell."""
import argparse
import copy
import csv
import hashlib
import importlib
import json
from pathlib import Path

from artifacts import RunStore, atomic_json, digest, summarize
from run_cell import validate_saved_smoke


METHODS = ["greedy", "vispec", "eagle", "eagle2", "eagle3", "medusa", "msd",
           "lookahead", "recycling", "pld", "sam"]
BATCHES = [1, 2, 4, 8, 16, 32, 64]
LABELS = {"eagle": "EAGLE-1", "eagle2": "EAGLE-2", "eagle3": "EAGLE-3",
          "vispec": "ViSpec", "medusa": "Medusa", "msd": "MSD", "sam": "SAM",
          "pld": "PLD", "lookahead": "Lookahead", "recycling": "Recycling", "greedy": "Greedy"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sum_available(values):
    values = list(values)
    return sum(values) if values and all(value is not None for value in values) else None


def performance_identity(identity):
    """Match measured execution while retaining each run's own validation gate.

    numerical_evidence.py runs before model loading/measurement. Its revision
    remains in the saved identity and is revalidated independently for every
    cell; changing that verifier alone must not require a second greedy timing.
    Every decoding/preprocessing module, backend flag and hardware field stays
    in this comparison. Unknown identity fields also remain significant.
    """
    comparable = {key: value for key, value in identity.items()
                  if key not in {"method", "drafter_checkpoint"}}
    if isinstance(comparable.get("source"), dict):
        comparable["source"] = {key: value for key, value in comparable["source"].items()
                                if key != "numerical_evidence.py"}
    return comparable


def performance_family_identity(identity):
    """Execution shared across batch sizes and validation/full dataset splits."""
    return {key: value for key, value in performance_identity(identity).items()
            if key not in {"batch_size", "stage", "dataset_sha256"}}


def performance_family_id(execution_identity, full_dataset_sha256):
    return digest({"execution": execution_identity, "full_dataset_sha256": full_dataset_sha256})[:16]


def campaign_scope(root):
    """Read reporting scope separately from immutable inference configurations."""
    path = Path(root) / "analysis/campaign_scope.json"
    if not path.exists():
        return {"schema_version": 1, "requested_batch_sizes": BATCHES[1:], "anchor_batch_sizes": [1],
                "retired_batch_sizes": [], "reason": "Original requested workload", "source": None}
    scope = _read(path)
    requested, anchors, retired = (scope.get(key) for key in
                                    ("requested_batch_sizes", "anchor_batch_sizes", "retired_batch_sizes"))
    if (scope.get("schema_version") != 1 or not isinstance(requested, list) or not requested
            or requested != sorted(set(requested)) or not set(requested) <= set(BATCHES[1:])
            or anchors != [1] or not isinstance(retired, list) or retired != sorted(set(retired))
            or set(requested) & set(retired) or set(requested) | set(retired) != set(BATCHES[1:])
            or not isinstance(scope.get("reason"), str) or not scope["reason"].strip()
            or not scope.get("effective_at_utc")):
        raise ValueError("Invalid campaign reporting-scope manifest")
    return {**scope, "source": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _apply_campaign_scope(rows, scope):
    active = set(scope["requested_batch_sizes"] + scope["anchor_batch_sizes"])
    for row in rows:
        row["requested_in_campaign"] = row["batch_size"] in active
        row["scope_manifest_sha256"] = scope.get("sha256")
        if not row["requested_in_campaign"]:
            if row["status"] != "out_of_scope":
                row["status_before_scope_change"] = row["status"]
                row["reason_before_scope_change"] = row["reason"]
            row.update(status="out_of_scope", reason="Retained historical/capacity evidence outside current sweep: "
                       + scope["reason"])
            for field in PERFORMANCE_METRICS:
                row[field] = None
    return rows


VALIDATION_FIELDS = ("validation_status", "validation_scope", "bitwise_equivalent", "numerical_evidence_passed",
                     "token_difference_count", "same_path_method_vs_greedy_difference_count",
                     "unexplained_method_vs_greedy_difference_count", "certificate_sha256")


def _validation_fields(validation=None, verified=False):
    """Separate revalidated smoke conclusions from preserved raw discrepancies."""
    value = validation or {}
    result = {"validation_status": (value.get("status", "exact") if verified else
                                    "failed" if value.get("passed") is False else "unverified" if validation else None),
              "validation_scope": "smoke" if validation is not None else None,
              "bitwise_equivalent": value.get("bitwise_equivalent") if verified else None,
              "numerical_evidence_passed": value.get("numerical_evidence_passed", False) if verified else
                                           False if validation is not None else None,
              "certificate_sha256": ((value.get("numerical_evidence_binding") or {}).get("certificate_sha256")
                                     if verified else None)}
    for source, target in (("token_differences", "token_difference_count"),
                           ("same_path_method_vs_greedy_differences", "same_path_method_vs_greedy_difference_count"),
                           ("unexplained_method_vs_greedy_differences", "unexplained_method_vs_greedy_difference_count")):
        differences = value.get(source, [])
        result[target] = len(differences) if validation is not None and isinstance(differences, list) else None
    return result


def _complete(directory):
    plan = _read(directory / "plan.json")
    identity = plan["identity"]
    status = _read(directory / "status.json")
    if status.get("status") != "completed":
        raise ValueError("Cell has no terminal completed status")
    store = RunStore(directory, identity, plan["cohorts"])
    records = store.completed()
    if len(records) != len(plan["cohorts"]):
        raise ValueError(f"Missing completed cohorts: {directory}")
    records = [records[index] for index in range(len(records))]
    summary = summarize(records)
    stage = identity.get("stage", directory.parent.name)
    if stage not in {"smoke", "testmini", "full"}:
        raise ValueError("Unknown workload stage")
    if stage != directory.parent.name:
        raise ValueError("A non-full or mislabelled workload is stored under the wrong stage")
    if identity["method"] != directory.name or f"batch_{identity['batch_size']}" != directory.parents[2].name:
        raise ValueError("Saved method/batch identity differs from its result directory")
    split = "test" if stage == "full" or (stage == "smoke" and identity["batch_size"] > 60) else "testmini"
    expected = identity.get("config", {}).get("splits", {}).get(split)
    if expected is not None:
        if stage == "smoke":
            expected = min(expected, max(6, identity["batch_size"]))
        if summary["completed_questions"] != expected:
            raise ValueError(f"Completed question count {summary['completed_questions']} != expected {expected} for {stage}")
    for key in ("completed_questions", "completed_turns", "generated_tokens"):
        if key in status and status[key] != summary[key]:
            raise ValueError(f"Terminal {key} disagrees with raw cohorts")
    turns = {}
    for record in records:
        for question in record["questions"]:
            indices = [turn["turn_index"] for turn in question["turns"]]
            if indices != list(range(question["expected_turns"])):
                raise ValueError("Missing, duplicate, or unordered question turn indices")
            for turn in question["turns"]:
                key = (question["question_id"], turn["turn_index"])
                if key in turns:
                    raise ValueError("Duplicate completed turn")
                for field in ("accepted_draft_tokens", "verification_rounds"):
                    value = turn.get(field)
                    if value is not None and (type(value) is not int or value < 0):
                        raise ValueError(f"Invalid speculative token accounting: {field}")
                proposed = turn.get("proposed_lengths")
                if proposed is not None:
                    if not isinstance(proposed, list) or any(type(n) is not int or n < 0 for n in proposed):
                        raise ValueError("Invalid proposed token lengths")
                    if turn.get("verification_rounds") is not None and len(proposed) != turn["verification_rounds"]:
                        raise ValueError("Proposal lengths do not match verification rounds")
                    if turn.get("accepted_draft_tokens") is not None and turn["accepted_draft_tokens"] > sum(proposed):
                        raise ValueError("Accepted tokens exceed proposed tokens")
                turns[key] = turn
    summary.update(
        total_proposed_tokens=_sum_available(
            sum(t["proposed_lengths"]) if t.get("proposed_lengths") is not None else None for t in turns.values()),
        total_accepted_draft_tokens=_sum_available(t.get("accepted_draft_tokens") for t in turns.values()),
        total_committed_tokens=sum(t["new_tokens"] for t in turns.values()),
        total_verification_rounds=_sum_available(t.get("verification_rounds") for t in turns.values()),
        target_decode_verification_forward_count=sum(summary["active_requests_per_decode_forward"].values()),
        draft_time_s=_sum_available(r.get("draft_time_s") for r in records),
        verification_time_s=_sum_available(r.get("verification_time_s") for r in records))
    for field in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"):
        if not all(record.get(field) is not None for record in records):
            summary[field] = None
    return plan, summary, turns


def lookahead_full_evidence(directory):
    """Require a separate, content-bound replay of this full Lookahead cell."""
    directory = Path(directory)
    evidence_root = directory.parents[4]
    proof = (evidence_root / "results" / "analysis" / "lookahead_ancestry"
             / directory.parents[1].name / directory.parents[2].name / "full.json")
    result = {"passed": False, "status": "blocked", "proof": str(proof),
              "reason": "Awaiting bound independent full Lookahead ancestry replay"}
    if not proof.is_file():
        return result
    try:
        from lookahead_full_replay import validate_proof
        checked = validate_proof(directory, proof, evidence_root)
        result.update(proof_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),
                      replay=checked)
        if checked.get("passed") is True and checked.get("status") == "completed":
            result.update(passed=True, status="completed",
                          reason="Independent full Lookahead ancestry replay and content bindings verified")
        elif checked.get("passed") is False and checked.get("status") == "correctness_failure":
            result.update(status="correctness_failure",
                          reason="Independent full Lookahead ancestry replay found a bound correctness failure: "
                          + "; ".join(checked.get("reasons", [])))
        else:
            result["reason"] += ": " + "; ".join(checked.get("reasons", []) or ["Replay is incomplete or invalid"])
    except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
        result["reason"] += f": Invalid or unavailable replay proof: {error}"
    return result


def lookahead_execution_block(root):
    """Validate an explicit hold on unrun cells of one defective implementation.

    This is a scheduling decision backed by three independently replayed failures,
    not an observation that any unrun workload itself failed.
    """
    root = Path(root)
    path = root / "analysis/lookahead_ancestry/block-unrun.json"
    if not path.is_file():
        return None
    result = {"valid": False, "path": str(path)}
    try:
        from lookahead_full_replay import validate_proof
        block = _read(path)
        if (block.get("schema_version") != 1 or block.get("kind") != "lookahead_execution_block"
                or block.get("method") != "lookahead" or block.get("blocked_batches") != [8, 16, 32, 64]):
            raise ValueError("Unsupported Lookahead execution-block scope")
        campaign = root.parent.resolve()
        family = block["execution_identity"]
        if (family.get("source", {}).get("lookahead_adapter.py") != block["lookahead_adapter_sha256"]
                or not block["lookahead_adapter_sha256"]
                or family.get("config", {}).get("upstream_commit") != block["upstream_revision"]
                or not block["upstream_revision"]):
            raise ValueError("Execution block lacks adapter/upstream bindings")
        refs = block["failure_proofs"]
        if len(refs) != 3 or {ref["batch_size"] for ref in refs} != {1, 2, 4}:
            raise ValueError("Execution block requires B1, B2 and B4 failure proofs")
        checked = []
        for ref in refs:
            cell, proof = ((campaign / ref[key]).resolve() for key in ("cell", "proof"))
            if not all(value.is_relative_to(campaign) for value in (cell, proof)):
                raise ValueError("Execution-block reference escapes campaign")
            if hashlib.sha256(proof.read_bytes()).hexdigest() != ref["proof_sha256"]:
                raise ValueError("Execution-block proof hash changed")
            identity = _read(cell / "plan.json")["identity"]
            if (identity.get("method") != "lookahead" or identity.get("stage") != "full"
                    or identity.get("batch_size") != ref["batch_size"]
                    or identity.get("dataset_sha256") != block["full_dataset_sha256"]
                    or performance_family_identity(identity) != family):
                raise ValueError("Failure proof belongs to another workload or implementation")
            verified = validate_proof(cell, proof, campaign)
            if verified.get("passed") is not False or verified.get("status") != "correctness_failure":
                raise ValueError("Referenced failure proof no longer independently validates")
            checked.append({"batch_size": ref["batch_size"], "proof": ref["proof"],
                            "proof_sha256": ref["proof_sha256"], "status": "correctness_failure"})
        result.update(valid=True, manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      execution_identity=family, full_dataset_sha256=block["full_dataset_sha256"],
                      blocked_batches=block["blocked_batches"], failure_proofs=checked,
                      reason="Full workload intentionally not run: the same pinned Lookahead implementation "
                             "has independently verified tree-ancestry failures at B1, B2 and B4; "
                             "this unrun cell is blocked, not an observed correctness failure")
    except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
        result["reason"] = f"Invalid Lookahead execution-block evidence: {error}"
    return result


def full_capacity_evidence(root, identity):
    """Replay one method's independent full-workload capacity observation.

    This cannot validate correctness or provide performance measurements. The
    separate pure checker binds the actual workload, implementation, hardware,
    raw completed prefix, failing forward and terminal Slurm accounting.
    """
    root = Path(root)
    proof = root / "analysis/full_capacity" / identity["method"] / f"batch_{identity['batch_size']}.json"
    if not proof.is_file():
        return None
    result = {"valid": False, "proof": str(proof), "scope": "full_workload_capacity_diagnostic",
              "performance_eligible": False, "correctness_validated": False}
    try:
        from full_capacity_evidence import verify_capacity_evidence
        checked = verify_capacity_evidence(proof, root.parent, identity=identity)
        result.update(proof_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(), replay=checked)
        details = checked.get("details", {})
        if (checked.get("passed") is True and details.get("status") == "OOM"
                and details.get("diagnostic_only") is True and details.get("performance_eligible") is False):
            result.update(valid=True, reason="Independently verified OOM on this method's exact BF16 full-test workload")
        else:
            result["reason"] = "Capacity evidence is incomplete or invalid: " + "; ".join(checked.get("reasons", []))
    except (ImportError, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        result["reason"] = f"Invalid or unavailable full-capacity evidence: {error}"
    return result


def _apply_full_capacity_evidence(root, row, family, candidates):
    # Preserve all actual full runs, including completed-but-unvalidated runs,
    # running attempts and observed failures. This overlay only resolves an
    # unrun performance cell whose exact workload failed a separate capacity job.
    if (not family["identity_verified"] or row["batch_size"] != 32
            or row["status"] not in {"unattempted", "blocked", "running"}
            or any(candidate["stage_gate_evidence"]["full"]["status"] != "unattempted"
                   for candidate in candidates)):
        return
    identity = {**family["identity"], "method": row["method"], "batch_size": row["batch_size"],
                "stage": "full", "dataset_sha256": family["full_dataset_sha256"]}
    evidence = full_capacity_evidence(root, identity)
    if evidence is None:
        return
    row["full_capacity_evidence"] = evidence
    if not evidence["valid"]:
        return
    row.update(status_before_capacity_evidence=row["status"], reason_before_capacity_evidence=row["reason"],
               status="OOM", capacity_only=True, full_performance_run_completed=False,
               reason=evidence["reason"] + "; separate diagnostic only. The full performance cell remains unrun; "
                      "smoke/testmini correctness prerequisites are not approved by this capacity result.")
    for field in PERFORMANCE_METRICS:
        row[field] = None


def _collect(root, errors=None, stage_reader=None):
    root = Path(root)
    stage_reader = stage_reader or _StageEvidenceCache()
    output = []
    for plan_path in sorted(root.glob("batch_*/*/full/*/plan.json")):
        directory = plan_path.parent
        status_file = directory / "status.json"
        try:
            if not status_file.exists() or _read(status_file).get("status") != "completed":
                continue
            plan, summary, turns = _complete(directory)
            if plan["identity"].get("stage", "full") != "full":
                raise ValueError("A non-full workload is stored in a full-test directory")
            identity = plan["identity"]
            smoke_directory = directory.parents[1] / "smoke" / identity["method"]
            smoke = stage_reader(smoke_directory)
            if identity.get("config") or smoke_directory.exists():
                mini_directory = root / f"batch_{min(identity['batch_size'], 2)}" / directory.parents[1].name / "testmini" / identity["method"]
                mini = stage_reader(mini_directory)
                if not all(gate["status"] == "completed" and _same_engine_gate(identity, gate["identity"])
                           for gate in (smoke, mini)):
                    raise ValueError("Full performance lacks matching revalidated smoke/testmini prerequisites")
                reference_dataset = identity.get("dataset_sha256") if identity["batch_size"] > 60 else mini["identity"].get("dataset_sha256")
                if smoke["identity"].get("dataset_sha256") != reference_dataset:
                    raise ValueError("Smoke prerequisite dataset does not match the required split")
            if identity["method"] == "lookahead":
                ancestry = lookahead_full_evidence(directory)
                if not ancestry["passed"]:
                    raise ValueError(ancestry["reason"])
        except (ValueError, KeyError, OSError, TypeError) as error:
            if errors is None:
                raise
            errors[str(directory)] = str(error)
            continue
        identity = plan["identity"]
        comparable = performance_identity(identity)
        # Both dataset fingerprint and exact cohort plan must match.
        compare_key = digest({"identity": comparable, "cohorts": plan["cohorts"]})
        execution_id = performance_family_id(performance_family_identity(identity), identity["dataset_sha256"])
        hardware = identity.get("environment", {}).get("hardware", identity.get("hardware"))
        output.append({"method": identity["method"], "batch_size": identity["batch_size"],
                       "hardware_config_id": directory.parents[1].name,
                       "performance_configuration_id": execution_id,
                       "full_dataset_sha256": identity["dataset_sha256"],
                       "validation_source_sha256": identity.get("source", {}).get("numerical_evidence.py"),
                       "target_model": identity.get("config", {}).get("target_model"),
                       "parameter_dtypes": identity.get("parameter_dtypes", []),
                       "configured_dtype": identity.get("config", {}).get("dtype"),
                       "gpu_name": hardware.get("name") if isinstance(hardware, dict) else hardware,
                       "lookahead_ancestry_proof": ancestry if identity["method"] == "lookahead" else None,
                       "source": str(directory.relative_to(root)), "comparison_key": compare_key,
                       **{field: smoke.get(field) for field in VALIDATION_FIELDS},
                       **summary, "_turns": turns})
    greedy = {}
    for row in output:
        if row["method"] == "greedy":
            greedy.setdefault(row["comparison_key"], []).append(row)
    for row in output:
        candidates = greedy.get(row["comparison_key"], [])
        exact = [candidate for candidate in candidates
                 if candidate["hardware_config_id"] == row["hardware_config_id"]]
        eligible = exact or candidates
        baseline = eligible[0] if len(eligible) == 1 else None
        row["greedy_baseline_status"] = "matched" if baseline else "ambiguous" if eligible else "missing"
        row["greedy_baseline_source"] = baseline["source"] if baseline else None
        row["greedy_baseline_hardware_config_id"] = baseline["hardware_config_id"] if baseline else None
        row["speedup_vs_same_batch_greedy"] = None
        row["output_length_ratio"] = None
        row["exact_token_match_turn_fraction"] = None
        row["exact_text_match_turn_fraction"] = None
        if baseline:
            if row["_turns"].keys() != baseline["_turns"].keys():
                raise ValueError("Matched comparison has inconsistent turn IDs")
            row["speedup_vs_same_batch_greedy"] = row["tokens_per_second"] / baseline["tokens_per_second"]
            row["output_length_ratio"] = row["generated_tokens"] / baseline["generated_tokens"]
            keys = row["_turns"].keys()
            row["exact_token_match_turn_fraction"] = sum(row["_turns"][k]["token_ids"] == baseline["_turns"][k]["token_ids"] for k in keys) / len(keys)
            row["exact_text_match_turn_fraction"] = sum(row["_turns"][k]["text"] == baseline["_turns"][k]["text"] for k in keys) / len(keys)
    for row in output:
        turns = row.pop("_turns")
        for field in ["latency_s", "ttft_s", "tpot_s"]:
            values = sorted(t[field] for t in turns.values() if t.get(field) is not None)
            for percentile in [50, 95]:
                row[f"{field}_p{percentile}"] = values[min(len(values) - 1, int((len(values) - 1) * percentile / 100))] if values else None
    stage_reader.assert_unchanged()
    return output


def collect(root):
    """Backward-compatible complete-full performance API; invalid completion raises."""
    return _collect(root)


def _stage_evidence(directory):
    evidence = {"source": str(directory), "status": "unattempted", "reason": "No saved stage artifacts",
                **_validation_fields()}
    if not directory.exists():
        return evidence
    try:
        status = _read(directory / "status.json") if (directory / "status.json").exists() else {}
        evidence.update(raw_status=status.get("status"), category=status.get("category"),
                        last_operation=status.get("last_operation"), memory_evidence=status.get("memory_evidence"))
        message = status.get("error") or status.get("reason") or ""
        validation = _read(directory / "validation.json") if (directory / "validation.json").exists() else None
        if validation is not None:
            evidence["validation"] = {key: validation.get(key) for key in (
                "passed", "shared_decode_forward", "shared_speculative_forward", "token_differences",
                "same_path_method_vs_greedy_differences", "unexplained_method_vs_greedy_differences",
                "status", "bitwise_equivalent", "numerical_evidence_passed", "numerical_evidence_binding")}
            evidence.update(_validation_fields(validation))
        if status.get("category") == "observed_oom" or status.get("status") in {"OOM", "oom"}:
            evidence.update(status="OOM", reason=message or "CUDA out of memory")
        elif validation is not None and validation.get("passed") is False:
            evidence.update(status="correctness_failure", reason=message or "Saved correctness validation failed")
        elif status.get("status") == "completed":
            plan, summary, _ = _complete(directory)
            if directory.parent.name == "smoke":
                validated = validate_saved_smoke(directory, plan["identity"], plan["cohorts"])
                evidence.update(_validation_fields(validated, verified=True))
            evidence.update(status="completed", reason="Raw terminal cohorts and counts verified",
                            completed_questions=summary["completed_questions"], completed_turns=summary["completed_turns"],
                            identity=plan["identity"])
            if directory.parent.name == "full" and plan["identity"]["method"] == "lookahead":
                ancestry = lookahead_full_evidence(directory)
                evidence.update(lookahead_ancestry=ancestry, status=ancestry["status"], reason=ancestry["reason"])
        elif status.get("status") == "running":
            evidence.update(status="running", reason=message or "Stage is running; no completed result")
        elif status:
            evidence.update(status="blocked", reason=message or f"Stage status is {status.get('status')}; no completed result")
        else:
            evidence.update(status="blocked", reason="Stage directory has no terminal status")
    except (ValueError, KeyError, OSError, TypeError) as error:
        evidence.update(status="correctness_failure", reason=f"Invalid stage artifacts: {error}")
        if evidence["validation_scope"] == "smoke":
            evidence.update(validation_status="invalid", numerical_evidence_passed=False,
                            bitwise_equivalent=None, certificate_sha256=None)
    return evidence


class _StageEvidenceCache:
    """One analysis invocation's completed prerequisite proofs, bound to bytes.

    Full cells and nonterminal stages always follow the normal reader. Resident
    numerical certificates have a deliberately explicit dependency graph here;
    offload extensions remain uncached. This is only duplicate-work elimination,
    never a persisted verdict or a replacement for the first semantic replay.
    """

    def __init__(self):
        self.entries = {}
        numerical = importlib.import_module("numerical_evidence")
        self.source_directories = {Path(__file__).resolve().parent,
                                   Path(numerical.__file__).resolve().parent}
        self.sources = self._sources()

    def _sources(self):
        return {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                for directory in self.source_directories for path in sorted(directory.glob("*.py"))}

    def _check_sources(self):
        if self._sources() != self.sources:
            raise ValueError("Analysis verifier source changed during this invocation; rerun analysis")

    @staticmethod
    def _snapshot(directory):
        files = {}

        def read(path, *, json_document=True):
            path = Path(path).absolute()
            raw = path.read_bytes()
            files[str(path)] = (str(path.resolve(strict=True)), hashlib.sha256(raw).hexdigest())
            return json.loads(raw) if json_document else None

        # Includes the listing: adding/removing an unexpected cohort or original
        # validation changes the snapshot even if all old files are unchanged.
        names = sorted(directory.glob("*.json"))
        for path in names:
            read(path, json_document=False)
        status = read(directory / "status.json")
        if status.get("status") != "completed":
            return None
        if directory.parent.name == "testmini":
            return files
        validation = read(directory / "validation.json")
        binding = validation.get("numerical_evidence_binding")
        if not binding:
            return files
        # Keep the lexical route as well as each resolved destination: retargeting
        # a symlink must invalidate reuse even if its replacement has equal bytes.
        root = (directory / binding["report_root"]).absolute()
        confined_root = root.resolve(strict=True)
        certificate_path = root / binding["certificate_path"]
        if not certificate_path.resolve(strict=True).is_relative_to(confined_root):
            return None
        certificate = read(certificate_path)
        allowed = {"schema_version", "policy", "method", "batch_sizes", "production_identity_sha256",
                   "original_validation_sha256", "production_plan", "production_records", "fp32_smoke",
                   "bf16_oracles", "fp32_oracles", "bf16_method_smoke", "observer_verifier_sha256"}
        if (certificate.get("schema_version") != 1 or certificate.get("policy") != "fp32_full_smoke_v1"
                or set(certificate) - allowed):
            return None  # Includes offload proof extensions, intentionally.

        def reference(value, base, *, json_document=True):
            relative = Path(value["path"])
            path = base / relative
            if relative.is_absolute() or ".." in relative.parts or not path.resolve(strict=True).is_relative_to(confined_root):
                raise ValueError("Unconfined evidence reference")
            document = read(path, json_document=json_document)
            if files[str(path.absolute())][1] != value["sha256"]:
                raise ValueError("Evidence byte binding changed")
            return document, path

        reference(certificate["production_plan"], root)
        for item in certificate["production_records"]:
            reference(item, root)
        for field in ("bf16_oracles", "fp32_oracles"):
            for item in certificate[field]:
                reference(item, root)
        method = certificate["method"]
        for field in ("fp32_smoke", "bf16_method_smoke"):
            if field not in certificate:
                continue
            report, report_path = reference(certificate[field], root)
            base = report_path.parent
            runs = [report["runs"][name] for name in ("greedy_batch", "greedy_serial")]
            if method != "greedy":
                runs += [report["methods"][method]["runs"][name] for name in ("batch", "serial")]
            for run in runs:
                reference(run["plan"], base)
                for item in run["records"]:
                    reference(item, base)
                    if method in {"recycling", "lookahead"} and item.get("diagnostic_audit"):
                        audit, _ = reference(item["diagnostic_audit"], base)
                        reference(audit["events_journal"], base, json_document=False)
        return files

    @staticmethod
    def _try_snapshot(directory):
        try:
            return _StageEvidenceCache._snapshot(directory)
        except (OSError, ValueError, KeyError, TypeError):
            # An unrecognized/invalid graph gets the ordinary fail-closed reader,
            # never a cached pass. Cache-hit errors instead abort below.
            return None

    def __call__(self, directory):
        directory = Path(directory).resolve()
        if (directory.parent.name not in {"smoke", "testmini"}
                or (directory not in self.entries and not directory.exists())):
            return _stage_evidence(directory)
        self._check_sources()
        if directory in self.entries:
            original, evidence = self.entries[directory]
            self._assert_snapshot(directory, original)
            return copy.deepcopy(evidence)
        before = self._try_snapshot(directory)
        evidence = _stage_evidence(directory)
        if evidence["status"] == "completed" and before is not None:
            self._check_sources()
            self._assert_snapshot(directory, before)
            self.entries[directory] = (before, copy.deepcopy(evidence))
        return evidence

    @staticmethod
    def _assert_snapshot(directory, snapshot):
        # Rehash bytes even if size/mtime stayed unchanged; do not parse the large
        # observer event arrays again merely to compare their previously bound set.
        own_files = {str(path.absolute()) for path in directory.glob("*.json")}
        original_files = {path for path in snapshot if Path(path).parent == directory}
        if own_files != original_files:
            raise ValueError(f"Prerequisite file set changed during analysis: {directory}")
        for name, (resolved, expected) in snapshot.items():
            path = Path(name)
            if (not path.is_file() or str(path.resolve(strict=True)) != resolved
                    or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
                raise ValueError(f"Prerequisite evidence changed during analysis: {path}")

    def assert_unchanged(self):
        self._check_sources()
        for directory, (snapshot, _) in self.entries.items():
            self._assert_snapshot(directory, snapshot)


def _same_engine_gate(full_identity, gate_identity):
    # Splits/cohorts intentionally differ for validation, while implementation,
    # GPU/environment, target/checkpoint, and decoding settings must agree.
    excluded = {"stage", "batch_size", "dataset_sha256"}
    return {k: v for k, v in full_identity.items() if k not in excluded} == {
        k: v for k, v in gate_identity.items() if k not in excluded}


def build_coverage(root):
    """All 66 requested cells plus eleven B1 anchors for each observed config.

    A prerequisite failure blocks an unrun full cell; its own stage keeps the
    precise OOM/correctness classification. Pilot timings never enter this table.
    """
    root = Path(root)
    scope = campaign_scope(root)
    observed = {}
    execution_families, full_datasets = {}, {}
    for directory in sorted(root.glob("batch_*/*/*/*")):
        if not directory.is_dir() or directory.parent.name not in {"smoke", "testmini", "full"}:
            continue
        hardware_id = directory.parents[1].name
        observed.setdefault(hardware_id, None)
        plan_path = directory / "plan.json"
        if plan_path.exists():
            try:
                identity = _read(plan_path)["identity"]
                execution_families.setdefault(hardware_id, set()).add(digest(performance_family_identity(identity)))
                if identity.get("stage") == "full" or (identity.get("stage") == "smoke"
                                                        and identity.get("batch_size", 0) > 60):
                    full_datasets.setdefault(hardware_id, set()).add(identity.get("dataset_sha256"))
                hardware = identity.get("environment", {}).get("hardware", identity.get("hardware"))
                if observed[hardware_id] is not None and hardware is not None and observed[hardware_id] != hardware:
                    raise ValueError(f"Conflicting hardware identities under configuration {hardware_id}")
                if hardware is not None:
                    observed[hardware_id] = hardware
            except (json.JSONDecodeError, KeyError):
                pass
    # No observed GPU is represented explicitly, without inventing a device.
    if not observed:
        observed[None] = None
    errors = {}
    stage_reader = _StageEvidenceCache()
    performance = {(r["hardware_config_id"], r["batch_size"], r["method"]): r
                   for r in _collect(root, errors, stage_reader)}
    rows = []
    execution_block = lookahead_execution_block(root)
    for hardware_id, hardware in observed.items():
        for size in BATCHES:
            for method in METHODS:
                prefix = root / f"batch_{size}" / str(hardware_id)
                full = stage_reader(prefix / "full" / method)
                smoke = stage_reader(prefix / "smoke" / method)
                mini = stage_reader(root / f"batch_{min(size, 2)}" / str(hardware_id) / "testmini" / method)
                row = {"method": method, "batch_size": size, "hardware_config_id": hardware_id,
                       "hardware": hardware, "role": "batch_1_anchor" if size == 1 else "requested_full_test",
                       "status": full["status"], "reason": full["reason"],
                       **{field: smoke.get(field) for field in VALIDATION_FIELDS},
                       "stage_gate_evidence": {"smoke": smoke, "testmini": mini, "full": full}}
                metrics = performance.get((hardware_id, size, method))
                full_identity = full.get("identity", {})
                needs_gates = bool(full_identity.get("config")) or full["status"] == "unattempted"
                gates_pass = all(gate["status"] == "completed" for gate in (smoke, mini))
                if full_identity and gates_pass:
                    gates_pass = all(_same_engine_gate(full_identity, gate["identity"]) for gate in (smoke, mini))
                    reference_dataset = full_identity.get("dataset_sha256") if size > 60 else mini["identity"].get("dataset_sha256")
                    gates_pass = gates_pass and smoke["identity"].get("dataset_sha256") == reference_dataset
                if full["status"] == "completed" and needs_gates and not gates_pass:
                    row.update(status="blocked", reason="Full artifacts exist but matching smoke/testmini prerequisites are absent or invalid")
                elif full["status"] == "unattempted":
                    failures = [(name, gate) for name, gate in (("smoke", smoke), ("testmini", mini))
                                if gate["status"] not in {"completed", "unattempted", "running"}]
                    if failures:
                        name, gate = failures[0]
                        row.update(status="blocked", reason=f"{name} prerequisite {gate['status']}: {gate['reason']}")
                    elif any(gate["status"] == "running" for gate in (smoke, mini)):
                        running = [name for name, gate in (("smoke", smoke), ("testmini", mini))
                                   if gate["status"] == "running"]
                        row.update(status="running", reason="Validation in progress: " + ", ".join(running)
                                   + "; full test has not run")
                    else:
                        missing = [name for name, gate in (("smoke", smoke), ("testmini", mini)) if gate["status"] != "completed"]
                        row["reason"] = ("Full test not run; pending prerequisites: " + ", ".join(missing)
                                         if missing else "Prerequisites complete; full test not run")
                if (method == "lookahead" and full["status"] == "unattempted"
                        and execution_block and execution_block["valid"]
                        and size in execution_block["blocked_batches"]
                        and execution_families.get(hardware_id) == {digest(execution_block["execution_identity"])}
                        and full_datasets.get(hardware_id) == {execution_block["full_dataset_sha256"]}):
                    row.update(status="blocked", reason=execution_block["reason"],
                               lookahead_execution_block=execution_block)
                if row["status"] == "completed" and metrics is not None:
                    row.update(metrics)
                else:
                    for field in ("completed_questions", "completed_turns", "generated_tokens", "elapsed_s",
                                  "tokens_per_second", "total_proposed_tokens", "total_accepted_draft_tokens",
                                  "total_committed_tokens", "total_verification_rounds", "accepted_draft_tokens_per_round",
                                  "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "speedup_vs_same_batch_greedy",
                                  "output_length_ratio", "exact_token_match_turn_fraction", "exact_text_match_turn_fraction"):
                        row[field] = None
                rows.append(row)
    _apply_campaign_scope(rows, scope)
    # A comparison must not use a greedy cell excluded by the coverage gates.
    valid_greedy = {r.get("comparison_key") for r in rows if r["method"] == "greedy" and r["status"] == "completed"}
    for row in rows:
        if row.get("comparison_key") not in valid_greedy:
            for field in ("speedup_vs_same_batch_greedy", "output_length_ratio", "exact_token_match_turn_fraction",
                          "exact_text_match_turn_fraction"):
                row[field] = None
    stage_reader.assert_unchanged()
    return rows


def _family_members(root, raw_rows):
    """Map raw directories using saved identities, never filenames alone."""
    configurations = {row["hardware_config_id"]: {} for row in raw_rows}
    for plan_path in sorted(Path(root).glob("batch_*/*/*/*/plan.json")):
        directory = plan_path.parent
        if directory.parent.name not in {"smoke", "testmini", "full"}:
            continue
        raw_id = directory.parents[1].name
        try:
            identity = _read(plan_path)["identity"]
            if (identity["method"] != directory.name or identity["stage"] != directory.parent.name
                    or f"batch_{identity['batch_size']}" != directory.parents[2].name):
                continue
            family = performance_family_identity(identity)
            family_id = digest(family)[:16]
            item = configurations.setdefault(raw_id, {}).setdefault(family_id, {
                "identity": family, "validation_source_sha256": [], "plan_sources": [],
                "split_fingerprints": {"test": [], "testmini": []}})
            # Smoke at B64 reads the full test split before selecting samples.
            # All other smoke/testmini plans identify testmini, never the full set.
            split = "test" if identity["stage"] == "full" or (
                identity["stage"] == "smoke" and identity["batch_size"] > 60) else "testmini"
            fingerprint = identity.get("dataset_sha256")
            if isinstance(fingerprint, str) and fingerprint and fingerprint not in item["split_fingerprints"][split]:
                item["split_fingerprints"][split].append(fingerprint)
            revision = identity.get("source", {}).get("numerical_evidence.py")
            if revision not in item["validation_source_sha256"]:
                item["validation_source_sha256"].append(revision)
            item["plan_sources"].append(plan_path.relative_to(root).as_posix())
        except (OSError, ValueError, KeyError, TypeError):
            continue
    families = {}
    for raw_id, candidates in configurations.items():
        verified = False
        full_dataset = None
        if len(candidates) == 1:
            _, metadata = next(iter(candidates.items()))
            splits = metadata["split_fingerprints"]
            if any(len(values) > 1 for values in splits.values()):
                error = "Conflicting dataset fingerprints within a saved split of the raw configuration"
            elif not splits["test"]:
                error = "Provisional performance family: full-test dataset fingerprint is unresolved; testmini is not a substitute"
            else:
                full_dataset = splits["test"][0]
                verified, error = True, None
        else:
            # Unknown/conflicting directories cannot be merged into a measured
            # family merely because their filenames look like known config IDs.
            metadata = {"identity": None, "validation_source_sha256": [], "plan_sources": [],
                        "split_fingerprints": {"test": [], "testmini": []}}
            error = ("Conflicting execution identities in the raw configuration" if candidates else
                     "No valid saved identity establishes a performance family")
        family_id = (performance_family_id(metadata["identity"], full_dataset) if verified else
                     "unresolved-" + digest(raw_id)[:16])
        family = families.setdefault(family_id, {"identity": metadata["identity"], "members": [],
                                                "identity_verified": verified, "identity_error": error,
                                                "full_dataset_sha256": full_dataset})
        family["members"].append({"hardware_config_id": raw_id, **metadata})
    return families


PERFORMANCE_METRICS = (
    "completed_questions", "completed_turns", "generated_tokens", "elapsed_s", "tokens_per_second",
    "total_proposed_tokens", "total_accepted_draft_tokens", "total_committed_tokens", "total_verification_rounds",
    "accepted_draft_tokens_per_round", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes",
    "draft_time_s", "verification_time_s", "speedup_vs_same_batch_greedy", "output_length_ratio",
    "target_decode_verification_forward_count", "mean_active_requests_per_decode_forward",
    "exact_token_match_turn_fraction", "exact_text_match_turn_fraction", "active_requests_per_decode_forward",
    "latency_s_p50", "latency_s_p95", "ttft_s_p50", "ttft_s_p95", "tpot_s_p50", "tpot_s_p95")
COMPARISON_METRICS = ("speedup_vs_same_batch_greedy", "output_length_ratio",
                      "exact_token_match_turn_fraction", "exact_text_match_turn_fraction")


def build_performance_coverage(root, raw_coverage=None):
    """Canonical 77-cell matrices, retaining every raw config's stage evidence.

    Only an individually revalidated full completion contributes a measurement.
    Two completions of one method/batch are explicitly ambiguous; this function
    neither selects the fastest nor averages runs with different provenance.
    Missing/failing cells retain their actual method, batch and stage outcomes.
    """
    root = Path(root)
    raw = build_coverage(root) if raw_coverage is None else raw_coverage
    families = _family_members(root, raw)
    indexed = {(row["hardware_config_id"], row["batch_size"], row["method"]): row for row in raw}
    output = []
    for family_id, family in sorted(families.items()):
        member_ids = [member["hardware_config_id"] for member in family["members"]]
        source_history = [{key: value for key, value in member.items() if key != "identity"}
                          for member in family["members"]]
        for size in BATCHES:
            for method in METHODS:
                candidates = [indexed[key, size, method] for key in member_ids]
                completed = [row for row in candidates if row["status"] == "completed"
                             and row.get("tokens_per_second") is not None]
                valid = len(completed) == 1 and family["identity_verified"]
                result = dict(completed[0]) if valid else {
                    "method": method, "batch_size": size, "role": candidates[0]["role"],
                    "hardware_config_id": None, "hardware": candidates[0]["hardware"], "source": None,
                    **{field: None for field in VALIDATION_FIELDS}, **{field: None for field in PERFORMANCE_METRICS}}
                histories = [{key: row.get(key) for key in (
                    "hardware_config_id", "status", "reason", "source", "validation_source_sha256",
                    "comparison_key", "stage_gate_evidence", *VALIDATION_FIELDS)} for row in candidates]
                result.update(performance_configuration_id=family_id,
                              full_dataset_sha256=family["full_dataset_sha256"],
                              family_identity_verified=family["identity_verified"],
                              hardware_config_ids=member_ids, source_history=source_history,
                              raw_config_history=histories, completed_run_count=len(completed),
                              completed_run_sources=[row["source"] for row in completed],
                              observed_statuses=sorted({row["status"] for row in candidates}),
                              stage_gate_evidence_by_raw_config={str(row["hardware_config_id"]): row["stage_gate_evidence"]
                                                                 for row in candidates})
                if not family["identity_verified"]:
                    observed = [f"{row['hardware_config_id']}: {row['status']}: {row['reason']}"
                                for row in candidates if row["status"] != "unattempted"]
                    in_progress = (any(row["status"] == "running" for row in candidates)
                                   and all(row["status"] in {"running", "unattempted"} for row in candidates)
                                   and not family["identity_error"].startswith("Conflicting"))
                    result.update(status="running" if in_progress else "blocked",
                                  reason="; ".join([family["identity_error"], *observed]))
                elif len(completed) > 1:
                    result.update(status="ambiguous", reason=(f"{len(completed)} independently validated full runs exist; "
                                  "no canonical measurement selected or averaged"))
                elif not valid:
                    failures = [row for row in candidates if row["status"] != "unattempted"]
                    statuses = {row["status"] for row in failures}
                    if len(statuses) == 1:
                        status = next(iter(statuses))
                    elif statuses:
                        status = "blocked"
                    else:
                        status = "unattempted"
                    if status == "completed":
                        status = "blocked"
                    reasons = [f"{row['hardware_config_id']}: {row['status']}: {row['reason']}"
                               for row in failures or candidates]
                    result.update(status=status, reason="; ".join(reasons))
                _apply_full_capacity_evidence(root, result, family, candidates)
                output.append(result)
    _apply_campaign_scope(output, campaign_scope(root))
    controls = {(row["performance_configuration_id"], row["batch_size"]): row
                for row in output if row["method"] == "greedy"}
    for row in output:
        control = controls[row["performance_configuration_id"], row["batch_size"]]
        valid_control = (row["status"] == "completed" and control["status"] == "completed"
                         and row.get("greedy_baseline_source") == control.get("source")
                         and row.get("comparison_key") == control.get("comparison_key"))
        if not valid_control:
            for field in COMPARISON_METRICS:
                row[field] = None
            row["canonical_greedy_baseline_status"] = ("ambiguous" if control["status"] == "ambiguous" else
                                                       "unavailable_or_incompatible")
        else:
            row["canonical_greedy_baseline_status"] = "matched"
    return output


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def make_plots(rows, directory, batch_sizes=None):
    """Optional standalone scientific figures; incomplete cells are never plotted."""
    rows = [row for row in rows if row.get("status", "completed") == "completed" and row.get("tokens_per_second") is not None]
    group_key = lambda row: row.get("performance_configuration_id") or row["hardware_config_id"]
    counts = {}
    for row in rows:
        key = group_key(row), row["method"], row["batch_size"]
        counts[key] = counts.get(key, 0) + 1
    # Also protect direct callers passing individual raw runs: duplicate points
    # are omitted, never connected into an arbitrary fastest/last-value curve.
    rows = [row for row in rows if counts[group_key(row), row["method"], row["batch_size"]] == 1]
    if not rows:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    metrics = [("speedup_vs_same_batch_greedy", "Speedup over matched greedy", 1),
               ("tokens_per_second", "Aggregate output tokens / second", 1),
               ("accepted_draft_tokens_per_round", "Accepted draft tokens /\nper-request verification round", 1),
               ("peak_gpu_allocated_bytes", "Peak GPU allocated memory (GiB)", 1024**3)]
    paths = []
    for hardware in sorted({group_key(row) for row in rows}):
        group = [row for row in rows if group_key(row) == hardware]
        def values(field):
            return sorted({str(row[field]) for row in group if row.get(field) is not None})
        model = ", ".join(name.rsplit("/", 1)[-1] for name in values("target_model")) or "Target model unspecified"
        gpu = ", ".join(values("gpu_name")) or "GPU unspecified"
        dtypes = sorted({dtype.removeprefix("torch.") for row in group for dtype in row.get("parameter_dtypes", [])})
        dtypes = dtypes or values("configured_dtype")
        precision = ", ".join({"bfloat16": "BF16", "float16": "FP16", "float32": "FP32"}.get(dtype, dtype)
                              for dtype in dtypes) or "Precision unspecified"
        questions, turns = values("completed_questions"), values("completed_turns")
        workload = f"{', '.join(questions) or '?'} questions / {', '.join(turns) or '?'} turns"
        for field, label, divisor in metrics:
            if not any(row.get(field) is not None for row in group):
                continue
            figure, axis = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
            for method in METHODS:
                points = sorted((row["batch_size"], row[field] / divisor) for row in group
                                if row["method"] == method and row.get(field) is not None)
                if points:
                    axis.plot(*zip(*points), marker="o", label=LABELS[method])
            axis.set_xscale("log", base=2)
            ticks = BATCHES if batch_sizes is None else batch_sizes
            axis.set_xticks(ticks, [str(size) for size in ticks])
            axis.set_xlabel("Requested batch size")
            axis.set_ylabel(label)
            axis.set_title(f"{model} • {precision}\n{gpu} • MMSpec test: {workload}", fontsize=10)
            figure.supxlabel(f"Performance family {hardware}", fontsize=8, color="0.35")
            axis.grid(True, alpha=0.25)
            if field == "speedup_vs_same_batch_greedy":
                axis.axhline(1, color="black", linestyle="--", linewidth=0.8)
            axis.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
            path = directory / f"{hardware}-{field}.png"
            figure.savefig(path, dpi=200)
            figure.savefig(path.with_suffix(".svg"))
            plt.close(figure)
            paths.append(str(path))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--plots", action="store_true", help="Render optional Matplotlib figures for completed full cells")
    args = parser.parse_args()
    scope = campaign_scope(args.root)
    requested_cells = len(scope["requested_batch_sizes"]) * len(METHODS)
    anchor_cells = len(scope["anchor_batch_sizes"]) * len(METHODS)
    coverage = build_coverage(args.root)
    rows = [row for row in coverage if row["status"] == "completed"]
    performance_coverage = build_performance_coverage(args.root, coverage)
    canonical = [row for row in performance_coverage if row["status"] == "completed"]
    output = args.root / "analysis"
    atomic_json(output / "coverage.json", {"requested_full_cells_per_hardware": requested_cells,
                "batch_1_anchors_per_hardware": anchor_cells, "scope": scope, "rows": coverage})
    write_csv(output / "coverage.csv", coverage)
    atomic_json(output / "matrix.json", {"complete_cells": len(rows), "rows": rows})
    write_csv(output / "matrix.csv", rows)
    atomic_json(output / "performance_coverage.json", {"requested_full_cells_per_performance_family": requested_cells,
                "batch_1_anchors_per_performance_family": anchor_cells, "scope": scope, "rows": performance_coverage})
    write_csv(output / "performance_coverage.csv", performance_coverage)
    atomic_json(output / "performance_matrix.json", {"complete_unambiguous_cells": len(canonical), "rows": canonical})
    write_csv(output / "performance_matrix.csv", canonical)
    if args.plots:
        try:
            plots = make_plots(canonical, output / "plots", scope["anchor_batch_sizes"] + scope["requested_batch_sizes"])
            print(f"Rendered {len(plots)} full-test figures.")
        except ImportError:
            print("Matplotlib is unavailable; coverage and performance files were saved without plots.")
    print(f"Verified {len(rows)} complete full GPU cells; missing/failed cells retain null performance metrics.")
    print(f"Canonical performance_coverage.csv has {len(performance_coverage)} cells; "
          f"performance_matrix.csv contains {len(canonical)} unambiguous completions. Raw coverage/matrix files are preserved.")


if __name__ == "__main__":
    main()
