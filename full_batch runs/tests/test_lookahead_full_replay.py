"""CPU reconstruction checks are distinct from a GPU correctness waiver."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from artifacts import atomic_json, digest
from lookahead_full_replay import (AncestryFailure, DEPENDENCIES, UPSTREAM, checker_sha, inspect_record,
    load_reference, reference, replay_turn, round_boundaries, validate_proof, validate_turn_proof)


@pytest.fixture
def tmp_path():
    # Windows app-container temp roots leave too little room for the canonical
    # analysis proof path. Keep fixture artifacts in an isolated ignored folder.
    base = (Path(__file__).resolve().parents[2] / "third_party").resolve()
    base.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="lr-", dir=base)).resolve()
    try:
        yield folder
    finally:
        assert folder.parent == base and folder.name.startswith("lr-")
        shutil.rmtree(folder)


class BranchCache:
    def put(self, ids, **kwargs):
        self.prompt = list(ids)

    def stream_put(self, ids, **kwargs):
        pass

    def hier_get(self, ids, **kwargs):
        return [10, 11, 12, 13], np.array([[1, 0, 0, 0], [1, 1, 0, 0],
                                         [1, 1, 1, 0], [1, 0, 0, 1]]), []


def turn(tokens=(10, 11, 12, 99), accepted=(2,), proposed=(3,), finish="eos"):
    return {"request_id": "question", "turn_index": 0, "token_ids": list(tokens), "new_tokens": len(tokens),
            "accepted_draft_tokens": sum(accepted), "verification_rounds": len(accepted),
            "acceptance_lengths": list(accepted), "proposed_lengths": list(proposed), "finish_reason": finish}


def observation():
    return [{"round_index": 0, "tree_tokens": [10, 11, 12, 13],
             "tree_mask": [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 0, 0, 1]],
             "tree_depths": [0, 1, 2, 1], "cached_path": [0, 1, 2], "selected_path": [0, 1, 2],
             "committed_tokens": [11, 12, 99], "context_length": 3, "context_sha256": digest([1, 2, 10])}]


def test_valid_used_prefix_matches_full_captured_proposal():
    result = replay_turn(BranchCache, [1, 2], turn(), {99}, 1024, observation())
    assert result["rounds"] == 1 and result["used_nodes"] == 3


def test_storage_order_sibling_failure_reports_exact_used_node():
    with pytest.raises(AncestryFailure) as raised:
        replay_turn(BranchCache, [1, 2], turn((10, 11, 12, 13, 99), (3,)), {99}, 1024)
    witness = raised.value.witness
    assert witness["request_id"] == "question" and witness["turn_index"] == 0 and witness["round_index"] == 0
    assert witness["offending_node"] == 3 and witness["visible_ancestors"] == [0, 3]
    assert witness["expected_ancestors"] == [0, 1, 2, 3]


def test_truncated_final_round_checks_only_nodes_actually_used():
    result = replay_turn(BranchCache, [1, 2], turn((10, 11, 12, 13), (3,), finish="length"), {99}, 4)
    assert result["used_nodes"] == 3


@pytest.mark.parametrize("key,value", [
    ("tree_tokens", [10, 11, 12, 14]),
    ("tree_mask", [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 0, 1]]),
    ("tree_depths", [0, 1, 2, 2]), ("cached_path", [0, 1, 3]),
    ("committed_tokens", [11, 12]), ("round_index", 1), ("context_sha256", "0" * 64),
    ("selected_path", [0, 2, 1]),
])
def test_capture_mismatch_prevents_calibration(key, value):
    captured = observation()
    captured[0][key] = value
    with pytest.raises(ValueError, match="observer|Observer"):
        replay_turn(BranchCache, [1, 2], turn(), {99}, 1024, captured)


def test_missing_observed_round_is_not_calibrated():
    with pytest.raises(ValueError, match="Observer verification count"):
        replay_turn(BranchCache, [1, 2], turn(), {99}, 1024, [])


@pytest.mark.parametrize("change,reason", [
    ({"accepted_draft_tokens": 99}, "Accepted total"),
    ({"verification_rounds": 2}, "per-round"),
    ({"proposed_lengths": []}, "per-round"),
    ({"new_tokens": 3}, "token limit"),
    ({"finish_reason": "unknown"}, "terminal"),
    ({"finish_reason": "length"}, "terminal"),
    ({"acceptance_lengths": [5], "accepted_draft_tokens": 5}, "accepted/proposed"),
    ({"acceptance_lengths": [0], "accepted_draft_tokens": 0}, "boundary"),
    ({"token_ids": [10, 99, 12, 99]}, "after EOS"),
    ({"token_ids": [10, -1, 12, 99]}, "token IDs"),
    ({"token_ids": [True, 11, 12, 99]}, "token IDs"),
])
def test_round_accounting_and_terminal_ambiguities_fail_closed(change, reason):
    row = {**turn(), **change}
    with pytest.raises(ValueError, match=reason):
        round_boundaries(row, {99}, 1024)


def test_prefill_only_retirement_needs_no_invented_verification():
    for row, limit in ((turn((99,), (), (), "eos"), 1024), (turn((10,), (), (), "length"), 1)):
        result = replay_turn(BranchCache, [1, 2], row, {99}, limit, [])
        assert result["rounds"] == result["used_nodes"] == 0


def test_nonfinal_boundaries_and_final_cap_are_unique():
    row = turn((10, 11, 12, 13, 14, 15), (1, 2), (3, 3), "length")
    assert round_boundaries(row, {99}, 6) == [[11, 12], [13, 14, 15]]
    row = turn((10, 11, 12, 13, 14), (1, 2), (3, 3), "length")
    assert round_boundaries(row, {99}, 5) == [[11, 12], [13, 14]]


def test_different_proposal_size_is_not_assumed_equivalent():
    with pytest.raises(ValueError, match="proposal size"):
        replay_turn(BranchCache, [1, 2], turn(proposed=(4,)), {99}, 1024)


def test_different_committed_draft_prefix_fails_even_on_valid_ancestry():
    with pytest.raises(ValueError, match="draft children"):
        replay_turn(BranchCache, [1, 2], turn((10, 11, 77, 99)), {99}, 1024)


def test_bound_reference_rejects_modified_bytes_and_parent_escape(tmp_path):
    path = tmp_path / "record.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_reference({"path": "record.json", "sha256": "0" * 64}, tmp_path)
    with pytest.raises(ValueError, match="Unconfined"):
        load_reference({"path": "../record.json", "sha256": "0" * 64}, tmp_path)


def test_reconstructed_prompt_must_match_observed_ids(monkeypatch):
    import lookahead_full_replay as replay
    row = turn()
    row["text"] = "saved answer"
    sample = {"id": "question", "image_sha256": "image", "turns": ["question"]}
    record = {"questions": [{"question_id": "question", "image_sha256": "image", "expected_turns": 1, "turns": [row]}]}
    monkeypatch.setattr(replay, "prompt_ids", lambda *args: [1, 2])
    monkeypatch.setattr("run_cell.clean_text", lambda *args: "saved answer")
    audit = {"events": [{"kind": "prefill_source", "generation": 0, "request_id": "question", "prompt_token_ids": [1, 3]}]}
    with pytest.raises(ValueError, match="processor prompt"):
        inspect_record(record, {"question": sample}, SimpleNamespace(tokenizer=None), BranchCache, {99}, 1024, audit)


def test_saved_history_text_cannot_be_replaced(monkeypatch):
    row = turn()
    row["text"] = "changed history"
    sample = {"id": "question", "image_sha256": "image", "turns": ["question"]}
    record = {"questions": [{"question_id": "question", "image_sha256": "image", "expected_turns": 1, "turns": [row]}]}
    monkeypatch.setattr("run_cell.clean_text", lambda *args: "actual decoded answer")
    with pytest.raises(ValueError, match="decoded history"):
        inspect_record(record, {"question": sample}, SimpleNamespace(tokenizer=None), BranchCache, {99}, 1024)


def turn_proof(row):
    result = replay_turn(BranchCache, [1, 2], row, {99}, 1024)
    return {"request_id": row["request_id"], "turn_index": row["turn_index"],
            "prompt_token_ids": [1, 2], "prompt_sha256": digest([1, 2]), **result}


def test_compact_success_payload_is_independently_replayed():
    row = turn()
    assert validate_turn_proof(row, turn_proof(row), {99}, 1024)


@pytest.mark.parametrize("change", ["mask", "root", "token", "missing_round", "missing_prompt", "ownership"])
def test_rehashed_payload_corruption_cannot_become_passed(change):
    row = turn()
    proof = turn_proof(row)
    if change == "mask":
        proof["round_proofs"][0]["ancestor_bits"][2] = 5
    elif change == "root":
        proof["round_proofs"][0]["tree_tokens"][0] = 77
    elif change == "token":
        proof["round_proofs"][0]["tree_tokens"][2] = 77
    elif change == "missing_round":
        proof["round_proofs"].clear()
    elif change == "missing_prompt":
        proof["prompt_token_ids"] = []
        proof["prompt_sha256"] = digest([])
    else:
        proof["request_id"] = "different request"
    proof["proposal_chain_sha256"] = digest(proof["round_proofs"])
    with pytest.raises(ValueError):
        validate_turn_proof(row, proof, {99}, 1024)


def valid_proof(cell_directory, evidence_root):
    """Synthetic bound-artifact fixture for analysis tests, never GPU evidence.

    The existing tiny test cell is given explicit replay metadata and real
    per-round payloads; validation uses the actual pure verifier, not a mock.
    """
    cell, root = Path(cell_directory), Path(evidence_root)
    plan = json.loads((cell / "plan.json").read_text())
    identity = plan["identity"]
    identity.setdefault("source", {}).update({name: "a" * 64 for name in DEPENDENCIES})
    identity.setdefault("config", {}).update(upstream_commit=UPSTREAM, max_new_tokens=1024)
    atomic_json(cell / "plan.json", plan)
    refs, rows = [], []
    for path in sorted(cell.glob("cohort_*.json")):
        record = json.loads(path.read_text())
        record["identity_hash"] = digest(identity)
        proofs = []
        for question in record["questions"]:
            for row in question["turns"]:
                row.update(token_ids=[10, 11, 12, 99], new_tokens=4, finish_reason="eos",
                           accepted_draft_tokens=2, verification_rounds=1, acceptance_lengths=[2], proposed_lengths=[3])
                proofs.append(turn_proof(row))
        atomic_json(path, record)
        refs.append({**reference(path, root), "index": int(path.stem.split("_")[-1]),
                     "turn_proofs": proofs, "turns_sha256": digest(proofs)})
        rows.extend(record["questions"])
    calibration = []
    inputs = []
    for name in ("captured-report", "captured-cohort", "captured-events"):
        path = root / "synthetic-calibration" / f"{name}.json"
        atomic_json(path, {"test_fixture_only": True, "kind": name})
        inputs.append(reference(path, root))
    for dtype in ("bfloat16", "float32"):
        calibration.append({"dtype": dtype, "passed": True, "checked_turns": 18, "checked_rounds": 18,
                            "inputs": inputs, "stop_ids": [99]})
    report = {"schema_version": 1, "diagnostic_only": True, "status": "completed", "passed": True,
        "source": {name: identity["source"][name] for name in DEPENDENCIES}, "upstream": {"revision": UPSTREAM},
        "calibration": calibration, "production_plan": reference(cell / "plan.json", root),
        "production_identity_sha256": digest(identity), "dataset_sha256": identity["dataset_sha256"],
        "records": refs, "checked_questions": len(rows), "checked_turns": sum(len(row["turns"]) for row in rows),
        "checked_rounds": sum(len(row["turns"]) for row in rows), "requested_batch_size": identity["batch_size"],
        "processor_files": inputs[:1], "checker_sha256": checker_sha()}
    path = cell.parents[3] / "analysis/lookahead_ancestry" / cell.parents[1].name / cell.parents[2].name / f"{identity['stage']}.json"
    atomic_json(path, report)
    return path


def proof_cell(tmp_path):
    from artifacts import RunStore
    cell = tmp_path / "results/batch_2/config/full/lookahead"
    identity = {"method": "lookahead", "batch_size": 2, "stage": "full", "dataset_sha256": "dataset"}
    store = RunStore(cell, identity, [["question"]])
    store.save(0, {"identity_hash": digest(identity), "elapsed_s": 1,
                   "questions": [{"question_id": "question", "expected_turns": 1, "turns": [turn()]}]})
    store.status("completed")
    return cell


def test_bound_full_proof_checks_actual_payload_and_input_bytes(tmp_path):
    cell = proof_cell(tmp_path)
    path = valid_proof(cell, tmp_path)
    assert validate_proof(cell, path, tmp_path)["passed"]
    report = json.loads(path.read_text())
    proof = report["records"][0]["turn_proofs"][0]
    proof["round_proofs"][0]["ancestor_bits"][2] = 5
    proof["proposal_chain_sha256"] = digest(proof["round_proofs"])
    report["records"][0]["turns_sha256"] = digest(report["records"][0]["turn_proofs"])
    atomic_json(path, report)
    result = validate_proof(cell, path, tmp_path)
    assert not result["passed"] and result["status"] == "blocked" and "ancestry" in str(result)


@pytest.mark.parametrize("change", ["raw", "calibration", "checker", "missing_turn", "missing_cohort", "count", "flag_only"])
def test_bound_full_proof_rejects_stale_or_incomplete_evidence(tmp_path, change):
    cell = proof_cell(tmp_path)
    path = valid_proof(cell, tmp_path)
    report = json.loads(path.read_text())
    if change == "raw":
        raw = json.loads((cell / "cohort_0000.json").read_text())
        raw["elapsed_s"] += 1
        atomic_json(cell / "cohort_0000.json", raw)
    elif change == "calibration":
        atomic_json(tmp_path / report["calibration"][0]["inputs"][0]["path"], {"changed": True})
    elif change == "checker":
        report["checker_sha256"] = "0" * 64
    elif change == "missing_turn":
        report["records"][0]["turn_proofs"] = []
        report["records"][0]["turns_sha256"] = digest([])
    elif change == "missing_cohort":
        report["records"] = []
        report.update(checked_questions=0, checked_turns=0, checked_rounds=0)
    elif change == "count":
        report["checked_rounds"] += 1
    else:
        report["status"] = "incomplete"
    atomic_json(path, report)
    assert validate_proof(cell, path, tmp_path)["status"] == "blocked"


def test_bound_observed_sibling_failure_is_not_reported_as_completed(tmp_path):
    cell = proof_cell(tmp_path)
    path = valid_proof(cell, tmp_path)
    report = json.loads(path.read_text())
    raw_path = cell / "cohort_0000.json"
    raw = json.loads(raw_path.read_text())
    bad = turn((10, 11, 12, 13, 99), (3,))
    raw["questions"][0]["turns"] = [bad]
    atomic_json(raw_path, raw)
    with pytest.raises(AncestryFailure) as raised:
        replay_turn(BranchCache, [1, 2], bad, {99}, 1024)
    report.update(status="correctness_failure", passed=False, records=[], checked_questions=0, checked_turns=0,
                  checked_rounds=0, failing_cohort=reference(raw_path, tmp_path),
                  failure=raised.value.witness, error=str(raised.value))
    atomic_json(path, report)
    assert validate_proof(cell, path, tmp_path)["status"] == "correctness_failure"
    report["failure"]["tree_mask"][3] = [1, 1, 1, 1]
    report["failure"]["tree_depths"][3] = 3
    atomic_json(path, report)
    assert validate_proof(cell, path, tmp_path)["status"] == "blocked"
