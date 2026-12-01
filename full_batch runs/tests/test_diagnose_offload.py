"""Reference CLI/identity checks; no GPU inference and no gate changes."""
import copy
import json
import subprocess
import sys
import textwrap
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from diagnose_offload import (SUCCESS, bind_reference_identity, matching_reference,
                               check_prior_calibration, parse_args, reference, validate_group_source,
                               CALIBRATION_GROUPS)


def test_calibration_is_full_b2_fp32_and_larger_runs_need_a_proof():
    args = parse_args(["campaign", "source", "--calibrate"])
    assert args.batch_size == 2 and args.max_new_tokens == 1024
    assert args.dtype == "float32" and args.split == "testmini"
    assert set(args.methods) == {"vispec", "eagle"}
    assert parse_args(["campaign", "source", "--calibrate", "--methods", "eagle", "vispec"]).methods == ["vispec", "eagle"]
    later = parse_args(["campaign", "source", "--batch-size", "32", "--calibration-proof", "proof.json"])
    assert later.split == "testmini" and later.calibration_proof == Path("proof.json")
    assert SUCCESS != "completed"  # Archived ordinary _provenance must reject it.


@pytest.mark.parametrize("extra", [[], ["--calibrate", "--batch-size", "32"],
    ["--calibrate", "--max-new-tokens", "16"], ["--batch-size", "32"],
    ["--calibrate", "--methods", "vispec"], ["--calibrate", "--methods", "vispec", "vispec"],
    ["--batch-size", "64", "--calibration-proof", "proof.json"]])
def test_cli_rejects_incomplete_or_short_calibration(extra):
    with pytest.raises(SystemExit):
        parse_args(["campaign", "source", *extra])


@pytest.mark.parametrize("group", list(CALIBRATION_GROUPS))
def test_group_calibration_requires_its_complete_ordered_method_set(group):
    args = parse_args(["campaign", "source", "--calibrate", "--calibration-group", group])
    assert args.methods == CALIBRATION_GROUPS[group]
    assert args.audit_recycling is (group == "recycling")
    larger = parse_args(["campaign", "source", "--calibration-group", group,
                        "--methods", args.methods[-1], "--batch-size", "16", "--calibration-proof", "proof.json"])
    assert larger.methods == [args.methods[-1]] and larger.split == "testmini"


@pytest.mark.parametrize("extra", [
    ["--calibrate", "--calibration-group", "eagle23", "--methods", "eagle2"],
    ["--calibrate", "--calibration-group", "heads", "--methods", "medusa", "eagle3"],
    ["--calibration-group", "recycling", "--methods", "lookahead", "--batch-size", "32", "--calibration-proof", "p"],
    ["--calibration-group", "lookup", "--methods", "vispec", "--batch-size", "32", "--calibration-proof", "p"],
])
def test_group_cli_rejects_partial_calibration_or_unvalidated_method_transfer(extra):
    with pytest.raises(SystemExit):
        parse_args(["campaign", "source", *extra])


def test_recycling_requires_actual_bounded_observer_and_selected_source(tmp_path):
    import recycling_audit
    tools = Path(recycling_audit.__file__).resolve().parent
    canonical = SimpleNamespace(SUPPORTED={"recycling"}, audit_factory=lambda *args: recycling_audit.RecyclingAudit)
    validate_group_source(canonical, tools, "recycling")
    (tmp_path / "recycling_audit.py").write_text("unreviewed or unbounded observer", encoding="utf-8")
    with pytest.raises(ValueError, match="exact reviewed bounded"):
        validate_group_source(canonical, tmp_path, "recycling")
    (tmp_path / "recycling_audit.py").write_bytes((tools / "recycling_audit.py").read_bytes())
    with pytest.raises(ValueError, match="imports escaped"):
        validate_group_source(canonical, tmp_path, "recycling")
    with pytest.raises(ValueError, match="does not implement"):
        validate_group_source(SimpleNamespace(SUPPORTED=set()), tools, "eagle23")


def test_identity_wrapper_binds_policy_without_mutating_original_and_restores_on_error():
    observed = []
    policy = {"kind": "test-only-residency"}
    phases = []

    @contextmanager
    def phase(**entry):
        phases.append(entry)
        yield

    offload = SimpleNamespace(policy=policy, phase=phase)

    def original(*args, **kwargs):
        observed.append(args[7])
        raise RuntimeError("simulated incomplete cohort")

    canonical = SimpleNamespace(run_cohort_set=original)
    identity = {"method": "vispec"}
    with pytest.raises(RuntimeError, match="incomplete cohort"):
        with bind_reference_identity(canonical, offload, "first3", {"driver": "bound-source"}):
            canonical.run_cohort_set(None, None, None, None, "vispec", "batch", None,
                                     identity, None, None, None)
    assert canonical.run_cohort_set is original
    assert identity == {"method": "vispec"}
    expected_phase = {"scope": "vispec_batch", "method": "vispec", "label": "batch", "mode": "offloaded"}
    assert phases == [expected_phase]
    assert observed == [{"method": "vispec", "reference_memory_policy": policy,
                         "reference_memory_phase": expected_phase,
                         "reference_calibration_group": "first3", "reference_producer_sources": {"driver": "bound-source"}}]


def test_larger_reference_cannot_change_calibrated_policy_runtime_or_sources():
    report = {key: {"marker": key} for key in (
        "reference_memory_policy", "reference_sources", "source_sha256", "processor_config", "config", "backend_flags",
        "dataset_sha256", "stop_ids", "pad_id", "attention_implementation", "repetition_penalty",
        "calibration_group", "diagnostic_observers")}
    report.update(environment={key: key for key in (
        "python", "torch", "transformers", "cuda", "hardware", "cpu_threads")},
        target={"repo_id": "target", "revision": "pinned"})
    matching_reference(report, copy.deepcopy(report))
    for field in ["reference_memory_policy", "reference_sources", "source_sha256", "dataset_sha256",
                  "stop_ids", "pad_id", "attention_implementation", "repetition_penalty",
                  "calibration_group", "diagnostic_observers"]:
        altered = copy.deepcopy(report)
        altered[field] = {}
        with pytest.raises(ValueError, match="Calibrated reference changed"):
            matching_reference(report, altered)
    altered = copy.deepcopy(report)
    altered["environment"]["cpu_threads"] = "unmatched"
    with pytest.raises(ValueError, match="runtime changed"):
        matching_reference(report, altered)


def test_reference_records_exact_bytes_and_rejects_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    file = root / "evidence.json"
    file.write_bytes(b'{"actual":true}\n')
    bound = reference(file, root)
    assert bound["path"] == "evidence.json" and bound["bytes"] == 16
    file.write_bytes(b'{"actual":false}\n')
    assert reference(file, root)["sha256"] != bound["sha256"]
    with pytest.raises(ValueError, match="inside the evidence root"):
        reference(file, tmp_path / "other")


def test_prior_calibration_replays_in_isolated_verifier_process_and_rechecks_report(tmp_path, monkeypatch):
    import subprocess
    report = tmp_path / "report.json"
    content = {"actual": "immutable", "calibration_group": "first3", "methods_requested": ["vispec", "eagle"]}
    report.write_text(json.dumps(content), encoding="utf-8")
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({"calibration_report": reference(report, tmp_path)}), encoding="utf-8")
    commands = []

    def checked(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout='{"passed":true}', stderr="")

    monkeypatch.setattr(subprocess, "run", checked)
    verified = {}
    assert check_prior_calibration(proof, tmp_path, verified) == content
    with pytest.raises(ValueError, match="complete selected method group"):
        check_prior_calibration(proof, tmp_path, group="recycling")
    assert verified == reference(proof, tmp_path)
    assert Path(commands[0][1]).name == "offload_methods_evidence.py"
    assert commands[0][-2:] == ["--proof", str(proof)]
    report.write_text('{"actual":"changed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="binding changed"):
        check_prior_calibration(proof, tmp_path)


def test_prior_proof_replacement_during_replay_is_rejected(tmp_path, monkeypatch):
    import subprocess
    proof = tmp_path / "proof.json"
    proof.write_text('{"original":true}', encoding="utf-8")

    def changed(command, **kwargs):
        proof.write_text('{"replacement":true}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout='{"passed":true}', stderr="")

    monkeypatch.setattr(subprocess, "run", changed)
    with pytest.raises(ValueError, match="changed during independent replay"):
        check_prior_calibration(proof, tmp_path)


@pytest.mark.parametrize("archived", [False, True])
def test_real_canonical_module_exports_loader_and_short_messages(tmp_path, archived):
    """Exercise the immutable runner API in a fresh namespace before any GPU."""
    repo = Path(__file__).resolve().parents[2]
    source = repo / "third_party/evidence-source-r15" if archived else repo
    if not (source / "full_batch runs/tools/diagnose_methods.py").is_file():
        pytest.skip("The independently extracted r15 snapshot is not present")
    code = textwrap.dedent('''
        import ast,json,sys
        from pathlib import Path
        from types import SimpleNamespace
        from PIL import Image
        sys.path.insert(0,sys.argv[1])
        import diagnose_offload as driver
        canonical,root=driver.load_canonical(Path(sys.argv[2]))
        import run_cell
        assert Path(run_cell.__file__).resolve().parent == root
        syntax=ast.parse(Path(driver.__file__).read_text())
        names={node.attr for node in ast.walk(syntax) if isinstance(node,ast.Attribute)
               and isinstance(node.value,ast.Name) and node.value.id=='canonical'}
        assert all(callable(getattr(canonical,name)) for name in names-{'SUPPORTED'})
        assert isinstance(canonical.SUPPORTED,set)
        folder=Path(sys.argv[3]); (folder/'images').mkdir()
        for index in range(2): Image.new('RGB',(2+index,3),(index,20,40)).save(folder/'images'/f'{index}.png')
        (folder/'mmspec.jsonl').write_text(''.join(json.dumps({'id':str(i),'image':f'{i}.png','prompt':f'question {i}'})+'\\n' for i in range(2)))
        samples,fingerprint=run_cell.load_samples(folder)
        assert len(samples)==2 and len(fingerprint)==64
        class Ready(Exception): pass
        prompts=[]
        def chat(messages,**kwargs):
            assert kwargs=={'tokenize':False,'add_generation_prompt':True}
            assert messages[1]['content'][0]=={'type':'image'}
            prompts.append(messages[1]['content'][1]['text'])
            return prompts[-1]
        def inputs(processor,text,images):
            assert text==['question 0','question 1'] and len(images)==2
            raise Ready()
        canonical.prepare_processor_inputs=inputs
        try:
            driver.short_runs(canonical,None,SimpleNamespace(apply_chat_template=chat),samples,None,0,{2},16)
        except Ready:
            pass
        else:
            raise AssertionError('Short preparation did not reach the frozen message path')
        assert 'torch' not in sys.modules
        print('actual canonical loader and short-message preparation passed')
    ''')
    result = subprocess.run([sys.executable, "-c", code, str(repo / "full_batch runs/tools"), str(source), str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
