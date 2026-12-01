"""CPU reproduction of the pinned upstream verifier on bound failing proposals.

Uses synthetic logits whose argmax reproduces the saved committed-token sequence.
It proves the verifier defect for identical inputs, not that a separate upstream
model run would emit these same logits or build the same global cache history.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import textwrap


UPSTREAM = "290486861eabd746075ca776adb66175636c1fc0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--runtime-source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    from lookahead_full_replay import validate_proof
    import torch

    revision = subprocess.check_output(
        ["git", "-C", str(args.upstream_root), "rev-parse", "HEAD"], text=True).strip()
    assert revision == UPSTREAM
    source = args.upstream_root / "method/lookahead/spec_model_lookahead.py"
    subprocess.run(["git", "-C", str(args.upstream_root), "diff", "--quiet", "HEAD", "--",
                    "method/lookahead/spec_model_lookahead.py"], check=True)
    lines = source.read_text().splitlines(keepends=True)
    first = next(i for i, line in enumerate(lines) if line.strip() == "accepted_tokens_list = []")
    last = next(i for i, line in enumerate(lines[first:], first)
                if line.strip() == "valid_path_indices = valid_path_indices[:len(accepted_tokens_list)]")
    block = textwrap.dedent("".join(lines[first:last + 1]))
    upstream_code = compile(block, str(source), "exec")
    frozen_tools = args.runtime_source / "full_batch runs/tools"
    for name in ("core.py", "lookahead_adapter.py"):
        assert (tools / name).read_bytes().replace(b"\r\n", b"\n") == (
            frozen_tools / name).read_bytes().replace(b"\r\n", b"\n")
    spec = importlib.util.spec_from_file_location("frozen_lookahead_adapter", frozen_tools / "lookahead_adapter.py")
    adapter_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter_module)
    adapter = adapter_module.LookaheadAdapter.__new__(adapter_module.LookaheadAdapter)
    result = {"schema_version": 1, "diagnostic_only": True, "upstream_revision": revision,
              "upstream_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "verifier_source_lines": [first + 1, last + 1],
              "logits_origin": "synthetic CPU logits consistent with saved committed argmax tokens; original logits were not recorded",
              "claim": "Pinned upstream verification selects the same invalid storage-order path for the same proposal and argmax sequence.",
              "not_claimed": "A separately executed upstream model/global-cache run reproduces these exact logits or proposals.",
              "cases": []}
    for batch in (1, 2):
        cell = args.evidence_root / f"results/batch_{batch}/fdb79e62ea78c449/full/lookahead"
        proof_path = args.evidence_root / f"results/analysis/lookahead_ancestry/fdb79e62ea78c449/batch_{batch}/full.json"
        verdict = validate_proof(cell, proof_path, args.evidence_root)
        assert verdict["status"] == "correctness_failure", verdict
        failure = verdict["failure"]
        tokens, committed = failure["tree_tokens"], failure["committed_tokens"]
        predictions = committed + [0] * (len(tokens) - len(committed))
        logits = torch.zeros((1, len(tokens), max(tokens + predictions) + 1))
        logits[0, torch.arange(len(tokens)), torch.tensor(predictions)] = 1
        scope = {"torch": torch, "logits": logits, "draft_ids": tokens[1:], "full_len": len(tokens)}
        exec(upstream_code, scope)
        tree = type("Tree", (), {"tokens": torch.tensor(tokens)})()
        port_tokens, accepted, port_path = adapter.verify(tree, predictions)
        assert scope["accepted_tokens_list"] == port_tokens == committed
        assert scope["valid_path_indices"] == port_path == failure["used_path"]
        node = failure["offending_node"]
        visible = [i for i, value in enumerate(failure["tree_mask"][node]) if value]
        assert visible != port_path[:port_path.index(node) + 1]
        result["cases"].append({"batch_size": batch, "proof_sha256": verdict["proof_sha256"],
            "request_id": failure["request_id"], "turn_index": failure["turn_index"],
            "round_index": failure["round_index"], "proposal_tokens": tokens,
            "argmax_tokens": predictions, "upstream_emitted_tokens": scope["accepted_tokens_list"],
            "upstream_selected_path": scope["valid_path_indices"], "port_accepted_draft_tokens": accepted,
            "port_matches_upstream": True, "offending_node": node,
            "actual_visible_ancestors": visible, "required_ancestors": port_path[:port_path.index(node) + 1],
            "invalid_used_ancestry_reproduced": True})
    result["passed"] = True
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
    print(json.dumps({"passed": True, "cases": len(result["cases"]),
                      "source_lines": result["verifier_source_lines"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
