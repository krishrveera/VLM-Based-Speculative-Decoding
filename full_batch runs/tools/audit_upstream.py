"""Locate concrete single-request assumptions at the pinned commit without importing it."""
import argparse
import json
import subprocess
from pathlib import Path

PIN = "290486861eabd746075ca776adb66175636c1fc0"
CHECKS = {
    "vispec": ("method/vispec/spec_model_ours.py", "candidates = draft_tokens[0, retrieve_indices]"),
    "eagle": ("method/eagle/spec_model.py", "candidates = draft_tokens[0, retrieve_indices]"),
    "eagle2": ("method/eagle2/spec_model.py", "candidates = draft_tokens[0, retrieve_indices]"),
    "eagle3": ("method/eagle3/spec_model.py", "candidates = draft_tokens[0, retrieve_indices]"),
    "medusa": ("method/medusa/spec_model_medusa.py", "candidates = draft_tokens[0, retrieve_indices]"),
    "msd": ("method/msd/ea_model.py", "candidates = draft_tokens[0, retrieve_indices]"),
    "lookahead": ("method/lookahead/spec_model_lookahead.py", "self.lookahead_cache.hier_get(input_ids[0].tolist()"),
    "recycling": ("method/recycling/spec_model_recycling.py", "assert input_ids.shape[0] == 1"),
    "pld": ("method/pld/spec_model_pld.py", "assert input_ids.shape[0] == 1"),
    "sam": ("method/sam/spec_model_sam.py", "assert input_ids.shape[0] == 1"),
}


def audit(root):
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != PIN:
        raise ValueError(f"Expected {PIN}, got {actual}")
    results = {}
    for method, (file, anchor) in CHECKS.items():
        lines = (root / file).read_text(encoding="utf-8").splitlines()
        matches = [{"line": n, "text": line.strip()} for n, line in enumerate(lines, 1) if anchor in line]
        if not matches:
            raise ValueError(f"Audit anchor missing for {method}")
        results[method] = {"file": file, "evidence": matches,
                           "status": "port_implemented_gpu_validation_pending" if method == "pld" else "blocked",
                           "blocker": "Request-local proposal state, KV cursors, verification and stopping must be ported; upstream evaluator alone cannot batch."}
    return {"commit": actual, "methods": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.upstream)
    if args.out:
        from artifacts import atomic_json
        atomic_json(args.out, result)
    print(json.dumps(result, indent=2))
