"""Publish exact, hash-bound trace excerpts; this does not grant correctness admission."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference(path, root):
    return {"path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def extract(root, verified_path):
    verified = read(verified_path)
    rows = [row for row in verified["rows"] if row["batch_size"] == 2]
    sources = {row["method"]: (root / row["source"]).parent.parent / "smoke" / row["method"] for row in rows}
    sources["lookahead"] = root / "results/batch_2/fdb79e62ea78c449/smoke/lookahead"
    assert len(sources) == 11
    output = []
    for method, directory in sorted(sources.items()):
        files = sorted(directory.glob("cohort_*.json"))
        assert files, (method, "missing raw trace")
        events, first = [], None
        for path in files:
            raw = read(path)
            source = reference(path, root)
            if first is None:
                first = raw
            for index, event in enumerate(raw["trace"]):
                events.append({"source": source, "trace_index": index, "event": event})
        prefill = next(row for row in events if row["event"]["phase"] == "prefill")
        shared = next(row for row in events if row["event"]["phase"] in {"decode", "verify"}
                      and row["event"]["active_sequence_count"] == 2)
        unequal = next((row for row in events if row["event"]["phase"] == "verify"
                        and row["event"]["active_sequence_count"] == 2
                        and len({request["accepted"] for request in row["event"]["requests"]}) > 1), None)
        retired = next(row for row in events if row["source"] == shared["source"]
                       and row["event"]["turn_index"] == shared["event"]["turn_index"]
                       and row["event"]["phase"] in {"decode", "verify"}
                       and row["event"]["active_sequence_count"] == 1)
        ids = shared["event"]["request_ids"]
        assert len(ids) == len(set(ids)) == 2 and shared["event"]["input_shape"][0] == 2
        assert prefill["event"]["request_ids"] == ids
        assert len(set(prefill["event"]["prompt_lengths"])) == 2
        assert len({question["image_sha256"] for question in first["questions"]}) == 2
        if method != "greedy":
            assert unequal is not None, (method, "no unequal accepted lengths observed")
        output.append({"method": method, "batch_size": 2,
                       "correctness_scope": "Trace excerpts establish batching only. Lookahead full runs failed ancestry checks."
                       if method == "lookahead" else "Admission comes from the separately verified smoke/pilot/full evidence, not these excerpts.",
                       "raw_plan": reference(directory / "plan.json", root),
                       "raw_cohorts": [reference(path, root) for path in files],
                       "first_cohort_requests": [{"request_id": q["question_id"], "image_sha256": q["image_sha256"],
                                                  "first_turn_output_tokens": q["turns"][0]["new_tokens"],
                                                  "first_turn_finish_reason": q["turns"][0]["finish_reason"]}
                                                 for q in first["questions"]],
                       "prefill": prefill, "shared_target_forward": shared,
                       "unequal_accepted_lengths": unequal, "after_request_retirement": retired})
    return {"schema_version": 1, "kind": "exact_batch2_trace_excerpts",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "evidence_root": str(root), "performance_measurements": False,
            "new_correctness_admission": False,
            "selection": "First shared decode/verify, first unequal accepted-prefix event, and first one-request forward in the same source cohort/turn after retirement. Exact original events are copied with indices and file hashes.",
            "verified_results": {"path": str(verified_path), "sha256": hashlib.sha256(verified_path.read_bytes()).hexdigest()},
            "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "methods": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("verified_results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = extract(args.evidence_root.resolve(), args.verified_results.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"methods": len(result["methods"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
