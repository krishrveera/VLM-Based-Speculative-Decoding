"""Rebuild summaries and matched same-batch comparisons from complete raw cohorts."""
import argparse
import csv
import json
from pathlib import Path

from artifacts import RunStore, atomic_json, digest, summarize


def collect(root):
    output = []
    for plan_path in sorted(root.glob("batch_*/*/full/*/plan.json")):
        directory = plan_path.parent
        status_file = directory / "status.json"
        if not status_file.exists() or json.loads(status_file.read_text())["status"] != "completed":
            continue
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        store = RunStore(directory, plan["identity"], plan["cohorts"])
        records = store.completed()
        if len(records) != len(plan["cohorts"]):
            raise ValueError(f"Missing completed cohorts: {directory}")
        summary = summarize(records.values())
        atomic_json(directory / "summary.json", summary)
        identity = plan["identity"]
        comparable = {k: v for k, v in identity.items() if k != "method"}
        # Both dataset fingerprint and exact cohort plan must match.
        compare_key = digest({"identity": comparable, "cohorts": plan["cohorts"]})
        turns = {(q["question_id"], t["turn_index"]): t for r in records.values()
                 for q in r["questions"] for t in q["turns"]}
        output.append({"method": identity["method"], "batch_size": identity["batch_size"],
                       "hardware_config_id": directory.parents[1].name,
                       "source": str(directory.relative_to(root)), "comparison_key": compare_key,
                       **summary, "_turns": turns})
    greedy = {r["comparison_key"]: r for r in output if r["method"] == "greedy"}
    for row in output:
        baseline = greedy.get(row["comparison_key"])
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
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    rows = collect(args.root)
    atomic_json(args.root / "analysis" / "matrix.json", {"complete_cells": len(rows), "rows": rows})
    if rows:
        with (args.root / "analysis" / "matrix.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Rebuilt {len(rows)} complete GPU cells. Missing cells are not zero-throughput measurements.")
