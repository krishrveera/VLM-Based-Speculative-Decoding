"""Verify decisions and prefix continuity on the private Volume. Output counts only."""
from pathlib import Path
import json
from statistics import median


def audit(key, cell, decisions, tokens, baseline=None):
    versions, last_draft, skipped, ever = {}, {}, set(), set()
    resumed = full_switch = 0
    for d in decisions:
        qid = d["id"]
        length = versions.get(qid, 1)
        assert length == d["prefix"]
        assert d["draft"] == (key.startswith("C-") or d["images"] < 2)
        if d["draft"]:
            if qid in last_draft:
                assert d["feature_rows"] == length - last_draft[qid]
            if qid in skipped:
                resumed += 1
                full_switch += qid in last_draft
                skipped.remove(qid)
            last_draft[qid] = length
        else:
            skipped.add(qid)
            ever.add(qid)
        versions[qid] = length + d["emitted"]
    rows = cell["requests"]
    assert all(versions[r["id"]] == r["tokens"] == len(tokens[r["id"]]) for r in rows)
    assert resumed == cell["summary"]["resumed"]
    result = dict(checked=len(decisions), skipped_requests=len(ever), resumed=resumed,
                  draft_skip_draft=full_switch, median_post_encode_ms=median(
                      r["ttft_ms"]-r["queue_ms"]-r["encode_ms"] for r in rows))
    if baseline is not None:
        changed = {i for i in tokens if tokens[i] != baseline[i]}
        assert len(changed) == cell["vs_C"]["changed"]
        result.update(changed_with_skip=len(changed & ever), changed_without_skip=len(changed - ever))
        # Distinguish an ordinary-step divergence from later differences on resumption.
        phases = {}
        for qid in changed:
            a, b = baseline[qid], tokens[qid]
            first = next((j for j, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), None)
            phase = "length"
            if first is not None:
                phase = "prefill"
                prior_skip = False
                for step in decisions:
                    if step["id"] != qid:
                        continue
                    if step["prefix"] <= first < step["prefix"] + step["emitted"]:
                        phase = ("ordinary" if not step["draft"] else
                                 "draft_after_skip" if prior_skip else "draft_before_skip")
                        break
                    prior_skip |= not step["draft"]
            phases[phase] = phases.get(phase, 0) + 1
        result["first_change_phase_D"] = phases
    return result


def main(run_id):
    import modal
    volume = modal.Volume.from_name("specepd-results-v1")

    def read(name):
        return json.loads(b"".join(volume.read_file(f"/{run_id}/{name}.json")))

    report = {}
    for key, cell in read("pilot")["cells"].items():
        data = read(key)
        baseline = read("C" + key[1:])["ids"] if key.startswith("D-") else None
        report[key] = audit(key, cell, data["decisions"], data["ids"], baseline)
    folder = Path(__file__).parent / "runs" / run_id
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
