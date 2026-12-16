"""Regenerate one run's Markdown tables from the compact pilot.json."""

import json
import sys
from pathlib import Path
from statistics import median


TRACES = ("light", "busy", "burst")
LATENCIES = ("ttft_ms", "tpot_ms", "e2e_ms")
NA = "unavailable"


def fmt(value):
    return NA if value is None else f"{value:.2f}"


def pct(value):
    return NA if value is None else f"{100 * value:.1f}%"


def table(out, title, columns, rows):
    if not rows:
        return
    out.extend([f"## {title}", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])
    for row in rows:
        out.append("| " + " | ".join(NA if x is None else str(x) for x in row) + " |")
    out.append("")


def gate(a, b):
    """Require the same completed prompts, verified placement and equal outputs."""
    if not a or not b:
        return "incomplete pair"
    if (a.get("topology") != b.get("topology")
            or a.get("profile", {}).get("mapping") != b.get("profile", {}).get("mapping")):
        return "different topologies"
    left = a.get("profile", {}).get("observed_uuids", {})
    right = b.get("profile", {}).get("observed_uuids", {})
    roles = set(a.get("profile", {}).get("mapping", {}))
    if not roles or set(left) != roles or left != right or len(set(left.values())) != len(roles):
        return "device placement unmatched or unverified"
    for cell in (a, b):
        s, p = cell["summary"], cell.get("profile", {})
        if s["failed"] or not s["successful"] or s["successful"] != len(cell["requests"]):
            return "incomplete requests"
        if not s["tokens_s"]:
            return "invalid timing"
        if p.get("encoder_images") != s["successful"] or p.get("local_image_calls") != 0:
            return "cold encoding unverified"
    if [r["id"] for r in a["requests"]] != [r["id"] for r in b["requests"]]:
        return "different requests"
    if (not b["profile"].get("draft_calls") or not b["profile"].get("verify_calls")
            or not b["summary"].get("spec_verify_ct")):
        return "drafting unverified"
    check = b.get("comparison", {})
    if not check.get("match") or check.get("checked") != len(a["requests"]):
        return "output mismatch or unchecked"


def render(pilot):
    cells, warm = pilot.get("cells", {}), pilot.get("warmups", {})
    out = [f"# SpecEPD run `{pilot['run_id']}`", "",
           f"Topology — {pilot.get('topology', NA)}. One pass per measured cell. "
           "C and D are unmeasured.", ""]
    checks, diagnostics, metrics, ratios, waves, profiles, timings = [], [], [], [], [], [], []
    warm_issue = gate(warm.get("A"), warm.get("B"))
    for mode, cell in warm.items():
        s = cell["summary"]
        if not (s.get("distinct") and s.get("pair_match")):
            warm_issue = "image or concurrency check failed"
        checks.append([mode, s["successful"], s["failed"], s.get("distinct"), s.get("pair_match"),
                       cell.get("comparison", {}).get("match") if mode == "B" else "reference"])
        p = cell.get("profile", {})
        diagnostics.append([mode, s["tokens"], fmt(s["elapsed_s"]), fmt(s["ttft_ms"]),
                            fmt(s["tpot_ms"]), fmt(s["e2e_ms"]), pct(s["cap_fraction"]),
                            p.get("encoder_images"), p.get("local_image_calls"),
                            (s.get("pair_divergence") or {}).get("index", "—")])

    for trace in TRACES:
        a, b = [cells.get(f"{mode}-{trace}") for mode in "AB"]
        for mode, cell in zip("AB", (a, b)):
            key = f"{mode}-{trace}"
            if not cell:
                metrics.append([key, "unmeasured"] + ["—"] * 9)
                continue
            s, p = cell["summary"], cell.get("profile", {})
            metrics.append([key, s["successful"], s["failed"], s["tokens"], fmt(s["elapsed_s"]),
                            fmt(s["tokens_s"]), *(fmt(s[k]) for k in LATENCIES),
                            pct(s["cap_fraction"]), s["bundled"]])
            for w in s.get("waves", []):
                waves.append([key, w["wave"], fmt(w["scheduled_s"] * 1000), w["successful"],
                              fmt(w["ttft_ms"]), fmt(w["max_ttft_ms"]), w["overlap"]])
            gaps = p.get("gaps_ms") or []
            gap_stats = " / ".join(fmt(f(gaps)) for f in (min, median, max)) if gaps else NA
            profiles.append([key, p.get("encoder_images"), p.get("encoder_calls"),
                             p.get("local_image_calls"), pct(p.get("encoder_busy_fraction")),
                             gap_stats, p.get("draft_calls"), p.get("verify_calls"),
                             s.get("spec_num_proposed_drafts"), s.get("spec_num_correct_drafts")])
            for phase, batches in p.get("timings_ms", {}).items():
                timings.append([key, phase, ", ".join(
                    f"{n} → {fmt(v['median'])} ({v['n']})"
                    for n, v in sorted(batches.items(), key=lambda pair: int(pair[0]))
                )])
        issue = gate(a, b) or (f"warmup {warm_issue}" if warm_issue else None)
        if issue:
            ratios.append([trace, issue, "—", "—", "—", "—"])
        else:
            sa, sb = a["summary"], b["summary"]
            deltas = [f"{sb[k]-sa[k]:+.2f}" if None not in (sa[k], sb[k]) else NA for k in LATENCIES]
            ratios.append([trace, f"{sa['successful']} matched, zero failures",
                           f"{sb['tokens_s'] / sa['tokens_s']:.3f}×", *deltas])

    table(out, "Warmup", ["Mode", "OK", "Failed", "Distinct captions", "Solo = concurrent", "Matches A"], checks)
    table(out, "Warmup diagnostics only", ["Mode", "Tokens", "Seconds", "TTFT ms", "TPOT ms", "E2E ms",
                                          "128 tokens", "Images on E", "Local image calls",
                                          "First solo vs concurrent difference (zero-based)"], diagnostics)
    if diagnostics:
        out.extend(["Warmup medians include first-use costs. The image count includes any encoder health "
                    "probes observed in the interval. These requests are excluded from the measured cells.", ""])
    table(out, "Measured cells", ["Cell", "OK", "Failed", "Tokens", "Seconds", "Tokens/s", "TTFT ms",
                                  "TPOT ms", "E2E ms", "128 tokens", "Bundled requests"], metrics)
    out.extend(["Throughput includes partial emissions and spans the first submission to the last completion, "
                "including burst gaps. Latencies are medians of successful requests. Bundled chunks limit "
                "token timing resolution. TPOT excludes single-token responses.", ""])
    table(out, "Matched comparisons", ["Trace", "Eligibility", "Throughput B/A", "TTFT B−A ms",
                                      "TPOT B−A ms", "E2E B−A ms"], ratios)
    comparisons = []
    for trace in ("warmup", *TRACES):
        cell = warm.get("B") if trace == "warmup" else cells.get("B-" + trace)
        comparison = (cell or {}).get("comparison", {})
        if "changed" not in comparison:
            continue
        first = comparison.get("first_divergence") or {}
        checked = comparison["checked"]
        comparisons.append([trace, checked, checked - comparison["changed"], first.get("id", "—"),
                            first.get("index", "—"), " / ".join(map(str, first.get("lengths", []))) or "—",
                            " / ".join(r["type"] for r in first.get("finish_reasons", [])) or "—"])
    table(out, "Token IDs and finish reasons", ["Trace", "Pairs checked", "Exact", "First changed request",
          "Zero-based index", "Length A / B", "Finish A / B"], comparisons)
    if pilot.get("target_check"):
        table(out, "Held-out target check", ["Image", "First index", "Emitted argmax A / B",
              "Same argmax", "Same top two", "Top-two margins A / B", "Same mRoPE position"], [
            [info["id"], info.get("first_index"), " / ".join(map(str, info.get("argmax_emitted", []))) or NA,
             info.get("same_target_argmax"), info.get("same_top_two"),
             " / ".join(f"{m:.5f}" for m in info.get("top_two_margins", [])) or NA, info.get("equal_mrope")]
            for info in pilot["target_check"]])
    table(out, "Burst waves", ["Cell", "Wave", "Scheduled ms", "OK", "Median TTFT ms",
                              "Max TTFT ms", "Overlapping arrivals"], waves)
    if waves:
        out.extend(["Overlap counts submissions during an earlier wave's first-to-last streamed token interval. "
                    "Zero overlapping arrivals means the burst did not demonstrate decode contention.", ""])
    table(out, "Execution evidence", ["Cell", "Images", "Encoder calls", "Local image calls", "Encoder busy",
                                     "Gap min / median / max ms", "Draft calls", "Verify calls",
                                     "Proposed tokens", "Accepted drafts"], profiles)
    table(out, "Observed timing by phase", ["Cell", "Phase", "Batch size → median ms (samples)"], timings)
    copy = pilot.get("copy_probe", {})
    table(out, "One-way copy microbenchmark", ["Shape", "Type", "Bytes", "Median µs"], [
        [" × ".join(map(str, row["shape"])), row["dtype"], row["bytes"], fmt(1000 * row["median_ms"])]
        for row in copy.get("samples", [])])
    if copy.get("samples"):
        out.extend(["Ten synchronized device-to-device copies after one warmup. The payload uses an observed "
                    "B-light feature shape. This omits RPC, state management, drafting, return and verification.", ""])
    return "\n".join(out)


def write(path):
    path = Path(path)
    content = render(json.loads((path / "pilot.json").read_text(encoding="utf-8")))
    output = path / "summary.md"
    output.write_text(content, encoding="utf-8")
    return output


if __name__ == "__main__":
    print(write(sys.argv[1]))
