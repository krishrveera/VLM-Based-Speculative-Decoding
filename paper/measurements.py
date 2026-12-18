"""Recompute the systems paper's secondary analyses from checked-in traces.

Run with Python 3.10+ from any directory. No models, servers or GPUs required.
"""
from pathlib import Path
import csv
import json
import random
import re
import sys
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "serving_bench"))
from analyze import summarize  # Use the original client metrics and time boundary.

RESULTS = ROOT / "serving_bench/results_a100/results"
A6000 = ROOT / ("full_batch runs/campaigns/insomnia-20261130/"
                "verified-results-20261201T200033Z.csv")
PILOT = ROOT / "epd disaggregation/runs/specepd-custom-two/pilot.json"
AUDIT = ROOT / "mmspec_repro/runs/l4_test_600"
AUDIT_CSV = ROOT / "mmspec_repro/analysis/l4_test_600/summary_vs_greedy.csv"
HEADS = ROOT / "serving_bench/results_a100/MMSpec_res/results/Qwen2.5-VL-7B"
AUDITED = ("vispec", "eagle", "eagle2", "msd_e2e", "medusa", "pld", "lookahead", "sam",
           "recycling", "eagle3")
METHODS = ("baseline", "eagle3", "draft_text", "ngram", "suffix")
RATES = (.5, 1., 2., 3., 4., 6., 8.)
LOADS = (1, 4, 8, 16, 32)
BATCHES = (1, 2, 4, 8, 16)


def arrivals():
    """Re-score the same 400 requests at each load. Keep the original makespan."""
    data = {}
    for rate in RATES:
        schedule = None
        for method in METHODS:
            path = RESULTS / "vllm" / method / "default" / f"open_rate{rate}_open400_r1.json"
            with path.open(encoding="utf-8") as f:
                raw = json.load(f)
            rows = [r for r in raw["records"] if r["tag"] == "run"]
            assert len(rows) == 400 and all("error" not in r and r["n_out"] for r in rows)
            actual = sorted((r["scheduled"], r["id"], r["turn"]) for r in rows)
            if schedule is None:
                schedule = actual
            assert schedule == actual
            scores = {}
            for first in (1, 2, 4):
                for per_token in (40, 60, 80):
                    # A single-token response has no subsequent-token delay.
                    bins = [0] * 4
                    for r in rows:
                        late = r["ttft"] > first
                        slow = (r["tpot"] or 0) > per_token / 1000
                        bins[late + 2 * slow] += 1
                    scores[first, per_token] = (bins, bins[0] / raw["makespan"])
            ref = summarize(path)
            assert abs(scores[2, 60][1] - ref["goodput_req_s"]) < 1e-8
            data[method, rate] = dict(p95=ref["e2e_p95"], scores=scores,
                                      goodput=scores[2, 60][1], bins=scores[2, 60][0])
    return data


def closed(engine, method, users, res="default", rep=1):
    subset = "all" if res == "default" else "half"
    path = RESULTS / engine / method / res / f"closed_c{users}_{subset}_r{rep}.json"
    result = summarize(path)
    assert not result["n_err"]
    return result["tok_s"], result["accept_per_step"]


def static():
    with A6000.open(encoding="utf-8") as f:
        rows = {(r["method"], int(r["batch_size"])): r for r in csv.DictReader(f)}
    assert len(rows) == 50
    return rows


def epd():
    with PILOT.open(encoding="utf-8") as f:
        return json.load(f)["cells"]


def research_run(directory, name):
    """MMSpec writes one JSON line per question."""
    with (directory / f"{name}-temperature-0.jsonl").open(encoding="utf-8") as f:
        rows = (json.loads(line) for line in f if line.strip())
        return {r["question_id"]: r["choices"][0] for r in rows}


def bootstrap(directory, names, pairs=(), resamples=2000):
    """Pooled tokens/s over pure greedy, with 95% paired bootstrap intervals over questions.

    Follows mmspec_repro/tools/analyze_runs.py: seed 0, the same resamples for every
    method, percentile bounds. A name ending in * also times vision preparation, which
    MSD's own timer leaves out.
    """
    greedy = research_run(directory, "baseline_greedy")
    questions = sorted(greedy)

    def totals(run, vision=False):
        tokens = [sum(run[q]["new_tokens"]) for q in questions]
        seconds = [sum(run[q]["wall_time"]) + (sum(run[q].get("embed_prep_time", [0])) if vision else 0)
                   for q in questions]
        return tokens, seconds

    def rate(run, idx):
        tokens, seconds = run
        return sum(tokens[i] for i in idx) / sum(seconds[i] for i in idx)

    def bounds(values):
        values = sorted(values)
        return values[int(.025 * len(values))], values[int(.975 * len(values)) - 1]

    runs = {}
    for name in names:
        run = research_run(directory, name.rstrip("*"))
        assert sorted(run) == questions
        runs[name] = totals(run, name.endswith("*"))
    base = totals(greedy)
    n = len(questions)
    random.seed(0)
    samples = [[random.randrange(n) for _ in range(n)] for _ in range(resamples)]
    base_rates = [rate(base, idx) for idx in samples]
    draws, out = {}, {}
    for name, run in runs.items():
        draws[name] = [rate(run, idx) / b for idx, b in zip(samples, base_rates)]
        out[name] = (rate(run, range(n)) / rate(base, range(n)), *bounds(draws[name]))
    for a, b in pairs:
        out[a, b] = (out[a][0] - out[b][0], *bounds([x - y for x, y in zip(draws[a], draws[b])]))
    return out


def flags(directory, names):
    """Share of answers with suspected mid-answer corruption, by the analyze_runs.py rules."""
    safe = {"that", "had", "is", "the", "very", "bye", "no", "yes", "ha", "so", "many", "far",
            "long", "more", "again", "really", "what", "on"}
    doubled = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.I)
    script = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]+")  # CJK and kana absent from greedy
    ends = (".", "!", "?", '"', ")", "*", "`", "'", ":")
    greedy = research_run(directory, "baseline_greedy")
    out = {}
    for name in names:
        run, flagged = research_run(directory, name), 0
        for q, reference in greedy.items():
            ref = " ".join(reference["turns"])
            bad = False
            for turn in run[q]["turns"]:
                # A stray token after a finished sentence is trailing debris, not corruption.
                if any(not turn[:x.start()].rstrip().endswith(ends)
                       for x in re.finditer("addCriterion", turn)):
                    bad = True
                pairs = list(doubled.finditer(turn))
                if (any(x.group(1).lower() not in safe for x in pairs)
                        and not any(x.group(0) in ref for x in pairs)):
                    bad = True
                if any(chunk not in ref for chunk in script.findall(turn)):
                    bad = True
            flagged += bad
        out[name] = flagged / len(greedy)
    return out


def audit():
    """The MMSpec audit on the L4: published speedups, ours with intervals, and flag rates."""
    with AUDIT_CSV.open(encoding="utf-8") as f:
        published = {r["method"]: float(r["paper_speedup"]) for r in csv.DictReader(f)
                     if r["topic"] == "Overall" and r["paper_speedup"]}
    return published, bootstrap(AUDIT, AUDITED + ("msd_e2e*",)), flags(AUDIT, AUDITED)


def heads():
    """Research-code heads on the A100 with 300 questions at low and high image budgets."""
    return {res: bootstrap(HEADS / f"mmspec_test_half_{res}", ("eagle", "eagle2", "vispec"),
                           pairs=[("eagle", "vispec")])
            for res in ("low", "high")}


def report():
    runs = arrivals()
    print("Reanalysis of recorded runs. No extrapolated load points.")
    print("\nAt 8 requests/s: pass, TTFT only missed, TPOT only missed, both missed")
    for m in METHODS:
        s = runs[m, 8]
        print(f"{m:12} {s['bins']}   {s['goodput']:.2f} req/s")
    print("\nSLO sensitivity at 8 requests/s, goodput in requests/s")
    print("TTFT(s) TPOT(ms)", *(f"{m:>11}" for m in METHODS))
    for (t, p) in runs["baseline", 8]["scores"]:
        values = [runs[m, 8]["scores"][t, p][1] for m in METHODS]
        print(f"{t:7} {p:8}", *(f"{v:11.2f}" for v in values))
    print("\nDefault resolution: first-run speedups across 1/4/8/16/32 users, MAT range")
    for engine, methods in (("vllm", METHODS[1:]), ("sglang", ("eagle1", "eagle3_tree", "ngram"))):
        base = [closed(engine, "baseline", u)[0] for u in LOADS]
        for m in methods:
            results = [closed(engine, m, u) for u in LOADS]
            mat = [a for _, a in results]
            print(f"{engine:7} {m:12}", *[f"{t/b:.2f}" for (t, _), b in zip(results, base)],
                  f"  {min(mat):.3f}-{max(mat):.3f}")
    print("\nStatic cohorts: mean active rows and fraction of draft time to save for parity")
    rows = static()
    for m in ("eagle", "vispec", "msd"):
        r = rows[m, 16]
        # Holding emitted tokens and all non-draft costs fixed, T_new = T * speedup.
        delta = float(r["elapsed_s"]) * (1 - float(r["speedup_vs_same_batch_greedy"]))
        print(f"{m:10} {float(r['mean_active_requests_per_decode_forward']):.2f} rows"
              f"  {delta:.1f}s   {delta/float(r['draft_time_s']):.1%} of draft time")
    print("\nBurst: total draft queue wait, median TTFT, median second-wave TTFT (ms)")
    cells = epd()
    for mode in ("C", "D"):
        burst = cells[mode + "-burst"]
        r = burst["summary"]
        print(mode, f"{r['draft_queue_ms']:.2f}", f"{r['ttft_ms']:.2f}",
              f"{r['waves'][1]['ttft_ms']:.2f}")
        wave = [x for x in burst["requests"] if x["scheduled_s"] == r["waves"][1]["offset_s"]]
        assert len(wave) == 8 and abs(median(x["ttft_ms"] for x in wave) - r["waves"][1]["ttft_ms"]) < .01
    for k in ("draft_queue_ms", "ttft_ms"):
        print(k, f"{cells['D-burst']['summary'][k] / cells['C-burst']['summary'][k] - 1:+.1%}")
    print("\nL4 audit: published speedup, ours [95% interval], mid-answer flags")
    published, speed, flagged = audit()
    for m in AUDITED:
        name = m + "*" if m == "msd_e2e" else m
        print(f"{m:10} {published[m]:.2f}  {speed[name][0]:.2f} [{speed[name][1]:.2f}, "
              f"{speed[name][2]:.2f}]  {flagged[m]:.1%}")
    print("MSD on its own timer, without vision preparation: "
          "{:.2f} [{:.2f}, {:.2f}]".format(*speed["msd_e2e"]))
    print("\nResearch heads on the A100: speedup [95% interval], then EAGLE-1 minus ViSpec")
    for res, r in heads().items():
        print(res, *(f"{m} {r[m][0]:.2f} [{r[m][1]:.2f}, {r[m][2]:.2f}]"
                     for m in ("eagle", "eagle2", "vispec")),
              "difference {:+.3f} [{:+.3f}, {:+.3f}]".format(*r["eagle", "vispec"]))


if __name__ == "__main__":
    report()
