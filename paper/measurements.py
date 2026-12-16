"""Recompute the systems paper's secondary analyses from checked-in traces.

Run with Python 3.10+ from any directory. No models, servers or GPUs required.
"""
from pathlib import Path
import csv
import json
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


if __name__ == "__main__":
    report()
