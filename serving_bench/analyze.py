"""Summarize serving-benchmark runs into one table per question of the proposal.

Per cell: throughput (output tokens / makespan), speedup over the same-engine
baseline at the same resolution, load and subset, TTFT/TPOT/E2E percentiles,
achieved concurrency, accepted draft tokens per step, peak GPU memory, goodput
under the SLO (TTFT <= 2 s and TPOT <= 60 ms), exact agreement with the baseline
and a corruption scan. Batch-1 cells also get a 2,000-resample paired bootstrap CI.

usage: python analyze.py <results dir> [--csv out.csv]
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import statistics

SLO_TTFT, SLO_TPOT = 2.0, 0.060
DOUBLED = re.compile(r"\b(\w{2,})\s+\1\b", re.IGNORECASE)
STRAY = re.compile(r"addCriterion|<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>")
NON_LATIN = re.compile(r"[Ѐ-ӿ֐-ۿ฀-๿぀-ヿ一-鿿가-힯]")


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def key(meta_path):
    # results/<engine>/<method>/<res>/<mode>_<load>_<subset>_r<rep>.json
    parts = meta_path.split(os.sep)
    engine, method, res, leaf = parts[-4], parts[-3], parts[-2], parts[-1][:-5]
    mode, load, subset, rep = leaf.split("_")
    return engine, method, res, mode, load, subset, int(rep[1:])


def corrupted(text, base_text):
    """Flags damage the baseline answer does not have."""
    flags = []
    if len(DOUBLED.findall(text)) > len(DOUBLED.findall(base_text or "")):
        flags.append("doubled_word")
    if STRAY.search(text) and not STRAY.search(base_text or ""):
        flags.append("stray_token")
    if NON_LATIN.search(text) and not NON_LATIN.search(base_text or ""):
        flags.append("foreign_script")
    return flags


def summarize(path):
    run = json.load(open(path))
    recs = [r for r in run["records"] if r.get("tag") == "run"]
    ok = [r for r in recs if "error" not in r and r.get("n_out")]
    toks = sum(r["n_out"] for r in ok)
    span = run["makespan"]
    names = run["gauges"]["names"]
    series = run["gauges"]["series"]
    end = run.get("dispatch_end") or span
    running = [row[1] for row in series if row[1] is not None and row[0] <= end]
    d = run["metrics_delta"]
    if "vllm:spec_decode_num_drafts_total" in d and d["vllm:spec_decode_num_drafts_total"]:
        acc = d.get("vllm:spec_decode_num_accepted_tokens_total", 0) / d["vllm:spec_decode_num_drafts_total"]
    elif any(r.get("spec_verify_ct") for r in ok):
        acc = sum(r["n_out"] for r in ok) / sum(r["spec_verify_ct"] for r in ok if r.get("spec_verify_ct")) - 1
    else:
        acc = None
    good = [r for r in ok if r["ttft"] is not None and r["ttft"] <= SLO_TTFT
            and (r["tpot"] is None or r["tpot"] <= SLO_TPOT)]
    return {
        "n_req": len(recs), "n_err": len(recs) - len(ok), "tokens": toks, "makespan": span,
        "tok_s": toks / span if span else None, "req_s": len(ok) / span if span else None,
        "ttft_p50": pct([r["ttft"] for r in ok], 0.5), "ttft_p95": pct([r["ttft"] for r in ok], 0.95),
        "tpot_p50": pct([r["tpot"] for r in ok], 0.5), "tpot_p95": pct([r["tpot"] for r in ok], 0.95),
        "e2e_p50": pct([r["e2e"] for r in ok], 0.5), "e2e_p95": pct([r["e2e"] for r in ok], 0.95),
        "conc_mean": statistics.mean(running) if running else None,
        "accept_per_step": acc,
        "tokens_per_chunk": toks / max(1, sum(r.get("chunks") or 0 for r in ok)),
        "gpu_mem_peak_gib": max((g[1] for g in run["gpu_mem_mib"]), default=0) / 1024,
        "goodput_req_s": len(good) / span if span else None,
        "slo_met_frac": len(good) / len(ok) if ok else None,
        "cache_reset": run.get("cache_reset_status"),
        "_records": {(r["id"], r["turn"]): r for r in ok},
        "_gauge_names": names,
    }


def paired_bootstrap(run, base, n=2000, seed=0):
    """Batch-1 pooled speedup CI: resample questions, ratio of sum tokens / sum time."""
    ids = sorted({k[0] for k in run} & {k[0] for k in base})
    per = {}
    for qid in ids:
        rk = [k for k in run if k[0] == qid]
        per[qid] = (sum(run[k]["n_out"] for k in rk), sum(run[k]["e2e"] for k in rk),
                    sum(base[k]["n_out"] for k in rk if k in base), sum(base[k]["e2e"] for k in rk if k in base))
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        smp = [per[rng.choice(ids)] for _ in ids]
        t_r, s_r, t_b, s_b = (sum(x[i] for x in smp) for i in range(4))
        if s_r and s_b and t_b:
            vals.append((t_r / s_r) / (t_b / s_b))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def load(results_dir):
    """All cells -> (cells by key, one summary row per cell)."""
    cells = {}
    for path in glob.glob(os.path.join(results_dir, "*", "*", "*", "*.json")):
        try:
            cells[key(path)] = summarize(path)
        except Exception as e:
            print("skip", path, e)
    return cells, build_rows(cells)


def per_task(run_recs, base_recs):
    """Batch-1 per-task speedup (sum tokens / sum time) and tokens per streamed chunk."""
    out = {}
    for task in sorted({r["task"] for r in run_recs.values()}):
        keys = [k for k, r in run_recs.items() if r["task"] == task and k in base_recs]
        tr = sum(run_recs[k]["n_out"] for k in keys)
        sr = sum(run_recs[k]["e2e"] for k in keys)
        tb = sum(base_recs[k]["n_out"] for k in keys)
        sb = sum(base_recs[k]["e2e"] for k in keys)
        ch = sum(run_recs[k].get("chunks") or 0 for k in keys)
        out[task] = {"speedup": (tr / sr) / (tb / sb) if sr and sb and tb else None,
                     "tokens_per_chunk": tr / ch if ch else None, "n": len(keys)}
    return out


def build_rows(cells):
    rows = []
    for k, s in sorted(cells.items()):
        engine, method, res, mode, load, subset, rep = k
        base = cells.get((engine, "baseline", res, mode, load, subset, rep)) or \
            cells.get((engine, "baseline", res, mode, load, subset, 1))
        row = {"engine": engine, "method": method, "res": res, "mode": mode, "load": load,
               "subset": subset, "rep": rep}
        row.update({x: y for x, y in s.items() if not x.startswith("_")})
        if base and base["tok_s"]:
            row["speedup"] = s["tok_s"] / base["tok_s"]
            row["len_ratio"] = s["tokens"] / base["tokens"] if base["tokens"] else None
            shared = set(s["_records"]) & set(base["_records"])
            same = sum(s["_records"][x].get("text") == base["_records"][x].get("text") for x in shared)
            row["same_as_base"] = same / len(shared) if shared else None
            flagged = [x for x in shared if corrupted(s["_records"][x].get("text", ""),
                                                      base["_records"][x].get("text", ""))]
            row["corrupted_frac"] = len(flagged) / len(shared) if shared else None
            if mode == "closed" and load == "c1" and method != "baseline":
                row["speedup_ci_lo"], row["speedup_ci_hi"] = paired_bootstrap(s["_records"], base["_records"])
        rows.append(row)
    return rows


COLS = ["engine", "method", "res", "mode", "load", "subset", "rep", "n_req", "n_err", "tok_s",
            "speedup", "speedup_ci_lo", "speedup_ci_hi", "accept_per_step", "tokens_per_chunk", "conc_mean",
            "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95", "e2e_p95", "goodput_req_s", "slo_met_frac",
            "gpu_mem_peak_gib", "same_as_base", "corrupted_frac", "len_ratio", "cache_reset"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()
    cells, rows = load(args.results)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else ("" if v is None else str(v))
    print("\t".join(COLS))
    for r in rows:
        print("\t".join(fmt(r.get(c)) for c in COLS))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
