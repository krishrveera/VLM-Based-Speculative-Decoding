"""Markdown tables for the paper from every experiment in the repo.

Sources: serving benchmark results (vLLM / SGLang), the L4 batch-1 reproduction
(mmspec_repro), the A6000 static-batching sweep (full_batch runs) and the MMSpec
paper's own numbers (carried in the reproduction summary).

usage: python report_tables.py <serving results dir> <out.md>
"""
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L4 = os.path.join(REPO, "mmspec_repro/analysis/l4_test_600/summary_vs_greedy.csv")
A6000 = glob.glob(os.path.join(REPO, "full_batch runs/campaigns/insomnia-20261130/verified-results-*.csv"))
CONC = [1, 4, 8, 16, 32]
NAMES = {"eagle3": "EAGLE-3", "draft_text": "Text-only drafter (Qwen2.5-0.5B)", "suffix": "Suffix decoding",
         "ngram": "N-gram (prompt lookup)", "eagle1": "EAGLE-1 (MMSpec draft)", "eagle3_tree": "EAGLE-3, tree",
         "baseline": "No speculation"}
TASKS = [("general vqa", "General VQA"), ("text vqa", "Text VQA"), ("chart understanding", "Chart QA"),
         ("image captioning", "Captioning"), ("complex reasoning pro", "Reasoning"),
         ("multi-turn conversation", "Multi-turn")]
f2 = lambda v: "–" if v is None else f"{v:.2f}"


def row(rows, **kw):
    return next((r for r in rows if all(r.get(k) == v for k, v in kw.items())), None)


def q1(rows, engine="vllm", methods=("eagle3", "draft_text", "suffix", "ngram")):
    out = [f"| Users | No speculation (tok/s) | " + " | ".join(NAMES[m] for m in methods) + " |",
           "|---|---|" + "---|" * len(methods)]
    for c in CONC:
        b = row(rows, engine=engine, method="baseline", res="default", mode="closed", load=f"c{c}", subset="all", rep=1)
        cells = []
        for m in methods:
            r = row(rows, engine=engine, method=m, res="default", mode="closed", load=f"c{c}", subset="all", rep=1)
            if not r or r.get("speedup") is None:
                cells.append("–")
                continue
            ci = f" [{f2(r['speedup_ci_lo'])}–{f2(r['speedup_ci_hi'])}]" if r.get("speedup_ci_lo") else ""
            cells.append(f"{f2(r['speedup'])}x{ci}")
        out.append(f"| {c} | {b['tok_s']:.0f} | " + " | ".join(cells) + " |" if b else f"| {c} | – | " + " | ".join(cells) + " |")
    acc = [row(rows, engine=engine, method=m, res="default", mode="closed", load="c1", subset="all", rep=1) for m in methods]
    out.append("| Accepted tokens / step | – | " + " | ".join(f2((a or {}).get("accept_per_step")) for a in acc) + " |")
    return "\n".join(out)


def tasks(cells, methods=("eagle3", "draft_text", "suffix", "ngram")):
    base = cells.get(("vllm", "baseline", "default", "closed", "c1", "all", 1))
    if not base:
        return "(no data)"
    per = {m: analyze.per_task(cells[("vllm", m, "default", "closed", "c1", "all", 1)]["_records"], base["_records"])
           for m in methods if ("vllm", m, "default", "closed", "c1", "all", 1) in cells}
    out = ["| Task | " + " | ".join(NAMES[m] for m in per) + " |", "|---|" + "---|" * len(per)]
    for t, label in TASKS:
        out.append(f"| {label} | " + " | ".join(
            f"{f2(per[m].get(t, {}).get('speedup'))}x ({f2((per[m].get(t, {}).get('tokens_per_chunk') or 1) - 1)})"
            for m in per) + " |")
    return "\n".join(out) + "\n\nCell: speedup at one user (accepted draft tokens per step, from streamed chunks)."


def resolution(rows, methods=("baseline", "eagle3", "draft_text", "suffix", "ngram")):
    out = ["| Method | Users | Low (~245) | Default (~679) | High (~1,305) | X-high (~4,159) |", "|---|---|---|---|---|---|"]
    for m in methods:
        for c in (1, 32):
            vals = []
            for res in ("low", "default", "high", "xhigh"):
                sub = "all" if res == "default" else "half"
                r = row(rows, engine="vllm", method=m, res=res, mode="closed", load=f"c{c}", subset=sub, rep=1)
                if m == "baseline":
                    vals.append(f"{r['tok_s']:.0f} tok/s" if r else "–")
                else:
                    vals.append(f"{f2(r.get('speedup'))}x" if r else "–")
            out.append(f"| {NAMES[m]} | {c} | " + " | ".join(vals) + " |")
    return "\n".join(out) + "\n\nVisual tokens per image in brackets (mean). Non-default resolutions use 300 questions (50 per task)."


def poisson(rows, methods=("baseline", "eagle3", "draft_text", "suffix", "ngram")):
    rates = sorted({float(r["load"][4:]) for r in rows if r["mode"] == "open"})
    out = ["| Method | " + " | ".join(f"{q:g} req/s" for q in rates) + " |", "|---|" + "---|" * len(rates)]
    for m in methods:
        vals = []
        for q in rates:
            r = row(rows, engine="vllm", method=m, res="default", mode="open", load=f"rate{q}", subset="open400", rep=1)
            vals.append(f"{f2(r['goodput_req_s'])} / {f2(r['e2e_p95'])} s" if r else "–")
        out.append(f"| {NAMES[m]} | " + " | ".join(vals) + " |")
    return "\n".join(out) + "\n\nCell: goodput (requests/s meeting TTFT <= 2 s and TPOT <= 60 ms) / end-to-end latency p95."


def repeats(rows):
    out = ["| Method | Users | tok/s run 1 / 2 / 3 | Spread |", "|---|---|---|---|"]
    for m in ("baseline", "eagle3", "draft_text", "suffix", "ngram"):
        for c in (16, 32):
            v = [row(rows, engine="vllm", method=m, res="default", mode="closed", load=f"c{c}", subset="all", rep=k)
                 for k in (1, 2, 3)]
            t = [x["tok_s"] for x in v if x]
            if len(t) > 1:
                out.append(f"| {NAMES[m]} | {c} | " + " / ".join(f"{x:.0f}" for x in t) +
                           f" | {100 * (max(t) - min(t)) / (sum(t) / len(t)):.1f}% |")
    return "\n".join(out)


def settings(rows):
    """Same method across settings: paper, L4 research code, A6000 static batching, production engine."""
    l4 = {r["method"]: r for r in csv.DictReader(open(L4)) if r["topic"] == "Overall"} if os.path.exists(L4) else {}
    a6 = {}
    for path in A6000:
        for r in csv.DictReader(open(path)):
            if r.get("speedup_vs_same_batch_greedy"):
                a6[(r["method"], int(r["batch_size"]))] = float(r["speedup_vs_same_batch_greedy"])
    prod = lambda eng, m, c: (row(rows, engine=eng, method=m, res="default", mode="closed", load=f"c{c}",
                                  subset="all", rep=1) or {}).get("speedup")
    spec = [  # label, L4/paper key, A6000 key, production (engine, method, note)
        ("EAGLE-1", "eagle", "eagle", ("sglang", "eagle1", "SGLang, same draft")),
        ("EAGLE-2", "eagle2", "eagle2", None),
        ("EAGLE-3", "eagle3", "eagle3", ("vllm", "eagle3", "vLLM, community draft")),
        ("ViSpec", "vispec", "vispec", None),
        ("MSD", "msd_e2e", "msd", None),
        ("Medusa", "medusa", "medusa", None),
        ("Prompt lookup / n-gram", "pld", "pld", ("vllm", "ngram", "vLLM n-gram")),
        ("SAM / suffix", "sam", "sam", ("vllm", "suffix", "vLLM suffix decoding")),
        ("Text-only drafter", None, None, ("vllm", "draft_text", "vLLM, Qwen2.5-0.5B")),
    ]
    rr = research_rows()
    out = ["| Method | MMSpec paper (A100, batch 1) | Ours, research code (L4, batch 1) | "
           "Ours, research code (A100, batch 1) low / high res | Static batching (A6000) b1 / b16 | "
           "Production engine 1 / 16 / 32 users |", "|---|---|---|---|---|---|"]
    for label, lk, ak, p in spec:
        paper = l4.get(lk, {}).get("paper_speedup") if lk else None
        ours = l4.get(lk, {}).get("speedup_tps") if lk else None
        a = f"{f2(a6.get((ak, 1)))} / {f2(a6.get((ak, 16)))}" if ak and (ak, 1) in a6 else "–"
        pr = "not supported"
        if p:
            vals = [prod(p[0], p[1], c) for c in (1, 16, 32)]
            pr = " / ".join(f2(v) for v in vals) + f" ({p[2]})" if any(v is not None for v in vals) else f"pending ({p[2]})"
        lo, hi = rr.get(("low", lk, "Overall")), rr.get(("high", lk, "Overall"))
        a100 = f"{float(lo['speedup_tps']):.2f} / {float(hi['speedup_tps']):.2f}" if lo and hi else "–"
        out.append(f"| {label} | {paper + 'x' if paper else '–'} | {f2(float(ours)) + 'x' if ours else '–'} | {a100} | {a} | {pr} |")
    return "\n".join(out)


RESEARCH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "results_a100/MMSpec_res/results/Qwen2.5-VL-7B/mmspec_test_half_{res}/summary.csv")
R_TOPICS = [("GQA", "General VQA"), ("TVQA", "Text VQA"), ("IC", "Captioning"), ("CQA", "Chart QA"),
            ("CR", "Reasoning"), ("MTC", "Multi-turn"), ("Overall", "Overall")]
R_METHODS = [("eagle", "EAGLE-1"), ("eagle2", "EAGLE-2"), ("vispec", "ViSpec")]


def research_rows():
    out = {}
    for res in ("low", "high"):
        path = RESEARCH.format(res=res)
        if os.path.exists(path):
            for r in csv.DictReader(open(path)):
                out[(res, r["method"], r["topic"])] = r
    return out


def research():
    rr = research_rows()
    if not rr:
        return "(no data)"
    out = ["| Method | Resolution | " + " | ".join(lbl for _, lbl in R_TOPICS) + " |",
           "|---|---|" + "---|" * len(R_TOPICS)]
    for m, name in R_METHODS:
        for res in ("low", "high"):
            cells = []
            for t, _ in R_TOPICS:
                r = rr.get((res, m, t))
                cells.append(f"{float(r['speedup_tps']):.2f}x ({float(r['MAT']):.2f})" if r else "–")
            out.append(f"| {name} | {res} | " + " | ".join(cells) + " |")
    return "\n".join(out) + ("\n\nMMSpec research code, A100, batch 1, 300 questions (50 per task); cell: pooled speedup "
                              "over MMSpec's pure-greedy baseline (accepted draft tokens per step). Low ~245, high ~1,305 "
                              "visual tokens per image.")


def main(results, out):
    cells, rows = analyze.load(results)
    parts = [
        "# Results tables (generated)",
        "## Q1: speedup vs. load, vLLM (600 questions)\n\n" + q1(rows),
        "## Q1 / H1: speedup by task at one user, vLLM\n\n" + tasks(cells),
        "## Q2: resolution (closed loop)\n\n" + resolution(rows),
        "## Open loop: goodput and tail latency vs. offered load\n\n" + poisson(rows),
        "## Run-to-run noise (repeats)\n\n" + repeats(rows),
        "## Second engine: SGLang\n\n" + q1(rows, engine="sglang", methods=("eagle1", "eagle3_tree", "ngram")),
        "## Q2 research-code setting: vision-aware vs. vision-agnostic drafters by resolution\n\n" + research(),
        "## Same method across settings (speedup over no speculation)\n\n" + settings(rows),
    ]
    with open(out, "w") as f:
        f.write("\n\n".join(parts) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
