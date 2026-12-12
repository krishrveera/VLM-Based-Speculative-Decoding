"""Paper figures from the serving benchmark (PNG + PDF, IEEE column widths).

usage: python figures.py <results dir> <out dir> [--research <mmspec results root>]
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# fixed identity per method across every figure (reference palette, validated order)
STYLE = {
    "baseline": ("No speculation", "#8c8c8c", "o"),
    "eagle3": ("EAGLE-3", "#257de0", "s"),
    "ngram": ("N-gram lookup", "#f47230", "^"),
    "suffix": ("Suffix decoding", "#00b894", "D"),
    "draft_text": ("Text-only drafter", "#f2a600", "v"),
    "eagle1": ("EAGLE-1 (MMSpec draft)", "#ee7fac", "P"),
    "eagle3_tree": ("EAGLE-3, tree", "#008a17", "X"),
    "vispec": ("ViSpec", "#6a4ce2", "*"),
    "eagle": ("EAGLE-1 (MMSpec draft)", "#ee7fac", "P"),
    "eagle2": ("EAGLE-2", "#ec4647", "h"),
}
VLLM_METHODS = ["baseline", "eagle3", "ngram", "suffix", "draft_text"]
SPEC_METHODS = VLLM_METHODS[1:]
TASKS = ["general vqa", "text vqa", "chart understanding", "image captioning",
         "complex reasoning pro", "multi-turn conversation"]
TASK_LABEL = {"general vqa": "General VQA", "text vqa": "Text VQA", "chart understanding": "Chart QA",
              "image captioning": "Captioning", "complex reasoning pro": "Reasoning (MMMU-Pro)",
              "multi-turn conversation": "Multi-turn"}
CONC = [1, 4, 8, 16, 32]
RES_TOKENS = {"low": 245, "default": 679, "high": 1305, "xhigh": 4159}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def get(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def line(ax, xs, ys, method, label_end=True, ls="-"):
    name, color, marker = STYLE[method]
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if not pts:
        return
    ax.plot(*zip(*pts), ls, color=color, lw=1.5, marker=marker, ms=4.5, mec="white", mew=0.6,
            label=name, zorder=3)
    if label_end:
        x, y = pts[-1]
        ax.__dict__.setdefault("_ends", []).append((x, y, name))


def finish_labels(ax, gap_pt=8.0):
    """Direct labels at line ends, nudged apart vertically so they never overlap."""
    ends = ax.__dict__.pop("_ends", [])
    if not ends:
        return
    ax.figure.canvas.draw()
    to_disp = ax.transData.transform
    items = sorted(((to_disp((x, y))[1], x, y, name) for x, y, name in ends), key=lambda t: t[0])
    gap = gap_pt * ax.figure.dpi / 72.0
    placed = []
    for disp_y, x, y, name in items:
        new_y = max(disp_y, placed[-1] + gap) if placed else disp_y
        placed.append(new_y)
        dy_pt = (new_y - disp_y) * 72.0 / ax.figure.dpi
        ax.annotate(name, (x, y), xytext=(5, dy_pt), textcoords="offset points", va="center",
                    fontsize=6.5, color=INK2)


def save(fig, out, name):
    for ax in fig.axes:
        finish_labels(ax)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def conc_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(CONC)
    ax.set_xticklabels([str(c) for c in CONC])
    ax.set_xlabel("Concurrent users (closed loop)")
    ax.set_xlim(0.8, 110)  # room on the right for direct labels at line ends


def fig_q1(rows, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.32})
    for m in VLLM_METHODS:
        t = [(get(rows, engine="vllm", method=m, res="default", mode="closed", load=f"c{c}", subset="all", rep=1)
              or {}).get("tok_s") for c in CONC]
        line(a, CONC, t, m, label_end=False)  # five lines end close together: legend instead
        if m != "baseline":
            s = [(get(rows, engine="vllm", method=m, res="default", mode="closed", load=f"c{c}", subset="all", rep=1)
                  or {}).get("speedup") for c in CONC]
            line(b, CONC, s, m)
    conc_axis(a)
    conc_axis(b)
    a.set_ylabel("Output tokens / s")
    a.set_title("Throughput, vLLM, MMSpec test (600 questions)")
    a.legend(loc="upper left", frameon=False)
    b.axhline(1.0, color=INK2, lw=0.9, ls="--", zorder=2)
    b.set_ylabel("Speedup over no speculation")
    b.set_title("Speedup at the same load")
    b.legend(loc="upper right", frameon=False)
    save(fig, out, "q1_throughput_speedup")


def fig_q1_detail(rows, out):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.4), gridspec_kw={"wspace": 0.42})
    for m in VLLM_METHODS:
        get_c = lambda k: [(get(rows, engine="vllm", method=m, res="default", mode="closed",
                                load=f"c{x}", subset="all", rep=1) or {}).get(k) for x in CONC]
        if m != "baseline":
            line(a, CONC, get_c("accept_per_step"), m, label_end=False)
        line(b, CONC, get_c("ttft_p95"), m, label_end=False)
        line(c, CONC, [v * 1000 if v else None for v in get_c("tpot_p50")], m, label_end=False)
    for ax in (a, b, c):
        conc_axis(ax)
    a.set_ylabel("Accepted draft tokens / step")
    a.set_title("Acceptance vs. load")
    b.set_ylabel("TTFT p95 (s)")
    b.axhline(2.0, color=INK2, lw=0.9, ls="--")
    b.set_title("Time to first token")
    c.set_ylabel("TPOT median (ms)")
    c.axhline(60, color=INK2, lw=0.9, ls="--")
    c.set_title("Time per output token")
    handles, labels = c.get_legend_handles_labels()  # panel c includes the baseline series
    a.legend(handles, labels, loc="center left", frameon=False, fontsize=6.5)
    save(fig, out, "q1_acceptance_latency")


def fig_tasks(cells, out):
    base = cells.get(("vllm", "baseline", "default", "closed", "c1", "all", 1))
    if not base:
        return
    grid, ann = [], []
    methods = [m for m in SPEC_METHODS if ("vllm", m, "default", "closed", "c1", "all", 1) in cells]
    for m in methods:
        pt = analyze.per_task(cells[("vllm", m, "default", "closed", "c1", "all", 1)]["_records"], base["_records"])
        grid.append([pt.get(t, {}).get("speedup") for t in TASKS])
    if not grid:
        return
    cmap = LinearSegmentedColormap.from_list("div", ["#c9393b", "#f4f4f4", "#1b64be"])
    fig, ax = plt.subplots(figsize=(3.5, 0.45 * len(methods) + 1.2))
    vals = [[v if v is not None else 1.0 for v in row] for row in grid]
    ax.imshow(vals, cmap=cmap, norm=TwoSlopeNorm(vmin=0.6, vcenter=1.0, vmax=1.8), aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, "" if v is None else f"{v:.2f}", ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(TASKS)))
    ax.set_xticklabels([TASK_LABEL[t] for t in TASKS], rotation=35, ha="right")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([STYLE[m][0] for m in methods])
    ax.grid(False)
    ax.set_title("Speedup by task, one user (vLLM)")
    save(fig, out, "h1_speedup_by_task")


def fig_resolution(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True, gridspec_kw={"wspace": 0.25})
    for ax, c in zip(axes, (1, 32)):
        for m in SPEC_METHODS:
            xs, ys = [], []
            for res in ("low", "default", "high", "xhigh"):
                subset = "all" if res == "default" else "half"
                r = get(rows, engine="vllm", method=m, res=res, mode="closed", load=f"c{c}", subset=subset, rep=1)
                if r and r.get("speedup"):
                    xs.append(RES_TOKENS[res])
                    ys.append(r["speedup"])
            line(ax, xs, ys, m, label_end=(c == 32))
        ax.set_xscale("log")
        ax.set_xticks(list(RES_TOKENS.values()))
        ax.set_xticklabels([str(v) for v in RES_TOKENS.values()])
        ax.minorticks_off()
        ax.axhline(1.0, color=INK2, lw=0.9, ls="--")
        ax.set_xlabel("Visual tokens per image (mean)")
        ax.set_title(f"{'One user' if c == 1 else '32 concurrent users'}")
    axes[0].set_ylabel("Speedup over no speculation")
    axes[0].legend(loc="best", frameon=False)
    save(fig, out, "q2_resolution")


def fig_poisson(rows, out):
    rates = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for m in VLLM_METHODS:
        rs = [get(rows, engine="vllm", method=m, res="default", mode="open", load=f"rate{q}",
                  subset="open400", rep=1) for q in rates]
        line(a, rates, [(r or {}).get("e2e_p95") for r in rs], m, label_end=False)
        line(b, rates, [(r or {}).get("goodput_req_s") for r in rs], m)
    a.set_xlabel("Offered load (requests / s, Poisson)")
    a.set_ylabel("End-to-end latency p95 (s)")
    a.set_title("Tail latency vs. offered load")
    b.set_xlabel("Offered load (requests / s, Poisson)")
    b.set_ylabel("Goodput (requests / s meeting SLO)")
    b.set_title("SLO: TTFT <= 2 s and TPOT <= 60 ms")
    b.plot([0, 8.4], [0, 8.4], ls=":", color=GRID, lw=1, zorder=1)
    a.legend(loc="upper left", frameon=False)
    save(fig, out, "open_loop_goodput")


def fig_engines(rows, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for engine, ls in (("vllm", "-"), ("sglang", "--")):
        for m in ("eagle3", "eagle3_tree", "eagle1", "ngram"):
            s = [(get(rows, engine=engine, method=m, res="default", mode="closed", load=f"c{c}", subset="all",
                      rep=1) or {}).get("speedup") for c in CONC]
            if any(v is not None for v in s):
                name, color, marker = STYLE[m]
                pts = [(x, y) for x, y in zip(CONC, s) if y is not None]
                ax.plot(*zip(*pts), ls, color=color, marker=marker, ms=4, lw=1.4, mec="white", mew=0.5,
                        label=f"{name} ({'vLLM' if engine == 'vllm' else 'SGLang'})")
    conc_axis(ax)
    ax.axhline(1.0, color=INK2, lw=0.9, ls=":")
    ax.set_ylabel("Speedup over same-engine baseline")
    ax.set_title("Same methods, two engines")
    ax.legend(frameon=False, fontsize=6)
    save(fig, out, "engines")


def fig_research(out):
    """Research code (MMSpec harness): speedup by task for each drafter at low and high resolution."""
    import report_tables as rt
    rr = rt.research_rows()
    if not rr:
        return
    topics = rt.R_TOPICS
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, sharex=True, gridspec_kw={"wspace": 0.08})
    for ax, res in zip(axes, ("low", "high")):
        for j, (m, _) in enumerate(rt.R_METHODS):
            name, color, marker = STYLE[m]
            xs = [float(rr[(res, m, t)]["speedup_tps"]) if (res, m, t) in rr else None for t, _ in topics]
            ys = [i + (j - 1) * 0.22 for i in range(len(topics))]
            pts = [(x, y) for x, y in zip(xs, ys) if x is not None]
            ax.scatter(*zip(*pts), color=color, marker=marker, s=(70 if marker == "*" else 30), edgecolor="white", linewidth=0.5,
                       label=name, zorder=3)
        ax.axvline(1.0, color=INK2, lw=0.9, ls="--")
        ax.set_yticks(range(len(topics)))
        ax.set_yticklabels([lbl for _, lbl in topics])
        ax.invert_yaxis()
        ax.set_xlabel("Speedup over no speculation (batch 1)")
        ax.set_title(f"{'Low (~245)' if res == 'low' else 'High (~1,305)'} visual tokens per image")
    axes[0].legend(loc="center left", frameon=False)  # left half of the panel is empty
    save(fig, out, "q2_research_code_by_task")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cells, rows = analyze.load(args.results)
    for f in (fig_q1, fig_q1_detail, fig_resolution, fig_poisson, fig_engines):
        try:
            f(rows, args.out)
        except Exception as e:
            print("skip", f.__name__, e)
    try:
        fig_tasks(cells, args.out)
    except Exception as e:
        print("skip fig_tasks", e)
    try:
        fig_research(args.out)
    except Exception as e:
        print("skip fig_research", e)


if __name__ == "__main__":
    main()
