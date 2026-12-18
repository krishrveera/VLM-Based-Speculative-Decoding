"""Build the paper's vector figures from the repository, without a GPU."""
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
import numpy as np

from measurements import HERE, BATCHES, METHODS, RATES, arrivals, audit, closed, epd, static

OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
INK, BLUE, ORANGE, GREEN, PURPLE = "#182638", "#175ca0", "#bc4814", "#007565", "#735199"
GREY, LIGHT, STEEL = "#44596b", "#d2dce4", "#90a5b6"
CYAN, PEACH, MINT = "#e5f1fb", "#ffefe1", "#e1f3ef"
NAMES = ["No speculation", "EAGLE-3", "Text-only", "n-gram", "Suffix"]
STYLES = dict(zip(METHODS, zip(NAMES, [INK, BLUE, ORANGE, GREEN, PURPLE],
                               ["s", "o", "D", "^", "v"], ["-", "-", "--", "-.", ":"])))
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": STEEL, "axes.linewidth": .6, "xtick.major.size": 2.5,
    "ytick.major.size": 0, "legend.frameon": False, "axes.axisbelow": True,
    "grid.color": LIGHT, "grid.linewidth": .52, "axes.titlepad": 5,
    "axes.titlesize": 8.4, "axes.titleweight": "bold", "legend.fontsize": 7.6,
})


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "Creator": "paper/figures.py"})
    plt.close(fig)


def legend(fig, methods=METHODS, y=1, ncols=5):
    handles = [Line2D([], [], label=name, color=c, marker=marker, ms=4, ls=style, lw=1.5)
               for name, c, marker, style in (STYLES[m] for m in methods)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, y),
               columnspacing=1.25, handletextpad=.45, borderaxespad=0, ncol=ncols)


def series(ax, method, xs, ys):
    _, c, marker, style = STYLES[method]
    ax.plot(xs, ys, lw=1.55, color=c, ls=style, marker=marker, ms=4.2, mew=.55, mec="white")


def reversal(data):
    fig, ax = plt.subplots(figsize=(3.5, 1.95))
    fig.subplots_adjust(left=.13, right=.97, bottom=.23, top=.88)
    ax.set_xlim(4.9, 8)
    ax.set_ylim(0, 6.7)
    ax.set_xticks(np.arange(5, 8.1, .5))
    ax.set_yticks([0, 2, 4, 6])
    ax.grid(axis="y")
    ax.set_title("Goodput at 8 requests/s  (requests/s)  ↑", loc="left")
    ax.set_xlabel("←  p95 latency at 0.5 requests/s  (seconds)")
    shifts = [(-6, 0), (-6, 0), (6, 3), (6, 3), (-6, 4)]
    for m, (x, y) in zip(METHODS, shifts):
        name, c, mark, _ = STYLES[m]
        pt = data[m, .5]["p95"], data[m, 8]["goodput"]
        ax.plot(*pt, marker=mark, color=c, ms=6, mec="white", mew=.65)
        ax.annotate(name, pt, (x, y), textcoords="offset points", va="center",
                    ha="left" if x > 0 else "right", color=c, weight="bold", fontsize=7.7)
    save(fig, "reversal")


def open_loop(data):
    fig, axs = plt.subplots(1, 2, figsize=(7.15, 2.38))
    fig.subplots_adjust(left=.048, right=.973, top=.74, bottom=.19, wspace=.18)
    for ax, metric, title, ticks in zip(axs, ["p95", "goodput"],
            ["(a)  p95 end-to-end latency  (s)", "(b)  Goodput  (requests/s meeting both targets)"],
            [[0, 10, 20, 30, 40], [0, 2, 4, 6]]):
        ax.set_title(title, loc="left")
        ax.set_xlabel("Offered load  (requests/s)")
        ax.set_yticks(ticks)
        ax.set_ylim(0, ticks[-1] * 1.075)
        ax.set_xticks([.5, 2, 3, 4, 6, 8], ["0.5", "2", "3", "4", "6", "8"])
        ax.set_xlim(.3, 8.2)
        ax.grid(axis="y")
        for m in reversed(METHODS):
            series(ax, m, RATES, [data[m, r][metric] for r in RATES])
    legend(fig)
    save(fig, "arrivals")


def resolution():
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.21), sharey=True)
    fig.subplots_adjust(left=.13, right=.973, top=.68, bottom=.208, wspace=.11)
    for ax, u in zip(axs, (1, 32)):
        ax.set_title("1 user" if u == 1 else "32 users")
        ax.set_xticks([0, 1, 2], ["245", "1,305", "4,159"], fontsize=7)
        ax.set_xlim(-.24, 2.31)
        ax.set_yticks([.8, 1, 1.2, 1.4], ["0.8×", "1.0×", "1.2×", "1.4×"])
        ax.set_ylim(.74, 1.53)
        ax.grid(axis="y")
        ax.axhline(1, color=INK, lw=.85)
        budgets = ["low", "high", "xhigh"]
        baseline = [closed("vllm", "baseline", u, b)[0] for b in budgets]
        for m in METHODS[1:]:
            ratios = [closed("vllm", m, u, b)[0]/t for b, t in zip(budgets, baseline)]
            series(ax, m, np.arange(3), ratios)
    legend(fig, METHODS[1:], ncols=2)
    fig.text(.54, .027, "Mean visual tokens per image", ha="center")
    save(fig, "images")


def claims():
    published, speed, flagged = audit()
    rows = [("vispec", "ViSpec"), ("eagle", "EAGLE-1"), ("eagle2", "EAGLE-2"), ("msd_e2e*", "MSD"),
            ("medusa", "Medusa"), ("pld", "Prompt lookup"), ("lookahead", "Lookahead"),
            ("sam", "SAM"), ("recycling", "Recycling"), ("eagle3", "EAGLE-3")]
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    fig.subplots_adjust(left=.245, right=.975, top=.862, bottom=.198)
    ax.set_xlim(.55, 2.72)
    ax.set_ylim(len(rows) - .45, -.8)
    ax.set_yticks(range(len(rows)), [name for _, name in rows], fontsize=7.6)
    ax.set_xticks([1, 1.5, 2, 2.5], ["1.0×", "1.5×", "2.0×", "2.5×"])
    ax.grid(axis="x")
    ax.axvline(1, color=INK, lw=.85)
    for y, (m, _) in enumerate(rows):
        run = m.rstrip("*")
        ours, lo, hi = speed[m]
        c = ORANGE if flagged[run] >= .05 else BLUE
        ax.plot([ours, published[run]], [y, y], color=LIGHT, lw=2.4, solid_capstyle="round", zorder=1)
        ax.plot(published[run], y, "o", ms=4.2, mfc="white", mec=GREY, mew=.9, zorder=3)
        ax.errorbar(ours, y, xerr=[[ours - lo], [hi - ours]], fmt="o", ms=3.0, color=c, mec="white",
                    mew=.35, elinewidth=1.1, capsize=2.0, capthick=1.0, zorder=4)
        if m == "msd_e2e*":
            own, lo, hi = speed["msd_e2e"]
            ax.errorbar(own, y - .4, xerr=[[own - lo], [hi - own]], fmt="D", ms=3.0, color=c,
                        mfc="white", mew=.9, elinewidth=1.0, capsize=1.6, capthick=.9, zorder=4)
            ax.text(own + .07, y - .4, "own timer", va="center", fontsize=6.8, color=GREY)
    handles = [Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=GREY, mew=.9,
                      label="Published (A100)"),
               Line2D([], [], ls="", marker="o", ms=4, color=BLUE, label="Ours (L4), 95% CI"),
               Line2D([], [], ls="", marker="o", ms=4, color=ORANGE, label="Ours, flagged")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1), ncol=3, handlelength=1.0,
               columnspacing=1.0, handletextpad=.3, borderaxespad=0)
    fig.text(.61, .025, "Speedup over pure greedy decoding  (tokens/s)", ha="center")
    save(fig, "claims")


# Diagrams use printer's points with the origin at top left.
def canvas(height, width=514):
    fig = plt.figure(figsize=(width/72, height/72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def text(ax, x, y, s, size=8, c=INK, bold=False, align="center"):
    ax.text(x, y, s, fontsize=size, color=c, fontweight="bold" if bold else "normal",
            va="center", ha=align, linespacing=1.3)


def box(ax, x, y, w, h, fill="white", stroke=STEEL):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=stroke, lw=.75))


def route(ax, pts, color=INK, dash=False):
    ax.plot(*zip(*pts), color=color, lw=1.12, ls="--" if dash else "-", solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], color=color, arrowstyle="-|>",
                                mutation_scale=9, shrinkA=0, shrinkB=0, lw=0))


def positions():
    """A schematic, independent of the hardware and measured batch sizes."""
    fig, ax = canvas(143, 250)
    text(ax, 69, 8, "Ordinary", 8.4, INK, True)
    text(ax, 174, 8, "Three draft tokens", 8.4, INK, True)
    for n, y in [(1, 25), (4, 56)]:
        text(ax, 2, y+7*n, f"{n} user" + ("s" if n > 1 else ""), 7.5, GREY, align="left")
        for i in range(n):
            cy = y + i*14
            for x, width in [(62, 1), (144, 4)]:
                box(ax, x, cy, 13, 12, BLUE, BLUE)
                text(ax, x+6.5, cy+6, "ABCD"[i], 7, "white", True)
                for j in range(1, width):
                    box(ax, x+j*15, cy, 13, 12, PEACH, ORANGE)
                    text(ax, x+6.5+j*15, cy+6, str(j), 7, ORANGE, True)
        for x, label in [(81, str(n)), (208, str(n*4))]:
            text(ax, x, y+7*n, label + " pos.", 7.5, GREY, align="left")
    ax.plot([2, 248], [46, 46], lw=.7, color=LIGHT)
    ax.plot([2, 248], [119, 119], lw=.7, color=LIGHT)
    for x, fc, ec, name in [(10, BLUE, BLUE, "Last committed token"), (138, PEACH, ORANGE, "Proposed token")]:
        box(ax, x, 127, 9, 9, fc, ec)
        text(ax, x+14, 131.5, name, 7.7, align="left")
    save(fig, "positions")


def batch():
    rows = static()
    fig, ax = canvas(164)
    text(ax, 1, 7, "(a)  One static batch, three active requests", 8.6, bold=True, align="left")
    text(ax, 275, 7, "(b)  EAGLE-1 time over 600 questions", 8.6, bold=True, align="left")
    ax.plot([261, 261], [2, 158], color=LIGHT, lw=.8)
    text(ax, 31, 28, "Request", 7.4, GREY)
    text(ax, 93, 28, "Propose", 7.4, ORANGE, True)
    text(ax, 161, 28, "Verify", 7.4, BLUE, True)
    text(ax, 221, 28, "Commit", 7.4, GREEN, True)
    for i, (req, tokens) in enumerate(zip(["A", "B", "C"], [3, 1, 2])):
        y = 50 + 26 * i
        text(ax, 31, y, req, bold=True)
        ax.plot([44, 132], [y, y], color=STEEL, lw=.8, zorder=0)
        box(ax, 55+26*i, y-8, 23, 16, PEACH, ORANGE)
        text(ax, 66.5+26*i, y, req, 7, ORANGE, True)
        route(ax, [(135, y), (144, y)], GREY)
        route(ax, [(179, y), (196, y)], GREY)
        for j in range(tokens):
            box(ax, 199+14*j, y-6, 11, 12, MINT, GREEN)
    box(ax, 145, 38, 34, 76, CYAN, BLUE)
    text(ax, 162, 76, "One\ntarget\npass", 7.5, BLUE, True)
    ax.plot([55, 133], [121, 121], color=ORANGE, lw=.85)
    text(ax, 94, 130, "Serial drafts", 7.5, ORANGE, True)
    text(ax, 184, 130, "Separate KV updates", 7.4, GREEN)
    route(ax, [(26, 146), (245, 146)])
    text(ax, 132, 156, "Execution order", 7.5, GREY)
    colors = [ORANGE, BLUE, STEEL]
    for x, name, col in zip([278, 331, 387], ["Draft", "Verify", "All other work"], colors):
        box(ax, x, 23, 7, 7, col, col)
        text(ax, x+11, 26.5, name, 7.6, align="left")
    for i, b in enumerate(BATCHES):
        r = rows["eagle", b]
        y = 42+i*19
        text(ax, 302, y+6, f"B={b}", 7.5, align="right")
        d, v, t = [float(r[k]) for k in ["draft_time_s", "verification_time_s", "elapsed_s"]]
        x = 308
        for j, duration in enumerate((d, v, t-d-v)):
            w = duration * .080
            box(ax, x, y, w, 12, colors[j], "white")
            text(ax, x+w/2, y+6, f"{duration:,.0f}", 7.1, "white" if j < 2 else INK, True)
            x += w
    ax.plot([308, 500], [137, 137], lw=.65, color=STEEL)
    for t in (0, 800, 1600, 2400):
        x = 308+.080*t
        ax.plot([x, x], [137, 140], color=STEEL, lw=.65)
        text(ax, x, 146, f"{t:,}", 7, GREY)
    text(ax, 407, 157, "Elapsed time  (s)", 7.5, GREY)
    save(fig, "batch")

def architecture():
    fig, ax = canvas(195)
    # Top: prefill and target-state migration. Bottom: one schedule decision.
    for x, top, body in [(2, "GPU 0   /   Encode", "Vision encoder"),
                         (196, "GPU 1   /   Prefill", "Target model"),
                         (390, "GPU 2   /   Decode", "Target model")]:
        box(ax, x, 3, 122, 47, "#f4f7f9")
        text(ax, x+61, 16, top, 8.6, INK, True)
        text(ax, x+61, 36, body, 8)
    for x, label in [(124, "Image\nfeatures"), (318, "First token\n+ target KV")]:
        text(ax, x+36, 17, label, 7.6, GREY)
        route(ax, [(x, 35), (x+71, 35)])
    route(ax, [(451, 50), (451, 71)])
    box(ax, 390, 72, 122, 30, "#f4f7f9")
    text(ax, 451, 87, "Check image count", 8.3, INK, True)
    ax.plot([63, 63], [50, 108], lw=.95, ls=":", color=GREY)
    box(ax, 2, 67, 122, 23, "white", "none")
    text(ax, 63, 78, "Shared FIFO", 8, GREY, True)
    box(ax, 2, 109, 122, 53, CYAN, BLUE)
    text(ax, 63, 121, "EAGLE-3 head", 8.4, BLUE, True)
    text(ax, 63, 143, "Update draft KV\nfrom pending rows", 7.8)
    route(ax, [(390, 87), (165, 87), (165, 122), (125, 122)], BLUE)
    text(ax, 277, 63, "Always draft, or count below two", 8, BLUE, True)
    text(ax, 277, 77, "Send pending rows to GPU 0", 7.9, BLUE)
    text(ax, 277, 106, "Target features • shifted embeddings • positions", 7.4, GREY)
    route(ax, [(124, 151), (229, 151)], BLUE)
    text(ax, 177, 141, "One proposal", 8, BLUE, True)
    box(ax, 230, 123, 138, 39, CYAN, BLUE)
    text(ax, 299, 135, "Verify on GPU 2", 8.3, BLUE, True)
    text(ax, 299, 150, "Commit 1 or 2 tokens", 7.7)
    route(ax, [(451, 102), (451, 122)], ORANGE, True)
    text(ax, 445, 112, "Skip at two", 7.4, ORANGE, True, "right")
    box(ax, 390, 123, 122, 39, PEACH, ORANGE)
    text(ax, 451, 135, "Skip the draft", 8.3, ORANGE, True)
    text(ax, 451, 150, "GPU 2 emits 1 token", 7.7)
    route(ax, [(299, 162), (299, 173)], BLUE)
    route(ax, [(451, 162), (451, 173)], ORANGE)
    box(ax, 230, 174, 282, 19, MINT, GREEN)
    text(ax, 371, 183.5, "Save committed rows and rotate to the next request", 7.8, GREEN, True)
    text(ax, 2, 183, "The first draft also consumes prompt rows.", 7.8, GREY, False, "left")
    save(fig, "remote")


def burst():
    cells = epd()
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.25), sharey=True)
    fig.subplots_adjust(left=.08, right=.953, top=.745, bottom=.20, wspace=.17)
    labels = ["Queue", "Encode", "After encode"]
    colors = [STEEL, BLUE, ORANGE]
    for ax, mode, title in zip(axs, "CD", ["Always draft", "Skip at two"]):
        cell = cells[mode + "-burst"]
        offset = cell["summary"]["waves"][1]["offset_s"]
        requests = sorted((r for r in cell["requests"] if r["scheduled_s"] == offset),
                          key=lambda r: r["offset_s"])
        assert len(requests) == 8
        ax.set_xlim(0, 1230)
        ax.set_ylim(8.55, .45)
        ax.set_yticks(range(1, 9))
        ax.set_xticks([0, 600, 1200], ["0", "600", "1,200"], fontsize=7.2)
        ax.set_title(title)
        ax.grid(axis="x")
        for i, r in enumerate(requests, 1):
            q, e = r["queue_ms"], r["encode_ms"]
            left = 0
            for w, c in zip([q, e, r["ttft_ms"]-q-e], colors):
                assert w >= 0
                ax.barh(i, w, .7, left=left, color=c)
                left += w
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=c, label=n) for n, c in zip(labels, colors)],
               ncol=3, loc="upper center", borderaxespad=0, handlelength=1.0, columnspacing=1.2)
    fig.text(.51, .023, "Time from arrival to first token  (ms)", ha="center")
    save(fig, "burst")


if __name__ == "__main__":
    data = arrivals()
    reversal(data)
    open_loop(data)
    resolution()
    claims()
    positions()
    batch()
    architecture()
    burst()
