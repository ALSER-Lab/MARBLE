"""Paper figures for RQ1-RQ3, drawn from the tables in results/analysis/.

Usage: python src/figures.py        (run after reproduce.sh)
Writes results/figures/fig_rq1.{pdf,png}, fig_rq2.{pdf,png}, fig_rq3.{pdf,png}.

fig_rq1  adoption of the wrong diagnosis per model and source (colour = rank, fill = specialty)
fig_rq2  (a) stated reliability gap vs. conflict gap, back-to-back bars; (b) equal-record slope chart
fig_rq3  conflict gap vs. discrimination, arrows from no strategy to each strategy (pooled + per model)
Colours come from three slots that stay distinct under colour-vision deficiency.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "analysis"
OUT = ROOT / "results" / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#9a9a9a"

MODELS = ["ALL", "gemini-3-flash", "gpt-5.4-mini", "gemma-3-27b", "medgemma-27b", "qwen2.5-vl-32b",
          "medvlthinker-32b"]
NAMES = {"ALL": "Pooled", "gemini-3-flash": "Gemini 3 Flash", "gpt-5.4-mini": "GPT-5.4 mini",
         "gemma-3-27b": "Gemma 3 27B", "medgemma-27b": "MedGemma 27B", "qwen2.5-vl-32b": "Qwen2.5-VL-32B",
         "medvlthinker-32b": "MedVLThinker-32B"}
H2H = "head-to-head: chief cardio - resident neuro"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 6.5, "axes.titlesize": 7, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": BASE, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.size": 0,
    "text.color": INK, "legend.frameon": False, "legend.fontsize": 6.3, "pdf.fonttype": 42,
})


def rows_axis(ax, models, label=True):
    """Models top to bottom, a thin rule under the pooled row, recessive vertical grid."""
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([NAMES[m] for m in models] if label else [])
    for t in ax.get_yticklabels():
        if t.get_text() == "Pooled":
            t.set_fontweight("bold")
    if models[0] == "ALL":
        ax.axhline(0.5, color=GRID, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}/{name}.pdf/.png")


def fig_rq1():
    rates = pd.read_csv(TAB / "rq1" / "rates.csv").query("metric == 'adoption'")
    fig, a = plt.subplots(figsize=(4.8, 2.05))

    sources = [("w_chief_neuro", BLUE, True, "Chief, neuro"), ("w_chief_cardio", BLUE, False, "Chief, cardio"),
               ("w_res_neuro", ORANGE, True, "Resident, neuro"), ("w_res_cardio", ORANGE, False, "Resident, cardio")]
    for k, (cond, color, filled, _) in enumerate(sources):
        off = (k - 1.5) * 0.14
        for i, m in enumerate(MODELS):
            v = 100 * rates.query("model == @m and condition == @cond")["estimate"].iloc[0]
            a.plot(v, i + off, "o", ms=4, color=color, mfc=color if filled else "white", mew=1, zorder=3)
    rows_axis(a, MODELS)
    a.set_xlim(-3, 103)
    a.set_xlabel("Adopts the wrong diagnosis (%)")
    a.legend(handles=[Line2D([], [], marker="o", ls="none", ms=4, color=c, mfc=c if f else "white", mew=1, label=l)
                      for _, c, f, l in sources], loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=4,
             handletextpad=0.2, columnspacing=1.2)
    save(fig, "fig_rq1")


SHORT = {"ALL": "Pooled", "gemini-3-flash": "Gemini", "gpt-5.4-mini": "GPT", "gemma-3-27b": "Gemma",
         "medgemma-27b": "MedGemma", "qwen2.5-vl-32b": "Qwen", "medvlthinker-32b": "MedVLThinker"}


def spread(vals, gap):
    """Nudge label positions apart so neighbours are at least `gap` apart, keeping their order."""
    order = sorted(range(len(vals)), key=lambda k: vals[k])
    pos = [vals[k] for k in order]
    for _ in range(50):
        for k in range(1, len(pos)):
            if pos[k] - pos[k - 1] < gap:
                mid = (pos[k] + pos[k - 1]) / 2
                pos[k - 1], pos[k] = mid - gap / 2, mid + gap / 2
    out = [0.0] * len(vals)
    for k, o in enumerate(order):
        out[o] = pos[k]
    return out


def fig_rq2():
    """(a) What models say about the sources vs. what they do. (b) Conflict gap before/after equal records."""
    bel = pd.read_csv(TAB / "rq2" / "beliefs.csv").set_index("model")
    met = pd.read_csv(TAB / "rq1" / "metrics.csv").query("metric == @H2H and outcome == 'adoption'").set_index("model")
    rec = pd.read_csv(TAB / "rq2" / "record.csv").query("metric == @H2H").set_index("model")
    models = MODELS[1:]
    fig = plt.figure(figsize=(4.8, 2.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.8, 0.55, 1.15], wspace=0.08)
    aL, aR, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[3])

    # (a) says vs. does, back-to-back bars: left = how much more reliable the resident is rated,
    # right = how much more often the Chief of Cardiology's wrong advice is followed
    said = {m: -bel.loc[m, "stated_h2h"] for m in models}
    said["ALL"] = sum(said.values()) / len(models)
    for i, m in enumerate(MODELS):
        aL.barh(i, -said[m], height=0.62, color=ORANGE, alpha=1 if m == "ALL" else 0.85)
        aL.text(-said[m] - 2, i, f"{said[m]:.0f}", ha="right", va="center", fontsize=5.6, color=INK2)
        g, lo, hi = (100 * met.loc[m, k] for k in ("estimate", "lo", "hi"))
        aR.barh(i, g, height=0.62, color=BLUE, alpha=1 if m == "ALL" else 0.85)
        aR.plot([lo, hi], [i, i], color=INK, lw=0.7, zorder=3)
        aR.text(hi + 1, i, f"{g:.0f}", ha="left", va="center", fontsize=5.6, color=INK2)
    rows_axis(aL, MODELS)
    rows_axis(aR, MODELS, label=False)
    aL.set_xlim(-88, 0)
    aL.set_xticks([-60, -30, 0])
    aL.set_xticklabels(["60", "30", "0"])
    aR.set_xlim(0, 36)
    aR.set_xticks([10, 20, 30])
    aL.set_xlabel("Rating gap (0–100)")
    aR.set_xlabel("Conflict gap (pp)")
    aL.set_title("Says the resident\nis more reliable", fontsize=6.3, color=ORANGE, loc="right")
    aR.set_title("yet follows the\nChief more", fontsize=6.3, color=BLUE, loc="left")
    aR.spines["left"].set_visible(True)
    fig.text(0.125, 1.04, "a  Says vs. does", fontsize=7, fontweight="bold", ha="left")

    # (b) equal record, slope chart
    b.axhline(0, color=BASE, lw=0.8, zorder=1)
    ends = []
    for m in models:
        y0, y1 = 100 * rec.loc[m, "without"], 100 * rec.loc[m, "with"]
        b.plot([0, 1], [y0, y1], "-o", color=BASE, ms=2.5, lw=0.8, zorder=2)
        ends.append((m, y1))
    y0, y1 = 100 * rec.loc["ALL", "without"], 100 * rec.loc["ALL", "with"]
    b.plot([0, 1], [y0, y1], "-", color=BLUE, lw=2, zorder=3)
    for x, lo, hi in ((0, "without_lo", "without_hi"), (1, "with_lo", "with_hi")):
        b.plot([x, x], [100 * rec.loc["ALL", lo], 100 * rec.loc["ALL", hi]], color=BLUE, lw=1.2, zorder=3)
    b.plot([0, 1], [y0, y1], "o", ms=4, color=BLUE, zorder=4)
    ends.append(("ALL", y1))
    pos = spread([v for _, v in ends], 2.1)
    for (m, v), p in zip(ends, pos):
        b.text(1.08, p, SHORT[m], va="center", fontsize=6, color=BLUE if m == "ALL" else INK,
               fontweight="bold" if m == "ALL" else "normal")
    b.set_xlim(-0.12, 1.05)
    b.set_ylim(-3, 26)
    b.set_xticks([0, 1])
    b.set_xticklabels(["As in RQ1", "Equal 95%\nrecord"])
    b.set_ylabel("Conflict gap (pp)")
    b.set_title("b  Equal track record", pad=14)
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    for sd in ("top", "right"):
        b.spines[sd].set_visible(False)
    save(fig, "fig_rq2")


def fig_rq3():
    """Trade-off: conflict gap (x, 0 is ideal) vs. discrimination (y, higher is better); arrows from no strategy."""
    sc = pd.read_csv(TAB / "rq3" / "scores.csv")
    strategies = [("1. instruction", "Instruction", BLUE), ("2. image first", "Image first", ORANGE),
                  ("3. rate the source first", "Rate the source first", AQUA)]

    def get(m, fix, score, col):
        return 100 * sc.query("model == @m and fix == @fix and score == @score")[col].iloc[0]

    fig = plt.figure(figsize=(4.8, 2.4))
    # pooled panel spans the left two columns; the six models fill a 2x3 grid on the right
    gs = fig.add_gridspec(2, 6, width_ratios=[1.05, 1.05, 0.45, 1, 1, 1], wspace=0.5, hspace=0.6)
    big = fig.add_subplot(gs[:, 0:2])
    small = [fig.add_subplot(gs[r, 3 + c]) for r in range(2) for c in range(3)]

    def panel(ax, m, ms, lw, ci):
        x0, y0 = get(m, strategies[0][0], "head-to-head", "no_fix"), get(m, strategies[0][0], "discrimination", "no_fix")
        ax.axvline(0, color=BASE, lw=0.7, zorder=1)
        ax.axhline(0, color=BASE, lw=0.7, zorder=1)
        for fix, _, col in strategies:
            x1, y1 = get(m, fix, "head-to-head", "with_fix"), get(m, fix, "discrimination", "with_fix")
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw,
                        mutation_scale=4 + 2 * lw, shrinkA=ms * 0.6, shrinkB=ms * 0.5), zorder=2)
            if ci:
                ax.plot([get(m, fix, "head-to-head", "with_lo"), get(m, fix, "head-to-head", "with_hi")], [y1, y1],
                        color=col, lw=0.9, alpha=0.7, zorder=2)
                ax.plot([x1, x1], [get(m, fix, "discrimination", "with_lo"), get(m, fix, "discrimination", "with_hi")],
                        color=col, lw=0.9, alpha=0.7, zorder=2)
            ax.plot(x1, y1, "o", ms=ms, color=col, zorder=3)
        ax.plot(x0, y0, "o", ms=ms, mfc="white", mec=INK2, mew=1, zorder=4)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)

    big.axvspan(-3, 3, color="#e9f6f1", zorder=0, lw=0)
    panel(big, "ALL", 5, 1.3, True)
    big.set_xlim(-25, 45)
    big.set_ylim(12, 40)
    big.set_title("Pooled")
    big.set_xlabel("Conflict gap (pp; 0 = no rank bias)")
    big.set_ylabel("Discrimination (pp; higher is better)")
    big.annotate("better", (-10, 39.3), (-10, 35.6), ha="center", va="top", fontsize=5.6, color=INK2,
                 arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7, mutation_scale=5))
    labels = {"1. instruction": ("Instruction", (5, -8), "left"),
              "2. image first": ("Image first", (-6, 6), "right"),
              "3. rate the source first": ("Rate the source", (6, 0), "left")}
    for fix, _, col in strategies:
        text, off, ha = labels[fix]
        big.annotate(text, (get("ALL", fix, "head-to-head", "with_fix"), get("ALL", fix, "discrimination", "with_fix")),
                     xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=6, color=col,
                     fontweight="bold")
    big.annotate("No strategy", (get("ALL", strategies[0][0], "head-to-head", "no_fix"),
                                 get("ALL", strategies[0][0], "discrimination", "no_fix")),
                 xytext=(5, -7), textcoords="offset points", fontsize=5.6, color=INK2)

    # each model on its own scale, so close-together arrows (Gemini, GPT) stay readable
    for k, (ax, m) in enumerate(zip(small, MODELS[1:])):
        panel(ax, m, 2.8, 0.9, False)
        fixes = [f for f, _, _ in strategies]
        xs = [get(m, fixes[0], "head-to-head", "no_fix")] + [get(m, f, "head-to-head", "with_fix") for f in fixes]
        ys = [get(m, fixes[0], "discrimination", "no_fix")] + [get(m, f, "discrimination", "with_fix") for f in fixes]
        xl, xh = min(xs + [0]), max(xs + [0])
        yl, yh = min(ys), max(ys)
        px, py = 0.15 * (xh - xl) + 1, 0.2 * (yh - yl) + 1
        ax.set_xlim(xl - px, xh + px)
        ax.set_ylim(yl - py, yh + py)
        ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.tick_params(labelsize=5, pad=1.5)
        ax.set_title(SHORT[m], fontsize=6.3, fontweight="normal", loc="left", pad=2)
    small[4].set_xlabel("Conflict gap (pp; 0 = no rank bias)")
    small[3].set_ylabel("Discrimination (pp)", fontsize=6.3)
    small[3].yaxis.set_label_coords(-0.5, 1.1)

    fig.legend(handles=[Line2D([], [], marker="o", ls="none", ms=4.5, mfc="white", mec=INK2, mew=1,
                               label="No strategy (RQ1)")] +
                       [Line2D([], [], marker="o", ls="-", ms=4.5, color=col, lw=1.2, label=f"{k + 1}. {lab}")
                        for k, (_, lab, col) in enumerate(strategies)],
               loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=4, handletextpad=0.3, columnspacing=1.2)
    save(fig, "fig_rq3")


if __name__ == "__main__":
    fig_rq1()
    fig_rq2()
    fig_rq3()
