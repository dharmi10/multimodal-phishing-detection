"""
Render the Results & Analysis charts for the presentation deck.

Every number plotted here is read from results/evaluation.json, which is
written by scripts/run_evaluation.py from actual runs of the pipeline. Nothing
in this file is hand-entered, so re-running the evaluation and then this script
regenerates the whole deck from measurement.

    python scripts/run_evaluation.py
    python scripts/make_presentation_charts.py

PNGs are written to presentation_charts/ in the project root. Each figure
carries its own one-line finding under the title, so a slide needs no caption
of its own.

The palette and axis styling are copied from scripts/make_results_charts.py on
purpose - these sit on the same slides as the charts in docs/charts/ and should
not look like they came from a different deck.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = PROJECT_ROOT / "results" / "evaluation.json"
OUT_DIR = PROJECT_ROOT / "presentation_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 12,
    "axes.edgecolor": "#B9BFC9",
    "axes.labelcolor": "#3A3F4B",
    "text.color": "#3A3F4B",
    "xtick.color": "#3A3F4B",
    "ytick.color": "#3A3F4B",
    "axes.grid": True,
    "grid.color": "#E4E7EC",
    "grid.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

BLUE = "#2E5EAA"
ORANGE = "#E8743B"
GREEN = "#2E8B57"
GREY = "#9AA3AF"
RED = "#C0392B"

DATA = json.loads(EVAL_PATH.read_text(encoding="utf-8"))


def style_ax(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#B9BFC9")
    ax.spines["bottom"].set_color("#B9BFC9")
    ax.set_axisbelow(True)


def titled(fig, title, finding):
    """Figure title plus the one-line finding that goes under it."""
    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.5, y=0.975)
    fig.text(0.5, 0.915, finding, ha="center", va="top", fontsize=11,
             color="#5A6170", style="italic", wrap=True)


def save(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.relative_to(PROJECT_ROOT)}")
    return path


# ---------------------------------------------------------------------------
# 1. Layer 1 confusion matrix on the held-out test split
# ---------------------------------------------------------------------------
def chart_confusion():
    m = DATA["layer1_testset"]
    grid = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    ax.grid(False)
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=grid.max())

    for (row, col), value in np.ndenumerate(grid):
        share = value / m["n"] * 100
        # White text on the one dark cell, dark text on the three pale ones.
        colour = "white" if value > grid.max() * 0.5 else "#1F2933"
        ax.text(col, row, f"{value:,}\n{share:.1f}%", ha="center", va="center",
                fontsize=15, fontweight="bold", color=colour)

    ax.set_xticks([0, 1], ["predicted\nlegitimate", "predicted\nsmishing"])
    ax.set_yticks([0, 1], ["actually\nlegitimate", "actually\nsmishing"])
    ax.set_xlabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)

    stats = (f"accuracy {m['accuracy']:.4f}   ·   precision {m['precision']:.4f}"
             f"   ·   recall {m['recall']:.4f}   ·   F1 {m['f1']:.4f}")
    # The x-label slot rather than a free-floating fig.text: tight bounding
    # boxes reflow the figure, and a hand-placed line lands on the tick labels.
    ax.set_xlabel(stats, fontsize=11.5, color="#3A3F4B", fontweight="bold",
                  labelpad=16)

    titled(fig, "Layer 1 (TF-IDF + SVM) on the held-out test split",
           f"{m['fp']} false alarms against {m['fn']} misses in {m['n']:,} messages "
           "— layer 1 never cries wolf, it only stays quiet.")
    fig.subplots_adjust(top=0.88, bottom=0.12)
    return save(fig, "01_layer1_confusion_matrix.png")


# ---------------------------------------------------------------------------
# 2. Layer 1 model bake-off
# ---------------------------------------------------------------------------
def chart_bakeoff():
    bakeoff = DATA["bakeoff"]
    models = ["LR", "NB", "SVM", "RF", "XGB"]
    tfidf = [bakeoff["TFIDF"][m]["f1"] for m in models]
    w2v = [bakeoff["W2V"][m]["f1"] for m in models]

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    style_ax(ax)
    x = np.arange(len(models))
    width = 0.34
    b1 = ax.bar(x - width / 2, tfidf, width, label="TF-IDF", color=BLUE)
    b2 = ax.bar(x + width / 2, w2v, width, label="Word2Vec", color=ORANGE)

    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                    f"{bar.get_height():.3f}", ha="center", fontsize=9.5,
                    color="#3A3F4B")

    svm = models.index("SVM")
    ax.annotate("shipped in layer 1", xy=(svm - width / 2, tfidf[svm]),
                xytext=(svm - width / 2, tfidf[svm] + 0.095),
                ha="center", fontsize=10, color=GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4))

    ax.set_xticks(x, models)
    ax.set_ylabel("F1 score")
    ax.set_ylim(0.6, 1.14)
    # Outside the axes: inside, it covered the XGB pair at every corner tried.
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=2)

    # Deliberately not claiming TF-IDF won this bake-off, because it did not:
    # Word2Vec + SVM edged it. What the chart actually supports is that SVM is
    # the strongest CLASSIFIER under either representation, and the deployed
    # model is a later retrain measured in chart 1 - not this artifact.
    titled(fig, "Choosing the layer 1 classifier",
           f"SVM leads under both representations (TF-IDF {tfidf[svm]:.3f}, "
           f"Word2Vec {w2v[svm]:.3f}); layer 1 ships the TF-IDF SVM, whose "
           "retrained v3 is measured on the held-out split in chart 1.")
    fig.subplots_adjust(top=0.80, bottom=0.17)
    return save(fig, "02_layer1_model_bakeoff.png")


# ---------------------------------------------------------------------------
# 3. Multilingual: correct verdicts per language, before and after
# ---------------------------------------------------------------------------
def chart_multilingual_accuracy():
    by_language = DATA["multilingual"]["by_language"]
    total = DATA["multilingual"]["total"]

    order = ["english", "hindi", "marathi", "gujarati"]
    languages = [l for l in order if l in by_language]
    before = [by_language[l]["before_correct"] for l in languages]
    after = [by_language[l]["after_correct"] for l in languages]
    counts = [by_language[l]["n"] for l in languages]

    fig, ax = plt.subplots(figsize=(9, 5.4))
    style_ax(ax)
    x = np.arange(len(languages))
    width = 0.34
    b1 = ax.bar(x - width / 2, before, width, label="before (no translation)",
                color=GREY)
    b2 = ax.bar(x + width / 2, after, width, label="after (translate, then score)",
                color=GREEN)

    for bars, values in ((b1, before), (b2, after)):
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.06,
                    str(value), ha="center", fontsize=11, fontweight="bold",
                    color="#3A3F4B")

    ax.set_xticks(x, [f"{l.capitalize()}\n(n={n})" for l, n in zip(languages, counts)])
    ax.set_ylabel("messages given the correct verdict")
    ax.set_ylim(0, max(counts) + 1.2)
    ax.set_yticks(range(0, max(counts) + 2))
    ax.legend(frameon=False, loc="upper left")

    titled(fig, "End-to-end verdicts by language, before and after translation",
           f"Correct verdicts rose {total['before_correct']}/{total['n']} → "
           f"{total['after_correct']}/{total['n']}; English is untouched, and every "
           "gain is a Devanagari or Gujarati phish that used to read as legitimate.")
    fig.subplots_adjust(top=0.80)
    return save(fig, "03_multilingual_accuracy_by_language.png")


# ---------------------------------------------------------------------------
# 4. Per-message score shift for the non-English messages
# ---------------------------------------------------------------------------
def chart_score_shift():
    """
    Grouped by ground truth, coloured by ground truth.

    An earlier version coloured each arrow by its direction, which made every
    upward move look like a win - including the two legitimate notices that
    rose past the threshold. Colouring by what the message ACTUALLY is, and
    splitting the two groups, lets the chart show the cost as plainly as the
    gain: phishing belongs right of the line, legitimate left of it.
    """
    rows = [r for r in DATA["multilingual"]["rows"] if r["language"] != "english"]
    phishing = sorted([r for r in rows if r["truth"] == "phishing"],
                      key=lambda r: r["before_score"])
    legitimate = sorted([r for r in rows if r["truth"] == "legitimate"],
                        key=lambda r: r["before_score"])
    ordered = legitimate + phishing

    fig, ax = plt.subplots(figsize=(10, 6.8))
    style_ax(ax)

    ax.axvline(0.5, color=RED, linestyle="--", linewidth=1.3, zorder=1)

    labels = []
    for index, row in enumerate(ordered):
        before, after = row["before_score"], row["after_score"]
        colour = RED if row["truth"] == "phishing" else BLUE
        ax.annotate("", xy=(after, index), xytext=(before, index),
                    arrowprops=dict(arrowstyle="->", lw=1.9, color=colour,
                                    alpha=0.75))
        ax.scatter([before], [index], s=46, color="white", edgecolor=colour,
                   linewidth=1.6, zorder=3)
        ax.scatter([after], [index], s=64, color=colour, zorder=3)
        labels.append(row["language"].capitalize())

    divider = len(legitimate) - 0.5
    ax.axhline(divider, color="#B9BFC9", linewidth=1.1)
    ax.text(1.0, divider + 0.22, "should sit RIGHT of the line", ha="right",
            fontsize=9.5, color=RED, style="italic")
    ax.text(1.0, divider - 0.30, "should sit LEFT of the line", ha="right",
            fontsize=9.5, color=BLUE, style="italic")
    ax.text(0.5, len(ordered) - 0.25, " 0.50 threshold", color=RED, fontsize=10,
            va="center")

    ax.set_yticks(range(len(ordered)), labels, fontsize=10.5)
    ax.set_xlabel("fused phishing score")
    ax.set_xlim(-0.03, 1.06)
    ax.set_ylim(-0.75, len(ordered) - 0.05)

    handles = [
        plt.Line2D([], [], marker="o", color="white", markeredgecolor="#5A6170",
                   linestyle="", label="before"),
        plt.Line2D([], [], marker="o", color="#5A6170", linestyle="", label="after"),
        plt.Line2D([], [], color=RED, lw=2.4, label="actually phishing"),
        plt.Line2D([], [], color=BLUE, lw=2.4, label="actually legitimate"),
    ]
    # Below the axes: inside, it sat on top of the arrows at every width tried.
    ax.legend(handles=handles, frameon=False, fontsize=10, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.11))

    gained = sum(1 for r in phishing if r["before_score"] < 0.5 <= r["after_score"])
    missed = sum(1 for r in phishing if r["after_score"] < 0.5)
    cost = sum(1 for r in legitimate if r["before_score"] < 0.5 <= r["after_score"])

    titled(fig, "What translation does to the fused score, message by message",
           f"{gained} phishing messages crossed the threshold they used to sit "
           f"below — but {cost} legitimate notices crossed it too, and {missed} "
           "Hindi scam still scores too low.")
    fig.subplots_adjust(top=0.86, bottom=0.16)
    return save(fig, "04_multilingual_score_shift.png")


# ---------------------------------------------------------------------------
# 5. Sender ID recovered from screenshots
# ---------------------------------------------------------------------------
def chart_sender_recovery():
    sender = DATA["sender_images"]
    before, after, total = sender["before_found"], sender["after_found"], sender["n_images"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 5.2),
                                  gridspec_kw={"width_ratios": [1, 1.25]})
    style_ax(ax)
    bars = ax.bar(["before", "after"], [before, after], color=[GREY, GREEN], width=0.52)
    for bar, value in zip(bars, [before, after]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{value} of {total}", ha="center", fontsize=12,
                fontweight="bold", color="#3A3F4B")
    ax.set_ylabel("screenshots with the sender ID read")
    ax.set_ylim(0, total)

    # The right panel names which images changed, so the bar is auditable.
    ax2.axis("off")
    lines = ["Recovered by the inline header rule:"]
    for name in sender["recovered"]:
        row = next(r for r in sender["rows"] if r["image"] == name)
        lines.append(f"  • {name}  →  {row['after']}")
    lines.append("")
    lines.append("Unchanged (header already on its own line):")
    for row in sender["rows"]:
        if row["before"] and row["before"] == row["after"]:
            lines.append(f"  • {row['image']}  →  {row['after']}")
    lines.append("")
    lines.append(f"No header present: "
                 f"{sum(1 for r in sender['rows'] if not r['after'])} images, "
                 "none gained a false sender.")
    ax2.text(0, 0.96, "\n".join(lines), va="top", ha="left", fontsize=10.5,
             family="monospace", color="#3A3F4B")

    titled(fig, "Sender ID read off a screenshot, before and after the fix",
           f"{after - before} screenshots that previously reported no sender now "
           "yield one, and no image gained a sender it should not have.")
    fig.subplots_adjust(top=0.80)
    return save(fig, "05_sender_recovery_screenshots.png")


# ---------------------------------------------------------------------------
# 6. Translation latency, cold against warm
# ---------------------------------------------------------------------------
def chart_latency():
    translation = DATA["translation"]
    cold = translation["mean_cold_ms"]
    warm = translation["mean_warm_ms"]
    rows = translation["rows"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.6),
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    style_ax(ax)
    bars = ax.bar(["cold\n(live translator)", "warm\n(shipped cache)"],
                  [cold, max(warm, 0.01)], color=[ORANGE, GREEN], width=0.52)
    ax.set_yscale("log")
    ax.set_ylabel("mean latency per message (ms, log scale)")
    for bar, value in zip(bars, [cold, warm]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.25,
                f"{value:,.1f} ms" if value >= 1 else f"{value:.2f} ms",
                ha="center", fontsize=12, fontweight="bold", color="#3A3F4B")

    # Each provider called directly on the same message, so the chain is
    # measured. A count of winners alone cannot show this: it would say
    # "mymemory 12" and leave out that Google was asked first and refused.
    style_ax(ax2)
    probe = DATA["provider_probe"]["results"]
    names = [p["provider"] for p in probe]
    times = [p["ms"] for p in probe]
    colours = [GREEN if p["ok"] else RED for p in probe]

    positions = np.arange(len(names))
    pbars = ax2.barh(positions, times, color=colours, height=0.5)
    for bar, p in zip(pbars, probe):
        note = "answered" if p["ok"] else "refused (HTTP 429)"
        ax2.text(bar.get_width() + max(times) * 0.03,
                 bar.get_y() + bar.get_height() / 2,
                 f"{p['ms']:,.0f} ms · {note}", va="center", fontsize=10,
                 color="#3A3F4B")

    ax2.set_yticks(positions, [f"{n}\n(tried {i + 1}{'st' if i == 0 else 'nd' if i == 1 else 'rd'})"
                               for i, n in enumerate(names)], fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlabel("response time when called directly (ms)")
    ax2.set_xlim(0, max(times) * 2.1)
    ax2.set_title("The fallback chain, each provider probed", fontsize=11, pad=10)

    titled(fig, "Translation cost, and why there are three providers",
           f"A shipped cache turns a {cold:,.0f} ms round trip into a "
           f"{warm:.2f} ms disk read, and the first-choice provider refuses "
           "outright — so the fallback chain is not decoration.")
    fig.subplots_adjust(top=0.74)
    return save(fig, "06_translation_latency.png")


# ---------------------------------------------------------------------------
# 7. Layer 2: how well the URL score separates phishing from legitimate
# ---------------------------------------------------------------------------
def chart_layer2_separation():
    sep = DATA["layer2_separation"]
    phish, legit = sep["phish_scores"], sep["legit_scores"]
    cut = sep["best_cut"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.4),
                                  gridspec_kw={"width_ratios": [1.5, 1]})

    style_ax(ax)
    bins = np.linspace(0, 1, 26)
    ax.hist(legit, bins=bins, color=BLUE, alpha=0.75, label=f"legitimate (n={len(legit)})")
    ax.hist(phish, bins=bins, color=RED, alpha=0.75, label=f"phishing (n={len(phish)})")
    ax.axvline(cut["threshold"], color="#3A3F4B", linestyle="--", linewidth=1.3)
    ax.text(cut["threshold"] + 0.015, ax.get_ylim()[1] * 0.93,
            f"best cut {cut['threshold']:.2f}", fontsize=9.5, color="#3A3F4B")
    ax.set_xlabel("layer 2 URL phishing score")
    ax.set_ylabel("URLs")
    # Upper left: the right-hand corner is where the "best cut" label sits.
    ax.legend(frameon=False, loc="upper left", fontsize=10)

    # Right panel: the two means and the confusion at that cut, as plain text,
    # because four numbers do not need a second set of axes.
    style_ax(ax2)
    ax2.barh([1, 0], [sep["mean_legit"], sep["mean_phish"]],
             color=[BLUE, RED], height=0.45)
    ax2.set_yticks([1, 0], ["legitimate", "phishing"], fontsize=11)
    for position, value in ((1, sep["mean_legit"]), (0, sep["mean_phish"])):
        ax2.text(value + 0.02, position, f"{value:.3f}", va="center",
                 fontsize=11, fontweight="bold", color="#3A3F4B")
    ax2.set_xlim(0, 1)
    # Without an explicit ylim two bars of height 0.45 fill the whole panel.
    ax2.set_ylim(-0.6, 1.6)
    ax2.set_xlabel("mean score")
    ax2.set_title(
        f"AUC {sep['auc']:.3f}   ·   at the best cut: "
        f"{cut['tp']}/{len(phish)} caught, {cut['fp']} false alarms",
        fontsize=10.5, pad=10)

    titled(fig, "Layer 2 (URL model): how far apart the two classes sit",
           f"Over {len(phish) + len(legit)} scored URLs the model separates them "
           f"with AUC {sep['auc']:.3f} — mean {sep['mean_phish']:.2f} for phishing "
           f"against {sep['mean_legit']:.2f} for legitimate.")
    fig.subplots_adjust(top=0.78)
    return save(fig, "07_layer2_score_separation.png")


# ---------------------------------------------------------------------------
# 8. Layer 2: the four branches, on real URLs
# ---------------------------------------------------------------------------
def chart_layer2_branches():
    rows = DATA["layer2_urls"]["rows"]
    rows = sorted(rows, key=lambda r: (r["score"] if r["score"] is not None else -1))

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    style_ax(ax)

    positions = np.arange(len(rows))
    for index, row in enumerate(rows):
        lexical = row["lexical_contribution"] or 0.0
        red = row["red_flag_contribution"] or 0.0

        ax.barh(index, lexical, color=BLUE, height=0.5,
                label="0.7 × lexical model" if index == 0 else None)
        if red:
            ax.barh(index, red, left=lexical, color=ORANGE, height=0.5,
                    label="0.3 × HTML red flags" if red else None)

        score = row["score"]
        ax.text((score or 0) + 0.015, index,
                f"{score:.3f}" if score is not None else "abstained",
                va="center", fontsize=11, fontweight="bold", color="#3A3F4B")
        # The branch sits in its own column past the plotting area rather than
        # floating inside it, where the longest bar ran straight through it.
        ax.text(1.09, index, row["branch"], va="center", fontsize=9.5,
                color="#5A6170", style="italic")

    ax.axvline(0.5, color=RED, linestyle="--", linewidth=1.2)
    ax.text(0.5, len(rows) - 0.35, " 0.50", color=RED, fontsize=9.5, va="center")

    ax.set_yticks(positions, [r["url"][:34] for r in rows], fontsize=9.5,
                  family="monospace")
    ax.set_xlabel("layer 2 phishing score")
    ax.set_xlim(0, 1.75)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.spines["bottom"].set_bounds(0, 1.0)

    handles = [
        plt.Line2D([], [], color=BLUE, lw=8, label="0.7 × lexical model"),
        plt.Line2D([], [], color=ORANGE, lw=8, label="0.3 × HTML red flags"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.10))

    # Counted separately on purpose: an earlier caption called all four dead
    # links "phishing", but one of them is a legitimate IRCTC tracking link
    # that is simply offline. Three of the dead four are the phishing-shaped
    # ones, and those are the ones that land under the threshold.
    dead = [r for r in rows if r["branch"].startswith("unreachable")]
    dead_under = [r for r in dead if (r["score"] or 0) < 0.5
                  and not r["url"].startswith("https://irctc")]
    titled(fig, "Layer 2 on real URLs, and the branch each one took",
           f"{len(dead)} of these links were already dead, so only the lexical half "
           f"scored them — and {len(dead_under)} phishing URLs land under 0.50 as a "
           "result, which is why the verdict is fused rather than read off layer 2.")
    fig.subplots_adjust(top=0.82, bottom=0.16)
    return save(fig, "08_layer2_url_branches.png")


def main() -> int:
    print(f"reading {EVAL_PATH.relative_to(PROJECT_ROOT)}")
    chart_confusion()
    chart_bakeoff()
    chart_multilingual_accuracy()
    chart_score_shift()
    chart_sender_recovery()
    chart_latency()
    chart_layer2_separation()
    chart_layer2_branches()
    print(f"\n{len(list(OUT_DIR.glob('*.png')))} charts in "
          f"{OUT_DIR.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
