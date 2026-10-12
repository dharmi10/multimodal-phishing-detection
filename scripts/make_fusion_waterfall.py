"""
Generates fusion_waterfall_example.png, embedded in README.md.

A worked, self-consistent example of how the fusion layer's log-odds
decomposition adds up — see src/pipeline/fusion.py's decompose(). The
contributions here are chosen to be clean and to land on the same score
(0.89) the README's prose quotes; they are not pulled from a real
inference call. The pipeline's own architecture diagram lives separately
as a hand-built SVG — see scripts/make_architecture_svg.py.

Run from project root: python scripts/make_fusion_waterfall.py
Saves the PNG to docs/charts/, alongside the results charts.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHARTS_DIR = PROJECT_ROOT / "docs" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "text.color": "#2B2F38",
    "figure.facecolor": "white",
})

INK = "#2B2F38"
BLUE = "#2E5EAA"      # layer 1 — text
ORANGE = "#E8743B"    # layer 2 — URL
TEAL = "#2E8B9A"      # layer 3 — sender
GREEN = "#2E8B57"     # final / verdict
GREY = "#9AA3AF"      # neutral / baseline
LINE = "#B9BFC9"


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


baseline_logit = -0.20
steps = [
    ("Baseline\n(no layer\ncontributes)", 0.0, baseline_logit),
    ("+ Layer 1\ntext model\n(measured 0.87)", baseline_logit, 1.50),
    ("+ Layer 2\nURL model\n(measured 0.92)", baseline_logit + 1.50, 0.80),
    ("Layer 3\nsender register\n(no match)", baseline_logit + 2.30, 0.00),
]
final_logit = baseline_logit + 1.50 + 0.80 + 0.00

fig, ax = plt.subplots(figsize=(9.5, 5.8))
colors = [GREY, BLUE, ORANGE, TEAL]
labels = [s[0] for s in steps] + ["Final"]
x = np.arange(len(labels))

for i, (lab, bottom, height) in enumerate(steps):
    ax.bar(i, height if height != 0 else 0.05, bottom=bottom, width=0.58,
           color=colors[i], edgecolor="white", linewidth=0.6,
           zorder=3, alpha=1.0 if height != 0 else 0.35)
    top = bottom + height
    tag = f"{height:+.2f}" if i > 0 else f"{height:+.2f} (intercept)"
    ax.annotate(tag, (i, top), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=9.5, color=INK, fontweight="bold")

ax.bar(len(steps), final_logit, width=0.58, color=GREEN, edgecolor="white",
       linewidth=0.6, zorder=3)
ax.annotate(f"{final_logit:+.2f}", (len(steps), final_logit), xytext=(0, 6),
            textcoords="offset points", ha="center", fontsize=9.5, color=INK,
            fontweight="bold")

# connecting dotted guide lines (classic waterfall look)
for i in range(len(steps)):
    top = steps[i][1] + steps[i][2]
    nxt = i + 1
    ax.plot([i + 0.29, nxt - 0.29], [top, top], color=LINE, lw=1.0, ls=":", zorder=1)

ax.set_xticks(list(x) + [len(steps)])
ax.set_xticklabels(labels + ["Final"], fontsize=9.6)
ax.set_ylabel("log-odds (logit)")
ax.set_title("Fusion score, decomposed exactly\n(a worked example — the sum is an identity, not an estimate)",
             fontsize=12.5, fontweight="bold", pad=14)
ax.axhline(0, color=LINE, lw=0.8)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color(LINE)
ax.spines["bottom"].set_color(LINE)
ax.grid(axis="y", color="#E4E7EC", linewidth=0.8)
ax.set_axisbelow(True)

ax2 = ax.twinx()
ax2.set_ylim(sigmoid(np.array(ax.get_ylim())))
ax2.set_ylabel("score = sigmoid(logit)")
for spine in ("top",):
    ax2.spines[spine].set_visible(False)

final_score = sigmoid(final_logit)
baseline_score = sigmoid(baseline_logit)
ax.text(0, ax.get_ylim()[0] - 0.35,
        f"baseline score {baseline_score:.4f}", ha="center", fontsize=8.6, color="#5A6070")
ax.text(len(steps), ax.get_ylim()[0] - 0.35,
        f"final score {final_score:.4f}  →  PHISHING", ha="center", fontsize=8.6,
        color=GREEN, fontweight="bold")

fig.tight_layout()
fig.savefig(CHARTS_DIR / "fusion_waterfall_example.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"wrote {CHARTS_DIR / 'fusion_waterfall_example.png'}")
