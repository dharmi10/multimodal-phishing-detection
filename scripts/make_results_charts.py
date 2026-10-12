"""
Generates the Results & Analysis charts for the presentation deck.
Reads numbers already produced by the pipeline (results/ml_results.json) plus
the evaluation runs recorded in the PPT prep session; does not retrain anything.
Saves PNGs to docs/charts/, which is what README.md embeds.

Run from project root: python scripts/make_results_charts.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHARTS_DIR = PROJECT_ROOT / "docs" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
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

BLUE = "#2E5EAA"     # TF-IDF / primary
ORANGE = "#E8743B"   # Word2Vec / secondary
GREEN = "#2E8B57"    # fusion / deployed / "good"
GREY = "#9AA3AF"      # neutral / baseline


def style_ax(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#B9BFC9")
    ax.spines["bottom"].set_color("#B9BFC9")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# 1. Layer-1 bake-off: TF-IDF vs Word2Vec, F1 score, across 5 classifiers
# ---------------------------------------------------------------------------
with open(PROJECT_ROOT / "results" / "ml_results.json") as f:
    bakeoff = json.load(f)

models = ["LR", "NB", "SVM", "RF", "XGB"]
tfidf_f1 = [bakeoff["TFIDF"][m]["f1"] for m in models]
w2v_f1 = [bakeoff["W2V"][m]["f1"] for m in models]

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(models))
width = 0.34
bars1 = ax.bar(x - width / 2, tfidf_f1, width, label="TF-IDF", color=BLUE)
bars2 = ax.bar(x + width / 2, w2v_f1, width, label="Word2Vec", color=ORANGE)

for bars in (bars1, bars2):
    for b in bars:
        ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9.5, color="#3A3F4B", xytext=(0, 2),
                    textcoords="offset points")

ax.set_xticks(x)
ax.set_xticklabels(["Logistic\nRegression", "Naive\nBayes", "SVM\n(rbf)", "Random\nForest", "XGBoost"])
ax.set_ylabel("F1 score")
ax.set_ylim(0, 1.09)
ax.set_title("Layer 1 text-model bake-off: TF-IDF vs. Word2Vec features", fontsize=13, fontweight="bold", pad=14)
ax.legend(frameon=False, loc="lower right")
style_ax(ax)
fig.tight_layout()
fig.savefig(CHARTS_DIR / "chart1_layer1_bakeoff_f1.png", dpi=200)
plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Deployed Layer 1 (TF-IDF+SVM) version history on the untouched test set
# ---------------------------------------------------------------------------
versions = ["v1\n(bake-off)", "v2\n(+augmented\ntransactional SMS)", "v3 — deployed\n(+custom legit SMS)"]
acc = [0.9974, 0.9968, 0.9965]
prec = [1.0000, 1.0000, 1.0000]
rec = [0.9841, 0.9806, 0.9788]
f1 = [0.9920, 0.9902, 0.9893]

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(versions))
width = 0.2
metrics = [("Accuracy", acc, BLUE), ("Precision", prec, GREEN), ("Recall", rec, ORANGE), ("F1", f1, GREY)]
for i, (name, vals, color) in enumerate(metrics):
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, vals, width, label=name, color=color)
    for b in bars:
        ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=7.8, rotation=90, xytext=(0, 3),
                    textcoords="offset points")

ax.set_xticks(x)
ax.set_xticklabels(versions)
ax.set_ylabel("Score")
ax.set_ylim(0.9, 1.07)
ax.set_title("Deployed layer 1 (TF-IDF + SVM) across retraining stages\n— held out, untouched test set", fontsize=12.5, fontweight="bold", pad=14)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
style_ax(ax)
fig.tight_layout()
fig.savefig(CHARTS_DIR / "chart2_layer1_version_history.png", dpi=200)
plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Pipeline layers vs. fusion (evaluated on the 433-row custom dataset)
# ---------------------------------------------------------------------------
layers = ["Layer 1\ntext (SVM)", "Layer 2\nURL (TF-IDF+NB)", "Layer 3\nsender lookup", "Fusion\n(logistic regression)"]
layer_acc = [0.9792, 0.9096, 1.0000, 0.9815]
layer_f1 = [0.9467, None, None, 0.9524]  # only l1 and fusion have f1 reported at this granularity
n_rows = [433, 177, 194, 433]

fig, ax = plt.subplots(figsize=(8, 5))
colors = [BLUE, ORANGE, GREY, GREEN]
bars = ax.bar(layers, layer_acc, color=colors, width=0.55)
for b, n in zip(bars, n_rows):
    ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                ha="center", va="bottom", fontsize=10.5, xytext=(0, 3), textcoords="offset points")
    ax.annotate(f"n={n}", (b.get_x() + b.get_width() / 2, 0.02),
                ha="center", va="bottom", fontsize=9, color="white")

ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1.08)
ax.set_title("Each layer alone vs. the fusion verdict\n(custom dataset, out-of-fold)", fontsize=13, fontweight="bold", pad=14)
style_ax(ax)
fig.tight_layout()
fig.savefig(CHARTS_DIR / "chart3_layers_vs_fusion.png", dpi=200)
plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Fusion layer confusion matrix (5-fold out-of-fold CV, 433 rows)
# ---------------------------------------------------------------------------
cm = np.array([[345, 8], [0, 80]])  # rows: actual [legit, phishing], cols: predicted [legit, phishing]
labels = ["Legit", "Phishing"]

fig, ax = plt.subplots(figsize=(5.5, 5))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(labels); ax.set_yticklabels(labels)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Fusion layer confusion matrix\n(5-fold out-of-fold CV, n=433)", fontsize=12.5, fontweight="bold", pad=14)
for i in range(2):
    for j in range(2):
        val = cm[i, j]
        color = "white" if val > cm.max() / 2 else "#1f2937"
        ax.text(j, i, str(val), ha="center", va="center", fontsize=20, color=color, fontweight="bold")
for spine in ax.spines.values():
    spine.set_visible(False)
fig.tight_layout()
fig.savefig(CHARTS_DIR / "chart4_fusion_confusion_matrix.png", dpi=200)
plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Dataset composition: SMS corpus & URL corpus class balance
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

sms_counts = [14414, 2836]
url_counts = [393125, 156422]
sms_labels = ["Legit\n14,414 (83.6%)", "Phishing\n2,836 (16.4%)"]
url_labels = ["Good\n393,125 (71.5%)", "Bad\n156,422 (28.5%)"]

for ax, counts, labs, title in (
    (axes[0], sms_counts, sms_labels, "SMS corpus\n(17,250 messages)"),
    (axes[1], url_counts, url_labels, "URL corpus\n(549,547 URLs)"),
):
    bars = ax.bar([0, 1], counts, color=[GREY, ORANGE], width=0.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labs)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Count")
    style_ax(ax)

fig.suptitle("Class imbalance across the two training corpora", fontsize=13.5, fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(CHARTS_DIR / "chart5_dataset_composition.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Saved 5 charts to {CHARTS_DIR}:")
for p in ["chart1_layer1_bakeoff_f1.png", "chart2_layer1_version_history.png",
          "chart3_layers_vs_fusion.png", "chart4_fusion_confusion_matrix.png",
          "chart5_dataset_composition.png"]:
    print(" -", p)
