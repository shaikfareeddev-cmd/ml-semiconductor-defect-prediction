"""Create every figure in figures/ from the raw data and results/ outputs.

Run train_evaluate.py first; the EDA figures only need the raw data.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from defect_ml.data import load_secom, split  # noqa: E402
from defect_ml.evaluation import THRESHOLDS, evaluate  # noqa: E402

FIG = ROOT / "figures"
RESULTS = ROOT / "results"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print(f"  figures/{name}")


def class_balance(y):
    counts = y.value_counts().reindex([-1, 1])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.barh(["Pass (-1)", "Fail (+1)"], counts.values, color=[BLUE, ORANGE], height=0.55)
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_width() + 15, bar.get_y() + bar.get_height() / 2,
                f"{n:,}  ({n / len(y):.1%})", va="center", color=INK)
    ax.set_xlim(0, counts.max() * 1.25)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of wafers")
    ax.set_title("Class imbalance: about 1 in 15 wafers fails")
    save(fig, "01_class_balance.png")


def missing_values(X_train):
    pct = X_train.isna().mean().mul(100).sort_values(ascending=False).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(np.arange(len(pct)), pct, color=BLUE, alpha=0.25, linewidth=0)
    ax.plot(np.arange(len(pct)), pct, color=BLUE, linewidth=2)
    ax.axhline(60, color=ORANGE, linewidth=1.5, linestyle="--")
    dropped = int((pct > 60).sum())
    ax.text(len(pct) * 0.98, 63, f"60 % cut-off: {dropped} sensors dropped",
            ha="right", color=INK)
    with_missing = int((pct > 0).sum())
    ax.set_title(f"Missing values: {with_missing} of {len(pct)} sensors have gaps")
    ax.set_xlabel("Sensors, sorted by share of missing readings")
    ax.set_ylabel("Missing readings (%)")
    ax.set_xlim(0, len(pct))
    ax.set_ylim(0, 100)
    save(fig, "02_missing_values.png")


def feature_reduction(metrics):
    stages = metrics["feature_reduction"]
    labels, values = list(stages)[::-1], list(stages.values())[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.barh(labels, values, color=BLUE, height=0.6)
    bars[0].set_color(ORANGE)
    for bar, v in zip(bars, values):
        ax.text(bar.get_width() + 6, bar.get_y() + bar.get_height() / 2, str(v),
                va="center", color=INK)
    ax.set_xlim(0, max(values) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of sensors")
    ax.set_title("Feature reduction, fitted on training data only")
    save(fig, "03_feature_reduction.png")


def imbalance_strategies(search):
    trees = search[search["family"] == "Extra trees"]
    best = trees.loc[trees.groupby("balancing")["cost_eur"].idxmin()]
    order = ["none", "smote", "weights"]
    names = {"none": "No balancing", "smote": "SMOTE oversampling",
             "weights": "Class weights"}
    best = best.set_index("balancing").loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    labels = [names[b] for b in order]
    axes[0].barh(labels, best["recall"] * 100, color=BLUE, height=0.55)
    axes[0].set_title("Defects caught (recall)")
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("%")
    axes[1].barh(labels, best["cost_per_wafer_eur"], color=ORANGE, height=0.55)
    axes[1].set_title("Cost per wafer")
    axes[1].set_xlabel("EUR")
    for ax, col, fmt in ((axes[0], "recall", "{:.0%}"), (axes[1], "cost_per_wafer_eur", "{:.0f}")):
        for i, v in enumerate(best[col]):
            ax.text((v * 100 if col == "recall" else v) * 1.02, i, fmt.format(v),
                    va="center", color=INK)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    fig.suptitle("Handling class imbalance (Extra trees, 5-fold CV, best threshold each)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "04_imbalance_strategies.png")


def model_comparison(search, n_train, n_fail):
    best = search.loc[search.groupby("family")["cost_eur"].idxmin()]
    best = best.sort_values("cost_per_wafer_eur")
    refs = {
        "Always pass (no inspection)": n_fail * 5000 / n_train,
        "Always flag (inspect all)": (n_train - n_fail) * 200 / n_train,
    }
    labels = list(best["family"]) + list(refs)
    values = list(best["cost_per_wafer_eur"]) + list(refs.values())
    colors = [ORANGE] + [BLUE] * (len(best) - 1) + ["#b3b3b3"] * len(refs)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(labels, values, color=colors, height=0.6)
    for i, v in enumerate(values):
        ax.text(v + 3, i, f"{v:.0f}", va="center", color=INK)
    recalls = list(best["recall"])
    for i, r in enumerate(recalls):
        ax.text(4, i, f"recall {r:.0%}", va="center", color="white", fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Expected cost per wafer (EUR), out-of-fold on training data")
    ax.set_title("Model comparison: lower is better")
    save(fig, "05_model_comparison.png")


def threshold_curve(scores, metrics):
    y, s = scores["y_train"], scores["oof_selected"]
    rows = [evaluate(y, s, t) for t in THRESHOLDS]
    t = [r["threshold"] for r in rows]
    cost = [r["cost_per_wafer_eur"] for r in rows]
    recall = [r["recall"] for r in rows]
    chosen = metrics["threshold"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2]})
    axes[0].plot(t, cost, color=BLUE, linewidth=2)
    axes[0].set_ylabel("Cost per wafer (EUR)")
    axes[0].set_title("Choosing the decision threshold (out-of-fold, training data)")
    axes[1].plot(t, recall, color=ORANGE, linewidth=2)
    axes[1].set_ylabel("Recall")
    axes[1].set_xlabel("Decision threshold on predicted defect probability")
    axes[1].set_ylim(0, 1.05)
    for ax in axes:
        ax.axvline(chosen, color=MUTED, linestyle="--", linewidth=1)
    axes[0].text(chosen + 0.01, max(cost) * 0.92, f"chosen: {chosen:.2f}", color=INK)
    axes[0].text(0.5, max(cost) * 0.92, "default 0.50", color=MUTED)
    axes[0].axvline(0.5, color=GRID, linewidth=1)
    save(fig, "06_threshold_cost.png")


def confusion(metrics):
    m = metrics["test"]["Selected model (tuned threshold)"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    rates = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1.3)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({rates[i, j]:.0%} of row)", ha="center",
                    va="center", color=INK, fontsize=11)
    ax.set_xticks([0, 1], ["Predicted pass", "Predicted fail"])
    ax.set_yticks([0, 1], ["Actual pass", "Actual fail"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Hold-out test set ({metrics['n_test']} wafers), threshold {metrics['threshold']:.2f}")
    save(fig, "07_confusion_matrix_test.png")


def roc_pr(scores, metrics):
    y = scores["y_test"]
    sel, base = scores["test_selected"], scores["test_baseline"]
    t = metrics["test"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for s, color, label, key in (
        (sel, BLUE, "Selected model", "Selected model (tuned threshold)"),
        (base, ORANGE, "Random forest baseline", "Random forest baseline (0.50)"),
    ):
        fpr, tpr, _ = roc_curve(y, s, pos_label=1)
        axes[0].plot(fpr, tpr, color=color, linewidth=2,
                     label=f"{label} (AUC {t[key]['roc_auc']:.2f})")
        prec, rec, _ = precision_recall_curve(y, s, pos_label=1)
        axes[1].plot(rec, prec, color=color, linewidth=2,
                     label=f"{label} (AP {t[key]['pr_auc']:.2f})")
    axes[0].plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate (recall)")
    axes[0].set_title("ROC curve, hold-out test")
    prevalence = (y == 1).mean()
    axes[1].axhline(prevalence, color=MUTED, linestyle="--", linewidth=1)
    axes[1].text(0.02, prevalence - 0.045, f"random guess: {prevalence:.2f}", ha="left", color=MUTED)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curve, hold-out test")
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "upper right", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    fig.tight_layout()
    save(fig, "08_roc_pr_test.png")


def top_sensors(metrics):
    top = pd.Series(metrics["top_sensors"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(top.index, top.values, color=BLUE, height=0.65)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Importance in the final model")
    ax.set_title("Most informative sensors (top 15)")
    save(fig, "09_top_sensors.png")


def main():
    FIG.mkdir(exist_ok=True)
    X, y = load_secom()
    X_train, _, _, _ = split(X, y)
    print("Writing figures:")
    class_balance(y)
    missing_values(X_train)

    metrics_file = RESULTS / "metrics.json"
    if not metrics_file.is_file():
        print("results/metrics.json missing: run scripts/train_evaluate.py for the model figures")
        return
    metrics = json.loads(metrics_file.read_text())
    search = pd.read_csv(RESULTS / "cv_search.csv")
    scores = np.load(RESULTS / "scores.npz")
    feature_reduction(metrics)
    imbalance_strategies(search)
    model_comparison(search, metrics["n_train"], int((scores["y_train"] == 1).sum()))
    threshold_curve(scores, metrics)
    confusion(metrics)
    roc_pr(scores, metrics)
    top_sensors(metrics)


if __name__ == "__main__":
    main()
