"""Small matplotlib helpers. Colours match the report and slides."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

NAVY = "#12355B"
TEAL = "#0E9594"
AMBER = "#EE964B"
GREY = "#9AA5B1"
CORAL = "#E4572E"

FAMILY_ORDER = ["Normal", "DoS", "Probe", "R2L", "U2R"]
FAMILY_COLORS = {
    "Normal": TEAL,
    "DoS": NAVY,
    "Probe": AMBER,
    "R2L": CORAL,
    "U2R": "#7B2CBF",
}


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def plot_history(history, path):
    epochs = range(1, len(history.history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epochs, history.history["loss"], color=NAVY, lw=2, label="Train")
    axes[0].plot(epochs, history.history["val_loss"], color=AMBER, lw=2, label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Binary crossentropy")
    axes[1].plot(epochs, history.history["accuracy"], color=TEAL, lw=2, label="Train")
    axes[1].plot(epochs, history.history["val_accuracy"], color=NAVY, lw=2, label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set_ylim(0.9, 1.005)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Training history", fontsize=13, color=NAVY)
    _save(fig, path)


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Intrusion"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix on the test set", color=NAVY)
    _save(fig, path)


def plot_label_counts(counts, path, top=8):
    """Bar chart of the most common original labels."""
    top_counts = counts.head(top)
    n_bars = len(top_counts)
    colors = ([TEAL, NAVY] + [AMBER] * max(0, n_bars - 2))[:n_bars]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bars = ax.barh([x.rstrip(".") for x in top_counts.index][::-1],
                    top_counts.values[::-1], color=colors)
    ax.bar_label(bars, fmt="{:,.0f}", padding=3, fontsize=9)
    ax.set_xlabel("Connections in the 10 percent file")
    title = "Most common labels"
    if n_bars >= 3 and str(top_counts.index[2]) == "normal.":
        title += " (normal is the third bar)"
    ax.set_title(title, color=NAVY)
    ax.grid(axis="x", alpha=0.25)
    _save(fig, path)


def plot_attack_families(counts, path):
    """Donut chart of normal traffic and attack family counts."""
    items = [(str(k), int(v)) for k, v in counts.items() if v and int(v) > 0]
    items.sort(key=lambda item: item[1], reverse=True)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    if not items:
        ax.text(0.5, 0.5, "No labelled rows", ha="center", va="center")
        ax.axis("off")
        _save(fig, path)
        return
    labels = [name for name, _ in items]
    values = [value for _, value in items]
    total = sum(values)
    colors = [FAMILY_COLORS.get(name, GREY) for name in labels]
    wedges, _ = ax.pie(
        values,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.36, "edgecolor": "white", "linewidth": 2},
    )
    ax.text(0, 0.08, f"{total:,}", ha="center", va="center",
            fontsize=20, fontweight="bold", color=NAVY)
    ax.text(0, -0.15, "connections", ha="center", va="center",
            fontsize=10, color=GREY)
    legend_labels = [
        f"{name}: {value:,} ({value / total:.2%})" for name, value in items
    ]
    ax.legend(wedges, legend_labels, loc="center left",
              bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)
    ax.set_title("Where the connections go", color=NAVY,
                 fontsize=14, fontweight="bold")
    ax.axis("equal")
    _save(fig, path)


def plot_family_detection(stats, path):
    """Horizontal bars showing correct-verdict rate for each traffic family."""
    rows = []
    for family in FAMILY_ORDER:
        entry = stats.get(family)
        if entry and entry.get("count"):
            rows.append((
                family, int(entry["count"]), int(entry["correct"]),
                float(entry["rate"]),
            ))
    for family, entry in stats.items():
        if (family not in FAMILY_ORDER and entry and entry.get("count")):
            rows.append((
                family, int(entry["count"]), int(entry["correct"]),
                float(entry["rate"]),
            ))
    fig, ax = plt.subplots(figsize=(8.8, 4.1))
    if not rows:
        ax.text(0.5, 0.5, "No labelled test rows", ha="center", va="center")
        ax.axis("off")
        _save(fig, path)
        return
    labels = [f"{family}  (n={count:,})" for family, count, _, _ in rows]
    rates = [rate * 100 for _, _, _, rate in rows]
    colors = [FAMILY_COLORS.get(family, NAVY) for family, _, _, _ in rows]
    bars = ax.barh(labels[::-1], rates[::-1], color=colors[::-1], height=0.62)
    annotations = [
        f"{rate * 100:.2f}%  ({correct:,}/{count:,})"
        for _, count, correct, rate in rows
    ]
    ax.bar_label(bars, labels=annotations[::-1], padding=5,
                 fontsize=9, color=NAVY)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Correct verdict rate (%)")
    ax.set_title("Who gets the right verdict? Accuracy by traffic family",
                 color=NAVY, fontsize=13, fontweight="bold", pad=20)
    ax.text(
        0.0, 1.01,
        "Normal = correctly called normal; attacks = detected as intrusion "
        "(held-out test set)",
        transform=ax.transAxes, fontsize=8.5, color=GREY, va="bottom",
    )
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    _save(fig, path)


def plot_confidence(proba, y_true, path, threshold=0.5):
    """Log-scale histogram of predicted intrusion probabilities by true class."""
    p = np.asarray(proba, dtype=float).reshape(-1)
    y = np.asarray(y_true).reshape(-1).astype(int)
    pred = (p >= threshold).astype(int)
    false_pos = int(np.sum((pred == 1) & (y == 0)))
    false_neg = int(np.sum((pred == 0) & (y == 1)))
    bins = np.linspace(0.0, 1.0, 51)
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    ax.hist(p[y == 0], bins=bins, color=TEAL, alpha=0.7,
            edgecolor="white", linewidth=0.5, label="Actually normal")
    ax.hist(p[y == 1], bins=bins, color=CORAL, alpha=0.6,
            edgecolor="white", linewidth=0.5, label="Actually intrusion")
    ax.set_yscale("log")
    ax.axvline(threshold, color=NAVY, lw=1.8, ls="--",
               label=f"Threshold ({threshold:g})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Predicted probability of intrusion")
    ax.set_ylabel("Test connections (log scale)")
    ax.set_title("How confident is the model? Two piles at the ends",
                 color=NAVY, fontsize=13, fontweight="bold", pad=26)
    ax.text(
        0.5, 1.01,
        f"{false_pos + false_neg:,} mistakes in {len(y):,} test rows "
        f"({false_pos} false alarms, {false_neg} missed intrusions)",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=9, color=CORAL,
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, loc="center")
    _save(fig, path)


def plot_pca_variance(explained_variance_ratio, n_components, path):
    """Variance kept per PCA component and cumulative."""
    ratio = np.asarray(explained_variance_ratio, dtype=float).reshape(-1)
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    if ratio.size == 0:
        ax.text(0.5, 0.5, "PCA was not used", ha="center", va="center")
        ax.axis("off")
        _save(fig, path)
        return
    components = np.arange(1, ratio.size + 1)
    cumulative = np.cumsum(ratio) * 100
    chosen = int(min(max(n_components, 1), ratio.size))
    ax.bar(components, ratio * 100, color=TEAL, alpha=0.35,
           label="Variance of each component")
    ax.plot(components, cumulative, color=NAVY, lw=2.5,
            marker="o", markersize=3.5, label="Cumulative variance")
    ax.axvline(chosen, color=CORAL, ls="--", lw=1.5)
    ax.scatter([chosen], [cumulative[chosen - 1]], color=CORAL, s=55, zorder=5)
    ax.annotate(
        f"{chosen} components keep {cumulative[chosen - 1]:.1f}% of the variance",
        xy=(chosen, cumulative[chosen - 1]),
        xytext=(max(1, ratio.size * 0.40), 56),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.4},
        fontsize=9.5, color=CORAL, fontweight="bold",
    )
    ax.set_ylim(0, 105)
    ax.set_xlim(0.4, ratio.size + 0.6)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("PCA: how much variance survives the squeeze?",
                 color=NAVY, fontsize=13, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    _save(fig, path)


def plot_threshold_tradeoff(y_true, proba, path, threshold=0.5):
    """False positives and false negatives as the decision threshold moves."""
    y = np.asarray(y_true).reshape(-1).astype(int)
    p = np.asarray(proba, dtype=float).reshape(-1)
    thresholds = np.linspace(0.01, 0.99, 99)
    fp = np.array([int(np.sum((p >= t) & (y == 0))) for t in thresholds])
    fn = np.array([int(np.sum((p < t) & (y == 1))) for t in thresholds])
    fig, ax = plt.subplots(figsize=(8.8, 4.3))

    def _positive(values):
        return np.where(values > 0, values, np.nan)

    ax.plot(thresholds, _positive(fp), color=CORAL, lw=2.3,
            label="False alarms (normal flagged as intrusion)")
    ax.plot(thresholds, _positive(fn), color=TEAL, lw=2.3,
            label="Missed intrusions (attack called normal)")
    ax.set_yscale("log")
    ax.axvline(threshold, color=NAVY, ls="--", lw=1.5)
    chosen_fp = int(np.sum((p >= threshold) & (y == 0)))
    chosen_fn = int(np.sum((p < threshold) & (y == 1)))
    ax.scatter([threshold, threshold], [max(chosen_fp, 1e-9), max(chosen_fn, 1e-9)],
               color=[CORAL, TEAL], s=40, zorder=5)
    text_x = min(threshold + 0.06, 0.60)
    ax.annotate(
        f"at {threshold:g}: {chosen_fp} false alarms, {chosen_fn} misses",
        xy=(threshold, max(chosen_fp, 1)),
        xytext=(text_x, max(chosen_fp, 1) * 6),
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.2},
        fontsize=8.5, color=NAVY, fontweight="bold",
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Errors on test set (log scale)")
    ax.set_title("Turning the alarm dial: false alarms vs missed attacks",
                 color=NAVY, fontsize=13, fontweight="bold")
    ax.grid(which="both", alpha=0.2)
    ax.legend(loc="lower center", frameon=True, fontsize=8.5)
    _save(fig, path)
