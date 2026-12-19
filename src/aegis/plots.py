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
