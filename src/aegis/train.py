"""Train Aegis and evaluate it on a held-out test set.

Install the project in editable mode from the repository root, then run:

    pip install -e .
    python -m aegis.train

The dataset downloads automatically on the first run if it is not already
in data/. Outputs land in results/ (metrics.json and model.keras) and the
figures folder (training curves, confusion matrix, label distribution,
attack-family mix, per-family accuracy, confidence histogram, PCA variance
and threshold trade-off charts).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

from aegis.data import (
    ATTACK_GROUPS, FEATURES, TARGET, binary_target, group_counts,
    label_counts, load_dataset,
)
from aegis.model import build_model, class_weights, predict_labels
from aegis.plots import (
    plot_attack_families, plot_confidence, plot_confusion,
    plot_family_detection, plot_history, plot_label_counts,
    plot_pca_variance, plot_threshold_tradeoff,
)
from aegis.preprocess import build_preprocessor, split_data


def evaluate(model, X_test, y_test, threshold=0.5):
    """Full metric set on the test rows. Threshold is 0.5 unless told otherwise."""
    proba = model.predict(X_test, verbose=0).reshape(-1)
    pred = predict_labels(proba, threshold)
    cm = confusion_matrix(y_test, pred, labels=[0, 1]).tolist()
    roc_auc = None
    if len(np.unique(y_test)) == 2:
        roc_auc = float(roc_auc_score(y_test, proba))
    return proba, {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
    }


def family_detection(frame, test_index, y_test, pred):
    """Correct-verdict rate for normal traffic and each attack family."""
    labels = frame.loc[test_index, TARGET].astype(str).str.rstrip(".").to_numpy()
    truth = np.asarray(y_test).reshape(-1)
    pred = np.asarray(pred).reshape(-1)
    groups = {"Normal": ["normal"], **ATTACK_GROUPS}
    stats = {}
    for family, names in groups.items():
        mask = np.isin(labels, names)
        count = int(mask.sum())
        correct = int(np.sum(pred[mask] == truth[mask]))
        stats[family] = {
            "count": count,
            "correct": correct,
            "rate": float(correct / count) if count else None,
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=None, help="path to kddcup.data_10_percent.gz")
    parser.add_argument("--components", type=int, default=32, help="PCA components, 0 turns PCA off")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--hidden", default="128,64,32", help="hidden layer sizes, comma separated")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None, help="cap rows, handy for a quick smoke run")
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--figures-dir", default="docs/figures")
    args = parser.parse_args()

    import keras

    started = time.time()
    frame = load_dataset(args.data)
    if args.max_rows:
        n_rows = min(args.max_rows, len(frame))
        frame = frame.sample(n_rows, random_state=args.seed).reset_index(drop=True)
    y = binary_target(frame)
    X = frame[FEATURES]

    print(f"rows: {len(frame)}, intrusion share: {y.mean():.1%}")
    print("attack families:", group_counts(frame))

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(
        X, y, seed=args.seed, val_size=args.val_size, test_size=args.test_size
    )
    print(f"train {len(X_train)}, validation {len(X_val)}, test {len(X_test)}")

    # Fit everything that learns from data on the training rows only.
    prep = build_preprocessor(n_components=args.components, seed=args.seed)
    X_train_p = np.asarray(prep.fit_transform(X_train), dtype="float32")
    X_val_p = np.asarray(prep.transform(X_val), dtype="float32")
    X_test_p = np.asarray(prep.transform(X_test), dtype="float32")
    print(f"feature width after preprocessing: {X_train_p.shape[1]}")

    hidden = tuple(int(x) for x in args.hidden.split(",") if x.strip())
    model = build_model(X_train_p.shape[1], hidden=hidden,
                        learning_rate=args.learning_rate, seed=args.seed)
    model.summary()

    weights = None if args.no_class_weight else class_weights(y_train)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
        ),
    ]
    history = model.fit(
        X_train_p, np.asarray(y_train), validation_data=(X_val_p, np.asarray(y_val)),
        batch_size=args.batch_size, epochs=args.epochs,
        class_weight=weights, callbacks=callbacks, verbose=2,
    )

    proba, metrics = evaluate(model, X_test_p, y_test, threshold=args.threshold)
    cm = np.array(metrics["confusion_matrix"])
    pred = predict_labels(proba, args.threshold)
    family_stats = family_detection(frame, X_test.index, y_test, pred)
    explained = None
    pca_variance = None
    if "pca" in prep.named_steps:
        explained = prep.named_steps["pca"].explained_variance_ratio_
        pca_variance = float(np.sum(explained))
    print("\ntest metrics")
    for key in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]:
        value = metrics[key]
        formatted = "n/a" if value is None else f"{value:.4f}"
        print(f"  {key:18s} {formatted}")
    print("confusion matrix [normal, intrusion] rows are the true labels:")
    print(cm)

    figures = Path(args.figures_dir)
    families = group_counts(frame)
    labels = label_counts(frame)
    plot_history(history, figures / "training_history.pdf")
    plot_history(history, figures / "training_history.png")
    plot_confusion(cm, figures / "confusion_matrix.pdf")
    plot_confusion(cm, figures / "confusion_matrix.png")
    plot_label_counts(labels, figures / "label_distribution.pdf")
    plot_label_counts(labels, figures / "label_distribution.png")
    for ext in ("pdf", "png"):
        plot_attack_families(families, figures / f"attack_families.{ext}")
        plot_family_detection(family_stats, figures / f"family_detection.{ext}")
        plot_confidence(
            proba, y_test, figures / f"confidence_histogram.{ext}",
            threshold=args.threshold,
        )
        plot_threshold_tradeoff(
            y_test, proba, figures / f"threshold_tradeoff.{ext}",
            threshold=args.threshold,
        )
        if explained is not None:
            plot_pca_variance(
                explained, args.components, figures / f"pca_variance.{ext}"
            )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / "model.keras"))
    summary = {
        "config": vars(args),
        "rows": int(len(frame)),
        "intrusion_share": float(y.mean()),
        "group_counts": group_counts(frame),
        "label_counts": {k: int(v) for k, v in label_counts(frame).items()},
        "split_sizes": {"train": int(len(X_train)), "validation": int(len(X_val)), "test": int(len(X_test))},
        "feature_width": int(X_train_p.shape[1]),
        "epochs_run": len(history.history["loss"]),
        "metrics": metrics,
        "family_detection": family_stats,
        "pca_explained_variance": pca_variance,
        "train_seconds": round(time.time() - started, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out / 'metrics.json'} and {out / 'model.keras'}")
    return summary


if __name__ == "__main__":
    main()
