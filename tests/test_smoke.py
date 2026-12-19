"""Quick checks on synthetic data. Run with: python -m pytest tests/ -q"""

import numpy as np
import pandas as pd
import pytest

from aegis import data
from aegis.data import CATEGORICAL, COLUMNS, FEATURES, NUMERIC, load_dataset
from aegis.model import build_model, class_weights, predict_labels
from aegis.plots import (
    plot_attack_families, plot_confidence, plot_family_detection,
    plot_label_counts, plot_pca_variance, plot_threshold_tradeoff,
)
from aegis.preprocess import build_preprocessor, split_data
from aegis.train import family_detection


def toy_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    data = {col: rng.normal(size=n) for col in NUMERIC}
    data["protocol_type"] = rng.choice(["tcp", "udp", "icmp"], n)
    data["service"] = rng.choice(["http", "smtp", "private"], n)
    data["flag"] = rng.choice(["SF", "S0", "REJ"], n)
    frame = pd.DataFrame(data)[FEATURES]
    y = (frame["src_bytes"] + frame["count"] > 0).astype(int)
    return frame, y


def test_split_sizes_and_strata():
    X, y = toy_frame()
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = split_data(
        X, y, seed=42, val_size=0.15, test_size=0.15
    )
    assert (len(X_tr), len(X_va), len(X_te)) == (420, 90, 90)
    assert abs(y_tr.mean() - y.mean()) < 0.06


def test_preprocessor_handles_unseen_category():
    X, y = toy_frame()
    (X_tr, y_tr), _, _ = split_data(X, y, seed=42)
    prep = build_preprocessor(n_components=10, seed=42)
    out = prep.fit_transform(X_tr)
    assert out.shape == (len(X_tr), 10)

    unseen = X_tr.head(5).copy()
    unseen.loc[unseen.index[0], "service"] = "service_the_model_never_saw"
    assert prep.transform(unseen).shape == (5, 10)


def test_threshold_is_not_argmin():
    proba = np.array([[0.9], [0.1], [0.51], [0.49]])
    assert predict_labels(proba).tolist() == [1, 0, 1, 0]
    assert predict_labels(proba, threshold=0.95).tolist() == [0, 0, 0, 0]


def test_model_output_shape():
    model = build_model(input_dim=10, hidden=(16, 8), seed=42)
    out = model.predict(np.zeros((3, 10), dtype="float32"), verbose=0)
    assert out.shape == (3, 1)
    assert set(CATEGORICAL).isdisjoint(NUMERIC)


def test_class_weights_are_balanced_and_handle_missing_class():
    weights = class_weights([0, 0, 1, 1, 1, 1])
    assert weights == {0: 1.5, 1: 0.75}
    single_class = class_weights([1, 1, 1])
    assert single_class[0] == 1.0
    assert single_class[1] == 0.5


def test_load_dataset_accepts_original_layout(tmp_path):
    X, y = toy_frame(n=5)
    frame = X.copy()
    frame["label"] = ["normal." if value == 0 else "neptune." for value in y]
    path = tmp_path / "valid.csv"
    frame.to_csv(path, header=False, index=False)

    loaded = load_dataset(path)
    assert list(loaded.columns) == COLUMNS
    assert len(loaded) == 5
    assert loaded["label"].str.endswith(".").all()


@pytest.mark.parametrize("content", ["16320,8202016,196,181,5450,11111111\n" * 3, ""])
def test_load_dataset_rejects_reduced_or_empty_file(tmp_path, content):
    bad = tmp_path / "reduced.csv"
    bad.write_text(content)
    with pytest.raises(ValueError):
        load_dataset(bad)


def test_download_falls_back_to_working_mirror(tmp_path, monkeypatch):
    mirror = tmp_path / "mirror.csv"
    mirror.write_text("payload\n")
    dest = tmp_path / "data" / "kddcup.data_10_percent.gz"
    monkeypatch.setattr(
        data, "DOWNLOAD_URLS", ["not-a-url://broken", mirror.as_uri()]
    )

    result = data._download(dest)
    assert result == dest
    assert dest.read_text() == "payload\n"
    assert list(dest.parent.glob("*.part")) == []


def test_plot_label_counts_handles_small_label_sets(tmp_path):
    for counts in [
        pd.Series({"normal.": 10}),
        pd.Series({"normal.": 10, "smurf.": 5}),
    ]:
        out = tmp_path / f"labels_{len(counts)}.png"
        plot_label_counts(counts, out)
        assert out.exists() and out.stat().st_size > 0


def test_family_detection_counts_and_rates():
    frame = pd.DataFrame({
        "label": ["normal.", "smurf.", "neptune.", "buffer_overflow.", "spy."]
    })
    y = pd.Series([0, 1, 1, 1, 1])
    pred = np.array([0, 1, 0, 1, 0])
    stats = family_detection(frame, frame.index, y, pred)
    assert stats["Normal"] == {"count": 1, "correct": 1, "rate": 1.0}
    assert stats["DoS"] == {"count": 2, "correct": 1, "rate": 0.5}
    assert stats["U2R"] == {"count": 1, "correct": 1, "rate": 1.0}
    assert stats["R2L"]["count"] == 1 and stats["R2L"]["rate"] == 0.0
    assert stats["Probe"] == {"count": 0, "correct": 0, "rate": None}


def test_visualization_charts_render(tmp_path):
    counts = {"Normal": 50, "DoS": 30, "Probe": 8, "R2L": 4, "U2R": 0}
    stats = {
        "Normal": {"count": 10, "correct": 9, "rate": 0.9},
        "DoS": {"count": 20, "correct": 20, "rate": 1.0},
        "Probe": {"count": 0, "correct": 0, "rate": None},
        "R2L": {"count": 2, "correct": 1, "rate": 0.5},
        "U2R": {"count": 1, "correct": 0, "rate": 0.0},
    }
    rng = np.random.default_rng(0)
    proba = np.concatenate([
        rng.uniform(0.0, 0.3, 40), rng.uniform(0.7, 1.0, 60)
    ])
    y = np.concatenate([np.zeros(40, dtype=int), np.ones(60, dtype=int)])
    ratio = np.array([0.4, 0.25, 0.15, 0.1, 0.05, 0.05])
    paths = {
        "families": tmp_path / "families.png",
        "detection": tmp_path / "detection.png",
        "confidence": tmp_path / "confidence.png",
        "pca": tmp_path / "pca.png",
        "threshold": tmp_path / "threshold.png",
    }
    plot_attack_families(counts, paths["families"])
    plot_family_detection(stats, paths["detection"])
    plot_confidence(proba, y, paths["confidence"])
    plot_pca_variance(ratio, 4, paths["pca"])
    plot_threshold_tradeoff(y, proba, paths["threshold"])
    for path in paths.values():
        assert path.exists() and path.stat().st_size > 0
