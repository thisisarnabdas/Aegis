"""Quick checks on synthetic data. Run with: python -m pytest tests/ -q"""

import numpy as np
import pandas as pd

from aegis.data import CATEGORICAL, FEATURES, NUMERIC
from aegis.model import build_model, predict_labels
from aegis.preprocess import build_preprocessor, split_data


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
