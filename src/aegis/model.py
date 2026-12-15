"""The neural network and the prediction threshold."""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential


def build_model(input_dim, hidden=(128, 64, 32), learning_rate=0.001, seed=42):
    """Binary classifier: ReLU hidden layers, one sigmoid output.

    The first notebook had a Dense(5, softmax) layer sitting between the
    hidden layers and the output. Softmax forces its five units to sum to
    one, which throws information away for no reason on a binary task, so
    that layer is gone. Weights use the default Glorot initialiser instead
    of random_uniform.
    """
    tf.keras.utils.set_random_seed(seed)
    model = Sequential(name="aegis_ann")
    model.add(Input(shape=(input_dim,)))
    for units in hidden:
        model.add(Dense(units, activation="relu"))
    model.add(Dense(1, activation="sigmoid"))
    model.compile(
        loss="binary_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        metrics=["accuracy"],
    )
    return model


def predict_labels(probabilities, threshold=0.5):
    """Turn sigmoid outputs into 0/1 labels at the given threshold.

    This replaces the old `np.argmin(model.predict(...))` line, which
    returned 0 for every single row because argmin over one output is
    always index 0.
    """
    return (np.asarray(probabilities).reshape(-1) >= threshold).astype(int)


def class_weights(y):
    """Balanced weights so the normal class is not outvoted 4 to 1."""
    y = np.asarray(y).reshape(-1)
    counts = np.bincount(y, minlength=2)
    total = counts.sum()
    return {0: total / (2 * counts[0]), 1: total / (2 * counts[1])}
