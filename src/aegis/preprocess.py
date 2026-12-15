"""Preprocessing and splitting.

One rule matters more than the rest here: the scaler, the encoder and PCA
are fitted on the training rows only. Fitting them on the whole file before
splitting, which is what the first notebook did, lets test rows shape the
features the model is later judged on. The numbers look a touch better that
way and mean a touch less.
"""

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC


def build_preprocessor(n_components=32, seed=42):
    """Encode, scale and (optionally) reduce the features to PCA components.

    Numeric columns are median-filled, constant columns dropped, then
    standardised. The three text columns are one-hot encoded, so a service
    the model has never seen becomes an all-zero row instead of a crash.
    PCA then keeps `n_components` components. Set it to 0 to skip PCA.
    """
    numeric = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("drop_constant", VarianceThreshold()),
        ("scale", StandardScaler()),
    ])
    text = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    steps = [
        ("features", ColumnTransformer([
            ("num", numeric, NUMERIC),
            ("cat", text, CATEGORICAL),
        ]))
    ]
    if n_components and n_components > 0:
        steps.append(("pca", PCA(n_components=n_components, random_state=seed)))
    return Pipeline(steps)


def split_data(X, y, seed=42, val_size=0.15, test_size=0.15):
    """Stratified train/val/test split with a fixed seed.

    The validation slice is what early stopping watches. Test rows stay
    untouched until the final evaluation, unlike the first notebook, which
    used the test set as its validation data throughout training.
    """
    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError("val_size and test_size must be fractions adding up to less than 1")
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest,
        test_size=val_size / (1.0 - test_size),
        random_state=seed, stratify=y_rest,
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
