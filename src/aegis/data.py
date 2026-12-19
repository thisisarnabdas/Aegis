"""Loading and describing the KDD Cup 1999 10 percent training file."""

import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

import pandas as pd

TARGET = "label"

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
COLUMNS = FEATURES + [TARGET]

# The four attack families used in the KDD Cup 1999 task description.
ATTACK_GROUPS = {
    "DoS": ["back", "land", "neptune", "pod", "smurf", "teardrop"],
    "U2R": ["buffer_overflow", "loadmodule", "perl", "rootkit"],
    "R2L": [
        "ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
        "warezclient", "warezmaster",
    ],
    "Probe": ["ipsweep", "nmap", "portsweep", "satan"],
}

# UCI is the original source. The figshare copy is the same file, kept by the
# scikit-learn project, and is tried when UCI refuses the download.
DOWNLOAD_URLS = [
    "https://kdd.ics.uci.edu/databases/kddcup99/kddcup.data_10_percent.gz",
    "https://ndownloader.figshare.com/files/5976042",
]

LOCAL_CANDIDATES = [
    Path("data/kddcup.data_10_percent.gz"),
    Path("kddcup.data_10_percent.gz"),
    Path("data/kddcup.data_10_percent"),
    Path("kddcup.data_10_percent"),
    Path("data/kddcup.data_10_percent.csv"),
]


def _download(dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in DOWNLOAD_URLS:
        tmp_path = None
        try:
            print(f"Downloading dataset from {url}")
            with urllib.request.urlopen(url, timeout=60) as response:
                with tempfile.NamedTemporaryFile(
                    mode="wb", delete=False, dir=dest.parent, suffix=".part"
                ) as tmp:
                    tmp_path = Path(tmp.name)
                    shutil.copyfileobj(response, tmp)
            if tmp_path.stat().st_size == 0:
                raise RuntimeError("downloaded file is empty")
            os.replace(tmp_path, dest)
            return dest
        except Exception as exc:  # keep trying the next mirror
            errors.append(f"{url}: {exc}")
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    raise RuntimeError(
        "Could not download the KDD Cup 1999 file. Tried:\n  "
        + "\n  ".join(errors)
        + "\nDownload kddcup.data_10_percent.gz yourself and point "
        "--data at it, or put it in the data/ folder."
    )


def load_dataset(path=None):
    """Return the raw frame with the 41 feature names plus a label column.

    Reads the file once. Aliases from the first version of the notebook
    (such as "Output Possibilities") are gone, the label is just `label`.
    """
    if path is not None:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"No dataset at {source}")
    else:
        source = next((p for p in LOCAL_CANDIDATES if p.exists()), None)
        if source is None:
            dest = Path("data/kddcup.data_10_percent.gz")
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = _download(dest)

    try:
        frame = pd.read_csv(source, names=COLUMNS, skipinitialspace=True)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(
            "Could not parse the KDD Cup 1999 file. Pass the original "
            "10 percent file, not a reduced export."
        ) from exc
    # `names=` always creates 42 columns, so a reduced export shows up as
    # missing values instead of a different column count. The original file
    # has all 42 fields populated on every row.
    if (
        len(frame) == 0
        or len(frame.columns) != len(COLUMNS)
        or frame.isna().any().any()
    ):
        raise ValueError(
            f"Expected {len(COLUMNS)} populated columns from the original "
            "10 percent file, not a reduced export."
        )
    frame[TARGET] = frame[TARGET].astype(str).str.strip()
    for col in CATEGORICAL:
        frame[col] = frame[col].astype(str).str.strip()
    return frame


def binary_target(frame):
    """1 for any attack label, 0 for normal. Returns an int Series."""
    return (frame[TARGET] != "normal.").astype(int)


def label_counts(frame):
    """Connections per original label, largest first."""
    return frame[TARGET].value_counts()


def group_counts(frame):
    """Connections per attack family, with normal traffic counted apart."""
    counts = frame[TARGET].value_counts().to_dict()
    out = {"Normal": counts.get("normal.", 0)}
    for group, names in ATTACK_GROUPS.items():
        out[group] = sum(counts.get(f"{name}.", 0) for name in names)
    return out
