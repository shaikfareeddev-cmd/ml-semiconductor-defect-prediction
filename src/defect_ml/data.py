"""Loading the SECOM sensor matrix and pass/fail labels."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RANDOM_STATE = 42


def load_secom(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """Return the 1567 x 590 sensor matrix and the labels (-1 = pass, 1 = fail)."""
    data_file = data_dir / "secom.data"
    if not data_file.is_file():
        raise FileNotFoundError(
            f"{data_file} not found. Run `python scripts/download_data.py` first."
        )
    X = pd.read_csv(data_file, sep=r"\s+", header=None, na_values=["NaN"])
    X.columns = [f"sensor_{i}" for i in range(X.shape[1])]
    labels = pd.read_csv(
        data_dir / "secom_labels.data", sep=r"\s+", header=None,
        names=["label", "timestamp"],
    )
    y = labels["label"].astype(int).rename("label")
    assert len(X) == len(y) and set(y) == {-1, 1}
    return X, y


def split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.20):
    """Stratified hold-out split. The test part is only used once, at the end."""
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
