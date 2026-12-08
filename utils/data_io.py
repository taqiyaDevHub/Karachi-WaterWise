"""Reading the real CSV files (Member 1's dataset and Member 2's split)."""
import pandas as pd

from . import paths
from .schema import TARGET_COLUMN, load_schema


def load_modeling_data() -> pd.DataFrame:
    """Member 1's modeling dataset: 938 rows, 15 features + `target`."""
    if not paths.MODELING_DATA_FILE.exists():
        raise FileNotFoundError(f"Missing data/{paths.MODELING_DATA_FILE.name}.")
    df = pd.read_csv(paths.MODELING_DATA_FILE)
    schema = load_schema()
    if list(df.columns) != schema.column_order + [TARGET_COLUMN]:
        raise ValueError("data/member1_modeling_dataset.csv does not have the expected "
                         "15 feature columns followed by 'target'.")
    return df


def split_features_target(df: pd.DataFrame):
    """Return X (the 15 named features, in model order) and y (target)."""
    schema = load_schema()
    return df[schema.column_order].copy(), df[TARGET_COLUMN].copy()


def load_split():
    """Member 2's saved train/test row numbers (750 train, 188 test)."""
    if not paths.SPLIT_FILE.exists():
        raise FileNotFoundError(f"Missing data/{paths.SPLIT_FILE.name}.")
    split = pd.read_csv(paths.SPLIT_FILE)
    train_idx = split.loc[split["set"] == "train", "row_index"].to_numpy()
    test_idx = split.loc[split["set"] == "test", "row_index"].to_numpy()
    return train_idx, test_idx


def training_ranges(df: pd.DataFrame) -> dict:
    """Min/max of each numeric feature in the real data (used for range warnings)."""
    schema = load_schema()
    return {c: (float(df[c].min()), float(df[c].max())) for c in schema.numeric}
