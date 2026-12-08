"""The 15 model input features, read from the saved feature_order.json.

The audit confirmed this exact order. We read it from the JSON that shipped with the
models (so it cannot drift from what the models were trained on) and ALSO compare it
with the audited list below, so a wrong file is caught immediately.
"""
import json
from dataclasses import dataclass

from .paths import FEATURE_ORDER_FILE

# The order confirmed in the audit report. `target` is deliberately NOT here.
AUDITED_FEATURE_ORDER = [
    "household_members", "house_size", "district", "area_name", "education",
    "house_type", "entitlement", "rent", "income_rank", "expenditure_rank",
    "has_piped", "supply_days", "fixed_timing", "has_underground", "has_overhead",
]

TARGET_COLUMN = "target"   # the label. NEVER an input feature.
TARGET_LABELS = {0: "No reported water scarcity", 1: "Reported water scarcity"}


@dataclass(frozen=True)
class FeatureSchema:
    column_order: list        # the 15 feature names, in model order
    numeric: list             # numeric columns
    binary: list              # 0/1 columns
    categorical: list         # text categories
    allowed_values: dict      # column -> list of allowed category strings


def load_schema() -> FeatureSchema:
    """Read models/feature_order.json and check it against the audited schema."""
    if not FEATURE_ORDER_FILE.exists():
        raise FileNotFoundError(
            f"Missing {FEATURE_ORDER_FILE.name} in the models/ folder. "
            "It lists the 15 input features and their allowed categories.")
    with open(FEATURE_ORDER_FILE, encoding="utf-8") as f:
        info = json.load(f)

    order = info["column_order"]
    if order != AUDITED_FEATURE_ORDER:
        raise ValueError(
            "feature_order.json does not match the 15 features confirmed in the audit. "
            f"Found: {order}")
    if TARGET_COLUMN in order:
        raise ValueError("'target' must never be an input feature.")

    return FeatureSchema(
        column_order=order,
        numeric=info["numeric_columns"],
        binary=info["binary_columns_0_or_1"],
        categorical=list(info["allowed_values"].keys()),
        allowed_values=info["allowed_values"],
    )
