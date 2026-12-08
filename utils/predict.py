"""The prediction pipeline: one household in, three model predictions + a profile out.

IMPORTANT design rules (from the project requirements):
  * The classification pipelines receive the ORIGINAL 15-column DataFrame. We do NOT
    scale, encode or impute anything ourselves; each saved pipeline does it internally.
  * K-Means uses its OWN saved preprocessor before .predict().
  * Nothing is retrained or modified. We only call predict / predict_proba / transform.
"""
import pandas as pd

from .schema import TARGET_COLUMN, TARGET_LABELS, FeatureSchema
from .validation import validate_household


class InvalidHouseholdError(ValueError):
    """Raised when the household inputs are contradictory or out of range."""
    def __init__(self, errors):
        self.errors = errors
        super().__init__("; ".join(errors))


def build_input_frame(record: dict, schema: FeatureSchema) -> pd.DataFrame:
    """Turn a dict of the 15 features into a 1-row DataFrame in the model's order."""
    if TARGET_COLUMN in record:
        raise InvalidHouseholdError(["'target' must never be used as an input."])
    frame = pd.DataFrame([record])[schema.column_order]
    assert TARGET_COLUMN not in frame.columns and frame.shape[1] == 15
    return frame


def predict_frame(classifiers: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Run every classifier on a DataFrame of raw features (one row per household).

    Used directly for real dataset rows, and by predict_household for form input.
    """
    rows = []
    for name, model in classifiers.items():
        pred = model.predict(X)
        proba = model.predict_proba(X)          # columns follow model.classes_ = [0, 1]
        p_scarcity = proba[:, list(model.classes_).index(1)]
        for i in range(len(X)):
            rows.append({
                "row": i,
                "model": name,
                "predicted_class": int(pred[i]),
                "predicted_label": TARGET_LABELS[int(pred[i])],
                "probability_scarcity": float(p_scarcity[i]),
                "probability_no_scarcity": float(1 - p_scarcity[i]),
            })
    return pd.DataFrame(rows)


def predict_household(classifiers: dict, record: dict, schema: FeatureSchema,
                      ranges: dict = None, area_districts: dict = None):
    """Validate one household, then predict with all three models.

    Returns (results DataFrame, ValidationResult). Contradictory input raises
    InvalidHouseholdError BEFORE any model is called.
    """
    check = validate_household(record, schema, ranges, area_districts)
    if not check.ok:
        raise InvalidHouseholdError(check.errors)
    X = build_input_frame(record, schema)
    return predict_frame(classifiers, X).drop(columns="row"), check


def summarize_agreement(results: pd.DataFrame) -> str:
    """One plain sentence comparing the three predictions (no model is ranked)."""
    classes = results["predicted_class"].tolist()
    probs = results.set_index("model")["probability_scarcity"]
    spread = f"Estimated scarcity probability ranges from {probs.min():.0%} to {probs.max():.0%}."
    if len(set(classes)) == 1:
        label = TARGET_LABELS[classes[0]].lower()
        return f"All three models predict: {label}. {spread}"
    votes = results.groupby("predicted_label")["model"].apply(", ".join).to_dict()
    detail = "; ".join(f"{label}: {models}" for label, models in votes.items())
    return f"The models disagree ({detail}). {spread}"


def assign_cluster(kmeans_bundle: dict, X: pd.DataFrame):
    """Assign household(s) to a K-Means profile using the bundle's OWN preprocessor."""
    Z = kmeans_bundle["preprocessor"].transform(X)
    return kmeans_bundle["kmeans"].predict(Z)
