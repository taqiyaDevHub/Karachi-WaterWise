"""Start-up self-check: do the loaded models reproduce the results the team saved?

This only RE-SCORES the saved models on the saved test split and compares with the
numbers Member 3 stored in outputs/member3/*.csv. Nothing is trained or changed.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)

from . import paths
from .data_io import load_modeling_data, load_split, split_features_target

TOLERANCE = 5e-4   # saved CSVs are rounded to 4 decimals

# our model name -> row name in outputs/member3/all_models_comparison.csv
SAVED_NAMES = {
    "Logistic Regression": "Logistic Regression",
    "Decision Tree": "Decision Tree (depth=3, balanced)",
    "Random Forest": "Random Forest (tuned)",
}
METRICS = {"accuracy": accuracy_score, "precision": precision_score,
           "recall": recall_score, "f1": f1_score}


def verify_models(loaded) -> pd.DataFrame:
    """Return one row per check with the saved value, recomputed value and pass/fail."""
    df = load_modeling_data()
    X, y = split_features_target(df)
    _, test_idx = load_split()
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    # The classifiers were retrained with area_name (15 features), so their reference
    # numbers are in outputs/with_area_name. Member 3's original 14-feature files are
    # kept unchanged and are still used for K-Means (clusters did not change).
    saved = pd.read_csv(paths.OUTPUTS_DIR / "with_area_name" / "all_models_comparison.csv")
    saved = saved.set_index("model")

    checks = []
    for name, model in loaded.classifiers.items():
        row = saved.loc[SAVED_NAMES[name]]
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        values = {m: f(y_test, pred) for m, f in METRICS.items()}
        values["roc_auc"] = roc_auc_score(y_test, proba)
        for metric, now in values.items():
            was = float(row[f"test_{metric}"])
            checks.append({"check": f"{name} - test {metric}", "saved": was,
                           "recomputed": round(now, 4),
                           "passed": bool(abs(now - was) <= TOLERANCE)})

    if loaded.kmeans is not None:
        Z = loaded.kmeans["preprocessor"].transform(X)
        labels = loaded.kmeans["kmeans"].predict(Z)
        sil = silhouette_score(Z, labels)
        k_sel = pd.read_csv(paths.OUTPUTS_DIR / "member3" / "kmeans_k_selection.csv")
        was = float(k_sel.loc[k_sel["k"] == 3, "silhouette"].iloc[0])
        checks.append({"check": "K-Means (k=3) - silhouette", "saved": was,
                       "recomputed": round(sil, 4), "passed": bool(abs(sil - was) <= TOLERANCE)})
        saved_labels = pd.read_csv(paths.OUTPUTS_DIR / "member3" / "kmeans_cluster_assignments.csv")
        same = bool(np.array_equal(saved_labels["cluster"].to_numpy(), labels))
        checks.append({"check": "K-Means - cluster assignments match saved file",
                       "saved": np.nan, "recomputed": np.nan, "passed": same})
    return pd.DataFrame(checks)
