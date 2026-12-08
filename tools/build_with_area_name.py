"""Rebuild the project with ONE new feature (area_name) and `area` renamed to `house_size`.

What this script does (run from the project folder, with scikit-learn 1.6.1):
  1. Adds the survey's 'Area Name' column (tidied) to the modelling dataset as `area_name`
     and renames the old `area` (size of the housing unit) to `house_size`.
  2. Retrains Logistic Regression, Decision Tree and Random Forest with the SAME settings,
     the SAME stratified train/test split (750/188) and the SAME random seeds as before.
  3. Re-fits K-Means (k=3) on the same 14 original features (area_name NOT used), so the
     clusters stay identical to Member 3's.
  4. Saves the models, feature_order.json, checksums and a 14-vs-15-feature comparison.
"""
import hashlib, json, re, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
D, M, O = ROOT / "data", ROOT / "models", ROOT / "outputs"

# ---------------------------------------------------------------- 1. data
full = pd.read_csv(D / "cleaned_full_dataset.csv")
old = pd.read_csv(D / "member1_modeling_dataset.csv")
if "area_name" in old.columns:
    raise SystemExit("Already built: data/member1_modeling_dataset.csv already has area_name.")
old.to_csv(D / "original_14_feature_modeling_dataset.csv", index=False)   # keep the old file

raw = full["Area Name"].astype(str).map(lambda s: re.sub(r"\s+", " ", s).strip())
key = raw.str.casefold()
best = raw.groupby(key).agg(lambda s: s.value_counts().idxmax())
new = old.rename(columns={"area": "house_size"}).copy()
new["area_name"] = key.map(best).values
order = ["household_members", "house_size", "district", "area_name", "education", "house_type",
         "entitlement", "rent", "income_rank", "expenditure_rank", "has_piped", "supply_days",
         "fixed_timing", "has_underground", "has_overhead"]
new = new[order + ["target"]]
assert new.shape == (938, 16) and new.area_name.notna().all()
new.to_csv(D / "member1_modeling_dataset.csv", index=False)

dd = pd.read_csv(D / "data_dictionary.csv")
dd.loc[dd.Column == "area", ["Column", "Meaning"]] = ["house_size", "Size of the housing unit (sq. ft.)"]
row = pd.DataFrame([{"Column": "area_name", "Meaning": "Neighbourhood name from the survey 'Area Name' column (spacing/case tidied)",
                     "Used_In": "Classifier"}])
i = dd.index[dd.Column == "district"][0] + 1
dd = pd.concat([dd.iloc[:i], row, dd.iloc[i:]], ignore_index=True)
dd.to_csv(D / "data_dictionary.csv", index=False)

# ---------------------------------------------------------------- 2. schema file
cats = ["district", "area_name", "education", "house_type", "entitlement", "fixed_timing"]
old_fo = json.load(open(M / "feature_order.json"))
for c in cats:
    if c in old_fo["allowed_values"]:
        assert old_fo["allowed_values"][c] == sorted(new[c].unique()), c
fo = {
    "column_order": order,
    "allowed_values": {c: sorted(new[c].unique().tolist()) for c in cats},
    "numeric_columns": ["household_members", "house_size", "rent", "supply_days", "income_rank", "expenditure_rank"],
    "binary_columns_0_or_1": ["has_piped", "has_underground", "has_overhead"],
    "missing_allowed_in": ["house_size", "rent"],
    "target_meaning": old_fo["target_meaning"],
    "built_with": old_fo["built_with"],
}
json.dump(fo, open(M / "feature_order.json", "w"), indent=2)

# ---------------------------------------------------------------- 3. models (same settings as the team)
split = pd.read_csv(D / "split_indices.csv")
tr = split.loc[split.set == "train", "row_index"].to_numpy()
te = split.loc[split.set == "test", "row_index"].to_numpy()
X, y = new[order], new["target"]
num, binary = fo["numeric_columns"], fo["binary_columns_0_or_1"]

def make_pipe(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
        ("bin", "passthrough", binary),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])
    return Pipeline([("prep", prep), ("model", model)])

makers = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Decision Tree (depth=3, balanced)": lambda: DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=42),
    "Random Forest (tuned)": lambda: RandomForestClassifier(max_depth=15, max_features="log2", min_samples_split=5, random_state=42),
}
files = {"Logistic Regression": "logistic_regression_pipeline.joblib",
         "Decision Tree (depth=3, balanced)": "decision_tree_pipeline.joblib",
         "Random Forest (tuned)": "random_forest_pipeline.joblib"}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rows = []
for name, mk in makers.items():
    p = make_pipe(mk()).fit(X.iloc[tr], y.iloc[tr])
    joblib.dump(p, M / files[name])
    pred, proba = p.predict(X.iloc[te]), p.predict_proba(X.iloc[te])[:, 1]
    r = cross_validate(make_pipe(mk()), X.iloc[tr], y.iloc[tr], cv=cv,
                       scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    tn, fp, fn, tp = confusion_matrix(y.iloc[te], pred).ravel()
    row = {"model": name}
    for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        row[f"cv_{m}_mean"] = round(r[f"test_{m}"].mean(), 4)
    row.update({
        "test_accuracy": round(accuracy_score(y.iloc[te], pred), 4),
        "test_precision": round(precision_score(y.iloc[te], pred), 4),
        "test_recall": round(recall_score(y.iloc[te], pred), 4),
        "test_f1": round(f1_score(y.iloc[te], pred), 4),
        "test_roc_auc": round(roc_auc_score(y.iloc[te], proba), 4),
        "test_TN": tn, "test_FP": fp, "test_FN": fn, "test_TP": tp,
        "source": "Retrained with 15 features (area_name added, area renamed house_size)"})
    rows.append(row)
new_cmp = pd.DataFrame(rows)
new_cmp.to_csv(O / "with_area_name" / "all_models_comparison.csv", index=False)

old_cmp = pd.read_csv(O / "member3" / "all_models_comparison.csv").set_index("model")
c14 = []
for _, r in new_cmp.iterrows():
    o = old_cmp.loc[r.model]
    for m in ["f1", "recall", "precision", "accuracy", "roc_auc"]:
        c14.append({"model": r.model, "metric": f"test_{m}", "14_features": o[f"test_{m}"],
                    "15_features": r[f"test_{m}"], "change": round(r[f"test_{m}"] - o[f"test_{m}"], 4)})
    c14.append({"model": r.model, "metric": "cv_f1_mean", "14_features": o["cv_f1_mean"],
                "15_features": r["cv_f1_mean"], "change": round(r["cv_f1_mean"] - o["cv_f1_mean"], 4)})
pd.DataFrame(c14).to_csv(O / "with_area_name" / "comparison_14_vs_15_features.csv", index=False)

# ---------------------------------------------------------------- 4. K-Means: same 14 original features, same settings
pre = ColumnTransformer([
    ("num_log", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scaler", StandardScaler())]), ["household_members", "house_size", "rent"]),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
     ["supply_days", "income_rank", "expenditure_rank"]),
    ("bin", "passthrough", binary),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
     ["district", "education", "house_type", "entitlement", "fixed_timing"])])
Z = pre.fit_transform(X)
km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(Z)
labels = km.predict(Z)
saved = pd.read_csv(O / "member3" / "kmeans_cluster_assignments.csv")["cluster"].to_numpy()
print("K-Means assignments identical to Member 3's:", bool(np.array_equal(saved, labels)),
      "| silhouette", round(silhouette_score(Z, labels), 4))
joblib.dump({"preprocessor": pre, "kmeans": km}, M / "kmeans_model.joblib")

# ---------------------------------------------------------------- 5. checksums
lines = []
for f in ["decision_tree_pipeline.joblib", "kmeans_model.joblib", "logistic_regression_pipeline.joblib",
          "random_forest_pipeline.joblib", "feature_order.json"]:
    lines.append(f"{hashlib.sha256((M / f).read_bytes()).hexdigest()}  {f}")
(M / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n")
print(new_cmp[["model", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "cv_f1_mean"]].to_string(index=False))
