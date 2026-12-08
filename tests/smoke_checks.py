"""Offline smoke checks for the packaged project.

Run from the project root: python tests/smoke_checks.py
Model reproduction checks run automatically only with scikit-learn 1.6.1.
"""
from pathlib import Path
import re
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.schema import load_schema, TARGET_COLUMN
from utils.validation import validate_household
from utils.predict import build_input_frame
from utils import model_loader

passed = []
def check(condition, message):
    if not condition:
        raise AssertionError(message)
    passed.append(message)

schema = load_schema()
model = pd.read_csv(ROOT / "data/member1_modeling_dataset.csv")
full = pd.read_csv(ROOT / "data/cleaned_full_dataset.csv")
check(len(model) == 938 and len(schema.column_order) == 15, "938-row modeling dataset and 15-feature schema")
check(list(model.columns) == schema.column_order + [TARGET_COLUMN], "target is separate from the 15 model inputs")
check(model[TARGET_COLUMN].value_counts().to_dict() == {1: 694, 0: 244}, "target distribution is 694 / 244")

# Unknown house size and rent are intentionally accepted; the saved pipelines impute them.
record = model.iloc[1].drop(TARGET_COLUMN).to_dict()
record["house_size"] = np.nan
record["rent"] = np.nan
result = validate_household(record, schema)
check(result.ok, "unknown house size and rent are accepted for pipeline imputation")
frame = build_input_frame(record, schema)
check(frame.shape == (1, 15) and TARGET_COLUMN not in frame.columns, "prediction frame contains exactly 15 features and no target")

# Validation must still identify the three historical logical exceptions without editing them.
rejected = []
for idx, row in model.iterrows():
    v = validate_household(row.drop(TARGET_COLUMN).to_dict(), schema)
    if not v.ok:
        rejected.append(idx)
check(rejected == [6, 7, 10], "only historical rows 6, 7 and 10 fail the new-household form rule")
invalid = record.copy(); invalid["supply_days"] = 31
check(not validate_household(invalid, schema).ok, "supply days outside 0–30 are rejected")
try:
    build_input_frame({**record, TARGET_COLUMN: 1}, schema)
    raise AssertionError("target was accepted as an input")
except ValueError:
    passed.append("target is explicitly rejected as a prediction input")

# Verify Q42 multi-select parsing from the raw cleaned survey file.
scarcity = full.loc[full.target == 1].copy()
patterns = {
    "Private water supplier": r"b\) Private Water Supplier",
    "Borehole": r"a\) Through Borehole",
    "Borrow from neighbours": r"d\) Borrow from neighbors",
    "Other": r"g\) Other",
    "Mosque / nearby amenity": r"f\) Take water from Mosque or nearby other Amenity",
    "Community tap": r"e\) Take water from community tap",
    "Dug well": r"c\) Dug Well",
}
counts = {k: int(scarcity.coping.fillna("").str.contains(v, regex=True).sum()) for k, v in patterns.items()}
expected = {"Private water supplier":444,"Borehole":128,"Borrow from neighbours":51,"Other":43,
            "Mosque / nearby amenity":37,"Community tap":32,"Dug well":9}
check(len(scarcity) == 694 and counts == expected, "Q42 strategy frequencies match the audited multi-select counts")
strategy_n = sum(scarcity.coping.fillna("").str.contains(v, regex=True).astype(int) for v in patterns.values())
per_household = pd.Series(0, index=scarcity.index)
for v in patterns.values(): per_household += scarcity.coping.fillna("").str.contains(v, regex=True).astype(int)
check(per_household.value_counts().to_dict() == {1:647,2:44,3:3}, "multi-select counts are 647 one, 44 two, 3 three strategies")
tanker = full.loc[full.uses_tanker == 1, "tanker_expense"].dropna()
check(len(tanker) == 307 and tanker.max() == 160000 and (tanker == 0).sum() == 1,
      "tanker expense distribution retains all 307 users, including one zero and the 160,000 outlier")

# Check saved model checksums without loading/unpickling the models.
checksums = model_loader.checksum_report()
check(bool(checksums) and all(x["status"] == "unchanged" for x in checksums), "all saved model/schema checksums match")

# Model reproduction needs the pinned sklearn environment; do not unpickle on a mismatch.
import sklearn
if sklearn.__version__ == model_loader.REQUIRED_SKLEARN:
    loaded = model_loader.load_all()
    check(loaded.all_loaded, "all four saved models load")
    from utils.verify import verify_models
    verification = verify_models(loaded)
    check(bool(verification.passed.all()), "saved model metrics, K-Means silhouette and assignments reproduce")
else:
    print(f"SKIP model unpickling/reproduction: installed scikit-learn {sklearn.__version__}; "
          f"required {model_loader.REQUIRED_SKLEARN}.")

print(f"PASS: {len(passed)} checks")
for item in passed:
    print(" -", item)
