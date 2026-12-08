"""Logical validation of one household's inputs.

The prediction form uses the small `rule` helpers below to LOCK or RESTRICT fields
(so contradictory input cannot be typed in), and `validate_household` re-checks the
whole record as a safety net before any model sees it.

Rules come from the project requirements and were checked against the 938 survey
records in the audit (see README "Documented exceptions").
"""
from dataclasses import dataclass, field
import math

from .schema import TARGET_COLUMN, FeatureSchema

# ---------------------------------------------------------------- small UI helpers
def fixed_timing_options(has_piped: int, schema: FeatureSchema) -> list:
    """No pipe -> only Not_Applicable. Pipe -> Not_Applicable is NOT selectable."""
    all_options = schema.allowed_values["fixed_timing"]
    if has_piped == 0:
        return ["Not_Applicable"]
    return [o for o in all_options if o != "Not_Applicable"]


def forced_supply_days(has_piped: int):
    """No pipe -> supply_days must be 0. Return None when the user may choose."""
    return 0 if has_piped == 0 else None


def forced_rent(entitlement: str):
    """Owners pay no rent -> 0. Return None when the user may choose (Rented)."""
    return 0 if entitlement == "Owner" else None


# ------------------------------------------------------------------- full validation
@dataclass
class ValidationResult:
    errors: list = field(default_factory=list)    # block the prediction
    warnings: list = field(default_factory=list)  # allowed, but worth noticing

    @property
    def ok(self) -> bool:
        return not self.errors


def _is_whole_number(x) -> bool:
    return float(x).is_integer()


def validate_household(record: dict, schema: FeatureSchema, ranges: dict = None,
                       area_districts: dict = None) -> ValidationResult:
    """Check one household (a dict of the 15 features). Returns errors and warnings."""
    res = ValidationResult()

    # 1. Exactly the 14 features. `target` must never be an input.
    if TARGET_COLUMN in record:
        res.errors.append("'target' is the label and must never be used as an input.")
    missing = [c for c in schema.column_order if c not in record]
    extra = [c for c in record if c not in schema.column_order and c != TARGET_COLUMN]
    if missing:
        res.errors.append(f"Missing input(s): {', '.join(missing)}.")
    if extra:
        res.errors.append(f"Unknown input(s): {', '.join(extra)}.")
    if missing:
        return res  # cannot check the rest

    # 2. Categories must be one of the allowed values.
    for col in schema.categorical:
        if record[col] not in schema.allowed_values[col]:
            res.errors.append(f"{col}: '{record[col]}' is not an allowed value.")

    # 3. Numbers must be real numbers. Missing values are explicitly permitted
    # only for house_size and rent; the saved pipelines impute these internally.
    optional_missing = {"house_size", "rent"}
    for col in schema.numeric + schema.binary:
        try:
            value = float(record[col])
        except (TypeError, ValueError):
            res.errors.append(f"{col}: must be a number.")
            continue
        if math.isnan(value) and col not in optional_missing:
            res.errors.append(f"{col}: must not be empty.")
    if res.errors:
        return res

    # 4. Range rules
    if record["household_members"] < 1 or not _is_whole_number(record["household_members"]):
        res.errors.append("household_members must be a whole number of at least 1.")
    for col in ("income_rank", "expenditure_rank"):
        if not (1 <= record[col] <= 9) or not _is_whole_number(record[col]):
            res.errors.append(f"{col} must be a whole number between 1 and 9.")
    if not (0 <= record["supply_days"] <= 30) or not _is_whole_number(record["supply_days"]):
        res.errors.append("supply_days must be a whole number between 0 and 30.")
    area_missing = math.isnan(float(record["house_size"]))
    rent_missing = math.isnan(float(record["rent"]))
    if not area_missing and not record["house_size"] > 0:
        res.errors.append("house_size must be greater than 0 when provided.")
    if not rent_missing and record["rent"] < 0:
        res.errors.append("rent cannot be negative.")
    for col in schema.binary:
        if record[col] not in (0, 1):
            res.errors.append(f"{col} must be 0 or 1.")

    # 5. Logical consistency rules
    if record["has_piped"] == 0:
        if record["supply_days"] != 0:
            res.errors.append("has_piped = 0 (no piped connection), so supply_days must be 0.")
        if record["fixed_timing"] != "Not_Applicable":
            res.errors.append("has_piped = 0, so fixed_timing must be Not_Applicable.")
    elif record["has_piped"] == 1:
        if record["fixed_timing"] == "Not_Applicable":
            res.errors.append("has_piped = 1, so fixed_timing cannot be Not_Applicable "
                              "(choose Yes or No).")
    if not rent_missing:
        if record["entitlement"] == "Owner" and record["rent"] != 0:
            res.errors.append("Owner households should have rent = 0.")
        if record["entitlement"] == "Rented" and not record["rent"] > 0:
            res.errors.append("Rented households must have rent greater than 0 when provided.")

    # 6. Warnings (allowed, but unusual)
    if record["has_underground"] == 0 and record["has_overhead"] == 0:
        res.warnings.append("No water tank selected. Every household in the survey had at "
                            "least one tank, so the models have not seen this case.")
    if area_districts and record["area_name"] in area_districts \
            and record["district"] not in area_districts[record["area_name"]]:
        seen = ", ".join(area_districts[record["area_name"]])
        res.warnings.append(
            f"In the survey, {record['area_name']} households were recorded under {seen}, "
            f"not {record['district']}. Check that the district and area match.")
    if ranges:
        for col, (lo, hi) in ranges.items():
            value = float(record[col]) if col in record else float("nan")
            if col in record and not math.isnan(value) and not (lo <= value <= hi):
                res.warnings.append(
                    f"{col} = {value:g} is outside the range seen in the survey "
                    f"({lo:g} to {hi:g}); the prediction is less reliable.")
    return res
