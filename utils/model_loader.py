"""Safe loading of the saved models. Nothing here trains or modifies a model.

Why so many checks? The models were pickled with scikit-learn 1.6.1. Unpickling them
under another version can fail OR (worse) give silently wrong results, so we refuse to
load unless the version matches, and we explain how to fix it.
"""
import hashlib
import warnings
from dataclasses import dataclass, field

import joblib
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from . import paths
from .schema import load_schema

REQUIRED_SKLEARN = "1.6.1"

# Display name -> file
CLASSIFIER_FILES = {
    "Logistic Regression": paths.LOGISTIC_REGRESSION_FILE,
    "Decision Tree": paths.DECISION_TREE_FILE,
    "Random Forest": paths.RANDOM_FOREST_FILE,
}


class ModelLoadError(Exception):
    """Raised with a plain-English message when a model cannot be loaded."""


@dataclass
class LoadedModels:
    classifiers: dict = field(default_factory=dict)  # name -> fitted Pipeline
    kmeans: dict = None                               # {"preprocessor":..., "kmeans":...}
    errors: dict = field(default_factory=dict)        # name -> error message
    environment_ok: bool = True
    environment_message: str = ""

    @property
    def all_loaded(self) -> bool:
        return len(self.classifiers) == 3 and self.kmeans is not None and not self.errors


def check_environment() -> tuple:
    """Return (ok, message) for the scikit-learn version requirement."""
    if sklearn.__version__ == REQUIRED_SKLEARN:
        return True, f"scikit-learn {sklearn.__version__} (required version)"
    return False, (
        f"scikit-learn {sklearn.__version__} is installed, but the saved models need "
        f"{REQUIRED_SKLEARN}. Install the pinned versions with:  "
        "pip install -r requirements.txt")


def _read_joblib(path):
    """Load one file; turn every failure into a ModelLoadError with a clear message."""
    if not path.exists():
        raise ModelLoadError(
            f"File not found: models/{path.name}. Make sure the models/ folder is "
            "complete (see README.md).")
    try:
        with warnings.catch_warnings():
            # A version-mismatch warning means results may be wrong -> treat as error.
            warnings.simplefilter("error", InconsistentVersionWarning)
            return joblib.load(path)
    except InconsistentVersionWarning as e:
        raise ModelLoadError(f"models/{path.name} was saved with a different "
                             f"scikit-learn version: {e}") from e
    except Exception as e:  # corrupt file, incompatible classes, etc.
        raise ModelLoadError(
            f"models/{path.name} could not be loaded ({type(e).__name__}: {e}). "
            f"The file may be damaged, or it may have been opened with a scikit-learn "
            f"version other than {REQUIRED_SKLEARN}. Compare it with models/CHECKSUMS.sha256."
        ) from e


def load_classifier(name: str):
    """Load one classification pipeline and check it has the expected 15 features."""
    schema = load_schema()
    model = _read_joblib(CLASSIFIER_FILES[name])
    if not isinstance(model, Pipeline):
        raise ModelLoadError(f"{name}: expected a scikit-learn Pipeline, "
                             f"got {type(model).__name__}.")
    if list(model.feature_names_in_) != schema.column_order:
        raise ModelLoadError(f"{name}: the model's input features do not match the "
                             "15 features in feature_order.json.")
    if list(model.classes_) != [0, 1]:
        raise ModelLoadError(f"{name}: unexpected class labels {list(model.classes_)}.")
    return model


def load_kmeans():
    """Load the K-Means bundle: a dict holding its OWN preprocessor and the KMeans."""
    schema = load_schema()
    bundle = _read_joblib(paths.KMEANS_FILE)
    if not (isinstance(bundle, dict) and {"preprocessor", "kmeans"} <= set(bundle)):
        raise ModelLoadError("kmeans_model.joblib should be a dict with the keys "
                             "'preprocessor' and 'kmeans'.")
    if list(bundle["preprocessor"].feature_names_in_) != schema.column_order:
        raise ModelLoadError("The K-Means preprocessor does not expect the 15 features.")
    if bundle["kmeans"].n_clusters != 3:
        raise ModelLoadError("Expected a K-Means model with 3 clusters.")
    return bundle


def load_all() -> LoadedModels:
    """Load everything. One failing model does not hide the others."""
    result = LoadedModels()
    result.environment_ok, result.environment_message = check_environment()
    if not result.environment_ok:
        # Do not even try to unpickle under the wrong version.
        result.errors["Environment"] = result.environment_message
        return result

    for name in CLASSIFIER_FILES:
        try:
            result.classifiers[name] = load_classifier(name)
        except (ModelLoadError, FileNotFoundError, ValueError) as e:
            result.errors[name] = str(e)
    try:
        result.kmeans = load_kmeans()
    except (ModelLoadError, FileNotFoundError, ValueError) as e:
        result.errors["K-Means"] = str(e)
    return result


def checksum_report() -> list:
    """Compare each model file with the checksum recorded when it was copied in.

    Returns rows like {"file": ..., "status": "unchanged" | "CHANGED" | "missing"}.
    This is evidence that the models were not altered; it never rewrites anything.
    """
    rows = []
    if not paths.CHECKSUM_FILE.exists():
        return [{"file": "CHECKSUMS.sha256", "status": "missing"}]
    for line in paths.CHECKSUM_FILE.read_text().splitlines():
        if not line.strip():
            continue
        expected, filename = line.split(maxsplit=1)
        filename = filename.strip().lstrip("*")
        path = paths.MODELS_DIR / filename
        if not path.exists():
            rows.append({"file": filename, "status": "missing"})
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append({"file": filename,
                     "status": "unchanged" if actual == expected else "CHANGED"})
    return rows
