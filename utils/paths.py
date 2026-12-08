"""All file locations, relative to the project folder (works outside Colab)."""
from pathlib import Path

# utils/paths.py -> project root is one level above utils/
BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Saved model files (copied unchanged from Members 2 and 3)
LOGISTIC_REGRESSION_FILE = MODELS_DIR / "logistic_regression_pipeline.joblib"
DECISION_TREE_FILE = MODELS_DIR / "decision_tree_pipeline.joblib"
RANDOM_FOREST_FILE = MODELS_DIR / "random_forest_pipeline.joblib"
KMEANS_FILE = MODELS_DIR / "kmeans_model.joblib"
FEATURE_ORDER_FILE = MODELS_DIR / "feature_order.json"
CHECKSUM_FILE = MODELS_DIR / "CHECKSUMS.sha256"

# Data files (from Member 1 and Member 2's split)
MODELING_DATA_FILE = DATA_DIR / "member1_modeling_dataset.csv"
SPLIT_FILE = DATA_DIR / "split_indices.csv"
