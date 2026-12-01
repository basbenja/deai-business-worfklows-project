from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"

RAW_DATA_FILENAME = "adult.data"
RAW_DATA_FILEPATH = DATA_DIR / RAW_DATA_FILENAME

CLEAN_DATA_FILENAME = "adult_cleaned.csv"
CLEAN_DATA_FILEPATH = DATA_DIR / CLEAN_DATA_FILENAME

SEED = 2026

# Outputs of 1-classification.ipynb, consumed by the following notebooks
CLASSIFICATION_OUTPUT_DIR = DATA_DIR / "classification"

DATA_BINARY_AGE_FILEPATH = CLASSIFICATION_OUTPUT_DIR / "data_binary_age.pkl"
SPLITS_FILEPATH = CLASSIFICATION_OUTPUT_DIR / "splits.pkl"
CLASSIFIER_FILEPATH = CLASSIFICATION_OUTPUT_DIR / "classifier.joblib"
