"""Paths and settings shared by training and serving."""

import os
from pathlib import Path

# Folder that holds artifacts/ and static/. Defaults to the repo root, which is
# right for an editable install; a normal install (as in Docker) puts this file
# in site-packages, so the Dockerfile sets FRAUD_HOME explicitly.
PROJECT_ROOT = Path(os.environ.get("FRAUD_HOME", Path(__file__).resolve().parents[2]))
ARTIFACTS_DIR = Path(os.environ.get("FRAUD_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
STATIC_DIR = PROJECT_ROOT / "static"

MODEL_FILE = "model.joblib"
SCALER_FILE = "scaler.joblib"
METADATA_FILE = "metadata.json"
REFERENCE_FILE = "reference_bins.json"
EXAMPLES_FILE = "examples.json"

# Column order of the Kaggle creditcard.csv file (minus the "Class" label).
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
# Only these two columns were standardised in the original pipeline; V1-V28 are
# already PCA components and were left untouched.
SCALED_FEATURES = ["Amount", "Time"]
TARGET = "Class"

RANDOM_STATE = 42
TEST_SIZE = 0.2

DEFAULT_THRESHOLD = float(os.environ.get("FRAUD_THRESHOLD", "0.5"))
TOP_REASONS = 5
DRIFT_WINDOW = int(os.environ.get("FRAUD_DRIFT_WINDOW", "500"))
