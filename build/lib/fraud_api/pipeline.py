"""Data preparation, ported from notebooks 02 and 03 of the original research.

Every step keeps the exact settings used in the dissertation (stratified 80/20
split, scaler fitted on training data only, SMOTE on the training set only,
Random Forest with 100 trees and random_state=42), so the trained model
reproduces the reported results.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, RANDOM_STATE, SCALED_FEATURES, TARGET, TEST_SIZE


@dataclass
class Split:
    X_train: pd.DataFrame  # raw (unscaled) features
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_raw(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df


def split(df: pd.DataFrame) -> Split:
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return Split(X_train, X_test, y_train, y_test)


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train[SCALED_FEATURES])
    return scaler


def apply_scaler(X: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    """Scale Amount and Time exactly as during training.

    Training and serving both go through this one function, so the API can
    never prepare data differently from the way the model was trained.
    """
    X = X[FEATURES].copy()
    X[SCALED_FEATURES] = scaler.transform(X[SCALED_FEATURES])
    return X


def balance(X_train_scaled: pd.DataFrame, y_train: pd.Series):
    # Imported here so the serving image does not need imbalanced-learn.
    from imblearn.over_sampling import SMOTE

    return SMOTE(random_state=RANDOM_STATE).fit_resample(X_train_scaled, y_train)


def build_model(n_jobs: int = -1) -> RandomForestClassifier:
    # n_jobs only changes speed: sklearn draws every tree's seed from
    # random_state up front, so results are identical to the n_jobs=1 run.
    return RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=n_jobs)
