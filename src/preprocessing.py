from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: List[str] = [
	"grade_avg",
	"attendance_rate",
	"lms_logins_per_week",
	"time_on_task_minutes",
	"missing_assignments",
]
CATEGORICAL_FEATURES: List[str] = []
TARGET_COLUMN = "risk_label"


def build_preprocessor() -> ColumnTransformer:
	numeric_pipeline = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("scaler", StandardScaler()),
		]
	)
	categorical_pipeline = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="most_frequent")),
			("onehot", OneHotEncoder(handle_unknown="ignore")),
		]
	)
	preprocessor = ColumnTransformer(
		transformers=[
			("num", numeric_pipeline, NUMERIC_FEATURES),
			("cat", categorical_pipeline, CATEGORICAL_FEATURES),
		]
	)
	return preprocessor


def label_from_score(score: float, threshold: float) -> str:
	return "at_risk" if score >= threshold else "on_track"


def make_training_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
	if TARGET_COLUMN not in df.columns:
		raise ValueError(f"Expected target column '{TARGET_COLUMN}' in training data")
	X = df[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]].copy()
	y = df[TARGET_COLUMN].astype(int)
	return X, y


def basic_feature_checks(df: pd.DataFrame) -> None:
	missing = [c for c in NUMERIC_FEATURES if c not in df.columns]
	if missing:
		raise ValueError(f"Missing required features: {missing}")
