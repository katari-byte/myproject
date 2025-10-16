from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

try:
	from xgboost import XGBClassifier  # type: ignore
except Exception:  # pragma: no cover
	XGBClassifier = None  # type: ignore

from src.preprocessing import build_preprocessor
from src.storage.io import save_artifact, load_artifact


@dataclass
class TrainResult:
	model_name: str
	auc: float
	artifact_path: str


class RiskModel:
	def __init__(self, model_name: str = "xgboost") -> None:
		self.model_name = model_name
		self.pipeline: Pipeline | None = None

	def _build_estimator(self):
		if self.model_name == "logistic":
			return LogisticRegression(max_iter=200)
		if self.model_name == "random_forest":
			return RandomForestClassifier(n_estimators=300, random_state=42)
		if self.model_name == "xgboost":
			if XGBClassifier is None:
				return RandomForestClassifier(n_estimators=300, random_state=42)
			return XGBClassifier(
				n_estimators=400,
				max_depth=5,
				subsample=0.9,
				colsample_bytree=0.9,
				learning_rate=0.05,
				eval_metric="logloss",
				random_state=42,
			)
		raise ValueError(f"Unknown model: {self.model_name}")

	def build(self) -> Pipeline:
		pre = build_preprocessor()
		estimator = self._build_estimator()
		self.pipeline = Pipeline(steps=[("preprocess", pre), ("clf", estimator)])
		return self.pipeline

	def train(self, X: pd.DataFrame, y: pd.Series) -> TrainResult:
		if self.pipeline is None:
			self.build()
		# Choose a test_size that works with tiny datasets and stratification
		n_samples = len(y)
		test_size = 0.5 if n_samples < 10 else 0.2
		try:
			X_train, X_val, y_train, y_val = train_test_split(
				X, y, test_size=test_size, random_state=42, stratify=y
			)
		except ValueError:
			# Fallback without stratification if class counts are too small
			X_train, X_val, y_train, y_val = train_test_split(
				X, y, test_size=test_size, random_state=42, stratify=None
			)
		assert self.pipeline is not None
		self.pipeline.fit(X_train, y_train)
		val_probs = self.pipeline.predict_proba(X_val)[:, 1]
		auc = roc_auc_score(y_val, val_probs)
		artifact = save_artifact(self.pipeline, f"risk_model_{self.model_name}.joblib")
		return TrainResult(self.model_name, float(auc), artifact)

	def load(self, artifact_name: str) -> None:
		self.pipeline = load_artifact(artifact_name)

	def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
		if self.pipeline is None:
			raise RuntimeError("Model pipeline not loaded/built")
		probs = self.pipeline.predict_proba(X)[:, 1]
		return probs
