from __future__ import annotations

import os
from typing import Any

import joblib
import pandas as pd

from src.config import paths


def ensure_directories() -> None:
	os.makedirs(paths.ARTIFACTS_DIR, exist_ok=True)
	os.makedirs(os.path.dirname(paths.SAMPLES_PATH), exist_ok=True)


def read_student_data(path: str | None = None) -> pd.DataFrame:
	file_path = path or paths.SAMPLES_PATH
	if not os.path.exists(file_path):
		raise FileNotFoundError(f"Samples file not found at {file_path}")
	return pd.read_csv(file_path)


def save_artifact(obj: Any, name: str) -> str:
	ensure_directories()
	file_path = os.path.join(paths.ARTIFACTS_DIR, name)
	joblib.dump(obj, file_path)
	return file_path


def load_artifact(name: str) -> Any:
	file_path = os.path.join(paths.ARTIFACTS_DIR, name)
	if not os.path.exists(file_path):
		raise FileNotFoundError(f"Artifact not found: {file_path}")
	return joblib.load(file_path)
