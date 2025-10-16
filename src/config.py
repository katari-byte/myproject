from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Paths:
	ARTIFACTS_DIR: str = os.getenv("ARTIFACTS_DIR", os.path.join("src", "storage", "artifacts"))
	SAMPLES_PATH: str = os.getenv("SAMPLES_PATH", os.path.join("src", "data", "samples.csv"))


@dataclass(frozen=True)
class ModelConfig:
	THRESHOLD: float = float(os.getenv("RISK_THRESHOLD", "0.6"))
	PRIMARY_MODEL: str = os.getenv("PRIMARY_MODEL", "xgboost")  # options: logistic, random_forest, xgboost


@dataclass(frozen=True)
class APIConfig:
	ENABLE_CORS: bool = os.getenv("ENABLE_CORS", "true").lower() == "true"
	CACHE_TTL_SECONDS: int = int(os.getenv("CACHE_TTL_SECONDS", "300"))


paths = Paths()
model_config = ModelConfig()
api_config = APIConfig()
