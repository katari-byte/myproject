from __future__ import annotations

import sys

import pandas as pd

from src.config import model_config, paths
from src.models import RiskModel
from src.preprocessing import make_training_frame
from src.storage.io import read_student_data


def main() -> int:
	print("[train] Loading data from:", paths.SAMPLES_PATH)
	df = read_student_data(paths.SAMPLES_PATH)
	X, y = make_training_frame(df)
	model = RiskModel(model_config.PRIMARY_MODEL)
	res = model.train(X, y)
	print(f"[train] Trained {res.model_name} AUC={res.auc:.3f}")
	print("[train] Saved artifact:", res.artifact_path)
	return 0


if __name__ == "__main__":
	sys.exit(main())
