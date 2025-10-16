import pandas as pd

from src.models import RiskModel
from src.preprocessing import make_training_frame


def sample_training_df():
	return pd.DataFrame([
		{"grade_avg": 50, "attendance_rate": 0.7, "lms_logins_per_week": 1, "time_on_task_minutes": 30, "missing_assignments": 5, "risk_label": 1},
		{"grade_avg": 85, "attendance_rate": 0.95, "lms_logins_per_week": 5, "time_on_task_minutes": 200, "missing_assignments": 0, "risk_label": 0},
		{"grade_avg": 60, "attendance_rate": 0.8, "lms_logins_per_week": 2, "time_on_task_minutes": 60, "missing_assignments": 3, "risk_label": 1},
		{"grade_avg": 90, "attendance_rate": 0.98, "lms_logins_per_week": 6, "time_on_task_minutes": 180, "missing_assignments": 0, "risk_label": 0},
	])


def test_training_and_prediction():
	df = sample_training_df()
	X, y = make_training_frame(df)
	model = RiskModel("logistic")
	res = model.train(X, y)
	assert res.auc >= 0.5
	probs = model.predict_proba(X)
	assert probs.shape[0] == len(X)
	assert (probs >= 0).all() and (probs <= 1).all()
