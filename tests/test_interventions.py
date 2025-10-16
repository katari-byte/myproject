import pandas as pd

from src.interventions import suggest_interventions


def test_interventions_rules():
	row = pd.Series({
		"grade_avg": 62,
		"attendance_rate": 0.78,
		"lms_logins_per_week": 1,
		"time_on_task_minutes": 40,
		"missing_assignments": 4,
	})
	recs = suggest_interventions(row, risk_score=0.85)
	assert any("Immediate counselor" in r for r in recs)
	assert len(recs) >= 3
