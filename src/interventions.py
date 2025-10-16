from __future__ import annotations

from typing import List

import pandas as pd


def suggest_interventions(row: pd.Series, risk_score: float) -> List[str]:
	recs: List[str] = []
	if row.get("grade_avg", 100.0) < 70:
		recs.append("Schedule tutoring session (math/reading as applicable)")
	if row.get("attendance_rate", 1.0) < 0.9:
		recs.append("Attendance follow-up: contact family and counselor")
	if row.get("missing_assignments", 0) > 0:
		recs.append("Create makeup plan for missing assignments with deadlines")
	if row.get("lms_logins_per_week", 3.0) < 3:
		recs.append("Peer mentoring to boost LMS engagement")
	if row.get("time_on_task_minutes", 120.0) < 90:
		recs.append("Study skills workshop and structured study plan")
	if not recs:
		recs.append("Positive reinforcement: maintain current study habits")
	if risk_score >= 0.8:
		recs.insert(0, "Immediate counselor check-in within 48 hours")
	return recs
