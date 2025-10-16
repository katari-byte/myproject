from __future__ import annotations

from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd

from src.preprocessing import NUMERIC_FEATURES, CATEGORICAL_FEATURES


ID_CANDIDATES = [
	"student_id",
	"Student ID",
	"studentId",
	"studentID",
	"id",
	"ID",
]


def resolve_student_id(record: Dict[str, Any]) -> str:
	for key in ID_CANDIDATES:
		if key in record and record[key] is not None and str(record[key]).strip() != "":
			return str(record[key])
	return "unknown"


def normalize_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	cleaned: List[Dict[str, Any]] = []
	for rec in records:
		rec = dict(rec)
		rec["student_id"] = resolve_student_id(rec)
		cleaned.append(rec)
	return cleaned


def build_feature_frame(records: List[dict]) -> pd.DataFrame:
	df = pd.DataFrame.from_records(records)
	for col in NUMERIC_FEATURES:
		if col not in df.columns:
			df[col] = np.nan
	return df[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]]


def simple_reason_codes(row: pd.Series) -> List[str]:
	reasons: List[str] = []
	if row.get("grade_avg", 100.0) < 65:
		reasons.append("Low grade average")
	if row.get("attendance_rate", 1.0) < 0.8:
		reasons.append("Poor attendance")
	if row.get("missing_assignments", 0) > 3:
		reasons.append("Multiple missing assignments")
	if row.get("lms_logins_per_week", 3.0) < 2:
		reasons.append("Low LMS activity")
	if row.get("time_on_task_minutes", 120.0) < 60:
		reasons.append("Limited time on task")
	return reasons or ["Combination of risk indicators"]
