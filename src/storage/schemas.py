from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ConfigDict


class StudentRecord(BaseModel):
	model_config = ConfigDict(extra='ignore')
	student_id: str = Field(..., description="Unique student identifier")
	grade_avg: Optional[float] = Field(default=None, ge=0.0, le=100.0)
	attendance_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
	lms_logins_per_week: Optional[float] = Field(default=None, ge=0.0)
	time_on_task_minutes: Optional[float] = Field(default=None, ge=0.0)
	missing_assignments: Optional[int] = Field(default=None, ge=0)
	prior_risk_flag: Optional[int] = Field(default=0, description="Historically at-risk")


class PredictRequest(BaseModel):
	# Accept arbitrary dicts; nodes will validate and impute
	records: List[Dict[str, Any]]


class PredictResponseItem(BaseModel):
	student_id: str
	risk_score: float
	risk_label: str
	reasons: List[str]
	recommendations: List[str]


class PredictResponse(BaseModel):
	items: List[PredictResponseItem]


class AlertItem(BaseModel):
	student_id: str
	risk_score: float
	recommendations: List[str]
	explanation: str


class AlertsResponse(BaseModel):
	alerts: List[AlertItem]
