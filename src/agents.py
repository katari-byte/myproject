from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd

from src.config import model_config
from src.features import build_feature_frame, simple_reason_codes, normalize_records, resolve_student_id
from src.interventions import suggest_interventions
from src.models import RiskModel
from src.preprocessing import basic_feature_checks, label_from_score
from src.explain import generate_explanation


@dataclass
class Context:
	records: List[dict]
	features_df: pd.DataFrame | None = None
	risk_scores: List[float] | None = None
	predictions: List[Dict[str, Any]] | None = None
	alerts: List[Dict[str, Any]] | None = None


class DataPreprocessNode:
	def __call__(self, ctx: Context) -> Context:
		ctx.records = normalize_records(ctx.records)
		df = build_feature_frame(ctx.records)
		basic_feature_checks(df)
		ctx.features_df = df
		return ctx


class RiskPredictNode:
	def __init__(self, model: RiskModel) -> None:
		self.model = model

	def __call__(self, ctx: Context) -> Context:
		assert ctx.features_df is not None
		probs = self.model.predict_proba(ctx.features_df)
		ctx.risk_scores = probs.tolist()
		items: List[Dict[str, Any]] = []
		for rec, score, (_, row) in zip(ctx.records, probs, ctx.features_df.iterrows()):
			reasons = simple_reason_codes(row)
			items.append(
				{
					"student_id": resolve_student_id(rec),
					"risk_score": float(score),
					"risk_label": label_from_score(float(score), model_config.THRESHOLD),
					"reasons": reasons,
				}
			)
		ctx.predictions = items
		return ctx


class InterventionNode:
	def __call__(self, ctx: Context) -> Context:
		assert ctx.features_df is not None and ctx.predictions is not None
		recs: List[Dict[str, Any]] = []
		for pred, (_, row) in zip(ctx.predictions, ctx.features_df.iterrows()):
			recommendations = suggest_interventions(row, pred["risk_score"])
			pred["recommendations"] = recommendations
			recs.append(pred)
		ctx.predictions = recs
		return ctx


class AlertNode:
	def __call__(self, ctx: Context) -> Context:
		assert ctx.predictions is not None
		alerts: List[Dict[str, Any]] = []
		for item in ctx.predictions:
			if item["risk_label"] == "at_risk":
				explanation = generate_explanation(item["student_id"], item.get("reasons", []), item["risk_score"])
				alerts.append(
					{
						"student_id": item["student_id"],
						"risk_score": item["risk_score"],
						"recommendations": item.get("recommendations", []),
						"explanation": explanation,
					}
				)
		ctx.alerts = alerts
		return ctx


class EarlyWarningWorkflow:
	def __init__(self, model: RiskModel) -> None:
		self.model = model
		self.nodes = [DataPreprocessNode(), RiskPredictNode(model), InterventionNode(), AlertNode()]

	def run(self, records: List[dict]) -> Context:
		ctx = Context(records=records)
		for node in self.nodes:
			ctx = node(ctx)
		return ctx
