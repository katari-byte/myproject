from __future__ import annotations

from typing import List

try:
	from langgraph.graph import StateGraph, END  # type: ignore
	langgraph_available = True
except Exception:  # pragma: no cover
	langgraph_available = False

from src.agents import EarlyWarningWorkflow
from src.models import RiskModel


class GraphRunner:
	def __init__(self, model: RiskModel | None = None) -> None:
		self.model = model or RiskModel("xgboost")
		self.workflow = EarlyWarningWorkflow(self.model)

	def run(self, records: List[dict]):
		# If LangGraph is present, we could map our nodes to a StateGraph for fine-grained control.
		# For portability, use the workflow directly; this keeps behavior identical across environments.
		ctx = self.workflow.run(records)
		return ctx
