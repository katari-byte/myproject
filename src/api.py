from __future__ import annotations

from functools import lru_cache
from typing import List

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from src.config import api_config, model_config
from src.models import RiskModel
from src.agents import EarlyWarningWorkflow
from src.storage.schemas import AlertsResponse, PredictRequest, PredictResponse, PredictResponseItem


def create_app() -> FastAPI:
	app = FastAPI(title="Agentic Early Warning System")
	if api_config.ENABLE_CORS:
		app.add_middleware(
			CORSMiddleware,
			allow_origins=["*"],
			allow_methods=["*"],
			allow_headers=["*"],
		)

	@lru_cache(maxsize=1)
	def get_workflow() -> EarlyWarningWorkflow:
		model = RiskModel(model_config.PRIMARY_MODEL)
		try:
			model.load(f"risk_model_{model_config.PRIMARY_MODEL}.joblib")
		except Exception:
			model.build()
		return EarlyWarningWorkflow(model)

	@app.get("/health")
	def health() -> dict:
		return {"status": "ok"}

	@app.get("/")
	def root() -> dict:
		return {"message": "Agentic Early Warning API running. Visit /docs for OpenAPI."}

	@app.get("/favicon.ico")
	def favicon() -> Response:
		return Response(status_code=204)

	@app.post("/predict", response_model=PredictResponse)
	def predict(req: PredictRequest) -> PredictResponse:
		wf = get_workflow()
		record_dicts = req.records
		ctx = wf.run(record_dicts)
		items: List[PredictResponseItem] = []
		assert ctx.predictions is not None
		for pred in ctx.predictions:
			items.append(
				PredictResponseItem(
					student_id=pred["student_id"],
					risk_score=pred["risk_score"],
					risk_label=pred["risk_label"],
					reasons=pred.get("reasons", []),
					recommendations=pred.get("recommendations", []),
				)
			)
		return PredictResponse(items=items)

	@app.get("/alerts", response_model=AlertsResponse)
	def alerts() -> AlertsResponse:
		# In this simple demo, return an empty list; batch job could fill this later.
		return AlertsResponse(alerts=[])

	return app


app = create_app()
