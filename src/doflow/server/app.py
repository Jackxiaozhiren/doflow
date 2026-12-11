"""FastAPI service: CSV upload, graph editing, full analysis, What-If, briefs."""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from doflow import __version__
from doflow.dgp.scenarios import SCENARIO_KEYS, build_scenario
from doflow.discovery.hybrid_merger import CycleError, LockedEdge, has_cycle, merge
from doflow.discovery.llm_prior import DomainPrior
from doflow.discovery.statistical import DiscoveryResult, run_discovery
from doflow.inference.counterfactual import dose_response_grid
from doflow.inference.estimators import EstimatorMethod, Nuisance, TreatmentFeaturizer
from doflow.inference.identification import identify_effect
from doflow.refutation.scorecard import (
    build_scorecard,
    render_html,
    render_markdown,
)
from doflow.server.pipeline import AnalysisBundle, run_analysis

DATASETS: dict[str, pd.DataFrame] = {}
DISCOVERIES: dict[str, DiscoveryResult] = {}
ANALYSES: dict[str, AnalysisBundle] = {}


class DiscoverRequest(BaseModel):
    dataset_id: str
    treatment: str
    outcome: str
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class EdgeInput(BaseModel):
    source: str
    target: str
    provenance: str = "statistical"


class GraphEditRequest(BaseModel):
    dataset_id: str
    analysis_id: str
    edges: tuple[EdgeInput, ...]
    locked_edges: tuple[EdgeInput, ...] = ()


class AnalyzeRequest(BaseModel):
    dataset_id: str
    treatment: str
    outcome: str
    covariates: tuple[str, ...] = ()
    effect_modifiers: tuple[str, ...] = ()
    method: EstimatorMethod = "linear_dml"
    nuisance: Nuisance = "linear"
    treatment_featurizer: TreatmentFeaturizer = "none"
    doses: tuple[float, ...] = ()
    baseline_dose: float = 0.0
    scenario: str = "custom"
    decision: str = "基于当前数据与先验的综合判断"
    subsets: int = Field(default=5, ge=1)


class WhatIfRequest(BaseModel):
    analysis_id: str
    doses: tuple[float, ...]
    baseline_dose: float = 0.0


class ReportRequest(BaseModel):
    analysis_id: str
    format: str = "md"


def create_app() -> FastAPI:  # noqa: PLR0915 - 路由注册属于声明式代码
    app = FastAPI(title="DoFlow API", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5174", "http://127.0.0.1:5174"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/scenarios")
    def scenarios() -> dict[str, Any]:
        return {
            "keys": list(SCENARIO_KEYS),
            "items": [
                {
                    "key": key,
                    "title": build_scenario(key).title,
                    "treatment": build_scenario(key).dataset.treatment,
                    "outcome": build_scenario(key).dataset.outcome,
                }
                for key in SCENARIO_KEYS
            ],
        }

    @app.post("/api/scenarios/load")
    def load_scenario(payload: dict[str, str]) -> dict[str, Any]:
        key = payload.get("key", "")
        if key not in SCENARIO_KEYS:
            raise HTTPException(404, f"unknown scenario {key!r}")
        dataset = build_scenario(key).dataset
        dataset_id = str(uuid.uuid4())
        DATASETS[dataset_id] = dataset.frame.copy()
        return {
            "dataset_id": dataset_id,
            "columns": list(dataset.frame.columns),
            "treatment": dataset.treatment,
            "outcome": dataset.outcome,
            "rows": len(dataset.frame),
        }

    @app.post("/api/datasets/upload")
    async def upload(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
        content = await file.read()
        try:
            frame = pd.read_csv(io.BytesIO(content))
        except Exception as exc:
            raise HTTPException(400, f"invalid CSV: {type(exc).__name__}") from exc
        if frame.empty:
            raise HTTPException(400, "CSV is empty")
        dataset_id = str(uuid.uuid4())
        DATASETS[dataset_id] = frame
        return {
            "dataset_id": dataset_id,
            "filename": file.filename,
            "columns": list(frame.columns),
            "rows": len(frame),
            "preview": frame.head(5).to_dict(orient="records"),
        }

    @app.post("/api/discover")
    def discover(payload: DiscoverRequest) -> dict[str, Any]:
        frame = _dataset(payload.dataset_id)
        columns = [payload.treatment, payload.outcome]
        for column in columns:
            if column not in frame.columns:
                raise HTTPException(400, f"column {column!r} missing")
        numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any():
            raise HTTPException(400, "discovery requires numeric treatment and outcome")
        result = run_discovery(numeric, "pc", alpha=payload.alpha)
        DISCOVERIES[payload.dataset_id] = result
        return {
            "edges": [{"source": source, "target": target} for source, target in result.edges()],
            "undirected_edges": [list(pair) for pair in result.undirected_edges],
            "columns": list(result.columns),
        }

    @app.post("/api/graph/edit")
    def edit_graph(payload: GraphEditRequest) -> dict[str, Any]:
        bundle = ANALYSES.get(payload.analysis_id)
        if bundle is None:
            raise HTTPException(404, "unknown analysis_id")
        frame = _dataset(payload.dataset_id)
        nodes = tuple(frame.columns)
        edges = tuple((edge.source, edge.target) for edge in payload.edges)
        if has_cycle(nodes, edges):
            raise HTTPException(409, "edge edit would create a cycle")

        position = {node: index for index, node in enumerate(nodes)}
        adjacency = np.zeros((len(nodes), len(nodes)), dtype=np.float64)
        for source, target in edges:
            if source not in position or target not in position:
                raise HTTPException(400, f"unknown node in edge ({source}, {target})")
            adjacency[position[source], position[target]] = 1.0
        discovery = DiscoveryResult(nodes, adjacency, np.maximum(adjacency, adjacency.T), "pc")
        locks = tuple(
            LockedEdge(item.source, item.target, item.provenance) for item in payload.locked_edges
        )
        try:
            graph = merge(discovery, DomainPrior(), locks)
        except CycleError as exc:
            raise HTTPException(409, str(exc)) from exc
        identification = identify_effect(frame, graph, bundle.brief.treatment, bundle.brief.outcome)
        scorecard = build_scorecard(
            bundle.gates,
            bundle.robustness,
            identifiable=identification.identifiable,
        )
        return {
            "graph": {
                "edges": [
                    {"source": edge.source, "target": edge.target, "provenance": edge.provenance}
                    for edge in graph.edges
                ],
                "undirected_edges": [list(pair) for pair in graph.undirected_edges],
            },
            "identification": {
                "identifiable": identification.identifiable,
                "adjustment_set": list(identification.adjustment_set),
            },
            "scorecard": {"rating": scorecard.rating, "reasons": list(scorecard.reasons)},
        }

    @app.post("/api/analyze")
    def analyze(payload: AnalyzeRequest) -> dict[str, Any]:
        frame = _dataset(payload.dataset_id)
        bundle = run_analysis(
            frame,
            treatment=payload.treatment,
            outcome=payload.outcome,
            covariates=payload.covariates,
            effect_modifiers=payload.effect_modifiers,
            method=payload.method,
            nuisance=payload.nuisance,
            treatment_featurizer=payload.treatment_featurizer,
            doses=payload.doses,
            baseline_dose=payload.baseline_dose,
            scenario=payload.scenario,
            decision=payload.decision,
            subsets=payload.subsets,
        )
        analysis_id = str(uuid.uuid4())
        ANALYSES[analysis_id] = bundle
        return {"analysis_id": analysis_id, **bundle.result}

    @app.post("/api/whatif")
    def whatif(payload: WhatIfRequest) -> dict[str, Any]:
        bundle = ANALYSES.get(payload.analysis_id)
        if bundle is None:
            raise HTTPException(404, "unknown analysis_id")
        points = dose_response_grid(
            bundle.estimate,
            baseline_dose=payload.baseline_dose,
            doses=payload.doses,
        )
        return {
            "points": [
                {
                    "dose": round(point.dose, 6),
                    "effect": round(point.effect, 6),
                    "ci_low": round(point.ci_low, 6),
                    "ci_high": round(point.ci_high, 6),
                }
                for point in points
            ]
        }

    @app.post("/api/report")
    def report(payload: ReportRequest) -> dict[str, str]:
        bundle = ANALYSES.get(payload.analysis_id)
        if bundle is None:
            raise HTTPException(404, "unknown analysis_id")
        if payload.format == "md":
            return {"format": "md", "content": render_markdown(bundle.brief)}
        if payload.format == "html":
            return {"format": "html", "content": render_html(bundle.brief)}
        raise HTTPException(400, "format must be 'md' or 'html'")

    packaged = Path(__file__).resolve().parents[1] / "web_dist"
    repository = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    dist = packaged if packaged.is_dir() else repository
    if dist.is_dir():

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str) -> FileResponse:
            """Serve the built SPA so one `doflow serve` command is enough."""
            if full_path.startswith("api/"):
                raise HTTPException(404, "unknown API route")
            root = dist.resolve()
            candidate = (dist / full_path).resolve()
            if candidate.is_file() and root in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")

    return app


def _dataset(dataset_id: str) -> pd.DataFrame:
    frame = DATASETS.get(dataset_id)
    if frame is None:
        raise HTTPException(404, "unknown dataset_id")
    return frame


app = create_app()
