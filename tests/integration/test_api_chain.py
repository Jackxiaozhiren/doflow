"""API end-to-end: upload CSV → discover → edit → analyze → What-If → offline brief."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from doflow.dgp.synthetic import linear_confounded
from doflow.server.app import ANALYSES, DATASETS, DISCOVERIES, create_app


@pytest.fixture()
def client() -> TestClient:
    DATASETS.clear()
    DISCOVERIES.clear()
    ANALYSES.clear()
    return TestClient(create_app())


def test_api_full_chain_and_offline_brief(client: TestClient) -> None:
    data = linear_confounded(n=1200, seed=101)
    buffer = io.BytesIO()
    data.frame.to_csv(buffer, index=False)

    uploaded = client.post(
        "/api/datasets/upload",
        files={"file": ("scenario.csv", buffer.getvalue(), "text/csv")},
    )
    assert uploaded.status_code == 200
    dataset_id = uploaded.json()["dataset_id"]
    assert uploaded.json()["rows"] == 1200

    discovered = client.post(
        "/api/discover",
        json={
            "dataset_id": dataset_id,
            "treatment": "treatment",
            "outcome": "outcome",
        },
    )
    assert discovered.status_code == 200
    assert "undirected_edges" in discovered.json()

    analyzed = client.post(
        "/api/analyze",
        json={
            "dataset_id": dataset_id,
            "treatment": "treatment",
            "outcome": "outcome",
            "covariates": ["c1", "c2"],
            "effect_modifiers": ["c1", "c2"],
            "doses": [0.5, 1.0, 1.5],
            "baseline_dose": 0.0,
            "subsets": 2,
        },
    )
    assert analyzed.status_code == 200
    body = analyzed.json()
    analysis_id = body["analysis_id"]
    ate = body["estimate"]["ate"]
    assert abs(ate - data.ate) < 0.15
    assert body["scorecard"]["rating"] in {"GREEN", "YELLOW", "RED"}
    assert len(body["whatif"]) == 3
    assert len(body["refutations"]) == 3

    edges = body["graph"]["edges"]
    invalid_edges = [
        *edges,
        {"source": "c1", "target": "c2", "provenance": "user_locked"},
        {"source": "c2", "target": "c1", "provenance": "user_locked"},
    ]
    rejected = client.post(
        "/api/graph/edit",
        json={
            "dataset_id": dataset_id,
            "analysis_id": analysis_id,
            "edges": invalid_edges,
        },
    )
    assert rejected.status_code == 409

    accepted = client.post(
        "/api/graph/edit",
        json={"dataset_id": dataset_id, "analysis_id": analysis_id, "edges": edges},
    )
    assert accepted.status_code == 200
    assert "identification" in accepted.json()

    whatif = client.post(
        "/api/whatif",
        json={"analysis_id": analysis_id, "doses": [0.5, 1.0, 1.5]},
    )
    assert whatif.status_code == 200
    effects = [point["effect"] for point in whatif.json()["points"]]
    assert effects[0] < effects[1] < effects[2]

    markdown = client.post("/api/report", json={"analysis_id": analysis_id, "format": "md"})
    assert markdown.status_code == 200
    assert f"{ate:+.4f}" in markdown.json()["content"]

    html = client.post("/api/report", json={"analysis_id": analysis_id, "format": "html"})
    assert html.status_code == 200
    content = html.json()["content"]
    assert f"{ate:+.4f}" in content
    assert "<style>" in content
    for external in ("http://", "https://", 'src="//', 'href="//', "<script"):
        assert external not in content


def test_api_rejects_unknown_ids_and_bad_format(client: TestClient) -> None:
    assert (
        client.post(
            "/api/discover",
            json={"dataset_id": "ghost", "treatment": "treatment", "outcome": "outcome"},
        ).status_code
        == 404
    )
    assert client.post("/api/report", json={"analysis_id": "ghost"}).status_code == 404
    unknown = client.post("/api/scenarios/load", json={"key": "missing"})
    assert unknown.status_code == 404


def test_cors_allows_local_vite_origin(client: TestClient) -> None:
    response = client.options(
        "/api/datasets/upload",
        headers={
            "Origin": "http://localhost:5174",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5174"


def test_built_spa_is_served_when_available(client: TestClient) -> None:
    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if not (dist / "index.html").exists():
        return
    response = client.get("/")
    assert response.status_code == 200
    assert '<div id="root"' in response.text
