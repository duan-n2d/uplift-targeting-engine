import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import FAST
from ute import api, drift, report, train


@pytest.fixture(scope="module")
def run_dir(rct, tmp_path_factory):
    frame, _ = rct
    root = tmp_path_factory.mktemp("run")
    summary = train.run(
        frame=frame,
        outcomes=("conversion",),
        learners=("random", "response", "t_learner", "x_learner"),
        n_boot=20,
        params=FAST,
        artifacts_dir=root / "artifacts",
        models_dir=root / "models",
    )
    return root, summary


def test_pipeline_writes_artifacts(run_dir):
    root, summary = run_dir
    for f in ("metrics.json", "curves.csv", "deciles.csv", "psi.csv"):
        assert (root / "artifacts" / f).exists()
    assert (root / "models" / "production.joblib").exists()
    assert summary["production_model"] in ("t_learner", "x_learner")
    m = json.loads((root / "artifacts" / "metrics.json").read_text())
    assert (
        m["leakage"]["leaky"]["response_model_auc_treated"]
        > (m["leakage"]["clean"]["response_model_auc_treated"])
    )


def test_report_renders(run_dir, tmp_path):
    root, summary = run_dir
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\ny\n")
    report.main(root / "artifacts" / "metrics.json", tmp_path / "docs", readme)
    text = readme.read_text()
    assert "old" not in text and "Production model" in text
    assert "Leakage study" in (tmp_path / "docs" / "results.md").read_text()


def test_api_scores_and_targets(run_dir, monkeypatch):
    root, _ = run_dir
    monkeypatch.setenv("UTE_MODEL", str(root / "models" / "production.joblib"))
    api.load_bundle.cache_clear()
    client = TestClient(api.app)
    assert client.get("/health").json()["model_loaded"] is True
    rng = np.random.default_rng(0)
    customers = [
        {"id": str(i), **{f"f{j}": float(v) for j, v in enumerate(rng.normal(size=12))}}
        for i in range(200)
    ]
    r = client.post("/score", json={"customers": customers, "budget": 0.2})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 200
    assert 10 < body["targeted"] < 90  # roughly 20% of a similar population
    # a customer's decision does not depend on the rest of the batch
    one = client.post("/score", json={"customers": customers[:1], "budget": 0.2}).json()
    assert one["results"][0]["target"] == body["results"][0]["target"]


def test_api_rejects_bad_budget(run_dir, monkeypatch):
    root, _ = run_dir
    monkeypatch.setenv("UTE_MODEL", str(root / "models" / "production.joblib"))
    client = TestClient(api.app)
    c = {f"f{j}": 0.0 for j in range(12)}
    assert client.post("/score", json={"customers": [c], "budget": 1.5}).status_code == 422


def test_decision_simulation_contract(run_dir, monkeypatch):
    root, _ = run_dir
    monkeypatch.setenv("UTE_MODEL", str(root / "models" / "production.joblib"))
    api.load_bundle.cache_clear()
    client = TestClient(api.app)
    customer = {
        "id": "synthetic-1",
        "eligible": True,
        "margin_per_conversion": 0,
        "voucher_cost": 1,
        "contact_cost": 0.1,
        "features_as_of": "2025-01-01T00:00:00Z",
        **{f"f{j}": 0.0 for j in range(12)},
    }
    req = {
        "campaign_id": "synthetic-test",
        "decision_at": "2025-01-02T00:00:00Z",
        "simulation_only": True,
        "budget_count": 1,
        "holdout_share": 0,
        "customers": [customer],
    }
    result = client.post("/decide", json=req)
    assert result.status_code == 200
    assert result.json()["targeted"] == 0
    assert result.json()["results"][0]["reason"] == "nonpositive_profit"
    req["simulation_only"] = False
    assert client.post("/decide", json=req).status_code == 422
    req["simulation_only"] = True
    customer["features_as_of"] = "2025-01-03T00:00:00Z"
    assert client.post("/decide", json=req).status_code == 422


def test_monitor_returns_versioned_drift_without_writing(run_dir, monkeypatch):
    root, _ = run_dir
    monkeypatch.setenv("UTE_MODEL", str(root / "models" / "production.joblib"))
    api.load_bundle.cache_clear()
    client = TestClient(api.app)
    customer = {f"f{j}": 0.0 for j in range(12)}
    response = client.post("/monitor", json={"customers": [customer] * 100})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == client.get("/model").json()["model_version"]
    assert len(body["features"]) == 12
    assert {row["status"] for row in body["features"]} <= {"stable", "watch", "drift"}
    assert client.post("/monitor", json={"customers": [customer]}).status_code == 422


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=50_000)
    assert drift.psi(a, rng.normal(size=50_000)) < 0.01
    assert drift.psi(a, rng.normal(loc=0.5, size=50_000)) > 0.1


@pytest.mark.parametrize("dominant,shifted", [(0.0, 1.0), (1.0, 0.0)])
def test_monitor_detects_collapsed_quantile_shift(monkeypatch, dominant, shifted):
    # No training or external dataset: the endpoint only needs a reference bundle.
    features = [f"f{j}" for j in range(12)]
    reference = np.zeros((100, 12), dtype=np.float32)
    reference[:, 0] = dominant
    reference[-1, 0] = shifted
    bundle = {
        "features": features,
        "monitor_reference": reference,
        "model_version": "synthetic-unchanged",
    }
    monkeypatch.setattr(api, "_bundle", lambda: bundle)
    client = TestClient(api.app)

    def monitor(rows):
        customers = [dict(zip(features, row.tolist(), strict=True)) for row in rows]
        response = client.post("/monitor", json={"customers": customers})
        assert response.status_code == 200
        body = response.json()
        assert body["model_version"] == bundle["model_version"]
        assert body["reference_rows"] == body["current_rows"] == 100
        return {row["feature"]: row for row in body["features"]}

    control = monitor(reference)
    assert all(row["status"] == "stable" and row["psi"] == 0 for row in control.values())

    current = reference.copy()
    current[:, 0] = shifted
    result = monitor(current)
    assert result["f0"]["status"] == "drift"
    assert result["f0"]["psi"] > 0.25
    assert all(result[f] == control[f] for f in features[1:])
