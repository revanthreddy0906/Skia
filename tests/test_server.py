import time

import pytest
from fastapi.testclient import TestClient

from skia import pipeline, server


@pytest.fixture
def client(tmp_path, monkeypatch, star):
    monkeypatch.setattr(pipeline, "load_model", lambda: None)
    monkeypatch.setattr(server, "RESULT_DIR", tmp_path / "results")
    monkeypatch.setattr(server, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(server, "find_sectors",
                        lambda tic, sectors=None: {5: "k"} if tic == 1 and sectors in (None, [5]) else {})
    monkeypatch.setattr(server, "fetch_key", lambda *a, **k: star())
    # The physical fit has its own test and would make this one slow.
    analyze = pipeline.analyze
    monkeypatch.setattr(pipeline, "analyze", lambda lc, **k: analyze(lc, **{**k, "fit": False}))
    return TestClient(server.app)


def finish(client, response):
    assert response.status_code == 202, response.text
    for _ in range(300):
        job = client.get(f"/api/jobs/{response.json()['id']}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.1)
    pytest.fail("job never finished")


def test_analyze_then_reuse_the_saved_result(client, monkeypatch):
    job = finish(client, client.post("/api/analyze", json={"tic": 1, "sector": 5}))
    assert job["status"] == "done"
    assert job["result"]["signals"][0]["classification"]["class"] == "transit"
    monkeypatch.setattr(server, "fetch_key", lambda *a, **k: pytest.fail("should reuse"))
    again = finish(client, client.post("/api/analyze", json={"tic": 1, "sector": 5}))
    assert again["result"] == job["result"]


def test_errors_are_clear(client):
    job = finish(client, client.post("/api/analyze", json={"tic": 2, "sector": 5}))
    assert job["status"] == "failed" and "no 2-minute data" in job["error"]
    assert client.post("/api/analyze", json={"tic": -1, "sector": 5}).status_code == 422
    assert client.get("/api/jobs/nope").status_code == 404
    bad = client.post("/api/upload", files={"file": ("x.csv", b"a,b\n1,2\n")})
    assert bad.status_code == 422 and "time" in bad.json()["detail"]


def test_sandbox_reports_what_was_hidden(client):
    r = client.post("/api/sandbox", json={"tic": 1, "sector": 5, "radius_earth": 11, "period_d": 4})
    assert finish(client, r)["result"]["injected"]["radius_earth"] == 11


def test_no_model_means_no_scores(client):
    assert client.get("/api/metrics").json() == {
        "metrics": None, "measurements": None, "sector_measurements": None, "confidence": None}
    assert client.get("/api/predictions").json() == []
    assert client.get("/api/candidates").json() == {"check": None, "rows": []}
    assert client.get("/").status_code == 200
    assert client.get("/examples.json").json()["hero"]


def test_sectors_searched_together(client, monkeypatch, star):
    monkeypatch.setattr(server, "find_sectors", lambda tic: {5: "a", 6: "b"} if tic == 1 else {5: "a"})
    monkeypatch.setattr(server, "fetch_key", lambda tic, s, key, **k: {
        **star(seed=s), "sector": s, "time": star()["time"] + 30 * (s - 5)})
    job = finish(client, client.post("/api/analyze", json={"tic": 1}))
    assert job["status"] == "done", job["error"]
    assert job["result"]["star"]["sectors"] == [5, 6]
    alone = finish(client, client.post("/api/analyze", json={"tic": 2}))
    assert "only one sector" in alone["error"]
    assert client.post("/api/analyze", json={"tic": 1, "pixels": True}).status_code == 422
