import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app
from pipeline import metrics, split, validate
from rank import fit, top


@pytest.fixture
def tiny():
    events = pd.DataFrame(
        [
            (1, 1, 5, 1),
            (1, 2, 1, 2),
            (2, 1, 5, 3),
            (2, 3, 5, 4),
            (3, 4, 5, 5),
            (3, 5, 5, 6),
            (3, 3, 4, 7),
            (2, 4, 3, 8),
            (1, 6, 5, 9),
            (4, 5, 5, 9),
        ],
        columns=["user", "movie", "rating", "time"],
    )
    catalog = pd.DataFrame(
        {
            "title": list("ABCDEF"),
            "Action": [1, 0, 1, 0, 1, 0],
            "Drama": [0, 1, 0, 1, 0, 1],
        },
        index=range(1, 7),
    )
    return events, catalog


@pytest.fixture
def index(tiny):
    events, catalog = tiny
    train, _, _ = split(events)
    return fit(train, catalog)


def test_no_temporal_leakage(tiny, index):
    train, test, ts = split(tiny[0])
    assert train.time.max() < ts == test.time.min() and len(test) == 2
    assert 6 not in index.ids and 4 not in index.users
    assert index.popularity[index.ids[4]] == 0.5


def test_input_validation(tiny):
    events, catalog = tiny
    validate(events, catalog)
    with pytest.raises(ValueError):
        validate(pd.concat([events, events]), catalog)
    with pytest.raises(ValueError):
        validate(events.assign(rating=7), catalog)
    with pytest.raises(ValueError):
        validate(events, catalog.drop(1))


def test_known_metrics():
    r = metrics([0, 1], {1, 2}, np.eye(3), 2)
    assert r["precision"] == r["recall"] == 0.5
    assert r["ndcg"] == pytest.approx(1 / (1 + np.log2(3)))
    assert r["diversity"] == 1 and not r["miss"]
    assert metrics([1, 2], {0}, np.eye(3), 2)["miss"] == 1


def test_rated_or_seeded_never_returned(index):
    picks = index.recommend(1, [4])["results"]
    assert {p["id"] for p in picks} == {3, 5}
    assert all(
        abs(sum(x["contributions"].values()) - x["score"]) < 0.0001 for x in picks
    )
    assert index.recommend(1, [4], "Drama")["results"] == []


def test_neighbors_and_ties(index):
    parts, allowed = index.components(1)
    for method in ("Item CF", "User CF"):
        assert top(parts[method], allowed, 1).tolist() == [index.ids[3]]
    assert top(np.ones(5), allowed, 2).tolist() == [2, 3]


def test_api_and_cold_start(index, monkeypatch):
    monkeypatch.setattr(app, "model", lambda: index)
    client = TestClient(app.app)
    assert len(client.get("/options").json()["films"]) == 5
    response = client.post(
        "/batch", json=[{"user": 999}, {"favorites": [1], "genre": "Action", "k": 1}]
    ).json()
    assert [r["strategy"] for r in response] == ["popular", "blended"]
    assert response[1]["results"][0]["id"] == 3
    for bad in ({"favorites": [2000]}, {"k": 99}, {"genre": "Missing"}, {"uid": 1}):
        assert client.post("/recommend", json=bad).status_code == 422
    assert client.post("/batch", json=[{}] * 33).status_code == 422


def test_report():
    report = TestClient(app.app).get("/report").json()
    assert report["train"] + report["test"] == 100000
    assert (
        report["warm"]["Hybrid"]["n"]
        + report["cold"]["Popularity"]["n"]
        + report["excluded_sparse"]
        == report["eligible_users"]
    )
