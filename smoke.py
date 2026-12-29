"""Exercise the running container from the host using only the standard library."""

import json
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def verify(port):
    def request(path, body=None):
        req = Request(
            f"http://127.0.0.1:{port}" + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        with urlopen(req, timeout=15) as response:
            if response.headers.get_content_type() == "application/json":
                return json.load(response)
            return response.read()

    deadline = time.monotonic() + 600
    while True:
        try:
            report = request("/report")
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)
    assert b"<html" in request("/").lower()
    assert len(request("/plotly.js")) > 100000
    assert report["train"] == 79999 and report["test"] == 20001
    hybrid = report["warm"]["Hybrid"]
    assert hybrid["n"] == 93 and report["cold"]["Popularity"]["n"] == 192
    assert 0 <= hybrid["ndcg"] <= 1
    options = request("/options")
    assert len(options["films"]) == report["movies"] == 1616
    assert len(options["users"]) == report["users"] == 751
    path = "/recommend"
    known = {"user": 1, "k": 5}
    new = {"user": 0, "k": 3}
    seeded = {"favorites": [1], "genre": "Comedy", "k": 4}
    requests = [known, new, seeded]
    results = [request(path, x) for x in requests]
    assert [r["strategy"] for r in results] == ["blended", "popular", "blended"]
    for query, result in zip(requests, results):
        films = result["results"]
        assert len(films) == len({f["id"] for f in films}) == query["k"]
        assert all(f["driver"] in f["contributions"] for f in films)
        assert all(
            abs(sum(f["contributions"].values()) - f["score"]) < 0.0001 for f in films
        )
    assert all("Comedy" in f["genres"] and f["id"] != 1 for f in results[2]["results"])
    assert request("/batch", requests) == results
    invalid = {"k": 0}
    print(
        "Movie catalog, personalized, cold, seeded and batch rankings verified",
        "NDCG@10",
        hybrid["ndcg"],
    )
    try:
        request(path, invalid)
    except HTTPError as err:
        assert err.code == 422
    else:
        raise AssertionError("Invalid score request was accepted")
    print("Dashboard, Plotly and rejection of invalid input verified")


if __name__ == "__main__":
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
