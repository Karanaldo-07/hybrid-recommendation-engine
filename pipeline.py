"""Measure top-K retrieval after a shared timestamp boundary."""

import json
import logging
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from rank import fit, top
from source import CACHE, acquire

ROOT = Path(__file__).resolve().parent
K = 10


def read():
    with zipfile.ZipFile(acquire()) as z:
        events = pd.read_csv(
            z.open("ml-100k/u.data"),
            sep="\t",
            names=["user", "movie", "rating", "time"],
        )
        items = pd.read_csv(
            z.open("ml-100k/u.item"),
            sep="|",
            header=None,
            encoding="latin1",
            index_col=0,
        )
        genres = [
            line.split("|")[0]
            for line in z.read("ml-100k/u.genre").decode().splitlines()
            if line.strip()
        ]
    metadata = items[[1, *range(5, 24)]].copy()
    metadata.columns = ["title", *genres]
    validate(events, metadata)
    if len(events) != 100000 or len(metadata) != 1682 or events.user.nunique() != 943:
        raise ValueError("Unexpected dataset dimensions")
    return events, metadata


def validate(events, metadata):
    if (
        events.isna().any().any()
        or events.duplicated(["user", "movie"]).any()
        or not events.rating.isin(range(1, 6)).all()
        or not events.movie.isin(metadata.index).all()
        or not events.time.gt(0).all()
    ):
        raise ValueError("Invalid rating or user-item key")
    flags = metadata.iloc[:, 1:]
    if (
        not metadata.index.is_unique
        or metadata.title.isna().any()
        or not flags.isin([0, 1]).all().all()
        or (flags.sum(axis=1) == 0).any()
    ):
        raise ValueError("Invalid film metadata")


def split(events):
    cutoff = int(events.time.sort_values().iloc[int(0.8 * len(events))])
    return events[events.time < cutoff], events[events.time >= cutoff], cutoff


def metrics(order, relevant, genres, k=K):
    hits = np.array([i in relevant for i in order], float)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal = discounts[: min(len(relevant), k)].sum()
    vectors = genres[order]
    pairs = np.triu_indices(len(order), 1)
    diversity = (
        np.clip(1 - vectors @ vectors.T, 0, 1)[pairs].mean() if len(order) > 1 else 0
    )
    return dict(
        precision=hits.sum() / k,
        recall=hits.sum() / len(relevant),
        ndcg=hits @ discounts[: len(order)] / ideal,
        diversity=diversity,
        miss=float(not hits.any()),
    )


def benchmark(index, test):
    future = test.loc[test.rating.ge(4)]
    known = future.loc[future.movie.isin(index.ids)]
    runs = {"warm": {}, "cold": {}}
    sparse = 0
    for user, rows in known.groupby("user"):
        row = index.users.get(user)
        if row is not None and index.likes.getrow(row).nnz < 5:
            sparse += 1
            continue
        group = runs["cold" if row is None else "warm"]
        relevant = set(rows.movie.map(index.ids))
        scores, ok = index.components(user)
        for method, values in scores.items():
            if row is None and method == "Hybrid":
                continue
            result = top(values, ok, K)
            summary = group.setdefault(method, dict(catalog=set(), values=[]))
            summary["catalog"].update(result)
            summary["values"].append(metrics(result, relevant, index.genres))
    report = {}
    for name, group in runs.items():
        report[name] = {}
        for method, summary in group.items():
            result = pd.DataFrame(summary["values"])
            report[name][method] = dict(
                n=len(result),
                coverage=len(summary["catalog"]) / len(index.ids),
                **result.mean().to_dict(),
            )
    return dict(
        **report,
        excluded_sparse=sparse,
        future_likes=len(future),
        unavailable_likes=len(future) - len(known),
        eligible_users=known.user.nunique(),
    )


def build():
    events, metadata = read()
    train, test, ts = split(events)
    index = fit(train, metadata)
    report = benchmark(index, test)
    interactions = train.groupby("user").size()
    report.update(
        k=K,
        cutoff=str(pd.Timestamp(ts, unit="s", tz="UTC")),
        train=len(train),
        test=len(test),
        users=len(index.users),
        movies=len(index.ids),
        density=len(train) / (len(index.users) * len(index.ids)),
        median_history=float(interactions.median()),
        median_volume=float(train.groupby("movie").size().median()),
        test_users=test.user.nunique(),
        no_likes=int((index.likes.sum(axis=0) == 0).sum()),
    )
    joblib.dump(index, CACHE / "model.joblib")
    (ROOT / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    logging.info("Evaluation\n%s", json.dumps(report, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with threadpool_limits(limits=2):
        build()
