"""Exact vector search on a small training catalog. No test data at serving time."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

WEIGHTS = {
    "Popularity": 0.1,
    "Genres": 0.1,
    "User CF": 0.25,
    "Item CF": 0.2,
    "SVD": 0.35,
}


def unit(scores):
    scores = np.maximum(scores, 0)
    return scores / max(float(scores.max()), 1e-9)


def top(scores, ok, k):
    candidates = np.flatnonzero(ok)
    return candidates[np.argsort(-scores[candidates], kind="stable")[:k]]


@dataclass
class Index:
    catalog: pd.DataFrame
    users: dict
    ids: dict
    ratings: csr_matrix
    likes: csr_matrix
    profiles: csr_matrix
    items: csr_matrix
    genres: np.ndarray
    popularity: np.ndarray
    embedding: np.ndarray

    def components(self, user=0, favorites=()):
        if any(mid not in self.ids for mid in favorites):
            raise ValueError("Choose favorite films from the training catalog.")
        row = self.users.get(user)
        ok = np.ones(len(self.catalog), bool)
        seed = np.zeros(len(ok), dtype="float32")
        if row is not None:
            ok[self.ratings.getrow(row).indices] = False
            seed[self.likes.getrow(row).indices] = 1
        for mid in favorites:
            seed[self.ids[mid]] = 1
        ok[seed > 0] = False
        if not seed.any():
            return {"Popularity": self.popularity, "Hybrid": self.popularity}, ok
        q = seed / np.linalg.norm(seed)
        # Exclude self before collecting up to 40 positively similar neighbors.
        similarities = self.profiles @ q
        if row is not None:
            similarities[row] = 0
        neighbors = top(similarities, similarities > 0, 40)
        collaborative = self.likes[neighbors].T @ similarities[neighbors]
        # Sum item cosine similarities without materializing an item x item matrix.
        item = self.items @ (self.items.T @ q)
        genre_profile = q @ self.genres
        genre = self.genres @ genre_profile
        latent = self.embedding @ (q @ self.embedding)
        parts = {
            "Popularity": self.popularity,
            "Genres": unit(genre),
            "User CF": unit(collaborative),
            "Item CF": unit(item),
            "SVD": unit(latent),
        }
        parts["Hybrid"] = sum(parts[name] * w for name, w in WEIGHTS.items())
        return parts, ok

    def recommend(self, user=0, favorites=(), genre=None, k=10):
        parts, ok = self.components(user, favorites)
        if genre:
            if genre not in self.catalog.columns[1:]:
                raise ValueError("Unknown genre.")
            ok &= self.catalog[genre].to_numpy() == 1
        rows = []
        for j in top(parts["Hybrid"], ok, k):
            record = self.catalog.iloc[j]
            attribution = (
                {
                    name: round(float(parts[name][j] * weight), 5)
                    for name, weight in WEIGHTS.items()
                }
                if len(parts) > 2
                else {"Popularity": float(self.popularity[j])}
            )
            rows.append(
                dict(
                    id=int(record.name),
                    title=record.title,
                    genres=list(record.index[1:][record.iloc[1:].to_numpy() == 1]),
                    score=round(float(parts["Hybrid"][j]), 5),
                    driver=max(attribution, key=attribution.get),
                    contributions=attribution,
                )
            )
        return {"strategy": "blended" if len(parts) > 2 else "popular", "results": rows}


def fit(train, metadata):
    users = {int(uid): j for j, uid in enumerate(sorted(train.user.unique()))}
    catalog = metadata.loc[sorted(train.movie.unique())].copy()
    ids = {int(mid): j for j, mid in enumerate(catalog.index)}
    ratings = csr_matrix(
        (train.rating.astype("float32"), (train.user.map(users), train.movie.map(ids))),
        shape=(len(users), len(ids)),
    )
    likes = (ratings >= 4).astype("float32")
    genres = normalize(catalog.iloc[:, 1:].to_numpy(dtype="float32"))
    popularity = unit(np.asarray(likes.sum(axis=0)).ravel())
    svd = TruncatedSVD(
        n_components=min(32, min(likes.shape) - 1), n_iter=8, random_state=42
    )
    svd.fit(likes)
    return Index(
        catalog,
        users,
        ids,
        ratings,
        likes,
        normalize(likes),
        normalize(likes.T.tocsr()),
        genres,
        popularity,
        svd.components_.T.copy(),
    )
