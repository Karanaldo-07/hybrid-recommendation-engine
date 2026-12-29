from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Hybrid movie recommendations")


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/plotly.js")
def plotly():
    return Response(get_plotlyjs(), media_type="application/javascript")


@app.get("/report")
def report():
    path = ROOT / "report.json"
    if not path.exists():
        raise HTTPException(503, "Run python pipeline.py")
    return FileResponse(path)


from functools import lru_cache
from typing import Annotated

import joblib
from pydantic import BaseModel, ConfigDict, Field

from source import CACHE


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    user: int = Field(0, ge=0)
    favorites: list[Annotated[int, Field(gt=0)]] = Field(
        default_factory=list, max_length=20
    )
    genre: str | None = Field(None, max_length=40)
    k: int = Field(10, ge=1, le=50)


@lru_cache(maxsize=1)
def model():
    path = CACHE / "model.joblib"
    if not path.exists():
        raise HTTPException(503, "Run python pipeline.py and reload.")
    return joblib.load(path)


@app.get("/options")
def options():
    index = model()
    return {
        "users": sorted(index.users),
        "genres": list(index.catalog.columns[1:]),
        "films": list(index.catalog.title.sort_values().items()),
    }


@app.post("/recommend")
def recommend(request: Request):
    try:
        return model().recommend(**request.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/batch")
def batch(requests: Annotated[list[Request], Field(min_length=1, max_length=32)]):
    return [recommend(item) for item in requests]
