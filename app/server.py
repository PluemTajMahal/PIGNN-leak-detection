"""FastAPI server for the Flunex demo (addendum v3.2).

Local, offline. One process serves the API and (in production) the built
frontend. Start with:  uvicorn app.server:app --port 8000

Endpoints: /network /leak /predict /stress /replay  (+ /health).
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.service import LeakService

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

app = FastAPI(title="Flunex Leak Demo", version="3.2")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

_service: LeakService | None = None


def service() -> LeakService:
    global _service
    if _service is None:
        _service = LeakService()
    return _service


class LeakReq(BaseModel):
    pipe_id: str
    hole_mm: float = 8.0
    mode: str = "burst"          # "burst" | "gradual"
    time_of_day: int = 72        # 0..95 (15-min bins); 72 = 18:00


class PredictReq(BaseModel):
    pressure: list[float]
    flow: list[float]
    time_of_day: int = 72
    sensor_mask: list[str] | None = None   # restrict to these node ids
    true_pipe: str | None = None           # optional, for the reveal error


class StressReq(BaseModel):
    n: int = 100
    seed: int | None = None


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/network")
def network():
    return service().network_payload()


@app.post("/leak")
def leak(req: LeakReq):
    return service().simulate_leak(req.pipe_id, req.hole_mm, req.mode,
                                   req.time_of_day)


@app.post("/predict")
def predict(req: PredictReq):
    return service().predict(req.pressure, req.flow, req.time_of_day,
                             req.sensor_mask, req.true_pipe)


@app.post("/stress")
def stress(req: StressReq):
    return service().stress(req.n, req.seed)


@app.post("/stress/stream")
def stress_stream(req: StressReq):
    """Stream each held-out prediction as newline-delimited JSON."""
    def rows():
        for update in service().stress_progress(req.n, req.seed):
            yield json.dumps(update, separators=(",", ":")) + "\n"

    return StreamingResponse(rows(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.get("/replay")
def replay():
    """The 10-node month with precomputed alarms/rankings (v3.1 replay)."""
    p = OUT / "replay.json"
    return json.loads(p.read_text()) if p.exists() else {"error": "no replay"}
