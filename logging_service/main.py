"""
Logging Service  (:8002)  —  non-ML microservice, single responsibility:
observability / prediction history.

Stores each prediction it receives and can return the recent history.

Run:  uvicorn logging_service.main:app --port 8002
"""
from datetime import datetime
from typing import Any, Dict, List

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Logging Service", version="1.0.0")

_LOG: List[Dict[str, Any]] = []


class LogEntry(BaseModel):
    customer_id: int
    reactivation_score: float
    segment: str


@app.get("/health")
def health():
    return {"status": "ok", "service": "logging", "records": len(_LOG)}


@app.post("/log")
def log(entry: LogEntry):
    record = entry.model_dump()
    record["timestamp"] = datetime.now().isoformat(timespec="seconds")
    _LOG.append(record)
    return {"logged": True, "count": len(_LOG)}


@app.get("/history")
def history():
    return {"count": len(_LOG), "records": _LOG[-50:]}
