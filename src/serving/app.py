import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features.online_store import RedisFeatureStore

state = {}


class TransactionIn(BaseModel):
    unix_time: int
    cc_num: int
    category: str
    amt: float = Field(ge=0.0)
    lat: float
    long: float
    city_pop: int
    dob: str
    merch_lat: float
    merch_long: float


class ScoreOut(BaseModel):
    fraud_probability: float
    is_fraud_alert: bool
    threshold: float
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = Path("models/model_config.json")
    with open(config_path, "r") as f:
        config = json.load(f)

    sess = ort.InferenceSession(config["model_path"], providers=["CPUExecutionProvider"])
    state["session"] = sess
    state["input_name"] = sess.get_inputs()[0].name
    state["threshold"] = float(config["threshold"])
    state["store"] = RedisFeatureStore(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
    )
    yield
    state.clear()


app = FastAPI(title="Sentinel Stream Fraud Scorer", lifespan=lifespan)


@app.get("/health")
def health():
    redis_ok = state["store"].client.ping()
    return {"status": "ok", "redis": redis_ok, "threshold": state["threshold"]}


@app.post("/score", response_model=ScoreOut)
def score_transaction(tx: TransactionIn):
    t0 = time.perf_counter()

    vec, features = state["store"].compute_and_update(tx.model_dump())
    ort_out = state["session"].run(None, {state["input_name"]: vec})[1]
    prob = float(ort_out[0][1]) if isinstance(ort_out, list) else float(ort_out[0, 1])

    is_alert = prob >= state["threshold"]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Gate async explainability: only push flagged transactions to the alert stream
    if is_alert:
        state["store"].client.xadd(
            "fraud_alerts",
            {
                "cc_num": str(tx.cc_num),
                "unix_time": str(tx.unix_time),
                "amt": str(tx.amt),
                "prob": f"{prob:.6f}",
                "features_json": json.dumps(features),
            },
            maxlen=10000,
        )

    return ScoreOut(
        fraud_probability=round(prob, 6),
        is_fraud_alert=is_alert,
        threshold=round(state["threshold"], 6),
        latency_ms=round(latency_ms, 3),
    )
