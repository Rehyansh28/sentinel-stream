# Sentinel Stream

End-to-end real-time credit card fraud detection pipeline with leak-free online/offline feature parity, ONNX Runtime serving, async TreeSHAP explanations, and PSI covariate drift monitoring.

## Architecture

```mermaid
flowchart LR
    P[Asyncio Replay Producer] -->|XADD tx_stream| RS[(Redis Streams & Sorted Sets)]
    RS -->|XREADGROUP| W[Scoring Worker / FastAPI]
    W <-->|7d Velocity & Spatial Lookup| RS
    W -->|ONNX Runtime| M[LightGBM ONNX Model]
    W -->|Flagged Alerts| FA[fraud_alerts Stream]
    W -->|All Scored Features| SE[scored_events Stream]
    FA -->|Async Consumer| SH[TreeSHAP Worker]
    SH -->|Top-3 Reason Codes| EA[explained_alerts]
    SE -->|PSI Drift Check| EV[Evidently Drift Monitor]
    EA --> D[Plotly Dash Ops Dashboard]
    EV --> D
```

## Live Ops Dashboard

![Sentinel Stream Dashboard](dashboard.png)

## Key Engineering Highlights

* **Zero Training-Serving Skew:** Offline pandas rolling windows (`closed="left"`) and online Redis Sorted Sets (`zrangebyscore` with exclusive upper bound) are verified for numerical parity via `pytest` (`rtol=1e-4`).
* **Low-Latency ONNX Serving:** LightGBM is exported to ONNX Runtime (`max abs diff = 6.98e-08` vs. native Python) and served behind FastAPI and Redis consumer-group workers.
* **Decoupled Observability:** TreeSHAP reason codes are computed asynchronously off the hot path strictly for flagged alerts; Evidently AI monitors covariate shift (PSI) on `scored_events`.

## Model Ablation (Sparkov ~1.85M Transactions)

Evaluated on a strict chronological holdout split with decision thresholds calibrated at **1% validation FPR**:

| Model | PR-AUC | Recall @ 1% FPR | Precision @ 1% FPR | Actual Test FPR |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.3209 | 81.35% | 23.79% | 0.01010 |
| **LightGBM (Selected)** | **0.9664** | **98.60%** | **31.71%** | **0.00823** |
| LightGBM + Isolation Forest | 0.9647 | 98.37% | 32.67% | 0.00786 |

*Pure LightGBM was selected over the Isolation Forest ensemble to avoid unnecessary hot-path latency with no PR-AUC gain.*

## Load Test Benchmarks (Locust)

Single-worker FastAPI + ONNX Runtime + Redis (`tests/locustfile.py`, 50 concurrent users, 30s headless run):

| Metric | Result |
| :--- | :---: |
| Total Requests | 15,751 |
| Throughput | ~525 TPS |
| p50 Latency | 86 ms |
| p95 Latency | 110 ms |
| p99 Latency | 120 ms |

## Quickstart (Docker Compose)

```bash
docker compose up --build -d
```

* **Scoring API Health:** `http://127.0.0.1:8000/health` (Swagger UI at `/docs`)
* **Live Ops Dashboard:** `http://127.0.0.1:8050`

## Running Replay & Drift Simulation Locally

```bash
# Replay 2,000 test transactions at 200 TPS
python -m src.streaming.producer --tps 200 --limit 2000

# Inject 3x amount drift and run Evidently PSI check
python -m src.streaming.producer --tps 200 --limit 1200 --drift-multiplier 3.0
python -m src.monitoring.drift_monitor --window 1000
```

## Running Tests

```bash
pytest -v
```
