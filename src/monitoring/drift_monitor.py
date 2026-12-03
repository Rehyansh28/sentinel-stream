import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import redis
from evidently import Report
from evidently.presets import DataDriftPreset

from src.features.schema import FEATURE_COLS


def load_current_window(client: redis.Redis, window_size: int) -> pd.DataFrame:
    entries = client.xrevrange("scored_events", count=window_size)
    if not entries:
        raise RuntimeError("No events found in 'scored_events'. Run the streaming worker first.")

    rows = [json.loads(fields["features_json"]) for _, fields in entries]
    return pd.DataFrame(rows)[FEATURE_COLS]


def extract_drift_summary(report_dict: dict) -> dict:
    drifted_count = 0
    drifted_share = 0.0
    column_scores = {}

    for metric in report_dict.get("metrics", []):
        name = metric.get("metric_name", "")
        val = metric.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(val, dict):
            drifted_count = int(val.get("count", 0))
            drifted_share = float(val.get("share", 0.0))
        elif name.startswith("ValueDrift") and "column=" in name:
            col = name.split("column=")[1].split(",")[0]
            column_scores[col] = round(float(val), 4)

    top_drifted = sorted(column_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "drifted_columns": drifted_count,
        "drifted_share": round(drifted_share, 4),
        "drift_detected": drifted_share >= 0.2 or any(score >= 0.2 for _, score in top_drifted),
        "top_psi_features": dict(top_drifted),
    }


def main():
    parser = argparse.ArgumentParser(description="Run PSI covariate drift check on recent scored events")
    parser.add_argument("--window", type=int, default=1000)
    parser.add_argument("--ref-sample", type=int, default=10000)
    parser.add_argument("--out-html", default="reports/drift_report.html")
    args = parser.parse_args()

    client = redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        decode_responses=True,
    )

    ref_df = pd.read_parquet("data/processed/train.parquet", columns=FEATURE_COLS)
    if len(ref_df) > args.ref_sample:
        ref_df = ref_df.sample(n=args.ref_sample, random_state=42)

    cur_df = load_current_window(client, args.window)

    report = Report([DataDriftPreset(method="psi")], include_tests=True)
    snapshot = report.run(current_data=cur_df, reference_data=ref_df)

    out_path = Path(args.out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_path))

    summary = extract_drift_summary(snapshot.dict())
    client.set("monitoring:latest_drift", json.dumps(summary))

    print(f"Evaluated {len(cur_df):,} live events vs {len(ref_df):,} reference rows")
    print(f"Drifted columns: {summary['drifted_columns']}/{len(FEATURE_COLS)} ({summary['drifted_share']:.1%})")
    print(f"Drift alert: {summary['drift_detected']}")
    print("Top PSI features:", summary["top_psi_features"])
    print(f"Saved HTML report to {out_path}")


if __name__ == "__main__":
    main()
