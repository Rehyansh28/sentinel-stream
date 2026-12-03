import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import redis
import shap

from src.features.schema import FEATURE_COLS

STREAM_KEY = "fraud_alerts"
OUT_STREAM = "explained_alerts"
GROUP_NAME = "shap_group"
CONSUMER_NAME = os.getenv("SHAP_CONSUMER", "shap-worker-1")


def ensure_group(client: redis.Redis):
    try:
        client.xgroup_create(STREAM_KEY, GROUP_NAME, id="0", mkstream=True)
    except redis.exceptions.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def top_shap_reasons(explainer: shap.TreeExplainer, features: dict, k: int = 3) -> list[dict]:
    vec = np.array([[features[col] for col in FEATURE_COLS]], dtype=np.float32)
    vals = explainer.shap_values(vec)
    # LightGBM binary classifiers return either [neg, pos] or a single 2D array depending on shap version
    if isinstance(vals, list):
        row_shap = np.asarray(vals[1])[0]
    else:
        row_shap = np.asarray(vals)[0]

    top_idx = np.argsort(np.abs(row_shap))[::-1][:k]
    return [
        {
            "feature": FEATURE_COLS[i],
            "value": round(float(features[FEATURE_COLS[i]]), 4),
            "shap": round(float(row_shap[i]), 4),
        }
        for i in top_idx
    ]


def main():
    with open(Path("models/model_config.json"), "r") as f:
        config = json.load(f)

    booster = lgb.Booster(model_file=config["booster_path"])
    explainer = shap.TreeExplainer(booster)

    client = redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        decode_responses=True,
    )
    ensure_group(client)
    print(f"[{CONSUMER_NAME}] Listening on '{STREAM_KEY}'...")

    while True:
        entries = client.xreadgroup(
            groupname=GROUP_NAME,
            consumername=CONSUMER_NAME,
            streams={STREAM_KEY: ">"},
            count=20,
            block=2000,
        )
        if not entries:
            continue

        for _, messages in entries:
            for msg_id, fields in messages:
                features = json.loads(fields["features_json"])
                reasons = top_shap_reasons(explainer, features, k=3)

                client.xadd(
                    OUT_STREAM,
                    {
                        "cc_num": fields["cc_num"],
                        "unix_time": fields["unix_time"],
                        "amt": fields["amt"],
                        "prob": fields["prob"],
                        "reasons_json": json.dumps(reasons),
                    },
                    maxlen=5000,
                )
                client.xack(STREAM_KEY, GROUP_NAME, msg_id)

                summary = ", ".join(f"{r['feature']}={r['value']} ({r['shap']:+.2f})" for r in reasons)
                print(f"Alert cc={fields['cc_num'][-4:]} amt= p={fields['prob']} | {summary}")


if __name__ == "__main__":
    main()
