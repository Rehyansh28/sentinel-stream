import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import redis

from src.features.online_store import RedisFeatureStore

STREAM_KEY = "tx_stream"
GROUP_NAME = "scoring_group"
CONSUMER_NAME = os.getenv("CONSUMER_NAME", "worker-1")


def ensure_group(client: redis.Redis):
    try:
        client.xgroup_create(STREAM_KEY, GROUP_NAME, id="0", mkstream=True)
    except redis.exceptions.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def main():
    with open(Path("models/model_config.json"), "r") as f:
        config = json.load(f)

    sess = ort.InferenceSession(config["model_path"], providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    threshold = float(config["threshold"])

    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    store = RedisFeatureStore(host=redis_host, port=redis_port)
    client = store.client
    ensure_group(client)

    print(f"[{CONSUMER_NAME}] Listening on '{STREAM_KEY}' (threshold={threshold:.6f})...")

    processed = 0
    alerts = 0
    latencies_ms = []

    while True:
        entries = client.xreadgroup(
            groupname=GROUP_NAME,
            consumername=CONSUMER_NAME,
            streams={STREAM_KEY: ">"},
            count=50,
            block=2000,
        )
        if not entries:
            continue

        for _, messages in entries:
            for msg_id, fields in messages:
                t0 = time.perf_counter()
                tx = json.loads(fields["payload"])

                vec, features = store.compute_and_update(tx)
                ort_out = sess.run(None, {input_name: vec})[1]
                prob = float(ort_out[0][1]) if isinstance(ort_out, list) else float(ort_out[0, 1])
                is_alert = prob >= threshold
                latency_ms = (time.perf_counter() - t0) * 1000.0

                # Log scored features for Week 3 Evidently drift monitoring
                client.xadd(
                    "scored_events",
                    {
                        "prob": f"{prob:.6f}",
                        "is_alert": "1" if is_alert else "0",
                        "features_json": json.dumps(features),
                    },
                    maxlen=20000,
                )

                # Gate async TreeSHAP strictly to flagged transactions
                if is_alert:
                    alerts += 1
                    client.xadd(
                        "fraud_alerts",
                        {
                            "cc_num": str(tx["cc_num"]),
                            "unix_time": str(tx["unix_time"]),
                            "amt": str(tx["amt"]),
                            "prob": f"{prob:.6f}",
                            "features_json": json.dumps(features),
                        },
                        maxlen=10000,
                    )

                client.xack(STREAM_KEY, GROUP_NAME, msg_id)
                processed += 1
                latencies_ms.append(latency_ms)

                if processed % 500 == 0:
                    arr = np.array(latencies_ms[-500:])
                    print(
                        f"[{CONSUMER_NAME}] Processed={processed:,} | Alerts={alerts:,} | "
                        f"p50={np.percentile(arr, 50):.2f}ms | "
                        f"p95={np.percentile(arr, 95):.2f}ms | "
                        f"p99={np.percentile(arr, 99):.2f}ms"
                    )


if __name__ == "__main__":
    main()
