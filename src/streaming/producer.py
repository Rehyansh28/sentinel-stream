import argparse
import asyncio
import json
import os
import time

import pandas as pd
import redis

USE_COLS = [
    "unix_time", "cc_num", "category", "amt",
    "lat", "long", "city_pop", "dob",
    "merch_lat", "merch_long", "is_fraud",
]


async def replay_transactions(
    csv_path: str,
    tps: float,
    limit: int,
    drift_multiplier: float,
    redis_host: str,
    redis_port: int,
):
    client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
    df = pd.read_csv(csv_path, usecols=USE_COLS).sort_values("unix_time").head(limit)

    interval = 1.0 / max(tps, 1.0)
    sent = 0
    t_start = time.perf_counter()

    print(
        f"Replaying {len(df):,} transactions to 'tx_stream' | "
        f"target={tps:.0f} TPS | drift_multiplier={drift_multiplier}x"
    )

    for row in df.to_dict(orient="records"):
        if drift_multiplier != 1.0:
            row["amt"] = round(float(row["amt"]) * drift_multiplier, 2)

        client.xadd("tx_stream", {"payload": json.dumps(row)}, maxlen=50000)
        sent += 1

        if sent % 500 == 0:
            elapsed = time.perf_counter() - t_start
            print(f"Sent {sent:,}/{len(df):,} | actual={sent / elapsed:.1f} TPS")

        # Pace to target TPS
        expected_elapsed = sent * interval
        sleep_time = expected_elapsed - (time.perf_counter() - t_start)
        if sleep_time > 0:
            await asyncio.sleep(sleep_time)

    total_time = time.perf_counter() - t_start
    print(f"Done. Sent {sent:,} events in {total_time:.2f}s ({sent / total_time:.1f} TPS).")


def main():
    parser = argparse.ArgumentParser(description="Replay Sparkov test transactions to Redis Streams")
    parser.add_argument("--csv", default="data/raw/fraudTest.csv")
    parser.add_argument("--tps", type=float, default=100.0)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--drift-multiplier", type=float, default=1.0)
    parser.add_argument("--redis-host", default=os.getenv("REDIS_HOST", "localhost"))
    parser.add_argument("--redis-port", type=int, default=int(os.getenv("REDIS_PORT", "6379")))
    args = parser.parse_args()

    asyncio.run(
        replay_transactions(
            args.csv, args.tps, args.limit, args.drift_multiplier, args.redis_host, args.redis_port
        )
    )


if __name__ == "__main__":
    main()
