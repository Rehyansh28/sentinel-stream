import math
import uuid
from datetime import datetime, timezone
import numpy as np
import redis

from src.features.schema import CATEGORY_TO_ID, FEATURE_COLS


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(max(a, 0.0), 1.0)))


class RedisFeatureStore:
    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        self.client = redis.Redis(host=host, port=port, db=db, decode_responses=True)

    def _keys(self, cc_num: int):
        return f"card:{cc_num}:txs", f"card:{cc_num}:last"

    def compute_and_update(self, tx: dict) -> tuple[np.ndarray, dict]:
        """Reads past state from Redis, builds the 18-feature vector, then writes the current tx."""
        cc_num = int(tx["cc_num"])
        ts = int(tx["unix_time"])
        amt = float(tx["amt"])
        merch_lat = float(tx["merch_lat"])
        merch_lon = float(tx["merch_long"])

        zset_key, last_key = self._keys(cc_num)

        # 1. Read strictly past transactions (7-day window, exclusive of current timestamp)
        pipe = self.client.pipeline()
        pipe.zrangebyscore(zset_key, ts - 7 * 86400, f"({ts}", withscores=True)
        pipe.hgetall(last_key)
        past_txs, last_state = pipe.execute()

        # 2. Compute rolling velocity features
        tx_count_10m = 0.0
        tx_count_24h = 0.0
        amt_sum_24h = 0.0
        amt_sum_7d = 0.0
        tx_count_7d = 0

        for member, score in past_txs:
            past_amt = float(member.split(":")[1])
            age_sec = ts - score
            amt_sum_7d += past_amt
            tx_count_7d += 1
            if age_sec <= 86400:
                tx_count_24h += 1.0
                amt_sum_24h += past_amt
            if age_sec <= 600:
                tx_count_10m += 1.0

        amt_mean_7d = (amt_sum_7d / tx_count_7d) if tx_count_7d > 0 else 0.0
        amt_to_7d_mean_ratio = (amt / (amt_mean_7d + 1e-5)) if amt_mean_7d > 0 else 1.0

        # 3. Compute spatial & impossible-travel features
        dist_from_home_km = haversine_km(
            float(tx["lat"]), float(tx["long"]), merch_lat, merch_lon
        )

        if last_state and int(last_state["ts"]) < ts:
            prev_ts = int(last_state["ts"])
            prev_lat = float(last_state["lat"])
            prev_lon = float(last_state["lon"])
            dist_from_last_merch_km = haversine_km(prev_lat, prev_lon, merch_lat, merch_lon)
            time_since_last_tx_sec = float(ts - prev_ts)
            hours_diff = time_since_last_tx_sec / 3600.0
            implied_speed_kmh = min(dist_from_last_merch_km / hours_diff, 2000.0) if hours_diff > 0 else 0.0
        else:
            dist_from_last_merch_km = 0.0
            time_since_last_tx_sec = -1.0
            implied_speed_kmh = 0.0

        # 4. Static & cyclical time features
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        try:
            dob_dt = datetime.strptime(str(tx["dob"]), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            age_years = (dt - dob_dt).days / 365.25
        except Exception:
            age_years = 40.0

        hour = dt.hour + dt.minute / 60.0
        features = {
            "amt": amt,
            "log_amt": math.log1p(max(amt, 0.0)),
            "category_id": float(CATEGORY_TO_ID.get(tx["category"], -1)),
            "city_pop": float(tx["city_pop"]),
            "age_years": age_years,
            "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
            "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
            "is_night": 1.0 if (dt.hour >= 22 or dt.hour <= 5) else 0.0,
            "day_of_week": float(dt.weekday()),
            "dist_from_home_km": dist_from_home_km,
            "dist_from_last_merch_km": dist_from_last_merch_km,
            "time_since_last_tx_sec": time_since_last_tx_sec,
            "implied_speed_kmh": implied_speed_kmh,
            "tx_count_10m": tx_count_10m,
            "tx_count_24h": tx_count_24h,
            "amt_sum_24h": amt_sum_24h,
            "amt_mean_7d": amt_mean_7d,
            "amt_to_7d_mean_ratio": amt_to_7d_mean_ratio,
        }

        # 5. Update Redis state & prune records older than 7 days
        member_id = f"{ts}:{amt:.2f}:{uuid.uuid4().hex[:8]}"
        write_pipe = self.client.pipeline()
        write_pipe.zadd(zset_key, {member_id: ts})
        write_pipe.zremrangebyscore(zset_key, "-inf", ts - 7 * 86400 - 1)
        write_pipe.hset(last_key, mapping={"ts": ts, "lat": merch_lat, "lon": merch_lon})
        write_pipe.execute()

        vec = np.array([[features[col] for col in FEATURE_COLS]], dtype=np.float32)
        return vec, features
