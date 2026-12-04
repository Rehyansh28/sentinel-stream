from pathlib import Path

import numpy as np
import pandas as pd

from src.features.build_features import USE_COLS, engineer_features
from src.features.online_store import RedisFeatureStore
from src.features.schema import FEATURE_COLS


def _load_sample_card_df() -> pd.DataFrame:
    raw_path = Path("data/raw/fraudTrain.csv")
    if raw_path.exists():
        raw = pd.read_csv(raw_path, usecols=USE_COLS, nrows=5000)
        card_counts = raw["cc_num"].value_counts()
        target_card = card_counts[card_counts >= 10].index[0]
        return (
            raw[raw["cc_num"] == target_card]
            .sort_values("unix_time")
            .reset_index(drop=True)
        )

    base_ts = 1592740000
    rows = []
    for i in range(15):
        rows.append(
            {
                "unix_time": base_ts + i * 300,
                "cc_num": 4000000000000001,
                "category": "shopping_net" if i % 2 == 0 else "grocery_pos",
                "amt": float(25.0 + i * 40.5),
                "lat": 33.9659,
                "long": -80.9355,
                "city_pop": 333497,
                "dob": "1985-06-15",
                "merch_lat": 33.9659 + i * 0.02,
                "merch_long": -80.9355 - i * 0.02,
                "is_fraud": 0,
            }
        )
    return pd.DataFrame(rows)


def test_offline_online_feature_parity():
    card_raw = _load_sample_card_df()
    offline_df = engineer_features(card_raw.copy())

    store = RedisFeatureStore(host="localhost", port=6379, db=15)
    store.client.flushdb()

    try:
        for i, row in card_raw.iterrows():
            vec, _ = store.compute_and_update(row.to_dict())
            expected = offline_df.loc[i, FEATURE_COLS].to_numpy(dtype=np.float32)
            np.testing.assert_allclose(
                vec[0],
                expected,
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"Feature mismatch on tx index {i}",
            )
    finally:
        store.client.flushdb()
