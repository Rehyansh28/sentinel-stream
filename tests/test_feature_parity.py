import numpy as np
import pandas as pd
import pytest

from src.features.build_features import USE_COLS, engineer_features
from src.features.online_store import RedisFeatureStore
from src.features.schema import FEATURE_COLS


def test_offline_online_feature_parity():
    # Load first 5,000 rows and pick a card with at least 10 transactions
    raw = pd.read_csv("data/raw/fraudTrain.csv", usecols=USE_COLS, nrows=5000)
    card_counts = raw["cc_num"].value_counts()
    target_card = card_counts[card_counts >= 10].index[0]

    card_raw = (
        raw[raw["cc_num"] == target_card]
        .sort_values("unix_time")
        .reset_index(drop=True)
    )
    offline_df = engineer_features(card_raw.copy())

    # Use isolated Redis DB 15 so we don't touch live serving state in DB 0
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
