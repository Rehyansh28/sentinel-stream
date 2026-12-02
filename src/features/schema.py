CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net",
    "grocery_pos", "health_fitness", "home", "kids_pets",
    "misc_net", "misc_pos", "personal_care", "shopping_net",
    "shopping_pos", "travel",
]

CATEGORY_TO_ID = {cat: idx for idx, cat in enumerate(CATEGORIES)}

FEATURE_COLS = [
    "amt",
    "log_amt",
    "category_id",
    "city_pop",
    "age_years",
    "hour_sin",
    "hour_cos",
    "is_night",
    "day_of_week",
    "dist_from_home_km",
    "dist_from_last_merch_km",
    "time_since_last_tx_sec",
    "implied_speed_kmh",
    "tx_count_10m",
    "tx_count_24h",
    "amt_sum_24h",
    "amt_mean_7d",
    "amt_to_7d_mean_ratio",
]

TARGET_COL = "is_fraud"
