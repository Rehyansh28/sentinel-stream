import pandas as pd

USE_COLS = [
    "trans_date_trans_time", "unix_time", "cc_num", "category",
    "amt", "lat", "long", "city_pop", "dob",
    "merch_lat", "merch_long", "is_fraud",
]

train = pd.read_csv("data/raw/fraudTrain.csv", usecols=USE_COLS)
test = pd.read_csv("data/raw/fraudTest.csv", usecols=USE_COLS)

for name, df in [("Train", train), ("Test", test)]:
    print(f"=== {name} ===")
    print(f"Rows: {len(df):,} | Fraud rate: {df['is_fraud'].mean():.4%}")
    print(f"Time range: {df['trans_date_trans_time'].min()} -> {df['trans_date_trans_time'].max()}")
    print(f"Unique cards: {df['cc_num'].nunique():,}\n")

overlap = set(train["cc_num"]).intersection(set(test["cc_num"]))
print(f"Strict temporal separation: {train['unix_time'].max() < test['unix_time'].min()}")
print(f"Card overlap between train and test: {len(overlap):,}")
