import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.features.schema import FEATURE_COLS, TARGET_COL


def calibrate_threshold_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= max_fpr)[0]
    best_idx = valid[-1] if len(valid) > 0 else 0
    return float(thresholds[best_idx])


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    pr_auc = float(average_precision_score(y_true, y_prob))
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    actual_fpr = fp / max(fp + tn, 1)

    return {
        "pr_auc": round(pr_auc, 4),
        "recall_at_1pct_fpr": round(recall, 4),
        "precision_at_1pct_fpr": round(precision, 4),
        "actual_test_fpr": round(actual_fpr, 5),
        "threshold": round(threshold, 6),
    }


def main():
    data_dir = Path("data/processed")
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading processed Parquet splits...")
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    X_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_train = train_df[TARGET_COL].to_numpy(dtype=np.int32)
    X_val = val_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_val = val_df[TARGET_COL].to_numpy(dtype=np.int32)
    X_test = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.int32)

    results = {}

    # 1. Baseline: Logistic Regression
    print("\n[1/3] Training Logistic Regression baseline...")
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=300, n_jobs=-1)),
    ])
    lr.fit(X_train, y_train)
    lr_val_prob = lr.predict_proba(X_val)[:, 1]
    lr_test_prob = lr.predict_proba(X_test)[:, 1]
    lr_thresh = calibrate_threshold_at_fpr(y_val, lr_val_prob, max_fpr=0.01)
    results["logistic_regression"] = evaluate_predictions(y_test, lr_test_prob, lr_thresh)

    # 2. Primary Model: LightGBM
    print("[2/3] Training LightGBM...")
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    lgbm = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=200000,
        colsample_bytree=0.8,
        subsample=0.8,
        scale_pos_weight=pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    lgbm_val_prob = lgbm.predict_proba(X_val)[:, 1]
    lgbm_test_prob = lgbm.predict_proba(X_test)[:, 1]
    lgbm_thresh = calibrate_threshold_at_fpr(y_val, lgbm_val_prob, max_fpr=0.01)
    results["lightgbm"] = evaluate_predictions(y_test, lgbm_test_prob, lgbm_thresh)

    # 3. Ensemble Ablation: LightGBM + Isolation Forest anomaly score
    print("[3/3] Training Isolation Forest + LightGBM ablation...")
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_train), size=min(100_000, len(X_train)), replace=False)
    iso = IsolationForest(n_estimators=100, max_samples=256, random_state=42, n_jobs=-1)
    iso.fit(X_train[sample_idx])

    X_train_iso = np.column_stack([X_train, -iso.decision_function(X_train).astype(np.float32)])
    X_val_iso = np.column_stack([X_val, -iso.decision_function(X_val).astype(np.float32)])
    X_test_iso = np.column_stack([X_test, -iso.decision_function(X_test).astype(np.float32)])

    lgbm_iso = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=200000,
        colsample_bytree=0.8,
        subsample=0.8,
        scale_pos_weight=pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_iso.fit(
        X_train_iso, y_train,
        eval_set=[(X_val_iso, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    iso_val_prob = lgbm_iso.predict_proba(X_val_iso)[:, 1]
    iso_test_prob = lgbm_iso.predict_proba(X_test_iso)[:, 1]
    iso_thresh = calibrate_threshold_at_fpr(y_val, iso_val_prob, max_fpr=0.01)
    results["lightgbm_plus_isoforest"] = evaluate_predictions(y_test, iso_test_prob, iso_thresh)

    # Print ablation table
    print("\n=== Test Set Ablation Results (Threshold calibrated at 1% Val FPR) ===")
    for name, m in results.items():
        print(
            f"{name:25s} | PR-AUC: {m['pr_auc']:.4f} | "
            f"Recall@1%FPR: {m['recall_at_1pct_fpr']:.4f} | "
            f"Precision: {m['precision_at_1pct_fpr']:.4f} | "
            f"Actual FPR: {m['actual_test_fpr']:.5f}"
        )

    # Save native LightGBM model (for async TreeSHAP) and export to ONNX (for low-latency serving)
    lgbm.booster_.save_model(str(models_dir / "fraud_lgbm.txt"))

    onnx_path = models_dir / "fraud_lgbm.onnx"
    initial_type = [("float_input", FloatTensorType([None, len(FEATURE_COLS)]))]
    onnx_model = convert_lightgbm(lgbm, initial_types=initial_type, target_opset=15)
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    # Verify ONNX numerical parity against Python LightGBM on 1,000 test rows
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    sample_X = X_test[:1000]
    ort_out = sess.run(None, {input_name: sample_X})[1]
    if isinstance(ort_out, list):
        onnx_probs = np.array([row[1] for row in ort_out], dtype=np.float32)
    else:
        onnx_probs = ort_out[:, 1].astype(np.float32)

    py_probs = lgbm_test_prob[:1000].astype(np.float32)
    max_diff = float(np.max(np.abs(py_probs - onnx_probs)))
    print(f"\nONNX Export Parity Check (1,000 rows) | Max abs diff: {max_diff:.2e}")
    assert max_diff < 1e-4, f"ONNX parity failed! max_diff={max_diff}"

    # Persist metrics and serving config
    with open(models_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    config = {
        "model_path": "models/fraud_lgbm.onnx",
        "booster_path": "models/fraud_lgbm.txt",
        "feature_cols": FEATURE_COLS,
        "threshold": lgbm_thresh,
        "target_val_fpr": 0.01,
    }
    with open(models_dir / "model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("Saved models/fraud_lgbm.onnx, models/fraud_lgbm.txt, models/model_config.json, and models/metrics.json.")


if __name__ == "__main__":
    main()
