"""Train and persist the PaySim1 LinearSVC fraud detection model bundle."""

from pathlib import Path
from datetime import datetime as dt

import joblib
import kagglehub
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

ARTIFACT_PATH = Path(__file__).resolve().parent / "fraud_model.joblib"


def engineer_features(df: pd.DataFrame, encoder: LabelEncoder) -> pd.DataFrame:
    """Apply type encoding and non-linear fraud indicator features."""
    df = df.copy()
    df["type_encoded"] = encoder.transform(df["type"])
    df["is_account_drained"] = (
        (df["amount"] == df["oldbalanceOrg"])
        & (df["newbalanceOrig"] == 0)
        & (df["amount"] > 0)
    ).astype(int)
    df["is_dest_zero_anomaly"] = (
        (df["oldbalanceDest"] == 0)
        & (df["newbalanceDest"] == 0)
        & (df["amount"] > 0)
    ).astype(int)
    df["amount_to_balance_ratio"] = np.clip(
        df["amount"] / (df["oldbalanceOrg"] + 1.0), 0.0, 10.0
    )
    return df


def train_and_save(output_path: Path = ARTIFACT_PATH) -> dict:
    """Download PaySim1, train LinearSVC pipeline, and save bundle to disk."""
    print("Downloading/loading PaySim1 dataset...")
    path = kagglehub.dataset_download("ealaxi/paysim1")
    csv_path = Path(path) / "PS_20174392719_1491204439457_log.csv"

    df = pd.read_csv(csv_path)
    df = df.loc[(df["type"] == "TRANSFER") | (df["type"] == "CASH_OUT")].copy()

    encoder = LabelEncoder()
    encoder.fit(df["type"])
    df = engineer_features(df, encoder)

    X = df.drop(["isFraud", "isFlaggedFraud", "nameOrig", "nameDest", "type"], axis=1)
    y = df["isFraud"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.to_numpy())
    X_test_scaled = scaler.transform(X_test.to_numpy())

    model = LinearSVC(class_weight={0: 1, 1: 10}, random_state=42)
    start_time = dt.now()
    model.fit(X_train_scaled, y_train)
    elapsed = (dt.now() - start_time).total_seconds()

    y_pred = model.predict(X_test_scaled)
    y_scores = model.decision_function(X_test_scaled)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_scores)), 4),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
        "training_seconds": round(elapsed, 2),
        "test_samples": int(len(y_test)),
    }

    bundle = {
        "model": model,
        "scaler": scaler,
        "encoder": encoder,
        "feature_names": feature_names,
        "metrics": metrics,
        "supported_model_types": encoder.classes_.tolist(),
    }

    joblib.dump(bundle, output_path, compress=3)
    print(f"Saved model bundle to {output_path} ({output_path.stat().st_size} bytes)")
    print("Metrics:", metrics)

    # Print sample test rows for documentation/verification
    test_raw = df.loc[X_test.index, ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"]]
    fraud_samples = test_raw[test_raw["isFraud"] == 1].head(3)
    legit_samples = test_raw[test_raw["isFraud"] == 0].head(3)
    print("\nSample FRAUD rows from test set:")
    print(fraud_samples.to_dict(orient="records"))
    print("\nSample LEGITIMATE rows from test set:")
    print(legit_samples.to_dict(orient="records"))

    return bundle


if __name__ == "__main__":
    train_and_save()
