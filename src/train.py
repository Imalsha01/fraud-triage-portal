from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from features import build_features

DATA_PATH = Path("data/paysim_raw.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "fraud_model.joblib"


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    X = build_features(df)
    y = df["isFraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training HistGradientBoostingClassifier...")
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n--- Evaluation Metrics (Test Set) ---")
    print(f"Accuracy         : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision (Fraud): {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall (Fraud)   : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-Score (Fraud) : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"PR-AUC (AP)      : {average_precision_score(y_test, y_proba):.4f}\n")

    print("--- Detailed Classification Report ---")
    print(classification_report(y_test, y_pred, digits=4))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    main()