import json
import joblib
import sklearn
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "ai4i2020.csv"
MODEL_PATH = ROOT / "model.joblib"
METRICS_PATH = ROOT / "metrics.json"

PARAMS = {
    "n_estimators": 50,
    "max_depth": 10,
    "random_state": 42
}

FEATURE_MAP = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min"
}

FEATURES = list(FEATURE_MAP.values())
TARGET = "Machine failure"


def load_data():
    df = pd.read_csv(DATA_PATH)

    df = df.rename(columns=FEATURE_MAP)

    X = df[FEATURES]
    y = df[TARGET]

    return X, y


def split_data(X, y):
    return train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )


def train_model(X_train, y_train):
    model = RandomForestClassifier(**PARAMS)

    model.fit(X_train, y_train)

    return model


def evaluate_model(y_test, y_pred):
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred))
    }

    return metrics


def main():
    # 2.a (load data)
    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    # 2.a (train model)
    model = train_model(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)

    # 2.a
    # Save model
    joblib.dump(model, MODEL_PATH)

    # Save metrics
    with open(METRICS_PATH, "w") as file:
        json.dump(metrics, file, indent=4)

    print("Scikit-learn version:", sklearn.__version__)
    print("Model configuration:", PARAMS)
    print("Accuracy:", metrics["accuracy"])
    print("F1 Score:", metrics["f1_score"])
    print("Model dan metrics tersimpan.")


if __name__ == "__main__":
    main()
