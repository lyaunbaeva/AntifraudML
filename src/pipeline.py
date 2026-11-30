"""Пайплайн обнаружения мошеннических транзакций.

Путь: data/raw/creditcard.csv -> масштабирование -> train/test split ->
SMOTE (только на обучающей выборке) -> RandomForest -> метрики в reports/.

Запуск из корня репозитория:
    python -m src.pipeline
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # без окна, чтобы работало в терминале
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"
REPORTS = ROOT / "reports"
RANDOM_STATE = 42


def load_data(path=DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла {path}. Скачайте creditcard.csv с Kaggle "
            "(см. data/README.md) и положите его в data/raw/."
        )
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path.relative_to(ROOT)}")
    return df


def split_data(df):
    X = df.drop(columns="Class")
    y = df["Class"]
    return train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )


def scale_features(X_train, X_test):
    """Масштабирует Time и Amount. Скейлер обучается только на train."""
    X_train, X_test = X_train.copy(), X_test.copy()
    for col in ["Amount", "Time"]:
        scaler = RobustScaler().fit(X_train[[col]])
        X_train[f"scaled_{col.lower()}"] = scaler.transform(X_train[[col]])
        X_test[f"scaled_{col.lower()}"] = scaler.transform(X_test[[col]])
    drop = ["Amount", "Time"]
    X_train, X_test = X_train.drop(columns=drop), X_test.drop(columns=drop)
    first = ["scaled_amount", "scaled_time"]
    cols = first + [c for c in X_train.columns if c not in first]
    return X_train[cols], X_test[cols]


def train_model(X_train, y_train):
    X_bal, y_bal = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)
    model = RandomForestClassifier(
        n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE
    )
    model.fit(X_bal, y_bal)
    return model


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    metrics = pd.DataFrame(
        {
            "metric": ["precision", "recall", "f1", "pr_auc", "roc_auc"],
            "value": [
                precision,
                recall,
                f1,
                average_precision_score(y_test, y_proba),
                roc_auc_score(y_test, y_proba),
            ],
        }
    )
    cm = pd.DataFrame(
        confusion_matrix(y_test, y_pred),
        index=["true_0", "true_1"],
        columns=["pred_0", "pred_1"],
    )
    return metrics, cm, y_proba


def save_pr_curve(y_test, y_proba, path):
    p, r, _ = precision_recall_curve(y_test, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(r, p)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curve (fraud class)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    REPORTS.mkdir(exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    X_train, X_test = scale_features(X_train, X_test)
    model = train_model(X_train, y_train)
    metrics, cm, y_proba = evaluate(model, X_test, y_test)

    metrics.to_csv(REPORTS / "metrics.csv", index=False)
    cm.to_csv(REPORTS / "confusion_matrix.csv")
    pd.Series(model.feature_importances_, index=X_train.columns).sort_values(
        ascending=False
    ).to_csv(REPORTS / "feature_importances.csv", header=["importance"])
    df.corr()["Class"].sort_values(ascending=False).to_csv(
        REPORTS / "correlation_with_class.csv", header=["corr"]
    )
    save_pr_curve(y_test, y_proba, REPORTS / "pr_curve.png")

    print(metrics.to_string(index=False))
    print("Saved reports to reports/")


if __name__ == "__main__":
    main()
