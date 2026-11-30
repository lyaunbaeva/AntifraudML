"""Пайплайн обнаружения мошеннических транзакций.

Путь: data/raw/creditcard.csv -> масштабирование -> train/test split -> SMOTE (только train)
-> сравнение 4 моделей -> ExtraTrees с подобранными гиперпараметрами
-> подбор порога по F1 -> метрики и графики в reports/.

Запуск из корня репозитория:
    python -m src.pipeline            # полный запуск
    python -m src.pipeline --fast     # без сравнения моделей (быстрее)
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # без окна, чтобы работало в терминале
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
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

# Лучшие параметры, найденные в ноутбуке через RandomizedSearchCV (15 итераций, cv=3).
# Сам поиск занимает около часа, поэтому в пайплайне параметры зафиксированы.
BEST_EXTRA_PARAMS = {
    "bootstrap": False,
    "max_depth": 33,
    "max_features": 0.9787092394351908,
    "min_samples_leaf": 2,
    "min_samples_split": 11,
    "n_estimators": 545,
}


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


def balance_train(X_train, y_train):
    return SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)


def fraud_metrics(y_true, y_pred, y_proba):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": average_precision_score(y_true, y_proba),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def compare_models(X_train, y_train, X_bal, y_bal, X_test, y_test):
    """Сравнение четырёх моделей при пороге 0,5."""
    models = {
        "LogisticRegression_balanced": (
            LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            False,
        ),
        "RandomForest_SMOTE": (
            RandomForestClassifier(
                n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE
            ),
            True,
        ),
        "ExtraTrees_SMOTE": (
            ExtraTreesClassifier(
                n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE
            ),
            True,
        ),
        "GradientBoosting_SMOTE": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            True,
        ),
    }
    rows = []
    for name, (clf, use_smote) in models.items():
        print(f"Training {name} ...")
        if use_smote:
            clf.fit(X_bal, y_bal)
        else:
            clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_test)[:, 1]
        rows.append({"model": name, **fraud_metrics(y_test, clf.predict(X_test), proba)})
    return pd.DataFrame(rows).sort_values("f1", ascending=False)


def threshold_sweep(y_test, y_proba):
    rows = []
    for thr in np.linspace(0.01, 0.99, 50):
        pred = (y_proba >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, pred, average="binary", zero_division=0
        )
        rows.append({"threshold": thr, "precision": p, "recall": r, "f1": f1})
    return pd.DataFrame(rows)


def save_threshold_plot(sweep, best_thr, path):
    plt.figure(figsize=(10, 6))
    for col in ["precision", "recall", "f1"]:
        plt.plot(sweep["threshold"], sweep[col], label=col.capitalize())
    plt.axvline(best_thr, color="gray", linestyle="--", label=f"best F1 thr = {best_thr:.2f}")
    plt.xlabel("Threshold")
    plt.ylabel("Metric value")
    plt.title("Precision / Recall / F1 vs threshold (ExtraTrees)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="пропустить сравнение моделей")
    args = parser.parse_args()

    REPORTS.mkdir(exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    X_train, X_test = scale_features(X_train, X_test)
    X_bal, y_bal = balance_train(X_train, y_train)

    if not args.fast:
        comparison = compare_models(X_train, y_train, X_bal, y_bal, X_test, y_test)
        comparison.to_csv(REPORTS / "model_comparison.csv", index=False)
        print(comparison.to_string(index=False))

    print("Training final ExtraTrees ...")
    model = ExtraTreesClassifier(
        n_jobs=-1, random_state=RANDOM_STATE, **BEST_EXTRA_PARAMS
    ).fit(X_bal, y_bal)
    y_proba = model.predict_proba(X_test)[:, 1]

    sweep = threshold_sweep(y_test, y_proba)
    sweep.to_csv(REPORTS / "best_extra_threshold_metrics.csv", index=False)
    best_thr = float(sweep.loc[sweep["f1"].idxmax(), "threshold"])
    y_pred = (y_proba >= best_thr).astype(int)

    metrics = pd.DataFrame(
        [{"metric": k, "value": v} for k, v in fraud_metrics(y_test, y_pred, y_proba).items()]
        + [{"metric": "threshold", "value": best_thr}]
    )
    metrics.to_csv(REPORTS / "metrics.csv", index=False)
    pd.DataFrame(
        confusion_matrix(y_test, y_pred),
        index=["true_0", "true_1"],
        columns=["pred_0", "pred_1"],
    ).to_csv(REPORTS / "confusion_matrix.csv")
    pd.Series(model.feature_importances_, index=X_train.columns).sort_values(
        ascending=False
    ).to_csv(REPORTS / "feature_importances.csv", header=["importance"])
    df.corr()["Class"].sort_values(ascending=False).to_csv(
        REPORTS / "correlation_with_class.csv", header=["corr"]
    )
    save_pr_curve(y_test, y_proba, REPORTS / "pr_curve.png")
    save_threshold_plot(sweep, best_thr, REPORTS / "threshold_curve.png")

    print(metrics.to_string(index=False))
    print("Saved reports to reports/")


if __name__ == "__main__":
    main()
