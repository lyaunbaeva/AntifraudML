import numpy as np
import pandas as pd

from src.pipeline import (
    balance_train,
    fraud_metrics,
    scale_features,
    split_data,
    threshold_sweep,
)
from sklearn.ensemble import ExtraTreesClassifier


def make_df(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.arange(n)
    df["Amount"] = rng.exponential(50, n)
    df["Class"] = (rng.random(n) < 0.05).astype(int)
    df.loc[df["Class"] == 1, "V14"] -= 3
    return df


def test_pipeline_produces_metrics():
    X_train, X_test, y_train, y_test = split_data(make_df())
    X_train, X_test = scale_features(X_train, X_test)
    assert list(X_train.columns[:2]) == ["scaled_amount", "scaled_time"]
    X_bal, y_bal = balance_train(X_train, y_train)
    assert y_bal.value_counts().nunique() == 1  # классы выровнены
    model = ExtraTreesClassifier(n_estimators=50, random_state=42).fit(X_bal, y_bal)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = fraud_metrics(y_test, (proba >= 0.5).astype(int), proba)
    assert set(metrics) == {"precision", "recall", "f1", "pr_auc", "roc_auc"}
    sweep = threshold_sweep(y_test, proba)
    assert len(sweep) == 50
