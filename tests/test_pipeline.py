import numpy as np
import pandas as pd

from src.pipeline import evaluate, scale_features, split_data, train_model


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
    model = train_model(X_train, y_train)
    metrics, cm, _ = evaluate(model, X_test, y_test)
    assert set(metrics["metric"]) == {"precision", "recall", "f1", "pr_auc", "roc_auc"}
    assert cm.values.sum() == len(y_test)
