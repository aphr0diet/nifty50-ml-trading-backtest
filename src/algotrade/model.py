"""Walk-forward classification of the next-period direction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
    "random_forest": lambda: RandomForestClassifier(n_estimators=400, max_depth=5, min_samples_leaf=50,
                                                    n_jobs=-1, random_state=0),
    "gradient_boosting": lambda: GradientBoostingClassifier(n_estimators=300, max_depth=2, learning_rate=0.03,
                                                            subsample=0.8, random_state=0),
}


def walk_forward(data: pd.DataFrame, model_name: str, first_test_year: int, horizon=1):
    """Expanding window, refit once a year. A gap of `horizon` days between train and
    test removes label overlap (the last training label would otherwise peek into test)."""
    X = data.drop(columns=["target", "fwd_ret"])
    y = data["target"]
    preds = []
    for yr in sorted(set(data.index.year)):
        if yr < first_test_year:
            continue
        test = data.index.year == yr
        train_end = np.flatnonzero(test)[0] - horizon
        if train_end < 500:
            continue
        m = MODELS[model_name]()
        m.fit(X.iloc[:train_end], y.iloc[:train_end])
        p = m.predict_proba(X[test])[:, 1]
        preds.append(pd.DataFrame({"prob_up": p, "target": y[test], "fwd_ret": data.loc[test, "fwd_ret"]},
                                  index=data.index[test]))
    out = pd.concat(preds)
    out["pred"] = (out["prob_up"] > 0.5).astype(int)
    return out


def pesaran_timmermann(y_true, y_pred):
    """PT (1992) test of directional predictability; returns (statistic, one-sided p-value)."""
    y, x = np.asarray(y_true), np.asarray(y_pred)
    n = len(y)
    p_hat = (y == x).mean()
    py, px = y.mean(), x.mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    stat = (p_hat - p_star) / np.sqrt(v_hat - v_star)
    return stat, 1 - norm.cdf(stat)


def evaluate(pred: pd.DataFrame):
    y, yhat, p = pred["target"], pred["pred"], pred["prob_up"]
    majority = max(y.mean(), 1 - y.mean())
    pt, pt_p = pesaran_timmermann(y, yhat)
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, yhat),
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "precision_up": precision_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "baseline_always_up": float(y.mean()),
        "baseline_majority": float(majority),
        "binom_p_vs_majority": binomtest(int((y == yhat).sum()), len(y), majority, alternative="greater").pvalue,
        "pesaran_timmermann": float(pt),
        "pt_p_value": float(pt_p),
        "high_conf_accuracy": accuracy_score(y[(p - 0.5).abs() > 0.05], yhat[(p - 0.5).abs() > 0.05])
        if ((p - 0.5).abs() > 0.05).sum() > 50 else np.nan,
        "high_conf_coverage": float(((p - 0.5).abs() > 0.05).mean()),
    }
