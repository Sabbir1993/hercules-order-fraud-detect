from datetime import datetime
from functools import lru_cache

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..config import settings
from ..features.builder import FEATURE_COLUMNS

PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 30,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "seed": 42,
    "num_threads": 4,
}


def _lift(y_true: np.ndarray, scores: np.ndarray, fraction: float) -> float:
    if len(y_true) == 0:
        return 0.0
    k = max(1, int(len(y_true) * fraction))
    order = np.argsort(-scores)[:k]
    return float(y_true[order].mean() / max(y_true.mean(), 1e-9))


def train_model(features: pd.DataFrame, y: pd.Series, weights: pd.Series,
                ts: pd.Series, params: dict | None = None, progress_callback=None) -> dict:
    def report(phase, pct, detail=""):
        if progress_callback:
            progress_callback(phase, pct, detail)

    if len(np.unique(y)) < 2:
        raise ValueError("Need both delivered (1) and no-sale (2) rows to train")

    report("Preparing data", 0.05, f"{len(y)} labeled rows")
    # y/weights are a subset of orders (pending rows stay unlabeled), so align all inputs
    idx = y.index
    X = features.loc[idx, FEATURE_COLUMNS]
    if not ts.index.equals(idx):
        ts = ts.reindex(idx)
    order = np.argsort(ts.to_numpy())
    cut = int(len(order) * (1 - settings.valid_fraction))
    cut = min(max(cut, 10), len(order) - 2)
    tr, va = order[:cut], order[cut:]
    Xt, Xv = X.iloc[tr], X.iloc[va]
    yt, yv = y.iloc[tr], y.iloc[va]
    wt, wv = weights.iloc[tr], weights.iloc[va]

    dtrain = lgb.Dataset(Xt, label=yt, weight=wt, feature_name=FEATURE_COLUMNS)
    dvalid = lgb.Dataset(Xv, label=yv, weight=wv, reference=dtrain)
    report("Splitting data", 0.12, f"{len(tr)} train / {len(va)} validation")

    class _IterationProgress:
        def __call__(self, env):
            if env.iteration % 25 == 0 or env.iteration == env.begin_iteration:
                done = env.iteration + 1
                total = max(env.end_iteration, 1)
                results = getattr(env, "results", {}) or {}
                score = results.get("valid_0", {}).get("average_precision")
                detail = f"iteration {done}/{total}"
                if score is not None:
                    detail += f" · best {score:.4f}"
                report("Training LightGBM", 0.15 + 0.55 * done / total, detail)

    model = lgb.train(
        {**PARAMS, **(params or {})}, dtrain, num_boost_round=600,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0), _IterationProgress()],
    )
    report("Model trained", 0.72, f"best iteration {model.best_iteration}")

    pv = model.predict(Xv, num_iteration=model.best_iteration)
    pt = model.predict(Xt, num_iteration=model.best_iteration)
    yva = yv.to_numpy()
    single = len(np.unique(yva)) < 2
    metrics = {
        "train_rows": len(tr),
        "valid_rows": len(va),
        "best_iteration": model.best_iteration,
        "valid_no_sale_rate": float(yva.mean()),
        "average_precision": 0.0 if single else float(average_precision_score(yva, pv, sample_weight=wv)),
        "roc_auc": 0.5 if single else float(roc_auc_score(yva, pv, sample_weight=wv)),
        "lift_at_1pct": _lift(yva, pv, 0.01),
        "lift_at_5pct": _lift(yva, pv, 0.05),
    }
    report("Evaluating", 0.80, f"AP {metrics['average_precision']:.3f} · AUC {metrics['roc_auc']:.3f}")
    threshold = float(np.quantile(pt, 1 - settings.flag_rate_target))
    flagged = pv >= threshold
    metrics["valid_flagged_rate"] = float(flagged.mean())
    metrics["valid_precision_at_threshold"] = (
        float(yva[flagged].mean()) if flagged.any() else 0.0
    )

    version = "lgbm-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    artifact = {
        "model": model,
        "version": version,
        "threshold": threshold,
        "metrics": metrics,
        "feature_columns": FEATURE_COLUMNS,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "feature_importance": dict(zip(FEATURE_COLUMNS, model.feature_importance("gain").tolist())),
    }
    report("Saving model", 0.95, version)
    joblib.dump(artifact, settings.model_path)
    load_artifact.cache_clear()
    report("Done", 1.0, version)
    return artifact


@lru_cache(maxsize=1)
def load_artifact():
    return joblib.load(settings.model_path)


def explain(row: pd.DataFrame, artifact: dict) -> list[dict]:
    contrib = artifact["model"].predict(row, pred_contrib=True)[0][:-1]
    pairs = sorted(zip(FEATURE_COLUMNS, contrib), key=lambda x: -abs(x[1]))
    total = sum(abs(v) for _, v in pairs) or 1.0
    return [
        {"feature": name, "contribution": float(value), "weight": float(abs(value) / total)}
        for name, value in pairs[:5] if abs(value) > 1e-6
    ]
