from celery import Celery

from ..config import settings

app = Celery("hercules", broker=settings.redis_url, backend=settings.redis_url)
app.conf.task_default_queue = "hercules"


@app.task(bind=True)
def retrain(self, csv_path: str | None = None, include_rules: bool = True):
    from ..features.builder import build_offline_features
    from ..ingest.loader import load_orders
    from ..labels.labeling import build_labels
    from ..models.train import train_model

    orders = load_orders(csv_path or settings.csv_path)
    features = build_offline_features(orders)
    y, weights, _ = build_labels(features, orders, include_rules)
    artifact = train_model(features, y, weights, orders["ts"])
    return {"version": artifact["version"], "metrics": artifact["metrics"]}


@app.task(bind=True)
def rebuild_feature_store(self, csv_path: str | None = None):
    import time

    from ..api.service import get_redis
    from ..features.builder import update_feature_store
    from ..ingest.loader import load_orders

    orders = load_orders(csv_path or settings.csv_path)
    r = get_redis()
    for row in orders.itertuples(index=False):
        update_feature_store({
            "order_id": row.order_id, "sr_id": row.sr_id, "cust_id": row.cust_id,
            "order_value": row.order_value, "lat": row.lat, "lon": row.lon,
            "status": row.status, "ts": row.ts.timestamp() if hasattr(row.ts, "timestamp") else time.time(),
        }, r)
    return {"rows": len(orders)}
