from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict

from .service import check_order, record_order, warmup
from ..storage import db

app = FastAPI(title="Hercules Fraud Engine", version="1.0.0")


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    order: dict[str, Any]
    context: dict[str, Any]


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    order: dict[str, Any]
    context: dict[str, Any]
    status: int = 0
    order_id: str | None = None


class FeedbackRequest(BaseModel):
    alert_id: int
    label: int


@app.on_event("startup")
def startup():
    db.init_db()
    warmup()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/check")
def check(req: CheckRequest):
    return check_order(req.order, req.context)


@app.post("/v1/ingest")
def ingest(req: IngestRequest):
    return record_order(req.order, req.context, req.status, req.order_id)


@app.post("/v1/feedback")
def feedback(req: FeedbackRequest):
    return {"ok": db.set_label(req.alert_id, req.label)}


@app.get("/v1/alerts")
def alerts(limit: int = 200):
    rows = db.list_alerts(limit)
    return [{
        "id": r.id, "order_id": r.order_id, "sr_id": r.sr_id, "risk_score": r.risk_score,
        "decision": r.decision, "reasons": r.reasons, "label": r.label,
        "lat": r.lat, "lon": r.lon, "ip": r.ip, "created_at": str(r.created_at),
    } for r in rows]


@app.get("/v1/stats")
def stats():
    return db.alert_stats()


class MysqlSourceRequest(BaseModel):
    name: str = "MySQL source"
    host: str
    port: int = 3307
    user: str
    password: str = ""
    database: str
    query: str = ""
    chunk_size: int = 10000


def _dataset_json(row):
    if row is None:
        return None
    return {
        "id": row.id, "name": row.name, "source": row.source, "path": row.path,
        "query": row.query, "rows": row.rows, "columns": row.columns,
        "status": row.status, "status_detail": row.status_detail,
        "min_date": row.min_date, "max_date": row.max_date,
        "status_counts": row.status_counts, "is_active": row.is_active,
        "created_at": str(row.created_at),
    }


def _run_json(row):
    if row is None:
        return None
    return {
        "id": row.id, "version": row.version, "dataset_id": row.dataset_id,
        "dataset_name": row.dataset_name, "rows_used": row.rows_used,
        "label_counts": row.label_counts, "metrics": row.metrics,
        "threshold": row.threshold, "status": row.status,
        "artifact_path": row.artifact_path, "created_at": str(row.created_at),
    }


@app.get("/v1/dataset/status")
def dataset_status():
    return {"dataset": _dataset_json(db.latest_dataset()), "training": _run_json(db.latest_training_run())}


@app.get("/v1/mysql/source")
def mysql_source():
    row = db.get_mysql_source()
    if row is None:
        return None
    from ..ingest.mysql import mask_secret
    return {
        "name": row.name, "host": row.host, "port": row.port, "user": row.user,
        "password_mask": mask_secret(row.password_enc), "database": row.database,
        "query": row.query, "chunk_size": row.chunk_size,
        "last_rows": row.last_rows, "last_status": row.last_status,
        "updated_at": str(row.updated_at),
    }


@app.post("/v1/mysql/source")
def save_mysql_source(req: MysqlSourceRequest):
    from ..ingest.mysql import encode_secret
    cfg = req.model_dump()
    password = cfg.pop("password", "")
    if password:
        cfg["password_enc"] = encode_secret(password)
    db.upsert_mysql_source(cfg)
    return {"ok": True}


@app.post("/v1/mysql/fetch")
def mysql_fetch():
    from ..ingest.mysql import fetch_saved
    try:
        dataset_id, meta, result = fetch_saved()
        return {"ok": True, "dataset_id": dataset_id, "dataset": meta, "result": result}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.post("/v1/mysql/test")
def mysql_test(req: MysqlSourceRequest | None = None):
    from ..ingest.mysql import build_url, encode_secret, test_connection
    row = db.get_mysql_source()
    cfg = req.model_dump() if req else {
        "host": row.host, "port": row.port, "user": row.user,
        "password_enc": row.password_enc, "database": row.database,
    }
    if req and req.password:
        cfg["password_enc"] = encode_secret(req.password)
    elif req and row:
        cfg["password_enc"] = row.password_enc
    try:
        test_connection(cfg)
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
