import base64
import socket
import time
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
import pymysql
from sqlalchemy import create_engine, text

from ..config import ROOT, settings
from ..storage import db

REQUIRED_COLUMNS = {
    "order_id", "customer_id", "order_placed_by", "order_date", "order_value",
    "order_status", "product_id", "order_unit", "order_lat", "order_lon",
}


def encode_secret(value: str) -> str:
    return base64.b64encode((value or "").encode("utf-8")).decode("ascii")


def decode_secret(value: str) -> str:
    try:
        return base64.b64decode(value or "").decode("utf-8")
    except Exception:
        return ""


def mask_secret(value: str) -> str:
    plain = decode_secret(value)
    return "*" * min(len(plain), 12) if plain else ""


def build_url(cfg: dict) -> str:
    user = quote_plus(str(cfg.get("user") or ""))
    password = quote_plus(decode_secret(cfg.get("password_enc") or ""))
    host = cfg.get("host") or "127.0.0.1"
    port = int(cfg.get("port") or 3307)
    database = quote_plus(str(cfg.get("database") or ""))
    return f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}?charset=utf8mb4"


def create_engine_no_timeout(cfg: dict):
    """Blocking socket with no timeout; PyMySQL still needs a positive value to pass its validation."""
    host = cfg.get("host") or "127.0.0.1"
    port = int(cfg.get("port") or 3307)
    user = str(cfg.get("user") or "")
    password = decode_secret(cfg.get("password_enc") or "")
    database = str(cfg.get("database") or "")

    def creator():
        conn = pymysql.connect(
            host=host, port=port, user=user, password=password,
            database=database, charset="utf8mb4",
            defer_connect=True, connect_timeout=1,
        )
        sock = socket.create_connection((host, port), None)  # blocking, no timeout
        conn.connect(sock)
        return conn

    return create_engine("mysql+pymysql://", creator=creator, pool_pre_ping=True)


def validate_query(query: str) -> str:
    q = (query or "").strip().rstrip(";").strip()
    if not q:
        raise ValueError("Query is empty")
    if not q.lower().startswith(("select", "with")):
        raise ValueError("Only SELECT / WITH queries are allowed")
    if ";" in q:
        raise ValueError("Only one statement is allowed")
    return q


def test_connection(cfg: dict) -> None:
    engine = create_engine_no_timeout(cfg)
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
    finally:
        engine.dispose()


def fetch_to_csv(cfg: dict, query: str | None = None, out_path=None, chunk_size=None,
                 progress_callback=None, count_total: bool = True) -> dict:
    """Streams a user query to CSV in chunks, reporting progress after every chunk."""
    q = validate_query(query or cfg.get("query") or "")
    out = Path(out_path) if out_path else ROOT / "data" / "mysql_dataset.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine_no_timeout(cfg)
    rows, columns, total, chunk_no = 0, [], None, 0
    started = time.perf_counter()
    try:
        with engine.connect() as conn, out.open("w", encoding="utf-8", newline="") as handle:
            if count_total:
                try:
                    total = int(conn.execute(text(f"SELECT COUNT(*) FROM ({q}) AS _count")).scalar_one())
                except Exception:
                    total = None
            for chunk in pd.read_sql_query(text(q), conn, chunksize=int(chunk_size or cfg.get("chunk_size") or 10000)):
                chunk.to_csv(handle, index=False, header=(rows == 0))
                if not columns:
                    columns = list(chunk.columns)
                rows += len(chunk)
                chunk_no += 1
                if progress_callback:
                    progress_callback(rows, total, chunk_no, time.perf_counter() - started)
    finally:
        engine.dispose()
    return {
        "path": str(out), "rows": rows, "columns": columns, "total": total,
        "chunks": chunk_no,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def analyze(path: str | Path) -> dict:
    try:
        df = pd.read_csv(path, dtype=str, na_values=["\\N"], low_memory=False)
    except pd.errors.EmptyDataError:
        return {
            "rows": 0, "columns": [], "status_counts": {}, "min_date": "", "max_date": "",
            "status": "invalid", "status_detail": "Query returned no rows",
        }
    status = pd.to_numeric(df["order_status"], errors="coerce") if "order_status" in df else pd.Series(dtype=float)
    dates = pd.to_datetime(df["order_date"], errors="coerce") if "order_date" in df else pd.Series(dtype="datetime64[ns]")
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "status_counts": {str(int(k)): int(v) for k, v in status.value_counts().items() if pd.notna(k)},
        "min_date": str(dates.min().date()) if dates.notna().any() else "",
        "max_date": str(dates.max().date()) if dates.notna().any() else "",
        "status": "ready" if not missing else "invalid",
        "status_detail": "" if not missing else "Missing columns: " + ", ".join(missing),
    }


def register(path: str | Path, name: str, source: str, query: str | None = None) -> tuple[int, dict]:
    meta = analyze(path)
    meta.update({"name": name, "source": source, "path": str(path), "query": query, "is_active": True})
    dataset_id = db.save_dataset(meta)
    return dataset_id, meta


def source_dict(row) -> dict:
    return {
        "id": row.id, "name": row.name, "host": row.host, "port": row.port,
        "user": row.user, "password_enc": row.password_enc, "database": row.database,
        "query": row.query, "chunk_size": row.chunk_size,
    }


def fetch_saved(query: str | None = None, chunk_size: int | None = None, progress_callback=None) -> tuple[int, dict, dict]:
    """Reuses the saved connection + query — the 'next time call' path."""
    row = db.get_mysql_source()
    if row is None:
        raise ValueError("No saved MySQL source")
    cfg = source_dict(row)
    result = fetch_to_csv(cfg, query or row.query, chunk_size=chunk_size, progress_callback=progress_callback)
    dataset_id, meta = register(result["path"], row.name or "mysql dataset", "mysql", query or row.query)
    db.upsert_mysql_source({"last_rows": result["rows"], "last_status": meta["status"]})
    return dataset_id, meta, result
