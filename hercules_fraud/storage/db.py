import json
from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine, event, func, select
from sqlalchemy.orm import declarative_base, sessionmaker

from ..config import settings

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if settings.database_url.startswith("sqlite") else {},
)
if settings.database_url.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_connection, _):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()


SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
Base = declarative_base()


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True)
    order_id = Column(String(80), index=True)
    sr_id = Column(String(40), index=True)
    cust_id = Column(String(40))
    risk_score = Column(Float)
    decision = Column(String(20))
    reasons = Column(Text)
    lat = Column(Float)
    lon = Column(Float)
    ip = Column(String(60))
    label = Column(Integer, nullable=True)  # 1 = confirmed fraud, 0 = legitimate
    created_at = Column(DateTime, default=datetime.now)


class OrderEvent(Base):
    __tablename__ = "order_events"

    id = Column(Integer, primary_key=True)
    order_id = Column(String(80), unique=True, index=True)
    sr_id = Column(String(40))
    cust_id = Column(String(40))
    order_value = Column(Float)
    status = Column(Integer, default=0)
    payload = Column(Text)
    created_at = Column(DateTime, default=datetime.now)


_initialized = False


def init_db() -> None:
    global _initialized
    if not _initialized:
        Base.metadata.create_all(engine)
        _initialized = True


def add_alert(record: dict) -> int:
    with SessionLocal() as s:
        row = Alert(
            order_id=str(record.get("order_id") or "")[:80],
            sr_id=str(record.get("sr_id") or "")[:40],
            cust_id=str(record.get("cust_id") or "")[:40],
            risk_score=float(record.get("risk_score") or 0),
            decision=record.get("decision", "ALLOW"),
            reasons=json.dumps(record.get("reasons", [])),
            lat=record.get("lat"), lon=record.get("lon"), ip=record.get("ip"),
        )
        s.add(row)
        s.commit()
        return row.id


def list_alerts(limit: int = 200):
    with SessionLocal() as s:
        return list(s.scalars(select(Alert).order_by(Alert.id.desc()).limit(limit)).all())


def set_label(alert_id: int, label: int) -> bool:
    with SessionLocal() as s:
        row = s.get(Alert, alert_id)
        if row is None:
            return False
        row.label = int(label)
        s.commit()
        return True


def alert_stats() -> dict:
    with SessionLocal() as s:
        total = s.scalar(select(func.count()).select_from(Alert)) or 0
        flagged = s.scalar(select(func.count()).select_from(Alert).where(Alert.decision == "FLAG")) or 0
        high = s.scalar(select(func.count()).select_from(Alert).where(Alert.risk_score >= 0.8)) or 0
        confirmed = s.scalar(select(func.count()).select_from(Alert).where(Alert.label == 1)) or 0
        checks = s.scalar(select(func.count()).select_from(CheckEvent)) or 0
        flag_checks = s.scalar(select(func.count()).select_from(CheckEvent).where(CheckEvent.decision == "FLAG")) or 0
        by_day = s.execute(
            select(func.date(Alert.created_at), func.count()).group_by(func.date(Alert.created_at))
        ).all()
        by_sr = s.execute(
            select(Alert.sr_id, func.count(), func.avg(Alert.risk_score))
            .group_by(Alert.sr_id).order_by(func.count().desc()).limit(10)
        ).all()
    return {
        "total": total, "flagged": flagged, "high_risk": high, "confirmed": confirmed,
        "checks": checks, "flag_checks": flag_checks,
        "by_day": [(str(d), int(c)) for d, c in by_day],
        "by_sr": [(str(sr), int(c), float(round(score, 3))) for sr, c, score in by_sr],
    }


def add_order_event(record: dict) -> None:
    with SessionLocal() as s:
        if s.scalar(select(OrderEvent).where(OrderEvent.order_id == record["order_id"])):
            return
        s.add(OrderEvent(
            order_id=str(record["order_id"]), sr_id=str(record["sr_id"]),
            cust_id=str(record["cust_id"]), order_value=float(record.get("order_value") or 0),
            status=int(record.get("status") or 0), payload=json.dumps(record.get("payload") or {}),
        ))
        s.commit()


class CheckEvent(Base):
    __tablename__ = "check_events"

    id = Column(Integer, primary_key=True)
    decision = Column(String(20))
    risk_score = Column(Float)
    model_version = Column(String(60))
    created_at = Column(DateTime, default=datetime.now)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True)
    name = Column(String(120))
    source = Column(String(20))          # csv | mysql
    path = Column(String(400))
    query = Column(Text)
    rows = Column(Integer, default=0)
    columns = Column(Text)
    status = Column(String(20))          # ready | invalid | stale
    status_detail = Column(Text)
    min_date = Column(String(30))
    max_date = Column(String(30))
    status_counts = Column(Text)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.now)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True)
    version = Column(String(80), index=True)
    dataset_id = Column(Integer)
    dataset_name = Column(String(120))
    rows_used = Column(Integer, default=0)
    label_counts = Column(Text)
    metrics = Column(Text)
    threshold = Column(Float)
    status = Column(String(20))          # active | shadow | failed
    artifact_path = Column(String(400))
    created_at = Column(DateTime, default=datetime.now)


class MysqlSource(Base):
    __tablename__ = "mysql_sources"

    id = Column(Integer, primary_key=True)
    name = Column(String(120))
    host = Column(String(200))
    port = Column(Integer, default=3307)
    user = Column(String(120))
    password_enc = Column(Text)          # base64 obfuscation, not encryption
    database = Column(String(120))
    query = Column(Text)
    chunk_size = Column(Integer, default=10000)
    last_rows = Column(Integer, default=0)
    last_status = Column(String(40))
    updated_at = Column(DateTime, default=datetime.now)


def log_check(decision: str, score: float, version: str) -> None:
    with SessionLocal() as s:
        s.add(CheckEvent(decision=decision, risk_score=float(score), model_version=version))
        s.commit()


def save_dataset(meta: dict) -> int:
    with SessionLocal() as s:
        if meta.get("is_active", True):
            for row in s.scalars(select(Dataset).where(Dataset.is_active.is_(True))).all():
                row.is_active = False
        row = Dataset(
            name=str(meta.get("name") or "dataset")[:120],
            source=meta.get("source", "csv"),
            path=str(meta.get("path") or ""),
            query=meta.get("query"),
            rows=int(meta.get("rows") or 0),
            columns=json.dumps(meta.get("columns") or []),
            status=meta.get("status", "ready"),
            status_detail=str(meta.get("status_detail") or "")[:400],
            min_date=meta.get("min_date"),
            max_date=meta.get("max_date"),
            status_counts=json.dumps(meta.get("status_counts") or {}),
            is_active=bool(meta.get("is_active", True)),
        )
        s.add(row)
        s.commit()
        return row.id


def latest_dataset(active_only: bool = False):
    with SessionLocal() as s:
        stmt = select(Dataset)
        if active_only:
            stmt = stmt.where(Dataset.is_active.is_(True))
        return s.scalar(stmt.order_by(Dataset.id.desc()).limit(1))


def list_datasets(limit: int = 20):
    with SessionLocal() as s:
        return list(s.scalars(select(Dataset).order_by(Dataset.id.desc()).limit(limit)).all())


def set_dataset_active(dataset_id: int) -> bool:
    with SessionLocal() as s:
        for row in s.scalars(select(Dataset)).all():
            row.is_active = row.id == dataset_id
        s.commit()
        return s.get(Dataset, dataset_id) is not None


def save_training_run(meta: dict) -> int:
    with SessionLocal() as s:
        row = TrainingRun(
            version=str(meta.get("version") or ""),
            dataset_id=meta.get("dataset_id"),
            dataset_name=meta.get("dataset_name"),
            rows_used=int(meta.get("rows_used") or 0),
            label_counts=json.dumps(meta.get("label_counts") or {}),
            metrics=json.dumps(meta.get("metrics") or {}),
            threshold=float(meta.get("threshold") or 0),
            status=meta.get("status", "shadow"),
            artifact_path=str(meta.get("artifact_path") or ""),
        )
        s.add(row)
        s.commit()
        return row.id


def latest_training_run():
    with SessionLocal() as s:
        return s.scalar(select(TrainingRun).order_by(TrainingRun.id.desc()).limit(1))


def list_training_runs(limit: int = 20):
    with SessionLocal() as s:
        return list(s.scalars(select(TrainingRun).order_by(TrainingRun.id.desc()).limit(limit)).all())


def upsert_mysql_source(cfg: dict) -> int:
    with SessionLocal() as s:
        row = s.get(MysqlSource, 1)
        if row is None:
            row = MysqlSource(id=1)
            s.add(row)
        for key in ("name", "host", "port", "user", "password_enc", "database",
                    "query", "chunk_size", "last_rows", "last_status"):
            if key in cfg:
                setattr(row, key, cfg[key])
        row.updated_at = datetime.now()
        s.commit()
        return row.id


def get_mysql_source():
    with SessionLocal() as s:
        return s.get(MysqlSource, 1)


init_db()
