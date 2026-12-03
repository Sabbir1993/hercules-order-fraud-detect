import json
import platform
import subprocess
import sys
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd
import psutil
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hercules_fraud.api.service import check_order, get_redis, record_order, warmup
from hercules_fraud.config import ROOT, settings
from hercules_fraud.features.builder import FEATURE_COLUMNS, build_offline_features
from hercules_fraud.ingest.loader import SAMPLE_COLUMNS, load_orders, sample_frame, template_frame
from hercules_fraud.ingest.mysql import (
    build_url, encode_secret, fetch_saved, fetch_to_csv, mask_secret,
    register, source_dict, test_connection, validate_query,
)
from hercules_fraud.labels.labeling import build_labels
from hercules_fraud.models.train import train_model
from hercules_fraud.storage import db

st.set_page_config(
    page_title="Hercules · Fraud Intelligence", page_icon="🛡️",
    layout="wide", initial_sidebar_state="expanded",
)
db.init_db()
warmup()

CSS = """
<style>
.block-container { padding-top: 1.1rem; padding-bottom: 3rem; max-width: 1580px; }
.hero { background: linear-gradient(115deg,#0b1220 0%,#162554 45%,#1d4ed8 100%);
  border-radius: 20px; padding: 26px 34px; color: #fff; margin-bottom: 22px;
  box-shadow: 0 12px 32px rgba(15,23,42,.22); position: relative; overflow: hidden; }
.hero:after { content:""; position:absolute; right:-70px; top:-110px; width:330px; height:330px;
  border-radius:50%; background: rgba(56,189,248,.18); }
.hero h1 { margin: 4px 0 0; font-size: 30px; letter-spacing: -.6px; }
.hero p { margin: 8px 0 0; opacity: .82; font-size: 14px; }
.hero-tag { display:inline-block; font-size:11px; letter-spacing:.18em; font-weight:700;
  background: rgba(56,189,248,.2); border:1px solid rgba(125,211,252,.45);
  padding: 4px 12px; border-radius: 999px; }
.card { background:#fff; border:1px solid #e6eaf1; border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 4px 16px rgba(15,23,42,.05); height: 100%; }
.label { font-size: 10px; color:#64748b; text-transform: uppercase; letter-spacing:.05em; font-weight:700; }
.metric { font-size: 23px; font-weight: 750; margin-top: 6px; color:#0f172a; word-break: break-word; }
.sub { font-size: 12px; color:#94a3b8; margin-top: 4px; }
.badge { display:inline-block; padding:3px 10px; border-radius:999px; font-size:11px; font-weight:700; }
.badge-ok { background:#dcfce7; color:#166534; }
.badge-warn { background:#fef3c7; color:#92400e; }
.badge-danger { background:#fee2e2; color:#991b1b; }
.badge-blue { background:#dbeafe; color:#1e40af; }
.badge-gray { background:#e2e8f0; color:#475569; }
.sec-title { font-size:17px; font-weight:700; color:#0f172a; margin: 4px 0 12px; }
.note { font-size:12px; color:#64748b; line-height:1.5; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 9px 16px; }
code { font-size: 12px; }
</style>
"""


st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><span class="hero-tag">RISK ENGINE · REAL-TIME</span>'
    '<h1>Hercules Fraud Intelligence</h1>'
    '<p>Pre-placement scoring · weak-label learning · Redis feature store · '
    'shadow → flag enforcement</p></div>',
    unsafe_allow_html=True,
)


def badge(text, tone="blue"):
    return f'<span class="badge badge-{tone}">{escape(str(text))}</span>'


def card(title, value, sub="", tone=""):
    return (
        f'<div class="card"><div class="label">{escape(str(title))}</div>'
        f'<div class="metric">{escape(str(value))}</div>'
        f'<div class="sub">{escape(str(sub))}</div></div>'
    )


def reason_frame(reasons):
    return pd.DataFrame(reasons, columns=["code", "detail", "weight"]) if reasons else pd.DataFrame()


def fmt_day(value):
    try:
        return str(value.date())
    except Exception:
        return "—"


def dataset_status_html(row):
    if row is None:
        return badge("NO DATASET", "gray") + " <span class='note'>Register a CSV or MySQL query below</span>"
    tone = "ok" if row.status == "ready" else "danger"
    counts = json.loads(row.status_counts or "{}")
    detail = (
        f"{row.rows:,} rows · {len(json.loads(row.columns or '[]'))} columns · "
        f"{row.min_date or '—'} → {row.max_date or '—'} · "
        f"delivered {counts.get('1', 0):,} / no-sale {counts.get('2', 0):,} / pending {counts.get('0', 0):,}"
    )
    return (
        f"{badge(row.status.upper(), tone)} {badge(row.source.upper(), 'blue')} "
        f"<b>{escape(row.name)}</b><div class='note'>{escape(detail)}</div>"
        + (f"<div class='note'>{escape(row.status_detail)}</div>" if row.status_detail else "")
    )


def model_status_html(row):
    if row is None:
        return badge("NO MODEL", "gray") + " <span class='note'>Train to enable scoring beyond rules</span>"
    metrics = json.loads(row.metrics or "{}")
    detail = (
        f"AP {metrics.get('average_precision', 0):.3f} · AUC {metrics.get('roc_auc', 0):.3f} · "
        f"lift@5% {metrics.get('lift_at_5pct', 0):.2f} · threshold {row.threshold:.3f}"
    )
    return (
        f"{badge(row.status.upper(), 'ok' if row.status == 'active' else 'warn')} "
        f"<b>{escape(row.version)}</b><div class='note'>{escape(str(row.created_at))} · "
        f"{row.rows_used:,} labeled rows · {escape(detail)}</div>"
    )


latest_ds = db.latest_dataset()
latest_run = db.latest_training_run()
with st.sidebar:
    st.markdown("### 🛡️ Hercules")
    st.caption("Order fraud detection engine")
    st.divider()
    st.markdown(f"**Engine mode:** `{ 'shadow' if settings.shadow_mode else 'enforcing' }`")
    st.markdown(f"**Model:** `{latest_run.version if latest_run else 'none'}`")
    st.markdown(f"**Dataset:** `{latest_ds.name if latest_ds else 'none'}`")
    st.divider()
    st.markdown("API `:8010` · Console `:8550`")
    st.caption("Redis 6379 · SQLite data/hercules.db")

tabs = st.tabs([
    "📊 Dashboard", "🧪 Playground", "🧠 Training",
    "🗄️ Data sources", "🖥️ Monitoring", "⚙️ System",
])


# ---------------------------------------------------------------- Dashboard
with tabs[0]:
    st.markdown('<div class="sec-title">Operations overview</div>', unsafe_allow_html=True)
    stats = db.alert_stats()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(card("Checks scored", f"{stats['checks']:,}", "all /v1/check calls"), unsafe_allow_html=True)
    c2.markdown(card("Alerts stored", f"{stats['total']:,}", "suspicious orders"), unsafe_allow_html=True)
    c3.markdown(card("Flagged", f"{stats['flag_checks']:,}", "would-be FLAG"), unsafe_allow_html=True)
    c4.markdown(card("High risk", f"{stats['high_risk']:,}", "score ≥ 0.80"), unsafe_allow_html=True)
    c5.markdown(card("Confirmed", f"{stats['confirmed']:,}", "analyst verdicts"), unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown('<div class="sec-title">Alerts per day</div>', unsafe_allow_html=True)
        if stats["by_day"]:
            st.bar_chart(pd.DataFrame(stats["by_day"], columns=["date", "alerts"]).set_index("date"), height=220)
        else:
            st.info("No alerts yet — run checks to populate")
    with right:
        st.markdown('<div class="sec-title">Top SRs by alert volume</div>', unsafe_allow_html=True)
        if stats["by_sr"]:
            st.dataframe(
                pd.DataFrame(stats["by_sr"], columns=["SR id", "alerts", "avg score"]),
                hide_index=True, width="stretch", height=220,
            )
        else:
            st.info("No SR data yet")

    st.markdown('<div class="sec-title">Model &amp; dataset status</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    a.markdown(dataset_status_html(db.latest_dataset()), unsafe_allow_html=True)
    b.markdown(model_status_html(db.latest_training_run()), unsafe_allow_html=True)

    st.markdown('<div class="sec-title">Alert feed</div>', unsafe_allow_html=True)
    rows = db.list_alerts(300)
    if rows:
        feed = pd.DataFrame([{
            "id": r.id, "order_id": r.order_id, "sr_id": r.sr_id, "score": round(r.risk_score, 3),
            "decision": r.decision, "ip": r.ip, "label": r.label,
            "top reason": (json.loads(r.reasons)[0]["code"] if r.reasons and json.loads(r.reasons) else ""),
        } for r in rows])
        st.dataframe(feed, hide_index=True, width="stretch", height=280)
        with st.expander("Inspect & review an alert"):
            selected = st.number_input("Alert id", min_value=1, value=rows[0].id)
            target = next((r for r in rows if r.id == selected), None)
            if target:
                st.json(json.loads(target.reasons) or {})
                verdict = st.radio("Verdict", ["unreviewed", "confirmed fraud", "legitimate"], index=0, horizontal=True)
                if verdict != "unreviewed" and st.button("Save verdict", key="save_verdict"):
                    db.set_label(target.id, 1 if verdict == "confirmed fraud" else 0)
                    st.success("Verdict saved — it will be used as a strong label on retrain")
    else:
        st.info("No alerts stored yet")


# ---------------------------------------------------------------- Playground
with tabs[1]:
    st.markdown('<div class="sec-title">Test a single order before placement</div>', unsafe_allow_html=True)
    sample_path = Path(r"C:\Users\sabbir.hosain\Downloads\order_create_param.json")
    sample_text = sample_path.read_text(encoding="utf-8") if sample_path.exists() else '{"product_list": []}'
    mode = st.selectbox("Payload", ["Attached sample", "Blank"], key="pg_mode")
    default_payload = sample_text if mode == "Attached sample" else '{\n  "product_list": []\n}'

    col1, col2 = st.columns([2, 1])
    with col1:
        raw = st.text_area("Order create payload", default_payload, height=380, key="pg_payload")
    with col2:
        sr_id = st.text_input("SR id", "116021", key="pg_sr")
        customer_id = st.text_input("Customer id", "150743", key="pg_cust")
        ip = st.text_input("IP", "103.230.120.14", key="pg_ip")
        lat = st.number_input("Latitude", value=23.4843615, format="%.6f", key="pg_lat")
        lon = st.number_input("Longitude", value=89.4051527, format="%.6f", key="pg_lon")
        sim_status = st.selectbox("Placed order status", [0, 1, 2],
                                  format_func=lambda x: {0: "0 pending", 1: "1 delivered", 2: "2 no sale"}[x],
                                  key="pg_status")
        show_features = st.checkbox("Show feature values", True, key="pg_feat")
    context = {"sr_id": sr_id, "customer_id": customer_id, "ip": ip, "lat": lat, "lon": lon}

    if st.button("🔍 Check order", type="primary", key="pg_check"):
        try:
            result = check_order(json.loads(raw), context, include_features=show_features)
            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(card("Risk score", f"{result['risk_score']:.3f}", result["risk_band"], "blue"), unsafe_allow_html=True)
            m2.markdown(card("Decision", result["decision"], f"would-be: {result.get('would_be')}"), unsafe_allow_html=True)
            m3.markdown(card("Latency", f"{result['latency_ms']:.1f} ms", "budget 500 ms"), unsafe_allow_html=True)
            m4.markdown(card("Model", result["model_version"], "scoring engine"), unsafe_allow_html=True)
            st.progress(min(float(result["risk_score"]), 1.0))
            st.markdown(f"<div class='note'>Shadow mode: {result['shadow_mode']} · "
                        f"model {escape(result['model_version'])} · "
                        f"model score {result.get('model_score', 0):.3f} · "
                        f"rule score {result.get('rule_score', 0):.3f}</div>", unsafe_allow_html=True)
            st.markdown('<div class="sec-title">Reason codes</div>', unsafe_allow_html=True)
            st.dataframe(reason_frame(result["reasons"]), hide_index=True, width="stretch")
            if show_features:
                with st.expander("Feature values (28)"):
                    st.dataframe(pd.DataFrame([result["features"]]).T.rename(columns={0: "value"}))
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    st.caption("Place the order to update Redis counters (velocity, geo reuse, IP sharing); the next check sees the new state.")
    if st.button("📦 Place order", key="pg_place"):
        try:
            record = record_order(json.loads(raw), context, status=sim_status)
            st.success(f"Recorded {record['order_id']} with status {sim_status}")
        except Exception as exc:
            st.error(str(exc))


# ---------------------------------------------------------------- Training
with tabs[2]:
    st.markdown('<div class="sec-title">Data set &amp; model status</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    a.markdown(dataset_status_html(db.latest_dataset()), unsafe_allow_html=True)
    b.markdown(model_status_html(db.latest_training_run()), unsafe_allow_html=True)

    st.markdown('<div class="sec-title">Train a new model</div>', unsafe_allow_html=True)
    datasets = db.list_datasets(20)
    source_options = ["Registered dataset"] + [f"#{d.id} {d.name} ({d.source})" for d in datasets] + ["Attached sample CSV"]
    choice = st.selectbox("Training data", source_options, key="tr_source")
    upload = st.file_uploader("Or upload a history CSV", type=["csv"], key="tr_upload")
    upload_path = None
    if upload:
        upload_path = ROOT / "data" / "training_upload.csv"
        upload_path.parent.mkdir(parents=True, exist_ok=True)
        upload_path.write_bytes(upload.getvalue())
        st.success(f"Uploaded {upload.name}")

    include_rules = st.checkbox("Seed weak labels from rules for pending orders", False, key="tr_rules")
    st.caption("Off by default — rule seeding is conservative (revisions ≥3, travel >1000 km/h, "
               "value gap >0.5, coord reuse ≥20) and should be enabled only after review.")
    algorithm = st.selectbox("Algorithm", ["LightGBM", "Rule baseline only"], key="tr_algo")
    flag_rate = st.slider("Target flag rate", 0.005, 0.10, settings.flag_rate_target, 0.005, key="tr_rate")

    train_bar = st.progress(0.0, text="Training idle")
    train_log = st.empty()
    train_lines = []

    def on_train(phase, pct, detail=""):
        value = min(max(float(pct), 0.0), 1.0)
        train_bar.progress(value, text=f"{phase}: {detail}")
        train_lines.append(f"{value:.0%}  {phase} — {detail}")
        train_log.caption("\n".join(train_lines[-14:]))

    if st.button("🚀 Train model", type="primary", key="tr_train"):
        try:
            if upload_path:
                csv_path, dataset_id, dataset_name = str(upload_path), None, upload.name
            elif choice == "Attached sample CSV" or not datasets:
                csv_path, dataset_id, dataset_name = str(settings.csv_path), None, "attached sample"
            else:
                idx = source_options.index(choice) - 1
                selected = datasets[idx]
                csv_path, dataset_id, dataset_name = selected.path, selected.id, selected.name

            with st.spinner("Building point-in-time features and training..."):
                on_train("Loading data", 0.02, Path(csv_path).name)
                orders = load_orders(csv_path)
                on_train("Data loaded", 0.06, f"{len(orders):,} orders")
                features = build_offline_features(orders)
                on_train("Features built", 0.10, f"{len(FEATURE_COLUMNS)} point-in-time features")
                st.caption(
                    f"{len(orders):,} orders · raw status counts {orders['status'].value_counts().to_dict()} · "
                    f"{len(FEATURE_COLUMNS)} features"
                )
                y, weights, mask = build_labels(features, orders, include_rules)
                on_train("Labels ready", 0.14, f"{len(y):,} labeled rows")
                label_counts = orders.loc[y.index, "status"].value_counts().to_dict()
                st.markdown(f"**Label coverage:** {len(y):,} rows · delivered {label_counts.get(1, 0):,} · "
                            f"no-sale {label_counts.get(2, 0):,}")

                if algorithm == "Rule baseline only":
                    on_train("Rule baseline", 1.0, "no model artifact produced")
                    st.warning("No model produced — rule-only scoring remains active. Train LightGBM for a learned score.")
                    st.dataframe(features[["sr_orders_1h", "sr_travel_speed_kmh", "sr_coord_reuse"]].head(20))
                else:
                    settings.flag_rate_target = flag_rate
                    artifact = train_model(features, y, weights, orders["ts"], progress_callback=on_train)
                    db.save_training_run({
                        "version": artifact["version"], "dataset_id": dataset_id,
                        "dataset_name": dataset_name, "rows_used": len(y),
                        "label_counts": label_counts, "metrics": artifact["metrics"],
                        "threshold": artifact["threshold"],
                        "status": "shadow" if settings.shadow_mode else "active",
                        "artifact_path": str(settings.model_path),
                    })
                    st.success(f"Trained {artifact['version']} and saved model status")
                    m = artifact["metrics"]
                    k1, k2, k3, k4 = st.columns(4)
                    k1.markdown(card("Average precision", f"{m['average_precision']:.3f}"), unsafe_allow_html=True)
                    k2.markdown(card("ROC AUC", f"{m['roc_auc']:.3f}"), unsafe_allow_html=True)
                    k3.markdown(card("Lift @5%", f"{m['lift_at_5pct']:.2f}x"), unsafe_allow_html=True)
                    k4.markdown(card("Flag threshold", f"{artifact['threshold']:.3f}"), unsafe_allow_html=True)
                    st.markdown('<div class="sec-title">Feature importance</div>', unsafe_allow_html=True)
                    imp = pd.DataFrame(sorted(artifact["feature_importance"].items(), key=lambda x: -x[1])[:15],
                                       columns=["feature", "gain"])
                    st.bar_chart(imp.set_index("feature"))
                    st.markdown('<div class="sec-title">Dataset status after training</div>', unsafe_allow_html=True)
                    st.markdown(
                        f"{badge('USED', 'ok')} {len(y):,} labeled rows from {escape(str(dataset_name))} · "
                        f"{fmt_day(orders['ts'].min())} → {fmt_day(orders['ts'].max())}",
                        unsafe_allow_html=True,
                    )
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    st.markdown('<div class="sec-title">Training history</div>', unsafe_allow_html=True)
    runs = db.list_training_runs(20)
    if runs:
        st.dataframe(pd.DataFrame([{
            "id": r.id, "version": r.version, "dataset": r.dataset_name, "rows": r.rows_used,
            "status": r.status, "threshold": round(r.threshold, 3), "created": str(r.created_at),
        } for r in runs]), hide_index=True, width="stretch")
    else:
        st.info("No training runs recorded")

    if settings.model_path.exists():
        import joblib
        art = joblib.load(settings.model_path)
        with st.expander("Current artifact details"):
            st.json({"version": art["version"], "trained_at": art["trained_at"],
                     "threshold": art["threshold"], "metrics": art["metrics"]})


# ---------------------------------------------------------------- Data sources
with tabs[3]:
    st.markdown('<div class="sec-title">Sample files</div>', unsafe_allow_html=True)
    s1, s2 = st.columns(2)
    sample_csv = sample_frame().to_csv(index=False)
    s1.download_button("⬇ Download sample CSV (12 rows)", sample_csv,
                       file_name="hercules_order_sample.csv", mime="text/csv", width="stretch")
    s2.download_button("⬇ Download empty template", template_frame().to_csv(index=False),
                       file_name="hercules_order_template.csv", mime="text/csv", width="stretch")
    with st.expander("Expected CSV columns"):
        st.code(", ".join(SAMPLE_COLUMNS), language="text")
        st.caption("status: 0 = pending, 1 = delivered, 2 = no sale. One row per product line is fine.")

    st.markdown('<div class="sec-title">Register a CSV data set</div>', unsafe_allow_html=True)
    csv_upload = st.file_uploader("History CSV", type=["csv"], key="ds_upload")
    if csv_upload and st.button("Register CSV", key="ds_register"):
        try:
            path = ROOT / "data" / "registered_history.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(csv_upload.getvalue())
            dataset_id, meta = register(path, csv_upload.name, "csv")
            st.success(f"Registered dataset #{dataset_id}: {meta['rows']:,} rows · status {meta['status']}")
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    st.markdown('<div class="sec-title">MySQL direct fetch (chunked)</div>', unsafe_allow_html=True)
    saved = db.get_mysql_source()
    cfg = source_dict(saved) if saved else {}
    mc1, mc2 = st.columns([1, 1])
    with mc1:
        name = st.text_input("Source name", cfg.get("name") or "MySQL production", key="my_name")
        host = st.text_input("Host", cfg.get("host") or "127.0.0.1", key="my_host")
        port = st.number_input("Port", value=int(cfg.get("port") or 3307), key="my_port")
        user = st.text_input("User", cfg.get("user") or "root", key="my_user")
        password = st.text_input("Password", "", type="password", key="my_pwd",
                                 placeholder="leave blank to keep saved password")
        database = st.text_input("Database", cfg.get("database") or "", key="my_db")
        chunk_size = st.number_input("Rows per chunk", min_value=500, max_value=200000,
                                     value=int(cfg.get("chunk_size") or 10000), step=500, key="my_chunk")
    with mc2:
        default_query = cfg.get("query") or (
            "SELECT order_id, order_type, customer_id, order_placed_by, order_date, delivery_date,\n"
            "       order_value, delivarable_value, source_app, order_status, no_sales_reason,\n"
            "       order_revise_count, product_id, product_type, order_unit, discount,\n"
            "       bonus_product_id, bonus_unit, order_lat, order_lon\n"
            "FROM orders\nWHERE order_date >= '2026-11-01'"
        )
        query = st.text_area("SQL query (SELECT / WITH only)", default_query, height=220, key="my_query")
        st.caption("The query is streamed to CSV with pandas chunksize, then registered as the active data set.")

    def form_payload():
        return {
            "name": name, "host": host, "port": int(port), "user": user,
            "database": database, "query": query, "chunk_size": int(chunk_size),
        }

    show_progress = st.checkbox("Show live chunk progress", True, key="my_progress")
    progress = st.progress(0.0, text="Idle — no fetch running")
    log_box = st.empty()
    chunk_lines = []

    def on_chunk(rows, total, chunk_no, elapsed):
        if total:
            fraction = min(rows / total, 0.999)
            label = f"Fetched {rows:,}/{total:,} rows · chunk {chunk_no} · {elapsed:.1f}s"
        else:
            fraction = min(0.05 * chunk_no, 0.95)
            label = f"Fetched {rows:,} rows · chunk {chunk_no} · {elapsed:.1f}s (total unknown)"
        progress.progress(fraction, text=label)
        if show_progress:
            chunk_lines.append(label)
            log_box.caption("\n".join(chunk_lines[-12:]))

    fc1, fc2, fc3, fc4 = st.columns(4)
    if fc1.button("💾 Save connection & query", key="my_save"):
        payload = form_payload()
        if password:
            payload["password_enc"] = encode_secret(password)
        db.upsert_mysql_source(payload)
        st.success("Saved — these settings are reused for the next fetch")
    if fc2.button("🔌 Test connection", key="my_test"):
        payload = form_payload()
        payload["password_enc"] = encode_secret(password) if password else (cfg.get("password_enc") or "")
        try:
            test_connection(payload)
            st.success("Connected successfully")
        except Exception as exc:
            st.error(str(exc))
    if fc3.button("⬇ Fetch & register", type="primary", key="my_fetch"):
        payload = form_payload()
        if password:
            payload["password_enc"] = encode_secret(password)
        db.upsert_mysql_source(payload)
        try:
            validate_query(query)
            result = fetch_to_csv(source_dict(db.get_mysql_source()), query,
                                  chunk_size=int(chunk_size), progress_callback=on_chunk)
            progress.progress(1.0, text=f"Done · {result['rows']:,} rows in {result['elapsed_ms']} ms")
            dataset_id, meta = register(result["path"], name, "mysql", query)
            db.upsert_mysql_source({"last_rows": result["rows"], "last_status": meta["status"]})
            st.success(f"Fetched {result['rows']:,} rows in {result['chunks']} chunks / {result['elapsed_ms']} ms · "
                       f"dataset #{dataset_id} · {meta['status']}")
            if meta["status_detail"]:
                st.warning(meta["status_detail"])
        except Exception as exc:
            st.error(str(exc))
    if fc4.button("↻ Re-run saved query", key="my_rerun"):
        try:
            dataset_id, meta, result = fetch_saved(progress_callback=on_chunk)
            progress.progress(1.0, text=f"Done · {result['rows']:,} rows in {result['elapsed_ms']} ms")
            st.success(f"Reused saved connection · {result['rows']:,} rows in {result['chunks']} chunks · "
                       f"dataset #{dataset_id} · {meta['status']}")
        except Exception as exc:
            st.error(str(exc))

    if saved:
        st.markdown('<div class="sec-title">Saved connection</div>', unsafe_allow_html=True)
        st.markdown(
            f"{badge('SAVED', 'ok')} **{escape(saved.name or '')}** · {escape(saved.user or '')}@"
            f"{escape(saved.host or '')}:{saved.port}/{escape(saved.database or '')} · "
            f"password `{mask_secret(saved.password_enc) or 'not set'}` · "
            f"last fetch {saved.last_rows:,} rows · {escape(saved.last_status or 'never')}",
            unsafe_allow_html=True,
        )
        with st.expander("Saved query"):
            st.code(saved.query or "", language="sql")
    st.caption("Note: the password is base64-obfuscated in the local SQLite store, not encrypted. "
               "Use a read-only MySQL account for safety.")

    st.markdown('<div class="sec-title">Registered data sets</div>', unsafe_allow_html=True)
    ds_rows = db.list_datasets(20)
    if ds_rows:
        st.dataframe(pd.DataFrame([{
            "id": d.id, "name": d.name, "source": d.source, "rows": d.rows,
            "status": d.status, "active": "yes" if d.is_active else "no", "created": str(d.created_at),
        } for d in ds_rows]), hide_index=True, width="stretch")
    else:
        st.info("No data sets registered")


# ---------------------------------------------------------------- System
with tabs[5]:
    st.markdown('<div class="sec-title">Configuration</div>', unsafe_allow_html=True)
    info = pd.DataFrame([
        {"setting": "Redis feature store", "value": settings.redis_url},
        {"setting": "Metadata database", "value": settings.database_url},
        {"setting": "Model artifact", "value": str(settings.model_path)},
        {"setting": "Engine mode", "value": "shadow" if settings.shadow_mode else "enforcing"},
        {"setting": "Block enabled", "value": settings.block_enabled},
        {"setting": "Flag threshold", "value": settings.threshold_flag},
        {"setting": "Block threshold", "value": settings.threshold_block},
        {"setting": "Target flag rate", "value": settings.flag_rate_target},
        {"setting": "Default history CSV", "value": str(settings.csv_path)},
    ])
    info["value"] = info["value"].astype(str)
    st.dataframe(info, hide_index=True, width="stretch")

    st.markdown('<div class="sec-title">Integration contract</div>', unsafe_allow_html=True)
    st.code(
        'POST /v1/check\n'
        '{\n'
        '  "order": { "...order_create_sample fields..." },\n'
        '  "context": {\n'
        '    "sr_id": "116021", "customer_id": "150743",\n'
        '    "ip": "103.xx.xx.xx", "lat": 23.4843615, "lon": 89.4051527\n'
        '  }\n'
        '}\n\n'
        '→ { "decision": "ALLOW|FLAG|BLOCK", "risk_score": 0.87, "reasons": [...],\n'
        '     "model_version": "...", "latency_ms": 14 }',
        language="json",
    )
    st.caption("Endpoints: /health · /v1/check · /v1/ingest · /v1/feedback · /v1/alerts · /v1/stats · "
               "/v1/dataset/status · /v1/mysql/source · /v1/mysql/fetch · /v1/mysql/test")

    st.markdown('<div class="sec-title">How labels work</div>', unsafe_allow_html=True)
    st.markdown(
        "No fraud labels exist yet. `order_status = 2` (no sale) is a **weak positive**, "
        "`1` (delivered) a negative, and `0` (pending) stays unlabeled unless a rule seeds it. "
        "Analyst verdicts stored from the dashboard become strong labels on the next retrain. "
        "Features are point-in-time: a row only sees orders placed strictly before it, so training "
        "does not leak future outcomes.",
        unsafe_allow_html=False,
    )

    st.markdown('<div class="sec-title">Latency budget</div>', unsafe_allow_html=True)
    st.markdown(
        "Redis profile read ~5–20 ms · point-in-time features &lt;5 ms · in-process LightGBM 1–5 ms · "
        "reason extraction 1–3 ms. Hard timeout 500 ms with rules-only fallback; fail-open on errors.",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- Monitoring
with tabs[4]:
    st.markdown('<div class="sec-title">Live system monitoring</div>', unsafe_allow_html=True)

    def gpu_names():
        if "gpu_names" not in st.session_state:
            try:
                out = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
                    capture_output=True, text=True,
                ).stdout
                names = [line.strip() for line in out.splitlines() if line.strip()]
            except Exception:
                names = []
            st.session_state["gpu_names"] = names or ["Not detected"]
        return st.session_state["gpu_names"]

    def nvidia_rows():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            ).stdout.strip()
            return [line.split(",") for line in out.splitlines()] if out else []
        except Exception:
            return []

    @st.fragment(run_every="2s")
    def live_panel():
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        net = psutil.net_io_counters()
        boot = datetime.fromtimestamp(psutil.boot_time())

        history = st.session_state.setdefault("monitor_history", [])
        history.append({"time": datetime.now().strftime("%H:%M:%S"), "CPU %": cpu, "RAM %": mem.percent})
        del history[:-60]

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(card("CPU", f"{cpu:.1f}%", f"{psutil.cpu_count()} logical cores"), unsafe_allow_html=True)
        m2.markdown(card("RAM", f"{mem.percent:.1f}%", f"{mem.used/2**30:.1f} / {mem.total/2**30:.1f} GB"), unsafe_allow_html=True)
        m3.markdown(card("Swap", f"{swap.percent:.1f}%", f"{swap.used/2**30:.2f} GB used"), unsafe_allow_html=True)
        m4.markdown(card("Uptime", str(datetime.now() - boot).split(".")[0], f"since {boot:%Y-%m-%d %H:%M}"), unsafe_allow_html=True)

        st.markdown('<div class="sec-title">CPU &amp; RAM history (last 2 min)</div>', unsafe_allow_html=True)
        st.line_chart(pd.DataFrame(history).set_index("time"), height=180)

        left, right = st.columns(2)
        with left:
            st.markdown('<div class="sec-title">Disks &amp; network</div>', unsafe_allow_html=True)
            disk_rows = []
            for drive in ("C:/", "D:/"):
                usage = psutil.disk_usage(drive)
                disk_rows.append({
                    "disk": drive, "used %": f"{usage.percent:.1f}",
                    "used GB": f"{usage.used/2**30:.1f}", "free GB": f"{usage.free/2**30:.1f}",
                })
            st.dataframe(pd.DataFrame(disk_rows), hide_index=True, width="stretch")
            st.caption(f"Network sent {net.bytes_sent/2**20:.1f} MB · received {net.bytes_recv/2**20:.1f} MB")
        with right:
            st.markdown('<div class="sec-title">GPU</div>', unsafe_allow_html=True)
            rows = nvidia_rows()
            if rows:
                st.dataframe(pd.DataFrame(rows, columns=["GPU", "used MB", "total MB", "util %"]),
                             hide_index=True, width="stretch")
            else:
                for name in gpu_names():
                    st.markdown(f"• {escape(name)}", unsafe_allow_html=True)
                st.caption("No NVIDIA telemetry available — showing adapter names only.")

        st.markdown('<div class="sec-title">Engine processes</div>', unsafe_allow_html=True)
        procs = []
        for proc in psutil.process_iter(["pid", "cmdline", "memory_info", "create_time"]):
            info = proc.info
            cmd = " ".join(info.get("cmdline") or [])
            if "hercules_fraud" not in cmd:
                continue
            memory = info.get("memory_info")
            procs.append({
                "pid": proc.pid,
                "role": "streamlit" if "streamlit" in cmd else ("api" if "uvicorn" in cmd else "other"),
                "RSS MB": round((memory.rss if memory else 0) / 2**20, 1),
                "started": datetime.fromtimestamp(info.get("create_time") or 0).strftime("%H:%M:%S"),
            })
        if procs:
            st.dataframe(pd.DataFrame(procs), hide_index=True, width="stretch")
        else:
            st.info("No engines running")

    live_panel()

    st.markdown('<div class="sec-title">Engine health</div>', unsafe_allow_html=True)
    try:
        redis_ok = bool(get_redis() and get_redis().ping())
    except Exception:
        redis_ok = False
    health = pd.DataFrame([
        {"component": "Redis feature store", "status": "ok" if redis_ok else "down", "detail": settings.redis_url},
        {"component": "Metadata database", "status": "ok", "detail": settings.database_url},
        {"component": "Model artifact", "status": "ok" if settings.model_path.exists() else "none",
         "detail": str(settings.model_path)},
        {"component": "Active dataset", "status": db.latest_dataset().status if db.latest_dataset() else "none",
         "detail": db.latest_dataset().name if db.latest_dataset() else "—"},
        {"component": "Python", "status": platform.python_version(), "detail": platform.platform()},
    ])
    st.dataframe(health, hide_index=True, width="stretch")
