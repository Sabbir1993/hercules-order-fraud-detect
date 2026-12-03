import re
import time
from functools import lru_cache

import pandas as pd
import redis

from ..config import settings
from ..features.builder import FEATURE_COLUMNS, _payload_order, compute_online_features, update_feature_store
from ..models.train import explain, load_artifact
from ..storage import db

FEATURE_REASON = {
    "sr_travel_speed_kmh": ("IMPOSSIBLE_TRAVEL", "Implied travel speed {v:.0f} km/h from previous order"),
    "sr_orders_1h": ("VELOCITY_BURST", "{v:.0f} SR orders in last hour"),
    "sr_orders_1d": ("VELOCITY_DAY", "{v:.0f} SR orders in last 24h"),
    "sr_coord_reuse": ("COORD_REUSE", "{v:.0f} prior orders at same GPS point"),
    "sr_centroid_dist_km": ("GEO_OUTLIER", "{v:.1f} km from SR's usual area"),
    "revise_count": ("HIGH_REVISION", "{v:.0f} order revisions"),
    "max_discount_ratio": ("DISCOUNT_SPIKE", "Discount ratio {v:.2f}"),
    "deliverable_gap": ("VALUE_MISMATCH", "Order/deliverable gap {v:.2f}"),
    "cust_order_count_prior": ("NEW_CUSTOMER", "Customer has {v:.0f} prior orders"),
    "sr_nosale_rate_prior": ("SR_NO_SALE_HISTORY", "SR no-sale rate {v:.2f}"),
    "cust_nosale_rate_prior": ("CUSTOMER_NO_SALE_HISTORY", "Customer no-sale rate {v:.2f}"),
    "sr_last_order_gap_min": ("RAPID_SEQUENCE", "Only {v:.1f} min since SR's last order"),
    "bonus_ratio": ("BONUS_SPIKE", "Bonus/unit ratio {v:.2f}"),
}


@lru_cache(maxsize=1)
def get_redis():
    try:
        return redis.from_url(
            settings.redis_url, decode_responses=False,
            socket_connect_timeout=0.1, socket_timeout=0.1,
        )
    except Exception:
        return None


def warmup() -> None:
    """Prime Redis, model artifact and feature code so the first request is not slow."""
    r = get_redis()
    try:
        if r:
            r.ping()
    except Exception:
        pass
    context = {"sr_id": "__warmup__", "customer_id": "__warmup__",
               "ip": "", "lat": 0.0, "lon": 0.0}
    features = compute_online_features({"product_list": []}, context, r)
    frame = pd.DataFrame([features])[FEATURE_COLUMNS]
    if settings.model_path.exists():
        artifact = load_artifact()
        artifact["model"].predict(frame, num_iteration=artifact["model"].best_iteration)


def _rule_reasons(features: dict, context: dict, r) -> list[dict]:
    out = []

    def add(code, detail, weight):
        out.append({"code": code, "detail": detail, "weight": float(weight)})

    if features["sr_travel_speed_kmh"] > 300:
        add("IMPOSSIBLE_TRAVEL", f"{features['sr_travel_speed_kmh']:.0f} km/h implied travel", 0.35)
    if features["sr_orders_1h"] >= 5:
        add("VELOCITY_BURST", f"{features['sr_orders_1h']:.0f} orders in 1h", 0.30)
    if features["sr_coord_reuse"] >= 2:
        add("COORD_REUSE", f"{features['sr_coord_reuse']:.0f} prior orders at this GPS point", 0.28)
    if features["sr_centroid_dist_km"] > 50:
        add("GEO_OUTLIER", f"{features['sr_centroid_dist_km']:.1f} km from SR territory", 0.22)
    if features["revise_count"] >= 2:
        add("HIGH_REVISION", f"{features['revise_count']:.0f} revisions", 0.25)
    if features["max_discount_ratio"] > 0.15:
        add("DISCOUNT_SPIKE", f"discount ratio {features['max_discount_ratio']:.2f}", 0.20)
    if features["cust_order_count_prior"] == 0 and features["order_value"] > 500:
        add("NEW_CUSTOMER_HIGH_VALUE", f"first order, value {features['order_value']:.0f}", 0.18)
    if features["deliverable_gap"] > 0.15:
        add("VALUE_MISMATCH", f"gap {features['deliverable_gap']:.2f}", 0.20)

    ip = context.get("ip")
    if r and ip:
        try:
            owners = r.scard(f"ip:{ip}:owners")
            recent = r.zcount(f"ip:{ip}:recent", time.time() - 3600, time.time())
            if owners >= 2:
                add("IP_SHARED", f"IP used by {owners} SRs", 0.30)
            if recent >= 5:
                add("IP_VELOCITY", f"{recent} orders from IP in 1h", 0.25)
        except Exception:
            pass
    return out


def _merge_reasons(rules: list[dict], model_reasons: list[dict], features: dict) -> list[dict]:
    merged = {r["code"]: dict(r) for r in rules}
    for item in model_reasons:
        if item["contribution"] <= 0:
            continue
        code, template = FEATURE_REASON.get(
            item["feature"], ("MODEL_SIGNAL", "Model signal: " + item["feature"]))
        try:
            detail = template.format(v=features.get(item["feature"], 0))
        except (KeyError, IndexError, ValueError):
            detail = template
        if code not in merged:
            merged[code] = {"code": code, "detail": detail, "weight": item["weight"] * 0.5}
    values = list(merged.values())
    total = sum(v["weight"] for v in values) or 1.0
    for v in values:
        v["weight"] = round(v["weight"] / total, 4)
    return sorted(values, key=lambda v: -v["weight"])[:5]


def check_order(payload: dict, context: dict, include_features: bool = False) -> dict:
    start = time.perf_counter()
    db.init_db()
    r = get_redis()
    try:
        features = compute_online_features(payload, context, r)
    except Exception:
        features = compute_online_features(payload, context, None)

    frame = pd.DataFrame([features])[FEATURE_COLUMNS]
    rules = _rule_reasons(features, context, r)

    rule_score = min(1.0, sum(x["weight"] for x in rules))
    if settings.model_path.exists():
        artifact = load_artifact()
        model = artifact["model"]
        model_score = float(model.predict(frame, num_iteration=model.best_iteration)[0])
        model_reasons = explain(frame, artifact)
        version, flag_threshold = artifact["version"], float(artifact["threshold"])
    else:
        model_score = 0.0
        model_reasons, version, flag_threshold = [], "rules-only", settings.threshold_flag

    # Hard signals (impossible travel, shared IP, geo outlier) must be able to flag
    # even when the weakly-labelled model predicts a low no-sale probability.
    score = max(model_score, rule_score)

    reasons = _merge_reasons(rules, model_reasons, features)
    block_threshold = settings.threshold_block
    if settings.shadow_mode:
        decision = "ALLOW"
        would_be = "BLOCK" if block_threshold <= score else ("FLAG" if score >= flag_threshold else "ALLOW")
    else:
        would_be = None
        decision = "BLOCK" if settings.block_enabled and score >= block_threshold else (
            "FLAG" if score >= flag_threshold else "ALLOW")

    db.log_check(decision, score, version)
    if decision in ("FLAG", "BLOCK") or (would_be in ("FLAG", "BLOCK")):
        db.add_alert({
            "order_id": payload.get("invoice_no") or f"live-{int(time.time()*1000)}",
            "sr_id": context.get("sr_id"), "cust_id": context.get("customer_id") or payload.get("order_from_id"),
            "risk_score": score, "decision": would_be or decision, "reasons": reasons,
            "lat": context.get("lat"), "lon": context.get("lon"), "ip": context.get("ip"),
        })
    result = {
        "decision": decision,
        "would_be": would_be,
        "risk_score": round(score, 4),
        "model_score": round(model_score, 4),
        "rule_score": round(rule_score, 4),
        "risk_band": "high" if score >= 0.75 else ("medium" if score >= flag_threshold else "low"),
        "reasons": reasons,
        "model_version": version,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "shadow_mode": settings.shadow_mode,
    }
    if include_features:
        result["features"] = features
    return result


def record_order(payload: dict, context: dict, status: int = 0, order_id: str | None = None) -> dict:
    db.init_db()
    order = _payload_order(payload)
    record = {
        "order_id": order_id or payload.get("invoice_no") or f"live-{int(time.time()*1000)}",
        "sr_id": str(context.get("sr_id") or payload.get("order_from_id") or "unknown"),
        "cust_id": str(context.get("customer_id") or payload.get("order_from_id") or "unknown"),
        "order_value": order["order_value"],
        "lat": context.get("lat") or 0,
        "lon": context.get("lon") or 0,
        "status": status,
        "ts": time.time(),
        "ip": context.get("ip"),
        "payload": {"order": payload, "context": context},
    }
    db.add_order_event(record)
    update_feature_store(record, get_redis())
    return record
