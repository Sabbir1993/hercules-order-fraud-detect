import math
import time

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "order_value", "log_order_value", "deliverable_gap", "n_lines", "total_units",
    "n_products", "max_discount_ratio", "bonus_ratio", "revise_count",
    "hour", "day_of_week", "day_of_month", "end_month_gap", "is_weekend",
    "sr_order_count_prior", "sr_orders_1h", "sr_orders_1d", "sr_value_mean_prior",
    "sr_nosale_rate_prior", "sr_centroid_dist_km", "sr_last_order_gap_min",
    "sr_travel_speed_kmh", "sr_coord_reuse",
    "cust_order_count_prior", "cust_nosale_rate_prior", "cust_age_days",
    "cust_sr_count_prior", "cust_centroid_dist_km",
]

NS_MIN = 60 * 1_000_000_000
NS_HOUR = 3600 * 1_000_000_000
NS_DAY = 86400 * 1_000_000_000


def _ns(values) -> np.ndarray:
    return pd.to_datetime(values).to_numpy(dtype="datetime64[ns]").astype("int64")


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _prior_count(times: np.ndarray, window_ns: int) -> np.ndarray:
    out = np.zeros(len(times), dtype=float)
    for i in range(1, len(times)):
        left = np.searchsorted(times[:i], times[i] - window_ns, side="right")
        out[i] = i - left
    return out


def _prior_rates(status: np.ndarray) -> np.ndarray:
    resolved = np.isin(status, [1, 2]).astype(float)
    nosale = (status == 2).astype(float)
    r = np.cumsum(resolved) - resolved
    ns = np.cumsum(nosale) - nosale
    return np.where(r > 0, ns / np.maximum(r, 1), 0.0)


def _order_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    value = df["order_value"].clip(lower=0)
    f["order_value"] = value
    f["log_order_value"] = np.log1p(value)
    f["deliverable_gap"] = ((df["order_value"] - df["deliverable_value"])
                            / df["order_value"].replace(0, np.nan)).fillna(0).clip(-1, 1)
    f["n_lines"] = df["n_lines"]
    f["total_units"] = df["total_units"]
    f["n_products"] = df["n_products"]
    f["max_discount_ratio"] = (df["max_discount"] / df["order_value"].replace(0, np.nan)).fillna(0).clip(0, 1)
    f["bonus_ratio"] = (df["bonus_units"] / df["total_units"].replace(0, np.nan)).fillna(0).clip(0, 5)
    f["revise_count"] = df["revise_count"]
    ts = pd.to_datetime(df["ts"])
    f["hour"] = ts.dt.hour.fillna(0)
    f["day_of_week"] = ts.dt.dayofweek.fillna(0)
    f["day_of_month"] = ts.dt.day.fillna(0)
    f["end_month_gap"] = (ts.dt.days_in_month - ts.dt.day).fillna(0)
    f["is_weekend"] = (f["day_of_week"] >= 5).astype(float)
    return f


def build_offline_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time features: every row only sees orders strictly before it."""
    df = orders.reset_index(drop=True)
    times = _ns(df["ts"])
    lat_all = df["lat"].to_numpy(dtype=float)
    lon_all = df["lon"].to_numpy(dtype=float)
    val_all = df["order_value"].to_numpy(dtype=float)
    status_all = df["status"].to_numpy(dtype=int)
    f = _order_features(df)

    for col in FEATURE_COLUMNS:
        if col not in f:
            f[col] = 0.0

    group_columns = ["sr_order_count_prior", "sr_orders_1h", "sr_orders_1d", "sr_value_mean_prior", "sr_nosale_rate_prior", "sr_centroid_dist_km", "sr_last_order_gap_min", "sr_travel_speed_kmh", "sr_coord_reuse", "cust_order_count_prior", "cust_nosale_rate_prior", "cust_age_days", "cust_sr_count_prior", "cust_centroid_dist_km"]
    arrays = {c: np.zeros(len(df)) for c in group_columns}

    for _, idx in df.groupby("sr_id").groups.items():
        ix = np.asarray(idx, dtype=int)
        t = times[ix]
        val = val_all[ix]
        status = status_all[ix]
        lat, lon = lat_all[ix], lon_all[ix]
        m = len(ix)
        prior = np.arange(m, dtype=float)

        arrays["sr_order_count_prior"][ix] = prior
        arrays["sr_orders_1h"][ix] = _prior_count(t, NS_HOUR)
        arrays["sr_orders_1d"][ix] = _prior_count(t, NS_DAY)
        arrays["sr_value_mean_prior"][ix] = np.where(
            prior > 0, (np.cumsum(val) - val) / np.maximum(prior, 1), 0.0)
        arrays["sr_nosale_rate_prior"][ix] = _prior_rates(status)

        cum_lat, cum_lon = np.cumsum(lat), np.cumsum(lon)
        c_lat = np.where(prior > 0, (cum_lat - lat) / np.maximum(prior, 1), lat)
        c_lon = np.where(prior > 0, (cum_lon - lon) / np.maximum(prior, 1), lon)
        arrays["sr_centroid_dist_km"][ix] = haversine(lat, lon, c_lat, c_lon)

        gap = np.zeros(m)
        dist = np.zeros(m)
        speed = np.zeros(m)
        if m > 1:
            gap[1:] = np.diff(t) / NS_MIN
            dist[1:] = haversine(lat[1:], lon[1:], lat[:-1], lon[:-1])
            speed[1:] = np.divide(dist[1:], gap[1:] / 60,
                                  out=np.zeros(m - 1), where=gap[1:] > 0)
        arrays["sr_last_order_gap_min"][ix] = gap
        arrays["sr_travel_speed_kmh"][ix] = speed

        # vectorized pairwise distance matrix avoids a Python loop per order
        d = haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
        reuse = np.tril((d < 0.05).astype(float), k=-1).sum(axis=1)
        arrays["sr_coord_reuse"][ix] = reuse

    for _, idx in df.groupby("cust_id").groups.items():
        ix = np.asarray(idx, dtype=int)
        t = times[ix]
        status = status_all[ix]
        lat, lon = lat_all[ix], lon_all[ix]
        m = len(ix)
        prior = np.arange(m, dtype=float)

        arrays["cust_order_count_prior"][ix] = prior
        arrays["cust_nosale_rate_prior"][ix] = _prior_rates(status)
        arrays["cust_age_days"][ix] = (t - t[0]) / NS_DAY

        seen, distinct = set(), np.zeros(m)
        for i in range(m):
            distinct[i] = len(seen)
            seen.add(df["sr_id"].iat[ix[i]])
        arrays["cust_sr_count_prior"][ix] = distinct

        cum_lat, cum_lon = np.cumsum(lat), np.cumsum(lon)
        c_lat = np.where(prior > 0, (cum_lat - lat) / np.maximum(prior, 1), lat)
        c_lon = np.where(prior > 0, (cum_lon - lon) / np.maximum(prior, 1), lon)
        arrays["cust_centroid_dist_km"][ix] = haversine(lat, lon, c_lat, c_lon)

    for c in group_columns:
        f[c] = arrays[c]

    f = f[FEATURE_COLUMNS].replace([np.inf, -np.inf], 0).fillna(0).astype(float)
    return f


def _redis_hash(r, key: str) -> dict:
    raw = r.hgetall(key) if r else {}
    out = {}
    for k, v in raw.items():
        k = k.decode() if isinstance(k, bytes) else k
        v = v.decode() if isinstance(v, bytes) else v
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            pass
    return out


def _payload_order(payload: dict) -> dict:
    products = payload.get("product_list") or []
    units = [float(p.get("unit") or 0) for p in products]
    value = sum(float(p.get("trade_price") or 0) * u for p, u in zip(products, units))
    discount = max([float(p.get("custom_discount") or 0) for p in products] or [0.0])
    bonus = sum(float(b.get("unit") or 0) for p in products for b in (p.get("bonus_product") or []))
    return {
        "order_value": value,
        "n_lines": len(products),
        "total_units": sum(units),
        "n_products": len({str(p.get("product_id")) for p in products}),
        "max_discount": discount,
        "bonus_units": bonus,
        "revise_count": float(payload.get("order_revise_count") or 0),
        "deliverable_value": float(payload.get("delivarable_value") or payload.get("deliverable_value") or value),
    }


def compute_online_features(payload: dict, context: dict, r=None) -> dict:
    """Same feature vector as offline, read from Redis profiles + request context."""
    order = _payload_order(payload)
    sr_id = str(context.get("sr_id") or payload.get("order_from_id") or "unknown")
    cust_id = str(context.get("customer_id") or payload.get("order_from_id") or "unknown")
    lat = float(context.get("lat") or 0)
    lon = float(context.get("lon") or 0)
    now = pd.Timestamp.now()
    ts = time.time()  # naive Timestamp.timestamp() shifts by local UTC offset

    sr = _redis_hash(r, f"sr:{sr_id}:profile")
    cust = _redis_hash(r, f"cust:{cust_id}:profile")
    sr_count, cust_count = sr.get("count", 0), cust.get("count", 0)
    sr_last_ts = sr.get("last_ts", 0)
    last_lat, last_lon = sr.get("last_lat", lat), sr.get("last_lon", lon)

    value = order["order_value"]
    dist_prev = float(haversine(lat, lon, last_lat, last_lon)) if sr_last_ts else 0.0
    gap_min = max((ts - sr_last_ts) / 60, 0) if sr_last_ts else 0.0
    speed = dist_prev / (gap_min / 60) if gap_min > 0 else 0.0
    c_lat = sr.get("sum_lat", 0) / sr_count if sr_count else lat
    c_lon = sr.get("sum_lon", 0) / sr_count if sr_count else lon
    cc_lat = cust.get("sum_lat", 0) / cust_count if cust_count else lat
    cc_lon = cust.get("sum_lon", 0) / cust_count if cust_count else lon

    r1h = r.zcount(f"sr:{sr_id}:recent", ts - 3600, ts) if r else 0
    r1d = r.zcount(f"sr:{sr_id}:recent", ts - 86400, ts) if r else 0
    coord_reuse = int(r.get(f"coord:{round(lat, 4)}:{round(lon, 4)}") or 0) if r else 0
    cust_first = cust.get("first_ts", ts)
    srs = r.scard(f"cust:{cust_id}:srs") if r else 0

    features = {
        "order_value": value,
        "log_order_value": math.log1p(max(value, 0)),
        "deliverable_gap": (value - order["deliverable_value"]) / value if value else 0.0,
        "n_lines": order["n_lines"],
        "total_units": order["total_units"],
        "n_products": order["n_products"],
        "max_discount_ratio": order["max_discount"] / value if value else 0.0,
        "bonus_ratio": order["bonus_units"] / order["total_units"] if order["total_units"] else 0.0,
        "revise_count": order["revise_count"],
        "hour": now.hour,
        "day_of_week": now.dayofweek,
        "day_of_month": now.day,
        "end_month_gap": now.days_in_month - now.day,
        "is_weekend": float(now.dayofweek >= 5),
        "sr_order_count_prior": sr_count,
        "sr_orders_1h": r1h,
        "sr_orders_1d": r1d,
        "sr_value_mean_prior": sr.get("sum_value", 0) / sr_count if sr_count else 0.0,
        "sr_nosale_rate_prior": sr.get("no_sale", 0) / sr["resolved"] if sr.get("resolved", 0) else 0.0,
        "sr_centroid_dist_km": float(haversine(lat, lon, c_lat, c_lon)),
        "sr_last_order_gap_min": gap_min,
        "sr_travel_speed_kmh": speed,
        "sr_coord_reuse": coord_reuse,
        "cust_order_count_prior": cust_count,
        "cust_nosale_rate_prior": cust.get("no_sale", 0) / cust["resolved"] if cust.get("resolved", 0) else 0.0,
        "cust_age_days": max((ts - cust_first) / 86400, 0),
        "cust_sr_count_prior": srs,
        "cust_centroid_dist_km": float(haversine(lat, lon, cc_lat, cc_lon)),
    }
    for key in features:
        if not np.isfinite(features[key]):
            features[key] = 0.0
    return features


def update_feature_store(record: dict, r) -> None:
    """Called after an order is placed: keeps online profiles current."""
    if not r:
        return
    sr_id, cust_id = str(record["sr_id"]), str(record["cust_id"])
    value = float(record.get("order_value") or 0)
    lat, lon = float(record.get("lat") or 0), float(record.get("lon") or 0)
    status = int(record.get("status") or 0)
    ts = float(record.get("ts") or pd.Timestamp.now().timestamp())
    member = f"{record.get('order_id') or 'order'}:{ts:.6f}"
    ip = str(record.get("ip") or "")

    pipe = r.pipeline()
    pipe.hincrby(f"sr:{sr_id}:profile", "count", 1)
    pipe.hincrbyfloat(f"sr:{sr_id}:profile", "sum_value", value)
    pipe.hincrbyfloat(f"sr:{sr_id}:profile", "sum_lat", lat)
    pipe.hincrbyfloat(f"sr:{sr_id}:profile", "sum_lon", lon)
    if status in (1, 2):
        pipe.hincrby(f"sr:{sr_id}:profile", "resolved", 1)
        if status == 2:
            pipe.hincrby(f"sr:{sr_id}:profile", "no_sale", 1)
    # Redis 3.x does not support multi-field HSET, so issue one command per field
    pipe.hset(f"sr:{sr_id}:profile", "last_ts", ts)
    pipe.hset(f"sr:{sr_id}:profile", "last_lat", lat)
    pipe.hset(f"sr:{sr_id}:profile", "last_lon", lon)
    pipe.zadd(f"sr:{sr_id}:recent", {member: ts})
    pipe.expire(f"sr:{sr_id}:recent", 172800)

    pipe.hincrby(f"cust:{cust_id}:profile", "count", 1)
    pipe.hincrbyfloat(f"cust:{cust_id}:profile", "sum_lat", lat)
    pipe.hincrbyfloat(f"cust:{cust_id}:profile", "sum_lon", lon)
    if status in (1, 2):
        pipe.hincrby(f"cust:{cust_id}:profile", "resolved", 1)
        if status == 2:
            pipe.hincrby(f"cust:{cust_id}:profile", "no_sale", 1)
    pipe.hsetnx(f"cust:{cust_id}:profile", "first_ts", ts)
    pipe.sadd(f"cust:{cust_id}:srs", sr_id)

    pipe.incr(f"coord:{round(lat, 4)}:{round(lon, 4)}")
    pipe.expire(f"coord:{round(lat, 4)}:{round(lon, 4)}", 604800)
    if ip:
        pipe.sadd(f"ip:{ip}:owners", sr_id)
        pipe.zadd(f"ip:{ip}:recent", {member: ts})
        pipe.expire(f"ip:{ip}:recent", 86400)
    pipe.execute()
