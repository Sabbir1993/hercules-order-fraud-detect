import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_COLUMNS = [
    "order_id", "order_type", "customer_id", "order_placed_by", "order_date",
    "delivery_date", "order_value", "delivarable_value", "source_app", "order_status",
    "no_sales_reason", "order_revise_count", "product_id", "product_type", "order_unit",
    "discount", "bonus_product_id", "bonus_unit", "order_lat", "order_lon",
]


def template_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=SAMPLE_COLUMNS)


def sample_frame(path: str | Path | None = None, nrows: int = 12) -> pd.DataFrame:
    source = Path(path) if path else Path(r"D:\OneDrive - Software Shop Ltd\Desktop\order_data_qg.csv")
    if source.exists():
        df = pd.read_csv(source, dtype=str, nrows=nrows, na_values=["\\N"])
        return df[[c for c in SAMPLE_COLUMNS if c in df.columns]]
    return template_frame()


def _timestamp(order_id: str, date_str: str) -> pd.Timestamp:
    # QG-<epoch microseconds> is embedded in every order id
    m = re.search(r"(\d{13,})", str(order_id))
    if m:
        value = int(m.group(1))
        for divisor in (1e6, 1e3, 1.0):
            seconds = value / divisor
            if 1_000_000_000 < seconds < 2_000_000_000:
                return pd.Timestamp(datetime.fromtimestamp(seconds))
    return pd.to_datetime(date_str, errors="coerce")


def load_orders(path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["\\N"], dtype=str, low_memory=False)
    for col in (
        "order_value", "delivarable_value", "order_revise_count", "order_unit",
        "discount", "bonus_unit", "order_lat", "order_lon",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["sr_id"] = df["order_placed_by"].astype(str)
    df["cust_id"] = df["customer_id"].astype(str)

    grouped = df.groupby("order_id", sort=False)
    orders = grouped.agg(
        sr_id=("sr_id", "first"),
        cust_id=("cust_id", "first"),
        order_date=("order_date", "first"),
        delivery_date=("delivery_date", "first"),
        order_value=("order_value", "first"),
        deliverable_value=("delivarable_value", "first"),
        order_status=("order_status", "first"),
        no_sales_reason=("no_sales_reason", "first"),
        revise_count=("order_revise_count", "max"),
        order_type=("order_type", "first"),
        lat=("order_lat", "first"),
        lon=("order_lon", "first"),
        n_lines=("order_id", "size"),
        total_units=("order_unit", "sum"),
        max_discount=("discount", "max"),
        bonus_units=("bonus_unit", "sum"),
        n_products=("product_id", "nunique"),
    ).reset_index()

    orders["ts"] = [_timestamp(i, d) for i, d in zip(orders.order_id, orders.order_date)]
    orders["status"] = pd.to_numeric(orders.order_status, errors="coerce").fillna(0).astype(int)
    for col in ("lat", "lon", "order_value", "deliverable_value", "revise_count",
                "n_lines", "total_units", "max_discount", "bonus_units", "n_products"):
        orders[col] = orders[col].fillna(0)
    return orders.sort_values("ts").reset_index(drop=True)
