import numpy as np
import pandas as pd


def build_labels(features: pd.DataFrame, orders: pd.DataFrame, include_rules: bool = True):
    """Weak labels: delivered=0, no-sale=1, pending=unlabeled (optionally rule-seeded)."""
    status = orders["status"].to_numpy()
    y = np.full(len(status), np.nan)
    w = np.zeros(len(status), dtype=float)

    y[status == 1] = 0.0
    w[status == 1] = 1.0
    y[status == 2] = 1.0
    w[status == 2] = 1.0

    if include_rules:
        # Conservative thresholds: coarse GPS makes coord reuse >=2 common and legit,
        # so only extreme values seed a pending order as suspicious.
        strong = (
            (features["revise_count"].to_numpy() >= 3)
            | (features["sr_travel_speed_kmh"].to_numpy() > 1000)
            | (features["deliverable_gap"].to_numpy() > 0.5)
            | (features["sr_coord_reuse"].to_numpy() >= 20)
        )
        seed = np.isnan(y) & strong
        y[seed] = 1.0
        w[seed] = 0.3

    mask = np.isfinite(y) & (w > 0)
    return (
        pd.Series(y[mask], index=features.index[mask]),
        pd.Series(w[mask], index=features.index[mask]),
        mask,
    )
