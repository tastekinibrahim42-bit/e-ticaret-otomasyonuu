"""IQR tabanlı aykırı değer işaretleme. Kayıt silinmez, yalnızca bayrak eklenir."""
from __future__ import annotations

import pandas as pd

from config import settings


def iqr_bounds(series: pd.Series, k: float = settings.IQR_MULTIPLIER) -> tuple[float, float]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return float("nan"), float("nan")
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def iqr_flag(series: pd.Series, k: float = settings.IQR_MULTIPLIER) -> pd.Series:
    """Alt/üst sınırın dışındaki değerler True. Eksik değerler False."""
    lower, upper = iqr_bounds(series, k)
    values = pd.to_numeric(series, errors="coerce")
    return ((values < lower) | (values > upper)).fillna(False)


def iqr_summary(series: pd.Series, k: float = settings.IQR_MULTIPLIER) -> dict:
    values = pd.to_numeric(series, errors="coerce").dropna()
    lower, upper = iqr_bounds(values, k)
    flags = (values < lower) | (values > upper)
    return {
        "n": int(len(values)), "alt_sinir": lower, "ust_sinir": upper,
        "aykiri_sayisi": int(flags.sum()),
        "aykiri_orani": float(flags.mean()) if len(values) else float("nan"),
    }
