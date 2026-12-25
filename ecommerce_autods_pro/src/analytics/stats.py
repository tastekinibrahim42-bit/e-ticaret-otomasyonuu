"""Tekrar kullanılan istatistik yardımcıları (korelasyon, grup testi, güven aralığı)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def describe_numeric(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"n": 0}
    return {
        "n": int(len(values)), "ortalama": float(values.mean()), "medyan": float(values.median()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
        "min": float(values.min()), "q1": float(values.quantile(0.25)),
        "q3": float(values.quantile(0.75)), "max": float(values.max()),
        "carpiklik": float(stats.skew(values)) if len(values) > 2 else float("nan"),
        "basiklik": float(stats.kurtosis(values)) if len(values) > 3 else float("nan"),
    }


def strength_label(value: float) -> str:
    """Korelasyon/etki büyüklüğü için sözel düzey (Cohen eşikleri)."""
    if value is None or math.isnan(value):
        return "hesaplanamadı"
    size = abs(value)
    if size < 0.10:
        return "yok denecek kadar zayıf"
    if size < 0.30:
        return "zayıf"
    if size < 0.50:
        return "orta"
    return "güçlü"


def correlation(x: pd.Series, y: pd.Series, method: str = "spearman") -> dict:
    """Korelasyon katsayısı, p değeri ve Fisher z ile %95 güven aralığı."""
    frame = pd.concat([pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")], axis=1).dropna()
    n = len(frame)
    if n < 10 or frame.iloc[:, 0].nunique() < 2 or frame.iloc[:, 1].nunique() < 2:
        return {"n": n, "r": float("nan"), "p": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "method": method, "yeterli": False}
    if method == "pearson":
        r, p = stats.pearsonr(frame.iloc[:, 0], frame.iloc[:, 1])
        se = 1 / math.sqrt(n - 3)
    else:
        r, p = stats.spearmanr(frame.iloc[:, 0], frame.iloc[:, 1])
        se = math.sqrt((1 + r * r / 2) / (n - 3))  # Bonett-Wright
    r = float(np.clip(r, -0.999999, 0.999999))
    z = math.atanh(r)
    return {"n": n, "r": r, "p": float(p), "ci_low": math.tanh(z - 1.96 * se),
            "ci_high": math.tanh(z + 1.96 * se), "method": method, "yeterli": True}


def kruskal_test(df: pd.DataFrame, value_col: str, group_col: str, min_group: int = 20) -> dict:
    """Kruskal-Wallis H testi ve epsilon-kare etki büyüklüğü."""
    data = df[[value_col, group_col]].dropna()
    sizes = data.groupby(group_col, observed=True).size()
    keep = sizes[sizes >= min_group].index
    data = data[data[group_col].isin(keep)]
    groups = [g[value_col].to_numpy() for _, g in data.groupby(group_col, observed=True)]
    if len(groups) < 2:
        return {"n": int(len(data)), "k": len(groups), "yeterli": False}
    h, p = stats.kruskal(*groups)
    n = len(data)
    return {"n": int(n), "k": len(groups), "H": float(h), "p": float(p),
            "epsilon2": float(h / (n - 1)), "yeterli": True}


def bootstrap_ci(values, statistic=np.mean, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.array([statistic(arr[i]) for i in idx])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def format_p(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "p hesaplanamadı"
    return "p < 0,001" if p < 0.001 else f"p = {p:.3f}".replace(".", ",")
