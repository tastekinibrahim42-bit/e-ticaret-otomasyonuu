"""Geçmiş satışlardan fiyat esnekliği tahmini ve gelir etkisi senaryosu.

Model: ürün bazında haftalık log(adet) = a + e * log(ortalama birim fiyat).
e (esneklik) fiyat %1 arttığında adetin yüzde kaç değiştiğini gösterir.
Maliyet ve rakip fiyat verisi yoktur; bu nedenle kâr değil gelir incelenir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def weekly_price_quantity(sales: pd.DataFrame) -> pd.DataFrame:
    data = sales.assign(hafta=sales["tarih"].dt.to_period("W").dt.start_time)
    weekly = data.groupby(["stok_kodu", "hafta"]).agg(adet=("adet", "sum"), ciro=("tutar", "sum")).reset_index()
    weekly["fiyat"] = weekly["ciro"] / weekly["adet"]
    return weekly[(weekly["adet"] > 0) & (weekly["fiyat"] > 0)]


def estimate_elasticities(weekly: pd.DataFrame, min_weeks: int = 20, min_price_cv: float = 0.05) -> pd.DataFrame:
    """Yeterli gözlemi ve fiyat değişkenliği olan ürünler için log-log eğim."""
    rows = []
    for code, grp in weekly.groupby("stok_kodu"):
        if len(grp) < min_weeks:
            continue
        log_p, log_q = np.log(grp["fiyat"].to_numpy()), np.log(grp["adet"].to_numpy())
        cv = grp["fiyat"].std() / grp["fiyat"].mean()
        if not np.isfinite(cv) or cv < min_price_cv:
            continue
        fit = stats.linregress(log_p, log_q)
        rows.append({"stok_kodu": code, "hafta_sayisi": len(grp), "fiyat_cv": float(cv),
                     "esneklik": float(fit.slope), "sabit": float(fit.intercept), "p": float(fit.pvalue),
                     "r2": float(fit.rvalue ** 2), "std_hata": float(fit.stderr),
                     "ort_fiyat": float(grp["fiyat"].mean()), "ort_haftalik_adet": float(grp["adet"].mean())})
    return pd.DataFrame(rows)


def backtest(weekly: pd.DataFrame, split_date: pd.Timestamp, min_weeks: int = 15) -> dict:
    """Esneklik modeli ile fiyatı kullanmayan referansın sonraki dönem adet tahmini."""
    train, test = weekly[weekly["hafta"] < split_date], weekly[weekly["hafta"] >= split_date]
    params = estimate_elasticities(train, min_weeks=min_weeks).set_index("stok_kodu")
    base = np.log(train["adet"]).groupby(train["stok_kodu"]).mean().rename("log_ort")
    test = test.join(params[["esneklik", "sabit"]], on="stok_kodu", how="inner").join(base, on="stok_kodu")
    if test.empty:
        return {"n": 0}
    actual = np.log(test["adet"])
    err_model = (actual - (test["sabit"] + test["esneklik"] * np.log(test["fiyat"]))).abs()
    err_base = (actual - test["log_ort"]).abs()
    by_product = pd.DataFrame({"model": err_model, "referans": err_base, "stok_kodu": test["stok_kodu"]}) \
        .groupby("stok_kodu").mean()
    wilcoxon = stats.wilcoxon(by_product["model"], by_product["referans"])
    return {
        "n": int(len(test)), "urun_sayisi": int(len(by_product)),
        "model_mae_log": float(err_model.mean()), "referans_mae_log": float(err_base.mean()),
        "iyilesme_orani": float(1 - err_model.mean() / err_base.mean()),
        "model_daha_iyi_urun_orani": float((by_product["model"] < by_product["referans"]).mean()),
        "wilcoxon_p": float(wilcoxon.pvalue), "ayrim_tarihi": str(split_date.date()),
    }


def revenue_scenarios(elasticities: pd.DataFrame, changes=(-0.20, -0.10, -0.05, 0.05, 0.10, 0.20)) -> pd.DataFrame:
    """Sabit esneklik varsayımıyla fiyat değişiminin gelir etkisi: (1+d)^(1+e) - 1."""
    sig = elasticities[(elasticities["p"] < 0.05) & (elasticities["esneklik"] < 0)]
    rows = []
    for delta in changes:
        effect = (1 + delta) ** (1 + sig["esneklik"]) - 1
        rows.append({"fiyat_degisimi": delta, "urun_sayisi": int(len(sig)),
                     "medyan_gelir_etkisi": float(effect.median()) if len(sig) else float("nan"),
                     "geliri_artan_urun_orani": float((effect > 0).mean()) if len(sig) else float("nan")})
    return pd.DataFrame(rows)


def recommend_direction(elasticity: float, p: float) -> str:
    """Gelir açısından yön önerisi. Kâr için maliyet verisi gerekir."""
    if not np.isfinite(elasticity) or p >= 0.05:
        return "Belirsiz (esneklik anlamlı değil)"
    if elasticity < -1:
        return "Fiyat düşürmek geliri artırır (esnek talep)"
    if elasticity < 0:
        return "Fiyat artırmak geliri artırır (esnek olmayan talep)"
    return "Beklenmeyen yön (pozitif esneklik)"
