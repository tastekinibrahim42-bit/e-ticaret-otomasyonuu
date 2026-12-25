"""Etiketsiz anomali tespiti: Isolation Forest ve Autoencoder (MLP).

Veride dolandırıcılık etiketi yoktur. Çıktı yalnızca "olağandışı davranış profili"
olarak yorumlanır; dolandırıcılık veya kötüye kullanım iddiası taşımaz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

from config import settings

FEATURES = ["frequency", "monetary", "ortalama_sepet", "urun_cesidi", "ort_adet", "maks_fatura_tutari", "iptal_orani"]
FEATURE_LABELS = {
    "frequency": "Fatura sayısı", "monetary": "Toplam harcama", "ortalama_sepet": "Ortalama sepet",
    "urun_cesidi": "Ürün çeşidi", "ort_adet": "Satır başına ortalama adet",
    "maks_fatura_tutari": "En yüksek fatura tutarı", "iptal_orani": "İptal fatura oranı",
}


def build_behavior(sales: pd.DataFrame, cancellations: pd.DataFrame | None = None) -> pd.DataFrame:
    data = sales[sales["musteri_id"].notna()]
    invoice_total = data.groupby(["musteri_id", "fatura_no"])["tutar"].sum()
    beh = data.groupby("musteri_id").agg(
        frequency=("fatura_no", "nunique"), monetary=("tutar", "sum"),
        urun_cesidi=("stok_kodu", "nunique"), ort_adet=("adet", "mean"),
    )
    beh["ortalama_sepet"] = beh["monetary"] / beh["frequency"]
    beh["maks_fatura_tutari"] = invoice_total.groupby("musteri_id").max()
    cancel_n = 0
    if cancellations is not None and len(cancellations):
        cancel_n = cancellations[cancellations["musteri_id"].notna()].groupby("musteri_id")["fatura_no"].nunique()
        cancel_n = cancel_n.reindex(beh.index).fillna(0)
    beh["iptal_orani"] = cancel_n / (beh["frequency"] + cancel_n)
    return beh.reset_index()


def detect(behavior: pd.DataFrame, contamination: float = 0.05) -> tuple[pd.DataFrame, dict]:
    x = RobustScaler().fit_transform(np.log1p(behavior[FEATURES].clip(lower=0)))
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=settings.RANDOM_STATE)
    iso_flag = iso.fit_predict(x) == -1
    iso_score = -iso.decision_function(x)
    ae = MLPRegressor(hidden_layer_sizes=(8, 3, 8), activation="tanh", max_iter=600,
                      early_stopping=True, random_state=settings.RANDOM_STATE)
    ae.fit(x, x)
    recon = ((x - ae.predict(x)) ** 2).mean(axis=1)
    ae_threshold = float(np.quantile(recon, 1 - contamination))
    ae_flag = recon >= ae_threshold

    out = behavior.copy()
    out["iso_skor"], out["ae_hata"] = iso_score, recon
    out["iso_anomali"], out["ae_anomali"] = iso_flag, ae_flag
    out["durum"] = np.select(
        [iso_flag & ae_flag, iso_flag, ae_flag],
        ["İki yöntem de olağandışı", "Yalnız Isolation Forest", "Yalnız Autoencoder"], "Olağan")
    z = pd.DataFrame(x, columns=FEATURES)
    out["en_sapan_ozellik"] = z.abs().idxmax(axis=1).map(FEATURE_LABELS).to_numpy()
    both, either = int((iso_flag & ae_flag).sum()), int((iso_flag | ae_flag).sum())
    summary = {
        "musteri_sayisi": int(len(out)), "kontaminasyon": contamination,
        "iso_anomali": int(iso_flag.sum()), "ae_anomali": int(ae_flag.sum()),
        "ortak_anomali": both, "jaccard": float(both / either) if either else float("nan"),
        "ae_esik": ae_threshold, "ozellikler": [FEATURE_LABELS[f] for f in FEATURES],
        "parametreler": {"Isolation Forest": f"200 ağaç, contamination={contamination}",
                         "Autoencoder": "MLP 7-8-3-8-7, tanh, erken durdurma; eşik = hata dağılımının üst yüzdeliği"},
    }
    return out, summary
