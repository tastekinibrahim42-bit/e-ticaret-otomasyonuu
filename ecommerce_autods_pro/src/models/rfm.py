"""RFM tablosu, kural tabanlı segmentler ve K-Means kümeleme (gerçek işlem verisi)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import settings

SEGMENT_ORDER = ["Şampiyonlar", "Sadık Müşteriler", "Yeni / Potansiyel", "Riskli (Kazanılmalı)", "Kayıp / Uyuyan"]


def compute_rfm(sales: pd.DataFrame, reference_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Müşteri bazında Recency (gün), Frequency (fatura sayısı), Monetary (ciro)."""
    data = sales[sales["musteri_id"].notna()]
    ref = reference_date or (data["tarih"].max().normalize() + pd.Timedelta(days=1))
    rfm = data.groupby("musteri_id").agg(
        son_alisveris=("tarih", "max"), ilk_alisveris=("tarih", "min"),
        frequency=("fatura_no", "nunique"), monetary=("tutar", "sum"),
        urun_cesidi=("stok_kodu", "nunique"),
    ).reset_index()
    rfm["recency"] = (ref - rfm["son_alisveris"]).dt.days
    rfm["ortalama_sepet"] = rfm["monetary"] / rfm["frequency"]
    for col, labels in (("recency", [5, 4, 3, 2, 1]), ("frequency", [1, 2, 3, 4, 5]), ("monetary", [1, 2, 3, 4, 5])):
        rfm[f"{col[0]}_skor"] = pd.qcut(rfm[col].rank(method="first"), 5, labels=labels).astype(int)
    rfm["rfm_skor"] = rfm["r_skor"] + rfm["f_skor"] + rfm["m_skor"]
    rfm["segment"] = [assign_segment(r, f, m) for r, f, m in zip(rfm["r_skor"], rfm["f_skor"], rfm["m_skor"])]
    return rfm


def assign_segment(r: int, f: int, m: int) -> str:
    if r >= 4 and f >= 4 and m >= 4:
        return "Şampiyonlar"
    if r >= 3 and f >= 3:
        return "Sadık Müşteriler"
    if r >= 4 and f <= 2:
        return "Yeni / Potansiyel"
    if r <= 2 and f >= 3:
        return "Riskli (Kazanılmalı)"
    return "Kayıp / Uyuyan"


def _features(rfm: pd.DataFrame) -> np.ndarray:
    return np.log1p(rfm[["recency", "frequency", "monetary"]].clip(lower=0)).to_numpy()


def evaluate_k(rfm: pd.DataFrame, k_values=range(2, 9), sample: int = 3000) -> pd.DataFrame:
    """Her k için atalet (inertia) ve siluet skoru."""
    scaled = StandardScaler().fit_transform(_features(rfm))
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=settings.RANDOM_STATE, n_init=10).fit(scaled)
        sil = silhouette_score(scaled, model.labels_, sample_size=min(sample, len(scaled)),
                               random_state=settings.RANDOM_STATE)
        rows.append({"k": k, "inertia": float(model.inertia_), "silhouette": float(sil)})
    return pd.DataFrame(rows)


def fit_clusters(rfm: pd.DataFrame, k: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """K-Means etiketleri, 2B PCA koordinatları ve küme özeti."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(_features(rfm))
    model = KMeans(n_clusters=k, random_state=settings.RANDOM_STATE, n_init=10).fit(scaled)
    pca = PCA(n_components=2, random_state=settings.RANDOM_STATE)
    coords = pca.fit_transform(scaled)
    out = rfm.copy()
    out["kume_id"] = model.labels_
    out["pca_1"], out["pca_2"] = coords[:, 0], coords[:, 1]
    summary = out.groupby("kume_id").agg(
        musteri_sayisi=("musteri_id", "size"), ort_recency=("recency", "mean"),
        ort_frequency=("frequency", "mean"), ort_monetary=("monetary", "mean"),
        toplam_ciro=("monetary", "sum"),
    ).reset_index().sort_values("ort_monetary", ascending=False)
    names = {cid: f"Küme {i + 1}" for i, cid in enumerate(summary["kume_id"])}
    summary["kume"] = summary["kume_id"].map(names)
    out["kume"] = out["kume_id"].map(names)
    info = {
        "k": k, "pca_aciklanan_varyans": [float(v) for v in pca.explained_variance_ratio_],
        "silhouette": float(silhouette_score(scaled, model.labels_, sample_size=min(3000, len(scaled)),
                                             random_state=settings.RANDOM_STATE)),
    }
    return out, summary, info
