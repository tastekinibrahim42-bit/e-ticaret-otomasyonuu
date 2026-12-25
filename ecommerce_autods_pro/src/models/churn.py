"""Müşteri terk (churn) tahmini: zaman dışı (out-of-time) doğrulama.

Veri sızıntısı önlemi: öznitelikler yalnızca kesim tarihinden ÖNCEKİ işlemlerden,
hedef yalnızca kesim tarihinden SONRAKİ pencereden üretilir. Eğitim ve test
farklı kesim tarihleri kullanır; test etiket penceresi eğitimde hiç görülmez.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, mean_absolute_error,
    precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import settings

FEATURES = [
    "recency_gun", "frequency", "monetary", "ortalama_sepet", "musteri_yasi_gun",
    "urun_cesidi", "son90_ciro", "son90_fatura", "ort_alisveris_araligi", "iptal_fatura",
]
FEATURE_LABELS = {
    "recency_gun": "Son alışverişten beri geçen gün", "frequency": "Fatura sayısı",
    "monetary": "Toplam harcama", "ortalama_sepet": "Ortalama sepet tutarı",
    "musteri_yasi_gun": "Müşteri yaşı (gün)", "urun_cesidi": "Ürün çeşidi",
    "son90_ciro": "Son 90 gün harcama", "son90_fatura": "Son 90 gün fatura",
    "ort_alisveris_araligi": "Ortalama alışveriş aralığı (gün)", "iptal_fatura": "İptal fatura sayısı",
}


def build_snapshot(sales: pd.DataFrame, cancellations: pd.DataFrame | None, cutoff: pd.Timestamp,
                   horizon_days: int, active_days: int = 365) -> pd.DataFrame:
    """Kesim tarihindeki müşteri öznitelikleri ve sonraki penceredeki hedefler."""
    data = sales[sales["musteri_id"].notna()]
    obs = data[data["tarih"] < cutoff]
    future = data[(data["tarih"] >= cutoff) & (data["tarih"] < cutoff + pd.Timedelta(days=horizon_days))]
    snap = obs.groupby("musteri_id").agg(
        son=("tarih", "max"), ilk=("tarih", "min"), frequency=("fatura_no", "nunique"),
        monetary=("tutar", "sum"), urun_cesidi=("stok_kodu", "nunique"),
    )
    snap["recency_gun"] = (cutoff - snap["son"]).dt.days
    snap["musteri_yasi_gun"] = (cutoff - snap["ilk"]).dt.days
    snap["ortalama_sepet"] = snap["monetary"] / snap["frequency"]
    snap["ort_alisveris_araligi"] = snap["musteri_yasi_gun"] / snap["frequency"]
    recent = obs[obs["tarih"] >= cutoff - pd.Timedelta(days=90)].groupby("musteri_id").agg(
        son90_ciro=("tutar", "sum"), son90_fatura=("fatura_no", "nunique"))
    snap = snap.join(recent).fillna({"son90_ciro": 0.0, "son90_fatura": 0})
    if cancellations is not None and len(cancellations):
        canc = cancellations[cancellations["musteri_id"].notna() & (cancellations["tarih"] < cutoff)]
        snap = snap.join(canc.groupby("musteri_id")["fatura_no"].nunique().rename("iptal_fatura"))
    if "iptal_fatura" not in snap:
        snap["iptal_fatura"] = 0
    snap["iptal_fatura"] = snap["iptal_fatura"].fillna(0)
    snap = snap[snap["recency_gun"] <= active_days]
    spend = future.groupby("musteri_id")["tutar"].sum()
    snap["gelecek_ciro"] = spend.reindex(snap.index).fillna(0.0)
    snap["churn"] = (snap["gelecek_ciro"] <= 0).astype(int)
    return snap.drop(columns=["son", "ilk"]).reset_index()


def _candidates() -> dict:
    rs = settings.RANDOM_STATE
    return {
        "Lojistik Regresyon (temel model)": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=rs)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=rs, n_jobs=-1),
        "Gradient Boosting (HistGB)": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=4, random_state=rs),
    }


def _auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 500) -> tuple[float, float]:
    rng = np.random.default_rng(settings.RANDOM_STATE)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], y_prob[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def train_evaluate(sales: pd.DataFrame, cancellations: pd.DataFrame | None, train_cutoff: pd.Timestamp,
                   test_cutoff: pd.Timestamp, horizon_days: int) -> dict:
    """Modelleri eğitim kesiminde eğitir, daha geç bir kesimde test eder."""
    train = build_snapshot(sales, cancellations, train_cutoff, horizon_days)
    test = build_snapshot(sales, cancellations, test_cutoff, horizon_days)
    x_train = np.log1p(train[FEATURES].clip(lower=0))
    x_test = np.log1p(test[FEATURES].clip(lower=0))
    y_train, y_test = train["churn"].to_numpy(), test["churn"].to_numpy()

    rows, probs, fitted = [], {}, {}
    for name, model in _candidates().items():
        model.fit(x_train, y_train)
        prob = model.predict_proba(x_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        low, high = _auc_ci(y_test, prob)
        rows.append({
            "model": name, "roc_auc": float(roc_auc_score(y_test, prob)), "auc_ci_alt": low, "auc_ci_ust": high,
            "pr_auc": float(average_precision_score(y_test, prob)),
            "accuracy": float(accuracy_score(y_test, pred)), "precision": float(precision_score(y_test, pred)),
            "recall": float(recall_score(y_test, pred)), "f1": float(f1_score(y_test, pred)),
        })
        probs[name], fitted[name] = prob, model
    # Tek değişkenli referans: yalnızca recency ile sıralama
    rows.append({"model": "Yalnız recency (kural tabanlı referans)",
                 "roc_auc": float(roc_auc_score(y_test, test["recency_gun"])),
                 "pr_auc": float(average_precision_score(y_test, test["recency_gun"]))})
    metrics = pd.DataFrame(rows)
    best = metrics.dropna(subset=["f1"]).sort_values("roc_auc", ascending=False).iloc[0]["model"]
    best_model = fitted[best]
    fpr, tpr, _ = roc_curve(y_test, probs[best])

    if hasattr(best_model, "feature_importances_"):
        importance = best_model.feature_importances_
    else:
        from sklearn.inspection import permutation_importance
        importance = permutation_importance(best_model, x_test, y_test, n_repeats=5, scoring="roc_auc",
                                            random_state=settings.RANDOM_STATE).importances_mean
    importance = np.clip(importance, 0, None)
    imp = pd.DataFrame({"ozellik": [FEATURE_LABELS[f] for f in FEATURES],
                        "onem": importance / max(importance.sum(), 1e-12)}).sort_values("onem", ascending=False)

    # RFM/harcama tahmini: gelecek dönem cirosu (regresyon)
    reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4,
                                        random_state=settings.RANDOM_STATE)
    reg.fit(x_train, np.log1p(train["gelecek_ciro"]))
    pred_spend = np.expm1(reg.predict(x_test)).clip(min=0)
    naive = test["monetary"] / (test["musteri_yasi_gun"].clip(lower=30)) * horizon_days
    rho = stats.spearmanr(test["gelecek_ciro"], pred_spend)
    rho_naive = stats.spearmanr(test["gelecek_ciro"], naive)
    spend = {
        "r2_log": float(r2_score(np.log1p(test["gelecek_ciro"]), np.log1p(pred_spend))),
        "mae": float(mean_absolute_error(test["gelecek_ciro"], pred_spend)),
        "mae_naif": float(mean_absolute_error(test["gelecek_ciro"], naive)),
        "spearman": float(rho.statistic), "spearman_naif": float(rho_naive.statistic),
        "medyan_gercek": float(test["gelecek_ciro"].median()),
    }
    scored = test[["musteri_id", "recency_gun", "frequency", "monetary", "churn"]].copy()
    scored["churn_olasiligi"] = probs[best]
    scored["tahmini_gelecek_ciro"] = pred_spend
    scored["risk_grubu"] = pd.cut(scored["churn_olasiligi"], [-0.01, 0.35, 0.65, 1.01],
                                  labels=["Düşük risk", "Orta risk", "Yüksek risk"]).astype(str)
    return {
        "metrics": metrics, "importance": imp, "scored": scored, "best_model": best,
        "roc": pd.DataFrame({"fpr": fpr, "tpr": tpr}), "spend": spend,
        "info": {
            "egitim_kesim": str(train_cutoff.date()), "test_kesim": str(test_cutoff.date()),
            "pencere_gun": horizon_days, "egitim_n": int(len(train)), "test_n": int(len(test)),
            "egitim_churn_orani": float(y_train.mean()), "test_churn_orani": float(y_test.mean()),
            "ozellikler": [FEATURE_LABELS[f] for f in FEATURES],
            "parametreler": {
                "Lojistik Regresyon": "StandardScaler + L2, class_weight=balanced, max_iter=2000",
                "Random Forest": "300 ağaç, max_depth=8, min_samples_leaf=5, class_weight=balanced",
                "Gradient Boosting (HistGB)": "200 iterasyon, öğrenme oranı 0,05, max_depth=4",
            },
        },
    }
