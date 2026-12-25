"""Uçtan uca boru hattı: toplama -> temizleme -> analiz -> modeller -> araştırma soruları.

Web arayüzü bu modülü çağırmaz; yalnızca ürettiği dosyaları okur. Çıktılar
data/processed altına atomik olarak yazılır, bir aşama hata verirse eski dosyalar korunur.
"""
from __future__ import annotations

import logging
import time
import warnings

import numpy as np
import pandas as pd

from config import settings
from src.analytics import eda
from src.collectors.open_data import collect_open_sources, load_manifest, probe_marketplaces
from src.database import store
from src.models import anomaly, churn, recommender, rfm
from src.preprocessing.log import TransformationLog
from src.preprocessing.products import build_catalog
from src.preprocessing.transactions import clean_uci, load_uci_raw
from src.pricing import elasticity
from src.research import questions

logger = logging.getLogger("ticaretpulse.pipeline")
TRAIN_CUTOFF = pd.Timestamp("2010-12-09")
TEST_CUTOFF = pd.Timestamp("2011-06-09")
HORIZON_DAYS = 183
RECO_SPLIT = pd.Timestamp("2011-09-09")
ELASTICITY_SPLIT = pd.Timestamp("2011-06-06")


def _collected_at(manifest: dict) -> dict:
    latest: dict[str, str] = {}
    for info in manifest.get("files", {}).values():
        key, when = info["source"], info["downloaded_at"]
        latest[key] = max(latest.get(key, when), when)
    return latest


def stage_clean(log: TransformationLog) -> dict:
    manifest = load_manifest()
    uci = clean_uci(load_uci_raw(), log)
    sales, cancels = uci["sales"], uci["cancellations"]
    catalog = build_catalog(sales, log=log, collected_at=_collected_at(manifest))
    category = catalog.set_index("urun_id")["ana_kategori"]
    sales["ana_kategori"] = ("UK-" + sales["stok_kodu"]).map(category).astype("category")
    store.write_table(catalog, "urunler")
    store.write_table(sales, "islemler", settings.DATA_DIR / "interim")
    store.write_table(cancels, "iptaller", settings.DATA_DIR / "interim")
    synthetic_products = pd.read_csv(settings.DATA_DIR / "synthetic" / "simulated_products.csv")
    synthetic_tx = pd.read_csv(settings.DATA_DIR / "synthetic" / "ecommerce_transactions.csv")
    quality = {
        "islem": uci["quality"],
        "urun": {
            "toplam": int(len(catalog)), "pazaryeri": catalog["pazaryeri"].value_counts().to_dict(),
            "kaynak": catalog["veri_kaynagi"].value_counts().to_dict(),
            "eksik_oran": catalog.isna().mean().round(4).to_dict(),
            "fiyat_aykiri": int(catalog["fiyat_aykiri"].sum()),
            "diger_kategori_orani": float((catalog["ana_kategori"] == "Diğer").mean()),
        },
        "sentetik": {"urun": int(len(synthetic_products)), "islem": int(len(synthetic_tx))},
    }
    store.write_json(quality, settings.PROCESSED_DIR / "kalite.json")
    store.write_json(log.to_list(), settings.PROCESSED_DIR / "donusum_kaydi.json")
    return {"sales": sales, "cancels": cancels, "catalog": catalog, "quality": quality}


def stage_aggregates(sales: pd.DataFrame) -> dict:
    """Arayüzün filtreleyebileceği küçük özet tablolar."""
    data = sales.assign(ay=sales["tarih"].dt.to_period("M").dt.start_time, gun=sales["tarih"].dt.normalize())
    top_countries = data.groupby("ulke", observed=True)["tutar"].sum().nlargest(8).index
    data["ulke_grup"] = data["ulke"].astype(str).where(data["ulke"].isin(top_countries), "Diğer ülkeler")
    daily = data.groupby(["gun", "ana_kategori", "ulke_grup"], observed=True).agg(
        ciro=("tutar", "sum"), adet=("adet", "sum"), satir=("tutar", "size"),
        fatura=("fatura_no", "nunique")).reset_index()
    monthly = data.groupby("ay").agg(
        ciro=("tutar", "sum"), adet=("adet", "sum"), satir=("tutar", "size"), fatura=("fatura_no", "nunique"),
        musteri=("musteri_id", "nunique"), medyan_fiyat=("birim_fiyat", "median")).reset_index()
    store.write_table(daily, "uci_gunluk")
    store.write_table(monthly, "uci_aylik")

    base = settings.RAW_DIR / "olist"
    items = pd.read_parquet(base / "order_items.parquet", columns=["order_id", "product_id", "price"])
    orders = pd.read_parquet(base / "orders.parquet", columns=["order_id", "order_purchase_timestamp"])
    items = items.merge(orders, on="order_id")
    items["ay"] = items["order_purchase_timestamp"].dt.to_period("M").dt.start_time
    olist = items.groupby("ay").agg(ciro=("price", "sum"), adet=("price", "size"), satir=("price", "size"),
                                    medyan_fiyat=("price", "median")).reset_index()
    olist = olist[olist["satir"] >= 100]  # veri setinin başındaki ve sonundaki seyrek aylar hariç
    store.write_table(olist, "olist_aylik")
    return {"uci_aylik": monthly, "olist_aylik": olist}


def stage_models(sales: pd.DataFrame, cancels: pd.DataFrame, catalog: pd.DataFrame) -> dict:
    trained_at = store.now_iso()
    # RFM + K-Means
    table = rfm.compute_rfm(sales)
    k_eval = rfm.evaluate_k(table)
    usable = k_eval[k_eval["k"].between(3, 6)]
    best_k = int(usable.loc[usable["silhouette"].idxmax(), "k"])
    clustered, cluster_summary, cluster_info = rfm.fit_clusters(table, best_k)
    country = sales[sales["musteri_id"].notna()].groupby("musteri_id")["ulke"].agg(lambda s: s.mode().iloc[0])
    clustered["ulke"] = clustered["musteri_id"].map(country).astype(str)

    # Churn
    churn_out = churn.train_evaluate(sales, cancels, TRAIN_CUTOFF, TEST_CUTOFF, HORIZON_DAYS)
    # Anomali
    behavior = anomaly.build_behavior(sales, cancels)
    flagged, anomaly_summary = anomaly.detect(behavior)

    customers = clustered.merge(
        churn_out["scored"][["musteri_id", "churn_olasiligi", "risk_grubu", "tahmini_gelecek_ciro"]],
        on="musteri_id", how="left").merge(
        flagged[["musteri_id", "iso_skor", "ae_hata", "durum", "en_sapan_ozellik", "ort_adet",
                 "maks_fatura_tutari", "iptal_orani"]], on="musteri_id", how="left")
    store.write_table(customers, "musteriler")
    store.write_table(k_eval, "kmeans_k")
    store.write_table(cluster_summary, "kume_ozet")
    store.write_table(churn_out["roc"], "churn_roc")
    store.write_table(churn_out["metrics"], "churn_metrikler")
    store.write_table(churn_out["importance"], "churn_onem")

    # Öneri
    train, test = sales[sales["tarih"] < RECO_SPLIT], sales[sales["tarih"] >= RECO_SPLIT]
    rules, rule_info = recommender.mine_rules(train)
    validation = recommender.validate_rules(rules, test)
    cf = recommender.evaluate_recommenders(train, test)
    names = catalog.set_index("urun_id")["urun_adi"]

    def label(codes: str) -> str:
        return " + ".join(str(names.get("UK-" + c, c)).title() for c in codes.split(" + "))

    rules_out = rules.drop(columns=["antecedents", "consequents"]).head(500).copy()
    rules_out["oncul_ad"] = rules_out["oncul"].map(label)
    rules_out["ardil_ad"] = rules_out["ardil"].map(label)
    store.write_table(rules_out, "kurallar")

    # Fiyat esnekliği
    weekly = elasticity.weekly_price_quantity(sales)
    elas = elasticity.estimate_elasticities(weekly)
    elas["urun_adi"] = ("UK-" + elas["stok_kodu"]).map(names).astype("string").str.title()
    elas["ana_kategori"] = ("UK-" + elas["stok_kodu"]).map(catalog.set_index("urun_id")["ana_kategori"])
    elas["oneri"] = [elasticity.recommend_direction(e, p) for e, p in zip(elas["esneklik"], elas["p"])]
    backtest = elasticity.backtest(weekly, ELASTICITY_SPLIT)
    scenarios = elasticity.revenue_scenarios(elas)
    store.write_table(elas, "esneklik")
    store.write_table(scenarios, "esneklik_senaryo")
    negative_sig = (elas["p"] < 0.05) & (elas["esneklik"] < 0)
    elasticity_summary = {
        "urun_sayisi": int(len(elas)), "hafta_gozlem": int(elas["hafta_sayisi"].sum()),
        "medyan_esneklik": float(elas["esneklik"].median()), "q1": float(elas["esneklik"].quantile(0.25)),
        "q3": float(elas["esneklik"].quantile(0.75)), "anlamli_negatif_orani": float(negative_sig.mean()),
        "esnek_orani": float(((elas["p"] < 0.05) & (elas["esneklik"] < -1)).mean()),
    }

    rfm_info = {"musteri_sayisi": int(len(table)), **cluster_info,
                "segmentler": table["segment"].value_counts().to_dict()}
    results = {
        "egitim_tarihi": trained_at, "rfm": rfm_info,
        "churn": {"en_iyi_model": churn_out["best_model"], "bilgi": churn_out["info"], "harcama": churn_out["spend"],
                  "metrikler": churn_out["metrics"].replace({np.nan: None}).to_dict("records")},
        "anomali": anomaly_summary,
        "oneri": {"kural": rule_info, "dogrulama": validation, "ayrim_tarihi": str(RECO_SPLIT.date()),
                  "cf": {k: v for k, v in cf.items() if not k.endswith("_hits")}},
        "esneklik": {"ozet": elasticity_summary, "geri_test": backtest},
    }
    store.write_json(results, settings.PROCESSED_DIR / "model_sonuclari.json")
    return {"churn": churn_out, "rfm_info": rfm_info, "rule_info": rule_info, "validation": validation, "cf": cf,
            "elasticity_summary": elasticity_summary, "backtest": backtest,
            "scenarios": scenarios.to_dict("records"), "results": results}


def stage_research(catalog: pd.DataFrame, models: dict) -> dict:
    eda_results = {
        "kategori_fiyat": eda.category_price(catalog),
        "indirim_puan": eda.relation(catalog, "indirim_orani", "urun_puani"),
        "fiyat_yorum": eda.relation(catalog, "guncel_fiyat", "yorum_sayisi"),
    }
    research = {
        "form_kaynagi": questions.FORM_SOURCE,
        "sorular": [
            questions.answer_rq1(models["churn"], models["rfm_info"]),
            questions.answer_rq2(models["elasticity_summary"], models["backtest"], models["scenarios"]),
            questions.answer_rq3(models["rule_info"], models["validation"], models["cf"]),
        ],
        "ek_kesif": questions.exploratory(eda_results),
        "uretim_zamani": store.now_iso(),
    }
    store.write_json(research, settings.PROCESSED_DIR / "arastirma.json")
    return research


def run(collect: bool = False, probe: bool = False) -> dict:
    """Tüm aşamaları çalıştırır ve meta veriyi günceller."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    started = time.time()
    summary: dict = {"basladi": store.now_iso()}
    if collect:
        summary["toplama"] = collect_open_sources()
        if summary["toplama"]["failed"]:
            raise RuntimeError(f"Veri toplama başarısız: {summary['toplama']['errors']}")
    if probe:
        store.write_json(probe_marketplaces(), settings.PROCESSED_DIR / "pazaryeri_erisim.json")
    log = TransformationLog()
    cleaned = stage_clean(log)
    stage_aggregates(cleaned["sales"])
    models = stage_models(cleaned["sales"], cleaned["cancels"], cleaned["catalog"])
    research = stage_research(cleaned["catalog"], models)

    catalog, quality = cleaned["catalog"], cleaned["quality"]
    manifest = load_manifest()
    meta = store.update_meta(
        toplam_kayit=int(len(catalog) + quality["islem"]["temiz_satir"] + quality["sentetik"]["urun"] + quality["sentetik"]["islem"]),
        benzersiz_urun=int(catalog["urun_id"].nunique()), gercek_urun=int(len(catalog)),
        gercek_islem=int(quality["islem"]["temiz_satir"]), ham_islem=int(quality["islem"]["ham_satir"]),
        gercek_kayit=int(len(catalog) + quality["islem"]["temiz_satir"]),
        sentetik_kayit=int(quality["sentetik"]["urun"] + quality["sentetik"]["islem"]),
        sentetik_urun=quality["sentetik"]["urun"], sentetik_islem=quality["sentetik"]["islem"],
        pazaryeri_sayisi=int(catalog["pazaryeri"].nunique()), kategori_sayisi=int(catalog["ana_kategori"].nunique()),
        alt_kategori_sayisi=int(catalog["alt_kategori"].nunique()), musteri_sayisi=int(quality["islem"]["benzersiz_musteri"]),
        son_veri_guncellemesi=manifest.get("last_successful_update"),
        son_model_egitimi=models["results"]["egitim_tarihi"], son_boru_hatti=store.now_iso(),
        boru_hatti_suresi_sn=round(time.time() - started, 1),
        kaynak_bazinda_urun=catalog["veri_kaynagi"].value_counts().to_dict(),
    )
    summary.update({"meta": meta, "kararlar": {q["kod"]: q["karar"] for q in research["sorular"]}})
    return summary
