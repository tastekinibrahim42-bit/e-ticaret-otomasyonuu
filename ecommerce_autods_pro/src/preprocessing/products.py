"""Üç gerçek kaynaktan birleşik ürün kataloğu üretir.

Kaynakta bulunmayan alanlar boş (NaN) bırakılır; tahminle doldurulmaz.
Para birimleri farklıdır (TRY, BRL, GBP); fiyatlar dönüştürülmez.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from src.preprocessing.categorize import (
    categorize_olist, categorize_tr, categorize_uci, standardize_brand,
)
from src.preprocessing.log import TransformationLog
from src.preprocessing.outliers import iqr_flag

PAZARYERI_TR = "Trendyol"
PAZARYERI_OLIST = "Olist (Brezilya)"
PAZARYERI_UCI = "UK Online Retail"


def _price_history(df: pd.DataFrame, key: str, date_col: str, price_col: str) -> pd.DataFrame:
    """Ürün başına son fiyat, ondan önceki farklı fiyat ve gözlem tarihleri."""
    ordered = df.sort_values([key, date_col])
    last = ordered.groupby(key, observed=True).agg(
        guncel_fiyat=(price_col, "last"), son_gozlem=(date_col, "max"),
        ilk_gozlem=(date_col, "min"), fiyat_gozlem_sayisi=(price_col, "size"),
        farkli_fiyat_sayisi=(price_col, "nunique"),
    )
    merged = ordered[[key, price_col]].join(last["guncel_fiyat"], on=key)
    previous = merged[merged[price_col] != merged["guncel_fiyat"]].groupby(key, observed=True)[price_col].last()
    last["onceki_fiyat"] = previous
    return last.reset_index()


def _discount(current: pd.Series, previous: pd.Series) -> pd.Series:
    """Önceki fiyat yoksa NaN; fiyat düştüyse oran; düşmediyse 0."""
    rate = (previous - current) / previous
    rate = rate.where(previous.notna())
    return rate.clip(lower=0).round(4)


def build_tr_products(raw_dir: Path, log: TransformationLog) -> pd.DataFrame:
    src = "Turkish E-Commerce Product Returns (Hugging Face)"
    reviews = pd.read_parquet(raw_dir / "tr_pazaryeri_yorum" / "train.parquet")
    n0 = len(reviews)
    reviews["pid"] = reviews["productUrl"].str.extract(r"-p-(\d+)")[0]
    reviews["merchant"] = reviews["productUrl"].str.extract(r"merchantId=(\d+)")[0]
    grouped = reviews.groupby("pid").agg(
        urun_adi=("productName", "first"), marka=("brand", "first"),
        guncel_fiyat=("price", "median"), urun_puani=("averageRating", "first"),
        yorum_sayisi=("reviewText", "size"), satici=("merchant", "first"),
        urun_baglantisi=("productUrl", "first"), farkli_fiyat_sayisi=("price", "nunique"),
    ).reset_index()
    log.add(src, "urun_bazinda_birlestirme",
            "Yorum satırları ürün kimliğine (URL içindeki -p- numarası) göre tek ürün kaydına indirildi.",
            once=n0, sonra=len(grouped))
    grouped["urun_id"] = "TY-" + grouped["pid"]
    grouped["urun_baglantisi"] = grouped["urun_baglantisi"].str.split("?").str[0]
    grouped["satici"] = "Trendyol satıcı #" + grouped["satici"].astype("string")
    grouped["marka"] = grouped["marka"].map(standardize_brand)
    cats = [categorize_tr(n, b) for n, b in zip(grouped["urun_adi"], grouped["marka"])]
    grouped["ana_kategori"] = [c[0] for c in cats]
    grouped["alt_kategori"] = [c[1] for c in cats]
    log.add(src, "kategori_esleme", "Ürün adı ve markadan anahtar kelime kurallarıyla ana/alt kategori atandı; "
            "eşleşmeyenler 'Diğer' kaldı.", once=len(grouped), sonra=len(grouped),
            etkilenen=int((grouped["ana_kategori"] != "Diğer").sum()))
    grouped["pazaryeri"] = PAZARYERI_TR
    grouped["para_birimi"] = "TRY"
    grouped["onceki_fiyat"] = np.nan
    grouped["indirim_orani"] = np.nan
    grouped["veri_kaynagi"] = src
    grouped["kaynak_donemi"] = "2025-2026 (yayın: 2026-08)"
    return grouped


def build_olist_products(raw_dir: Path, log: TransformationLog) -> pd.DataFrame:
    src = "Olist Brazilian E-Commerce (Kaggle)"
    base = raw_dir / "olist"
    products = pd.read_parquet(base / "products.parquet")
    items = pd.read_parquet(base / "order_items.parquet")
    orders = pd.read_parquet(base / "orders.parquet", columns=["order_id", "order_purchase_timestamp"])
    reviews = pd.read_parquet(base / "reviews.parquet", columns=["order_id", "review_score"])
    translation = pd.read_parquet(base / "category_translation.parquet")

    items = items.merge(orders, on="order_id", how="left")
    hist = _price_history(items, "product_id", "order_purchase_timestamp", "price")
    seller = items.groupby("product_id")["seller_id"].agg(lambda s: s.mode().iloc[0])
    order_score = reviews.groupby("order_id")["review_score"].mean()
    scored = items[["order_id", "product_id"]].drop_duplicates().join(order_score, on="order_id").dropna()
    rating = scored.groupby("product_id")["review_score"].agg(urun_puani="mean", yorum_sayisi="size")

    out = products[["product_id", "product_category_name"]].merge(
        translation, on="product_category_name", how="left")
    out = out.merge(hist, on="product_id", how="left").join(seller, on="product_id").join(rating, on="product_id")
    n0 = len(out)
    out = out[out["guncel_fiyat"].notna()]
    log.add(src, "fiyatsiz_urunler", "Hiç satış satırı (dolayısıyla fiyatı) olmayan ürünler katalog dışında bırakıldı.",
            once=n0, sonra=len(out))
    cats = [categorize_olist(c) for c in out["product_category_name_english"]]
    out["ana_kategori"] = [c[0] for c in cats]
    out["alt_kategori"] = [c[1] for c in cats]
    log.add(src, "kategori_esleme", "74 Olist kategorisi eşleme tablosuyla Türkçe ana/alt kategoriye çevrildi.",
            once=len(out), sonra=len(out), etkilenen=int((out["ana_kategori"] != "Diğer").sum()))
    out["urun_id"] = "OL-" + out["product_id"]
    out["urun_adi"] = pd.NA  # kaynak ürün adlarını anonimleştirmiştir
    out["marka"] = None
    out["satici"] = "Olist satıcı " + out["seller_id"].str[:8]
    out["urun_puani"] = out["urun_puani"].round(3)
    out["indirim_orani"] = _discount(out["guncel_fiyat"], out["onceki_fiyat"])
    out["pazaryeri"] = PAZARYERI_OLIST
    out["para_birimi"] = "BRL"
    out["urun_baglantisi"] = pd.NA
    out["veri_kaynagi"] = src
    out["kaynak_donemi"] = "2016-09 / 2018-10"
    return out


def build_uci_products(sales: pd.DataFrame, log: TransformationLog) -> pd.DataFrame:
    src = "UCI Online Retail II"
    hist = _price_history(sales, "stok_kodu", "tarih", "birim_fiyat")
    names = sales.dropna(subset=["urun_adi"]).groupby("stok_kodu")["urun_adi"].agg(lambda s: s.mode().iloc[0])
    out = hist.join(names, on="stok_kodu")
    log.add(src, "urun_bazinda_birlestirme", "Temiz satış satırları stok koduna göre tek ürün kaydına indirildi.",
            once=len(sales), sonra=len(out))
    cats = [categorize_uci(n) for n in out["urun_adi"]]
    out["ana_kategori"] = [c[0] for c in cats]
    out["alt_kategori"] = [c[1] for c in cats]
    log.add(src, "kategori_esleme", "Ürün açıklamasındaki anahtar kelimelerle ana/alt kategori atandı; "
            "eşleşmeyenler 'Diğer' kaldı.", once=len(out), sonra=len(out),
            etkilenen=int((out["ana_kategori"] != "Diğer").sum()))
    out["urun_id"] = "UK-" + out["stok_kodu"]
    out["marka"] = None
    out["satici"] = "Tek satıcı (anonim perakendeci)"
    out["urun_puani"] = np.nan
    out["yorum_sayisi"] = np.nan
    out["indirim_orani"] = _discount(out["guncel_fiyat"], out["onceki_fiyat"])
    out["pazaryeri"] = PAZARYERI_UCI
    out["para_birimi"] = "GBP"
    out["urun_baglantisi"] = pd.NA
    out["veri_kaynagi"] = src
    out["kaynak_donemi"] = "2009-12 / 2011-12"
    return out


def build_catalog(uci_sales: pd.DataFrame, raw_dir: Path | None = None,
                  log: TransformationLog | None = None, collected_at: dict | None = None) -> pd.DataFrame:
    """Birleşik, tekilleştirilmiş ürün kataloğu. collected_at: kaynak -> indirme zamanı."""
    raw_dir = raw_dir or settings.RAW_DIR
    log = log or TransformationLog()
    collected_at = collected_at or {}
    frames = [build_tr_products(raw_dir, log), build_olist_products(raw_dir, log),
              build_uci_products(uci_sales, log)]
    for frame, key in zip(frames, ("tr_pazaryeri_yorum", "olist", "uci_online_retail_ii")):
        frame["veri_toplama_tarihi"] = collected_at.get(key)
        frame["son_guncelleme_tarihi"] = collected_at.get(key)
        frame["veri_turu"] = "gercek"
        frame["stok_durumu"] = pd.NA  # hiçbir kaynakta stok bilgisi yok
    extra = ["kaynak_donemi", "farkli_fiyat_sayisi"]
    catalog = pd.concat([f.reindex(columns=settings.PRODUCT_COLUMNS + extra) for f in frames], ignore_index=True)
    n0 = len(catalog)
    catalog = catalog.drop_duplicates(subset="urun_id", keep="first")
    log.add("Birleşik katalog", "tekillestirme", "Aynı ürün kimliğine sahip kayıtlar tekilleştirildi.",
            once=n0, sonra=len(catalog))
    for col in ("guncel_fiyat", "onceki_fiyat", "indirim_orani", "urun_puani", "yorum_sayisi"):
        catalog[col] = pd.to_numeric(catalog[col], errors="coerce")
    bad_price = catalog["guncel_fiyat"].isna() | (catalog["guncel_fiyat"] <= 0)
    n1 = len(catalog)
    catalog = catalog[~bad_price].copy()
    log.add("Birleşik katalog", "hatali_fiyat", "Fiyatı eksik, sıfır veya negatif olan ürünler çıkarıldı.",
            once=n1, sonra=len(catalog))
    # Aykırı değerler para birimi karışmasın diye pazaryeri içinde işaretlenir; silinmez.
    catalog["fiyat_aykiri"] = catalog.groupby("pazaryeri")["guncel_fiyat"].transform(iqr_flag).astype(bool)
    log.add("Birleşik katalog", "iqr_isaretleme", "Fiyat aykırı değerleri pazaryeri içinde 1,5×IQR ile bayraklandı; silinmedi.",
            once=len(catalog), sonra=len(catalog), etkilenen=int(catalog["fiyat_aykiri"].sum()))
    for col in ("urun_adi", "marka", "satici", "urun_baglantisi", "stok_durumu"):
        catalog[col] = catalog[col].astype("string")
    return catalog.reset_index(drop=True)
