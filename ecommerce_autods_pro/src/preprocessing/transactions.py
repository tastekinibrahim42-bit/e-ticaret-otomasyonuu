"""UCI Online Retail II işlem verisinin temizlenmesi.

Ham dosya değiştirilmez. İade/iptal satırları silinmez, ayrı tabloda tutulur.
Aykırı değerler silinmez, IQR bayrağı ile işaretlenir.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from config import settings
from src.preprocessing.log import TransformationLog
from src.preprocessing.outliers import iqr_flag

SOURCE = "UCI Online Retail II"
PRODUCT_CODE_PATTERN = r"^\d{5}[A-Za-z]*$"


def load_uci_raw(raw_dir: Path | None = None, cache_dir: Path | None = None) -> pd.DataFrame:
    """Zip içindeki iki Excel sayfasını birleştirir; sonucu ara belleğe alır."""
    raw_dir = raw_dir or settings.RAW_DIR
    cache_dir = cache_dir or (settings.DATA_DIR / "interim")
    cache = cache_dir / "uci_raw.parquet"
    zip_path = raw_dir / "uci_online_retail_ii" / "online_retail_ii.zip"
    if cache.exists() and (not zip_path.exists() or cache.stat().st_mtime >= zip_path.stat().st_mtime):
        return pd.read_parquet(cache)
    with zipfile.ZipFile(zip_path) as archive:
        sheets = pd.read_excel(io.BytesIO(archive.read("online_retail_II.xlsx")), sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["Description"] = df["Description"].astype("string")
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def clean_uci(raw: pd.DataFrame, log: TransformationLog | None = None) -> dict[str, pd.DataFrame]:
    """Temiz satış satırlarını, iptalleri ve kalite özetini döndürür."""
    log = log or TransformationLog()
    df = raw.rename(columns={
        "Invoice": "fatura_no", "StockCode": "stok_kodu", "Description": "urun_adi",
        "Quantity": "adet", "InvoiceDate": "tarih", "Price": "birim_fiyat",
        "Customer ID": "musteri_id", "Country": "ulke",
    }).copy()
    n0 = len(df)
    quality = {"ham_satir": n0, "eksik_oran": raw.isna().mean().round(4).to_dict()}

    df["tarih"] = pd.to_datetime(df["tarih"], errors="coerce")
    df["adet"] = pd.to_numeric(df["adet"], errors="coerce")
    df["birim_fiyat"] = pd.to_numeric(df["birim_fiyat"], errors="coerce")
    df["stok_kodu"] = df["stok_kodu"].astype(str).str.strip().str.upper()
    df["urun_adi"] = df["urun_adi"].astype("string").str.strip()
    df["musteri_id"] = df["musteri_id"].astype("Int64")
    log.add(SOURCE, "tip_standardizasyonu",
            "Tarih datetime, adet/fiyat sayısal, stok kodu büyük harf, müşteri kimliği tam sayı yapıldı.",
            once=n0, sonra=n0, etkilenen=0)

    dup_mask = df.duplicated(keep="first")
    quality["tam_tekrar_satir"] = int(dup_mask.sum())
    df = df[~dup_mask]
    log.add(SOURCE, "tekrar_temizleme", "Tüm sütunları aynı olan tekrar satırlar çıkarıldı (ilk kayıt korundu).",
            once=n0, sonra=len(df))

    is_cancel = df["fatura_no"].str.upper().str.startswith("C")
    cancels = df[is_cancel].copy()
    quality["iptal_satir"] = int(is_cancel.sum())
    n1 = len(df)
    df = df[~is_cancel]
    log.add(SOURCE, "iptal_ayirma", "Fatura numarası 'C' ile başlayan iptal/iade satırları ayrı tabloya alındı.",
            once=n1, sonra=len(df))

    is_product = df["stok_kodu"].str.match(PRODUCT_CODE_PATTERN)
    quality["urun_disi_kod_satir"] = int((~is_product).sum())
    n2 = len(df)
    df = df[is_product]
    log.add(SOURCE, "urun_disi_kodlar", "Kargo, banka masrafı, düzeltme gibi ürün olmayan stok kodları çıkarıldı.",
            once=n2, sonra=len(df))

    invalid = (df["adet"] <= 0) | (df["birim_fiyat"] <= 0) | df["tarih"].isna()
    quality["gecersiz_adet_fiyat_satir"] = int(invalid.sum())
    n3 = len(df)
    df = df[~invalid].copy()
    log.add(SOURCE, "hatali_fiyat_adet", "Adedi veya birim fiyatı sıfır/negatif olan satırlar hatalı kabul edilip çıkarıldı.",
            once=n3, sonra=len(df))

    df["tutar"] = (df["adet"] * df["birim_fiyat"]).round(2)
    df["musteri_var"] = df["musteri_id"].notna()
    quality["musterisiz_satir"] = int((~df["musteri_var"]).sum())
    log.add(SOURCE, "eksik_musteri", "Müşteri kimliği eksik satırlar silinmedi; 'musteri_var' bayrağı ile işaretlendi "
            "ve yalnızca müşteri bazlı analizlerin dışında tutuldu.", once=len(df), sonra=len(df),
            etkilenen=quality["musterisiz_satir"])

    for col in ("adet", "birim_fiyat", "tutar"):
        df[f"{col}_aykiri"] = iqr_flag(df[col])
        quality[f"{col}_aykiri"] = int(df[f"{col}_aykiri"].sum())
    log.add(SOURCE, "iqr_isaretleme", "Adet, birim fiyat ve tutar için 1,5×IQR dışındaki değerler bayraklandı; silinmedi.",
            once=len(df), sonra=len(df), etkilenen=int(df["tutar_aykiri"].sum()))

    df["ulke"] = df["ulke"].astype("category")
    quality.update({
        "temiz_satir": len(df), "benzersiz_musteri": int(df["musteri_id"].nunique()),
        "benzersiz_urun": int(df["stok_kodu"].nunique()), "benzersiz_fatura": int(df["fatura_no"].nunique()),
        "ilk_tarih": str(df["tarih"].min()), "son_tarih": str(df["tarih"].max()),
        "ulke_sayisi": int(df["ulke"].nunique()),
    })
    return {"sales": df.reset_index(drop=True), "cancellations": cancels.reset_index(drop=True),
            "quality": quality}
