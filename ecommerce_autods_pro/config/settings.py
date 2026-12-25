"""TicaretPulse merkezi ayarları: yollar, veri kaynakları ve sabitler.

Bu dosyada gizli anahtar bulunmaz. Gizli değerler yalnızca ortam değişkeni
veya Streamlit secrets üzerinden okunur.
"""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"

USER_AGENT = "TicaretPulse-academic-research/2.0 (universite donem projesi)"
REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 4
MIN_SECONDS_BETWEEN_REQUESTS = 2.0

# Lisanslı açık veri kaynakları. Her dosya değişmeden data/raw altına iner.
OPEN_SOURCES = {
    "uci_online_retail_ii": {
        "title": "UCI Online Retail II",
        "kind": "islem",
        "license": "CC BY 4.0",
        "homepage": "https://archive.ics.uci.edu/dataset/502/online+retail+ii",
        "citation": "Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D",
        "files": {
            "online_retail_ii.zip": "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip",
        },
    },
    "olist": {
        "title": "Brazilian E-Commerce Public Dataset by Olist",
        "kind": "urun+siparis",
        "license": "CC BY-NC-SA 4.0",
        "homepage": "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
        "citation": "Olist & Sionek, A. (2018). Brazilian E-Commerce Public Dataset by Olist [Dataset]. Kaggle. https://doi.org/10.34740/kaggle/dsv/195341",
        "files": {
            f"{name}.parquet": f"https://huggingface.co/datasets/rachelvo/olist-ecommerce-analytics/resolve/main/{name}.parquet"
            for name in (
                "products", "order_items", "orders", "reviews", "sellers",
                "customers", "payments", "category_translation",
            )
        },
    },
    "tr_pazaryeri_yorum": {
        "title": "Turkish E-Commerce Product Returns Dataset",
        "kind": "urun+yorum",
        "license": "CC BY 4.0",
        "homepage": "https://huggingface.co/datasets/EgehanK/turkish-ecommerce-product-returns",
        "citation": "EgehanK (2026). Turkish E-Commerce Product Returns Dataset [Dataset]. Hugging Face.",
        "files": {
            "train.parquet": "https://huggingface.co/datasets/EgehanK/turkish-ecommerce-product-returns/resolve/main/data/train-00000-of-00001.parquet",
        },
    },
}

# Otomatik erişim politikası yalnızca yoklanan (veri çekilmeyen) pazaryerleri.
MARKETPLACE_PROBES = {
    "Trendyol": "https://www.trendyol.com/robots.txt",
    "Hepsiburada": "https://www.hepsiburada.com/robots.txt",
    "N11": "https://www.n11.com/robots.txt",
    "Cimri": "https://www.cimri.com/robots.txt",
}

PRODUCT_COLUMNS = [
    "urun_id", "urun_adi", "marka", "ana_kategori", "alt_kategori", "pazaryeri",
    "guncel_fiyat", "onceki_fiyat", "indirim_orani", "para_birimi", "urun_puani",
    "yorum_sayisi", "stok_durumu", "satici", "urun_baglantisi", "veri_kaynagi",
    "veri_turu", "veri_toplama_tarihi", "son_guncelleme_tarihi",
]

IQR_MULTIPLIER = 1.5
RANDOM_STATE = 42
