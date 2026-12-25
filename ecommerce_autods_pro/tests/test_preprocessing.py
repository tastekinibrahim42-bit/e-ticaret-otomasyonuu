import numpy as np
import pandas as pd

from src.preprocessing.categorize import categorize_olist, categorize_tr, categorize_uci, standardize_brand
from src.preprocessing.log import TransformationLog
from src.preprocessing.outliers import iqr_bounds, iqr_flag, iqr_summary
from src.preprocessing.products import _discount, _price_history
from src.preprocessing.transactions import clean_uci


def _raw():
    return pd.DataFrame({
        "Invoice": ["1", "1", "1", "C2", "3", "4", "5"],
        "StockCode": ["10001", "10001", "POST", "10002", "10003", "10004", "10005A"],
        "Description": ["A", "A", "POSTAGE", "B", "C", "D", " E "],
        "Quantity": [2, 2, 1, -1, 0, 5, 3],
        "InvoiceDate": pd.to_datetime(["2011-01-01"] * 7),
        "Price": [1.5, 1.5, 10.0, 2.0, 3.0, -1.0, 4.0],
        "Customer ID": [1.0, 1.0, 1.0, 2.0, 3.0, 4.0, np.nan],
        "Country": ["United Kingdom"] * 7,
    })


def test_clean_uci_steps_are_counted():
    log = TransformationLog()
    out = clean_uci(_raw(), log)
    quality, sales = out["quality"], out["sales"]
    assert quality["tam_tekrar_satir"] == 1
    assert quality["iptal_satir"] == 1 and len(out["cancellations"]) == 1
    assert quality["urun_disi_kod_satir"] == 1
    assert quality["gecersiz_adet_fiyat_satir"] == 2
    assert list(sales["stok_kodu"]) == ["10001", "10005A"]
    assert sales["tutar"].tolist() == [3.0, 12.0]
    assert sales["musteri_var"].tolist() == [True, False]  # müşterisiz satır silinmez
    assert [s["adim"] for s in log.to_list()][:3] == ["tip_standardizasyonu", "tekrar_temizleme", "iptal_ayirma"]


def test_raw_frame_is_not_modified():
    raw = _raw()
    before = raw.copy()
    clean_uci(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_iqr_flags_without_deleting():
    series = pd.Series([1, 2, 3, 4, 5, 100, np.nan])
    lower, upper = iqr_bounds(series)
    assert (lower, upper) == (-1.5, 8.5)
    flags = iqr_flag(series)
    assert flags.tolist() == [False] * 5 + [True, False] and len(flags) == len(series)
    assert iqr_summary(series)["aykiri_sayisi"] == 1


def test_categories_and_brands():
    assert categorize_tr("Siyah Dolgusuz Sütyeni", "Penti") == ("Giyim ve Moda", "İç Giyim")
    assert categorize_tr("Erkek Sneaker Ayakkabı", "Puma")[1] == "Ayakkabı"
    assert categorize_tr("Biberon 250 ml", "Philips Avent")[0] == "Anne ve Bebek"
    assert categorize_tr("Anlamsız Ürün Adı", "X") == ("Diğer", "Diğer")
    assert categorize_uci("WHITE HANGING HEART T-LIGHT HOLDER")[0] == "Ev ve Yaşam"
    assert categorize_uci(None) == ("Diğer", "Diğer")
    assert categorize_olist("perfumery") == ("Kozmetik ve Kişisel Bakım", "Parfüm")
    assert categorize_olist("bilinmeyen") == ("Diğer", "Diğer")
    assert standardize_brand("  ALTINYILDIZ   CLASSICS ") == "Altınyıldız Classics"
    assert standardize_brand(None) is None and standardize_brand("Genel Markalar") is None


def test_price_history_and_discount():
    df = pd.DataFrame({"k": ["a", "a", "a", "b"], "t": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01", "2020-01-01"]),
                       "p": [10.0, 12.0, 9.0, 5.0]})
    hist = _price_history(df, "k", "t", "p").set_index("k")
    assert hist.loc["a", "guncel_fiyat"] == 9.0 and hist.loc["a", "onceki_fiyat"] == 12.0
    assert pd.isna(hist.loc["b", "onceki_fiyat"])  # önceki fiyat yoksa uydurulmaz
    disc = _discount(pd.Series([9.0, 5.0, 12.0]), pd.Series([12.0, np.nan, 10.0]))
    assert disc.iloc[0] == 0.25 and pd.isna(disc.iloc[1]) and disc.iloc[2] == 0.0
