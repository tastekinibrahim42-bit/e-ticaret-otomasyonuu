"""İşlenmiş gerçek veri üzerinde doğrulama, grafik doğruluğu ve filtre testleri."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from config import settings
from src.analytics import eda
from src.visualization import charts

ROOT = Path(__file__).resolve().parent.parent


def test_catalog_integrity(products):
    assert products["urun_id"].is_unique
    assert (products["guncel_fiyat"] > 0).all()
    assert set(products["veri_turu"]) == {"gercek"}
    assert set(products["para_birimi"]) == {"TRY", "BRL", "GBP"}
    assert products["urun_puani"].dropna().between(1, 5).all()
    assert products["indirim_orani"].dropna().between(0, 1).all()
    assert products["stok_durumu"].isna().all()  # kaynaklarda stok yok; uydurulmamalı
    assert products[products["pazaryeri"] == "UK Online Retail"]["urun_puani"].isna().all()
    assert set(settings.PRODUCT_COLUMNS) <= set(products.columns)
    assert len(products) >= 13000


def test_meta_matches_tables(products):
    meta = json.loads((settings.PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    assert meta["benzersiz_urun"] == products["urun_id"].nunique() == meta["gercek_urun"]
    assert meta["pazaryeri_sayisi"] == products["pazaryeri"].nunique()
    assert meta["kategori_sayisi"] == products["ana_kategori"].nunique()
    assert meta["toplam_kayit"] == meta["gercek_kayit"] + meta["sentetik_kayit"]
    assert sum(meta["kaynak_bazinda_urun"].values()) == len(products)
    customers = pd.read_parquet(settings.PROCESSED_DIR / "musteriler.parquet")
    assert customers["musteri_id"].is_unique and len(customers) == meta["musteri_sayisi"]


def test_synthetic_data_is_separate(products):
    assert not products["urun_id"].str.startswith("PRD-").any()
    assert not list((settings.DATA_DIR / "raw").glob("*.csv"))
    demo = pd.read_csv(settings.DATA_DIR / "synthetic" / "simulated_products.csv")
    assert set(demo["source_mode"]) == {"simulated"}


def test_model_outputs_are_sane():
    m = json.loads((settings.PROCESSED_DIR / "model_sonuclari.json").read_text(encoding="utf-8"))
    info = m["churn"]["bilgi"]
    assert info["egitim_kesim"] < info["test_kesim"]
    aucs = [r["roc_auc"] for r in m["churn"]["metrikler"]]
    assert all(0.5 < a < 0.95 for a in aucs)  # 0,95 üstü sızıntı şüphesi olurdu
    assert 0 <= m["anomali"]["jaccard"] <= 1
    research = json.loads((settings.PROCESSED_DIR / "arastirma.json").read_text(encoding="utf-8"))
    assert [q["kod"] for q in research["sorular"]] == ["AS1", "AS2", "AS3"]
    for q in research["sorular"]:
        for key in ("soru", "veri_seti", "yontem", "orneklem", "grafik", "istatistik", "bulgular", "cevap", "sinirliliklar", "oneri"):
            assert q[key]


def test_research_questions_match_form_verbatim():
    from src.research.questions import QUESTIONS
    assert QUESTIONS["AS1"].startswith("E-ticaret platformundaki müşteri satın alma geçmişi") and QUESTIONS["AS1"].endswith("tahmin edilebilir mi?")
    assert "rakip fiyat hareketleri" in QUESTIONS["AS2"] and "Apriori/FP-Growth" in QUESTIONS["AS3"]


def test_chart_values_equal_data(products):
    table = eda.marketplace_distribution(products)["tablo"]
    fig = charts.donut(table, "Pazaryeri", "Ürün sayısı", "t", charts.MARKET_COLORS)
    assert dict(zip(fig.data[0].labels, fig.data[0].values)) == products["pazaryeri"].value_counts().to_dict()
    cats = eda.category_distribution(products)["tablo"]
    bar = charts.bar_h(cats, "Ürün sayısı", "Ana kategori", "t", "x")
    assert dict(zip(bar.data[0].y, bar.data[0].x)) == products["ana_kategori"].value_counts().to_dict()
    hist = charts.price_histograms(products)
    assert sum(len(trace.x) for trace in hist.data) == products["guncel_fiyat"].notna().sum()
    corr = eda.correlations(products, "Olist (Brezilya)")["tablo"]
    olist = products[products["pazaryeri"] == "Olist (Brezilya)"]
    expected = olist[["guncel_fiyat", "urun_puani"]].corr(method="spearman").iloc[0, 1]
    assert corr.loc["Güncel fiyat", "Ürün puanı"] == pytest.approx(expected)


def test_every_eda_analysis_is_fully_documented(products):
    results = [eda.overview(products), eda.missing(products), eda.duplicates(products), eda.descriptives(products),
               eda.price_distribution(products), eda.category_distribution(products), eda.brand_distribution(products),
               eda.marketplace_distribution(products), eda.outliers(products), eda.correlations(products, "Trendyol"),
               eda.relation(products, "guncel_fiyat", "urun_puani"), eda.relation(products, "guncel_fiyat", "yorum_sayisi"),
               eda.relation(products, "indirim_orani", "urun_puani"), eda.category_price(products),
               eda.price_history(pd.read_parquet(settings.PROCESSED_DIR / "uci_aylik.parquet"), "UCI")]
    assert len(results) >= 15
    for r in results:
        for key in ("baslik", "amac", "yontem", "yorum", "ticari", "sinirlilik"):
            assert isinstance(r[key], str) and len(r[key]) > 15, (r["id"], key)
        assert r["n"] > 0 and r["bulgular"]


def test_filters_recompute_results(products):
    full = eda.marketplace_distribution(products)
    sub = products[products["pazaryeri"] == "Trendyol"]
    part = eda.marketplace_distribution(sub)
    assert part["n"] == len(sub) < full["n"] and len(part["tablo"]) == 1
    one_cat = sub[sub["ana_kategori"] == "Giyim ve Moda"]
    assert eda.category_distribution(one_cat)["tablo"]["Pay"].iloc[0] == 1.0
    assert eda.descriptives(one_cat)["tablo"]["N"].max() == len(one_cat)
    empty_rel = eda.relation(products[products["pazaryeri"] == "UK Online Retail"], "guncel_fiyat", "urun_puani")
    assert empty_rel["tablo"].empty and "yeterli kayıt yok" in empty_rel["yorum"]


def test_no_secrets_in_repository():
    pattern = re.compile(r"(api[_-]?key|secret|token|password|passwd)\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}", re.I)
    hits = []
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".toml", ".yml", ".yaml", ".md", ".txt", ".json", ".cfg", ".ipynb"} \
                and ".venv" not in path.parts and "raw" not in path.parts:
            if pattern.search(path.read_text(encoding="utf-8", errors="ignore")):
                hits.append(str(path.relative_to(ROOT)))
    assert not hits, hits
    assert ".streamlit/secrets.toml" in (ROOT / ".gitignore").read_text()
