"""notebooks/TicaretPulse_EDA.ipynb dosyasını üretir (içerik tek yerden yönetilsin diye)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
cells = []
md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))  # noqa: E731
code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))  # noqa: E731

md("""
# TicaretPulse - Keşifsel Veri Analizi ve Araştırma Soruları

Bu defter web sitesinden bağımsızdır ve tüm analizi baştan sona yeniden çalıştırır:
veri indirme -> temizleme -> EDA -> modeller -> araştırma sorularının yanıtları.

- Veriler lisanslı açık kaynaklardan indirilir (UCI Online Retail II, Olist, Turkish E-Commerce Product Returns).
- Sentetik veri kullanılmaz.
- Google Colab'da çalıştırmak için ilk hücre depoyu kopyalar ve bağımlılıkları kurar.
""")
code("""
import os, sys, subprocess
from pathlib import Path

REPO = "https://github.com/tastekinibrahim42-bit/e-ticaret-otomasyonuu.git"
BRANCH = os.environ.get("TICARETPULSE_BRANCH", "main")
here = Path.cwd()
root = next((p for p in [here, *here.parents] if (p / "config" / "settings.py").exists()), None)
if root is None:  # Colab veya boş ortam: depoyu kopyala
    subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO, "ticaretpulse_repo"], check=True)
    root = Path("ticaretpulse_repo/ecommerce_autods_pro").resolve()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(root / "requirements.txt")], check=True)
os.chdir(root)
sys.path.insert(0, str(root))
print("Proje kökü:", root)
""")
md("## 1. Veri toplama\nDoğrulanmış dosyalar yeniden indirilmez (SHA-256 denetimi).")
code("""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
import plotly.io as pio
from IPython.display import Markdown, display
from src.collectors.open_data import collect_open_sources, load_manifest

run = collect_open_sources()
print({k: run[k] for k in ("downloaded", "skipped", "failed")})
pd.DataFrame([{"dosya": k, "lisans": v["license"], "MB": round(v["bytes"] / 1e6, 2), "indirme": v["downloaded_at"]}
              for k, v in load_manifest()["files"].items()])
""")
md("## 2. Temizleme ve birleşik ürün kataloğu\nHer adım dönüşüm kaydına yazılır; aykırı değerler silinmez, işaretlenir.")
code("""
from src.preprocessing.log import TransformationLog
from src.preprocessing.transactions import load_uci_raw, clean_uci
from src.preprocessing.products import build_catalog
from src.pipeline import _collected_at

log = TransformationLog()
uci = clean_uci(load_uci_raw(), log)
sales, cancels = uci["sales"], uci["cancellations"]
catalog = build_catalog(sales, log=log, collected_at=_collected_at(load_manifest()))
print(f"Temiz işlem satırı: {len(sales):,} | Benzersiz gerçek ürün: {len(catalog):,}")
pd.DataFrame(log.to_list())[["sira", "kaynak", "adim", "kayit_once", "kayit_sonra", "etkilenen_kayit"]]
""")
code("catalog.groupby('pazaryeri').agg(urun=('urun_id', 'size'), para_birimi=('para_birimi', 'first'), medyan_fiyat=('guncel_fiyat', 'median'), ort_puan=('urun_puani', 'mean'))")
md("""
## 3. Keşifsel veri analizi
Her analiz için amaç, yöntem, kayıt sayısı, grafik/tablo, sayısal bulgular, akademik yorum, ticari anlam ve sınırlılıklar yazdırılır.
Metinlerdeki sayılar o an hesaplanır.
""")
code("""
from src.analytics import eda
from src.visualization import charts

def goster(sonuc, fig=None, tablo=True):
    display(Markdown(f"### {sonuc['baslik']}\\n**Amaç:** {sonuc['amac']}  \\n**Yöntem:** {sonuc['yontem']}  \\n**Kullanılan kayıt:** {eda.num(sonuc['n'])}"))
    if fig is not None:
        fig.show()
    if tablo and sonuc.get("tablo") is not None and len(sonuc["tablo"]):
        display(sonuc["tablo"].head(25))
    display(Markdown("**Sayısal bulgular:**\\n" + "\\n".join(f"- {b}" for b in sonuc["bulgular"])
                     + f"\\n\\n**Akademik yorum:** {sonuc['yorum']}  \\n**Ticari anlamı:** {sonuc['ticari']}  \\n**Sınırlılıklar:** {sonuc['sinirlilik']}"))

goster(eda.overview(catalog))
""")
code("""
eksik = eda.missing(catalog)
goster(eksik, charts.bar_h(eksik["tablo"].assign(oran=eksik["tablo"]["Eksik oranı"] * 100), "oran", "Sütun", "Sütun bazında eksik veri oranı", "Eksik oranı (%)", fmt=".1f"), tablo=False)
goster(eda.duplicates(catalog))
""")
code("goster(eda.descriptives(catalog))")
code("goster(eda.price_distribution(catalog), charts.price_histograms(catalog))")
code("""
kat = eda.category_distribution(catalog)
goster(kat, charts.bar_h(kat["tablo"], "Ürün sayısı", "Ana kategori", "Ana kategoriye göre ürün sayısı", "Ürün sayısı"), tablo=False)
charts.treemap(catalog).show()
""")
code("""
marka = eda.brand_distribution(catalog)
goster(marka, charts.bar_h(marka["tablo"], "Ürün sayısı", "Marka", "En çok ürünü olan 20 marka", "Ürün sayısı", color=charts.ORANGE), tablo=False)
paz = eda.marketplace_distribution(catalog)
goster(paz, charts.donut(paz["tablo"], "Pazaryeri", "Ürün sayısı", "Pazaryeri payları", charts.MARKET_COLORS))
""")
code("""
goster(eda.outliers(catalog))
for pazar in ["Olist (Brezilya)", "Trendyol", "UK Online Retail"]:
    kor = eda.correlations(catalog, pazar)
    goster(kor, charts.heatmap(kor["tablo"], f"Spearman korelasyon matrisi - {pazar}") if len(kor["tablo"]) else None, tablo=False)
""")
code("""
goster(eda.relation(catalog, "guncel_fiyat", "urun_puani"), charts.scatter_relation(catalog, "guncel_fiyat", "urun_puani", "Güncel fiyat (log)", "Ürün puanı"))
goster(eda.relation(catalog, "guncel_fiyat", "yorum_sayisi"), charts.scatter_relation(catalog, "guncel_fiyat", "yorum_sayisi", "Güncel fiyat (log)", "Yorum sayısı (log)", log_y=True))
goster(eda.relation(catalog, "indirim_orani", "urun_puani"), charts.scatter_relation(catalog[catalog["indirim_orani"] > 0], "indirim_orani", "urun_puani", "İndirim oranı", "Ürün puanı", log_x=False))
""")
code("""
goster(eda.category_price(catalog), charts.box_by_category(catalog, "Olist (Brezilya)"))
charts.box_by_category(catalog, "Trendyol").show()
""")
code("""
aylik = sales.assign(ay=sales["tarih"].dt.to_period("M").dt.start_time).groupby("ay").agg(
    ciro=("tutar", "sum"), adet=("adet", "sum"), satir=("tutar", "size"), medyan_fiyat=("birim_fiyat", "median")).reset_index()
goster(eda.price_history(aylik, "UK Online Retail (GBP)"), charts.time_series(aylik, "ay", "medyan_fiyat", "Aylık medyan birim fiyat", "Medyan birim fiyat (GBP)", charts.AQUA), tablo=False)
charts.time_series(aylik, "ay", "ciro", "Aylık ciro", "Ciro (GBP)", charts.AQUA).show()
""")
md("## 4. Modeller\nTüm değerlendirmeler zamansal ayrımla yapılır (veri sızıntısı önlemi).")
code("""
from src import pipeline
from src.models import rfm, churn, anomaly, recommender
from src.pricing import elasticity

rfm_tablo = rfm.compute_rfm(sales)
k_deger = rfm.evaluate_k(rfm_tablo)
display(k_deger)
k = int(k_deger[k_deger["k"].between(3, 6)].sort_values("silhouette").iloc[-1]["k"])
kumeli, kume_ozet, kume_bilgi = rfm.fit_clusters(rfm_tablo, k)
display(kume_ozet)
display(rfm_tablo.groupby("segment").agg(musteri=("musteri_id", "size"), ort_harcama=("monetary", "mean"), toplam_ciro=("monetary", "sum")).sort_values("ort_harcama", ascending=False))
""")
code("""
churn_sonuc = churn.train_evaluate(sales, cancels, pipeline.TRAIN_CUTOFF, pipeline.TEST_CUTOFF, pipeline.HORIZON_DAYS)
display(churn_sonuc["metrics"].round(3))
en_iyi = churn_sonuc["metrics"].set_index("model").loc[churn_sonuc["best_model"]]
charts.roc_curve(churn_sonuc["roc"], en_iyi["roc_auc"], churn_sonuc["best_model"]).show()
charts.bar_h(churn_sonuc["importance"], "onem", "ozellik", "Öznitelik önemleri", "Göreli önem", fmt=".3f").show()
print("Harcama tahmini:", {k: round(v, 3) for k, v in churn_sonuc["spend"].items()})
""")
code("""
davranis = anomaly.build_behavior(sales, cancels)
isaretli, anomali_ozet = anomaly.detect(davranis)
print({k: v for k, v in anomali_ozet.items() if k not in ("ozellikler", "parametreler")})
print("Not: etiket yoktur; bu işaretler dolandırıcılık anlamına gelmez.")
""")
code("""
egitim, test = sales[sales["tarih"] < pipeline.RECO_SPLIT], sales[sales["tarih"] >= pipeline.RECO_SPLIT]
kurallar, kural_bilgi = recommender.mine_rules(egitim)
dogrulama = recommender.validate_rules(kurallar, test)
cf = recommender.evaluate_recommenders(egitim, test)
print(kural_bilgi); print(dogrulama); print({k: v for k, v in cf.items() if not k.endswith("_hits")})
adlar = catalog.set_index("urun_id")["urun_adi"]
kurallar.head(10).assign(oncul=lambda d: d["oncul"].map(lambda s: " + ".join(str(adlar.get("UK-" + c, c)) for c in s.split(" + "))),
                         ardil=lambda d: d["ardil"].map(lambda s: " + ".join(str(adlar.get("UK-" + c, c)) for c in s.split(" + "))))[["oncul", "ardil", "destek", "guven", "lift"]]
""")
code("""
haftalik = elasticity.weekly_price_quantity(sales)
esneklik = elasticity.estimate_elasticities(haftalik)
geri_test = elasticity.backtest(haftalik, pipeline.ELASTICITY_SPLIT)
senaryo = elasticity.revenue_scenarios(esneklik)
print(geri_test); display(senaryo)
charts.histogram(esneklik["esneklik"].clip(-8, 4), f"Ürün bazında fiyat esnekliği (n = {len(esneklik):,})", "Esneklik (uçlar -8 ve 4'e toplandı)", vline=-1, vline_label="e = -1").show()
""")
md("## 5. Araştırma sorularının yanıtları\nSorular Ek A - Konu Öneri Formu'ndan değiştirilmeden alınmıştır.")
code("""
from src.research import questions

negatif = (esneklik["p"] < 0.05) & (esneklik["esneklik"] < 0)
esneklik_ozet = {"urun_sayisi": len(esneklik), "hafta_gozlem": int(esneklik["hafta_sayisi"].sum()),
                 "medyan_esneklik": float(esneklik["esneklik"].median()), "q1": float(esneklik["esneklik"].quantile(.25)),
                 "q3": float(esneklik["esneklik"].quantile(.75)), "anlamli_negatif_orani": float(negatif.mean()),
                 "esnek_orani": float(((esneklik["p"] < 0.05) & (esneklik["esneklik"] < -1)).mean())}
rfm_bilgi = {"musteri_sayisi": len(rfm_tablo), **kume_bilgi}
yanitlar = [questions.answer_rq1(churn_sonuc, rfm_bilgi),
            questions.answer_rq2(esneklik_ozet, geri_test, senaryo.to_dict("records")),
            questions.answer_rq3(kural_bilgi, dogrulama, cf)]
for y in yanitlar:
    display(Markdown(f"### {y['kod']} - {y['karar']}\\n**Soru:** {y['soru']}\\n\\n**Veri seti:** {y['veri_seti']}\\n\\n**Yöntem:** {y['yontem']}\\n\\n"
                     f"**Örneklem:** {y['orneklem']}\\n\\n**İstatistiksel sonuç:**\\n" + "\\n".join(f"- {s}" for s in y["istatistik"])
                     + f"\\n\\n**Bulgular:** {y['bulgular']}\\n\\n**Cevap:** {y['cevap']}\\n\\n**Sınırlılıklar:** {y['sinirliliklar']}\\n\\n**Öneri:** {y['oneri']}"))
""")
md("""
## 6. Genel sınırlılıklar
- Veriler farklı ülke, dönem ve para birimlerindedir; güncel Türkiye pazarına genellenemez.
- Bulgular gözlemseldir; korelasyonlar nedensellik göstermez.
- Rakip fiyatı ve maliyet verisi yoktur.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                "language_info": {"name": "python"}})
out = ROOT / "notebooks" / "TicaretPulse_EDA.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)
