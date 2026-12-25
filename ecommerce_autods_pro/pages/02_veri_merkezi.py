import pandas as pd
import streamlit as st

from config import settings
from src.analytics import eda
from src.analytics.eda import num
from src.visualization import charts, ui

ui.page_header("Veri Merkezi", "Ürün kataloğu, veri kalitesi, dönüşüm kaydı ve veri sözlüğü")
if not ui.data_ready():
    st.stop()
df = ui.product_filters(ui.load_table("urunler"))
quality, log = ui.load_json("kalite.json"), ui.load_json("donusum_kaydi.json")

ui.kpi_row([
    ("Seçili ürün", num(len(df)), "filtrelere göre"),
    ("Marka", num(df["marka"].nunique()), "marka bilgisi olanlar"),
    ("Satıcı", num(df["satici"].nunique()), "benzersiz satıcı"),
    ("Fiyatı aykırı", num(int(df["fiyat_aykiri"].sum())), "işaretli, silinmedi"),
])
tab1, tab2, tab3, tab4 = st.tabs(["Ürün tablosu", "Veri kalitesi", "Dönüşüm kaydı", "Veri sözlüğü"])
with tab1:
    st.caption("İlk 1.000 satır gösterilir; tamamı indirilebilir.")
    cols = ["urun_id", "urun_adi", "marka", "ana_kategori", "alt_kategori", "pazaryeri", "guncel_fiyat", "onceki_fiyat",
            "indirim_orani", "para_birimi", "urun_puani", "yorum_sayisi", "satici", "veri_kaynagi", "veri_toplama_tarihi"]
    st.dataframe(df[cols].head(1000), width="stretch", hide_index=True)
    st.download_button("Seçili veriyi CSV indir", df[cols].to_csv(index=False).encode("utf-8-sig"),
                       "ticaretpulse_urunler.csv", "text/csv")
with tab2:
    miss = eda.missing(df)
    fig = charts.bar_h(miss["tablo"].assign(oran=miss["tablo"]["Eksik oranı"] * 100), "oran", "Sütun",
                       "Sütun bazında eksik veri oranı", "Eksik oranı (%)", fmt=".1f")
    ui.analysis_card(miss, fig, table_format={"Eksik oranı": "{:.1%}"})
    ui.analysis_card(eda.duplicates(df))
    islem = quality["islem"]
    st.subheader("İşlem verisi kalite özeti (UCI Online Retail II)")
    st.dataframe(pd.DataFrame([
        ("Ham satır", islem["ham_satir"]), ("Tam tekrar satır (çıkarıldı)", islem["tam_tekrar_satir"]),
        ("İptal/iade satırı (ayrı tabloda)", islem["iptal_satir"]), ("Ürün dışı kod satırı (çıkarıldı)", islem["urun_disi_kod_satir"]),
        ("Hatalı adet/fiyat satırı (çıkarıldı)", islem["gecersiz_adet_fiyat_satir"]),
        ("Müşteri kimliği eksik satır (işaretli)", islem["musterisiz_satir"]),
        ("Tutarı IQR dışı satır (işaretli)", islem["tutar_aykiri"]), ("Temiz satış satırı", islem["temiz_satir"]),
    ], columns=["Adım", "Satır"]), width="stretch", hide_index=True)
with tab3:
    st.caption("Ham dosyalar değiştirilmez. Aşağıdaki her adım boru hattı tarafından otomatik kaydedilir.")
    st.dataframe(pd.DataFrame(log)[["sira", "kaynak", "adim", "aciklama", "kayit_once", "kayit_sonra", "etkilenen_kayit"]],
                 width="stretch", hide_index=True)
with tab4:
    path = settings.REPORTS_DIR / "Veri_Sozlugu.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), width="stretch", hide_index=True)
    else:
        st.info("Veri sözlüğü henüz üretilmedi (`python scripts/run_pipeline.py --reports`).")
