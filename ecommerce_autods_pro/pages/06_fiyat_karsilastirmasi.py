import numpy as np
import streamlit as st

from src.analytics.eda import num
from src.visualization import charts, ui

ui.page_header("Fiyat Karşılaştırması", "Pazaryeri içi göreli fiyat düzeyleri: kategori, marka ve satıcı kırılımı")
if not ui.data_ready():
    st.stop()
df = ui.product_filters(ui.load_table("urunler"))

st.warning("Aynı ürünün farklı pazaryerlerindeki fiyatı karşılaştırılamadı: üç kaynakta ortak ürün kimliği (barkod) yok, "
           "para birimleri ve dönemler farklı. Bu sayfa bunun yerine her pazaryerinin KENDİ medyanına göre göreli fiyatı gösterir.")

data = df.copy()
data["goreli_fiyat"] = data["guncel_fiyat"] / data.groupby("pazaryeri", observed=True)["guncel_fiyat"].transform("median")
st.subheader("Kategorilerin göreli fiyat düzeyi")
pivot = data.groupby(["ana_kategori", "pazaryeri"], observed=True)["goreli_fiyat"].agg(["median", "size"]).reset_index()
pivot = pivot[pivot["size"] >= 20].pivot(index="ana_kategori", columns="pazaryeri", values="median")
if len(pivot):
    log_pivot = np.log2(pivot)
    st.plotly_chart(charts.heatmap(log_pivot, "Kategori medyan fiyatı / pazaryeri medyan fiyatı (log2; 0 = pazaryeri medyanı)",
                                   zmin=-2, zmax=2, colorbar="log2 oran"), width="stretch")
    st.markdown(
        '<div class="tp-card"><h5>Nasıl okunur</h5><p>Hücre değeri 1 ise kategori medyanı pazaryeri medyanının 2 katı, '
        '-1 ise yarısıdır. Boş hücre: o pazaryerinde kategoride 20\'den az ürün var.</p>'
        '<h5>Yöntem</h5><p>Her ürünün fiyatı kendi pazaryerinin medyan fiyatına bölündü; kategori bazında medyan alındı. '
        'Bu oran para biriminden bağımsızdır.</p>'
        '<h5>Sınırlılık</h5><p>Göreli düzey, ürün karmasına bağlıdır; aynı ürünün fiyat farkını göstermez.</p></div>',
        unsafe_allow_html=True)

branded = data.dropna(subset=["marka"])
if len(branded):
    st.subheader("Marka bazında fiyat (Trendyol, TRY)")
    brand = branded.groupby("marka").agg(urun=("urun_id", "size"), medyan=("guncel_fiyat", "median"),
                                         q1=("guncel_fiyat", lambda s: s.quantile(0.25)),
                                         q3=("guncel_fiyat", lambda s: s.quantile(0.75)), puan=("urun_puani", "mean")).reset_index()
    brand = brand[brand["urun"] >= 20].sort_values("medyan", ascending=False)
    st.plotly_chart(charts.bar_h(brand, "medyan", "marka", f"En az 20 ürünü olan {len(brand)} markanın medyan fiyatı",
                                 "Medyan fiyat (TRY)", color=charts.ORANGE), width="stretch")
    st.dataframe(brand.rename(columns={"marka": "Marka", "urun": "Ürün", "medyan": "Medyan", "q1": "Q1", "q3": "Q3",
                                       "puan": "Ortalama puan"}).style.format(precision=2, thousands=".", decimal=","),
                 width="stretch", hide_index=True)

st.subheader("Alt kategori içinde fiyat yayılımı")
spread = data.groupby(["pazaryeri", "alt_kategori"], observed=True)["guncel_fiyat"].agg(
    urun="size", medyan="median", p10=lambda s: s.quantile(0.1), p90=lambda s: s.quantile(0.9)).reset_index()
spread = spread[spread["urun"] >= 30]
spread["P90 / P10"] = spread["p90"] / spread["p10"]
st.dataframe(spread.sort_values("P90 / P10", ascending=False).rename(columns={
    "pazaryeri": "Pazaryeri", "alt_kategori": "Alt kategori", "urun": "Ürün", "medyan": "Medyan", "p10": "P10", "p90": "P90"})
    .style.format(precision=2, thousands=".", decimal=","), width="stretch", hide_index=True)
st.caption(f"{num(len(spread))} alt kategori (en az 30 ürün). P90/P10 yüksekse aynı alt kategoride fiyat rekabeti alanı geniştir.")
