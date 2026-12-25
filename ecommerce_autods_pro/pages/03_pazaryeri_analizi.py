import streamlit as st

from src.analytics import eda
from src.analytics.eda import num
from src.visualization import charts, ui

ui.page_header("Pazaryeri Analizi", "Pazaryerlerinin katalog büyüklüğü, fiyat yapısı ve puan dağılımı")
if not ui.data_ready():
    st.stop()
df = ui.product_filters(ui.load_table("urunler"))
result = eda.marketplace_distribution(df)
table = result["tablo"]
ui.kpi_row([(r["Pazaryeri"], num(r["Ürün sayısı"]), f"medyan {num(r['Medyan fiyat'])} {r['Para birimi']}")
            for _, r in table.iterrows()])
st.write("")
ui.analysis_card(result, charts.donut(table, "Pazaryeri", "Ürün sayısı", "Pazaryeri payları (ürün sayısı)", charts.MARKET_COLORS),
                 table_format={"Pay": "{:.1%}"})
ui.analysis_card(eda.price_distribution(df), charts.price_histograms(df))

rated = df.dropna(subset=["urun_puani"])
if len(rated):
    st.subheader("Ürün puanı dağılımı")
    cols = st.columns(rated["pazaryeri"].nunique())
    for col, (market, grp) in zip(cols, rated.groupby("pazaryeri", observed=True)):
        with col:
            st.plotly_chart(charts.histogram(grp["urun_puani"], f"{market} (n = {num(len(grp))})", "Ürün puanı (1-5)",
                                             charts.MARKET_COLORS.get(market, charts.BLUE), bins=20,
                                             vline=float(grp["urun_puani"].mean()), vline_label="ortalama"),
                            width="stretch")
    st.caption("Puanlar üst uca yığılmıştır (tavan etkisi). Olist puanı, ürünü içeren siparişlerin değerlendirme "
               "ortalamasıdır; Trendyol puanı pazaryerinin yayımladığı ürün ortalamasıdır. UCI verisinde puan yoktur.")

sellers = df.groupby(["pazaryeri", "satici"], observed=True).size().reset_index(name="urun")
top = sellers.sort_values("urun", ascending=False).groupby("pazaryeri", observed=True).head(1)
st.subheader("Satıcı yoğunlaşması")
conc = sellers.groupby("pazaryeri", observed=True)["urun"].agg(
    satici_sayisi="size", en_buyuk_satici_urun="max", toplam="sum").reset_index()
conc["En büyük satıcının payı"] = conc["en_buyuk_satici_urun"] / conc["toplam"]
st.dataframe(conc.rename(columns={"pazaryeri": "Pazaryeri", "satici_sayisi": "Satıcı sayısı",
                                  "en_buyuk_satici_urun": "En büyük satıcının ürün sayısı", "toplam": "Toplam ürün"})
             .style.format({"En büyük satıcının payı": "{:.1%}"}), width="stretch", hide_index=True)
st.caption("UCI verisi tek bir perakendeciye aittir; bu yüzden satıcı sayısı 1'dir. Bu bir pazaryeri değil, tek satıcılı mağazadır.")
