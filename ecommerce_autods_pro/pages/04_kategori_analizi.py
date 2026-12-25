import streamlit as st

from src.analytics import eda
from src.visualization import charts, ui

ui.page_header("Kategori Analizi", "Ana ve alt kategori dağılımı, kategoriler arası fiyat farklılıkları")
if not ui.data_ready():
    st.stop()
df = ui.product_filters(ui.load_table("urunler"))

dist = eda.category_distribution(df)
ui.analysis_card(dist, charts.bar_h(dist["tablo"], "Ürün sayısı", "Ana kategori", "Ana kategoriye göre ürün sayısı", "Ürün sayısı"),
                 table_format={"Pay": "{:.1%}"})
st.plotly_chart(charts.treemap(df), width="stretch")

price = eda.category_price(df)
markets = [m for m in charts.MARKET_COLORS if m in set(df["pazaryeri"])]
market = st.selectbox("Kutu grafiği için pazaryeri", markets)
ui.analysis_card(price, charts.box_by_category(df, market), table_format={"p": "{:.2e}", "ε²": "{:.3f}", "H": "{:.1f}"})

st.subheader("Kategori ve pazaryerine göre ürün sayısı")
pivot = df.pivot_table(index="ana_kategori", columns="pazaryeri", values="urun_id", aggfunc="count", fill_value=0, observed=True)
st.dataframe(pivot.sort_values(pivot.columns[0], ascending=False), width="stretch")
