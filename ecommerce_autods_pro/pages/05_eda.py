import streamlit as st

from src.analytics import eda
from src.visualization import charts, ui

ui.page_header("Keşifsel Veri Analizi (EDA)", "Her analiz: amaç, yöntem, örneklem, grafik, bulgular, yorum, ticari anlam, sınırlılık")
if not ui.data_ready():
    st.stop()
df = ui.product_filters(ui.load_table("urunler"))
st.caption("Tüm sayılar ve yorumlardaki değerler kenar çubuğundaki filtrelere göre yeniden hesaplanır.")

sections = ["Yapı ve kalite", "Dağılımlar", "Aykırı değer ve korelasyon", "İlişkiler", "Zaman"]
t1, t2, t3, t4, t5 = st.tabs(sections)
with t1:
    ui.analysis_card(eda.overview(df))
    miss = eda.missing(df)
    ui.analysis_card(miss, charts.bar_h(miss["tablo"].assign(oran=miss["tablo"]["Eksik oranı"] * 100), "oran", "Sütun",
                                        "Sütun bazında eksik veri oranı", "Eksik oranı (%)", fmt=".1f"),
                     table_format={"Eksik oranı": "{:.1%}"})
    ui.analysis_card(eda.duplicates(df))
with t2:
    ui.analysis_card(eda.descriptives(df))
    ui.analysis_card(eda.price_distribution(df), charts.price_histograms(df))
    cat = eda.category_distribution(df)
    ui.analysis_card(cat, charts.bar_h(cat["tablo"], "Ürün sayısı", "Ana kategori", "Ana kategoriye göre ürün sayısı", "Ürün sayısı"),
                     table_format={"Pay": "{:.1%}"})
    brand = eda.brand_distribution(df)
    fig = charts.bar_h(brand["tablo"], "Ürün sayısı", "Marka", "En çok ürünü olan 20 marka", "Ürün sayısı",
                       color=charts.ORANGE) if len(brand["tablo"]) else None
    ui.analysis_card(brand, fig, table_format={"Pay": "{:.1%}"})
    market = eda.marketplace_distribution(df)
    ui.analysis_card(market, charts.donut(market["tablo"], "Pazaryeri", "Ürün sayısı", "Pazaryeri payları", charts.MARKET_COLORS),
                     table_format={"Pay": "{:.1%}"})
with t3:
    markets = [m for m in charts.MARKET_COLORS if m in set(df["pazaryeri"])]
    sel = st.selectbox("Pazaryeri", markets, key="eda_market")
    out = eda.outliers(df)
    out_table = out["tablo"].assign(etiket=out["tablo"]["Pazaryeri"] + " - " + out["tablo"]["Değişken"],
                                    oran=out["tablo"]["Aykırı oranı"] * 100)
    ui.analysis_card(out, charts.bar_h(out_table, "oran", "etiket", "1,5×IQR sınırı dışındaki kayıtların oranı",
                                       "Aykırı oranı (%)", fmt=".1f"), table_format={"Aykırı oranı": "{:.1%}"})
    corr = eda.correlations(df, sel)
    fig = charts.heatmap(corr["tablo"], f"Spearman korelasyon matrisi - {sel}") if len(corr["tablo"]) else None
    ui.analysis_card(corr, fig, show_table=False)
with t4:
    ui.analysis_card(eda.relation(df, "guncel_fiyat", "urun_puani"),
                     charts.scatter_relation(df, "guncel_fiyat", "urun_puani", "Güncel fiyat (log)", "Ürün puanı"),
                     table_format={"p": "{:.2e}"})
    ui.analysis_card(eda.relation(df, "guncel_fiyat", "yorum_sayisi"),
                     charts.scatter_relation(df, "guncel_fiyat", "yorum_sayisi", "Güncel fiyat (log)", "Yorum sayısı (log)", log_y=True),
                     table_format={"p": "{:.2e}"})
    disc = df[df["indirim_orani"] > 0]
    ui.analysis_card(eda.relation(df, "indirim_orani", "urun_puani"),
                     charts.scatter_relation(disc, "indirim_orani", "urun_puani", "İndirim oranı", "Ürün puanı", log_x=False)
                     if disc["urun_puani"].notna().sum() >= 10 else None, table_format={"p": "{:.2e}"})
    price = eda.category_price(df)
    ui.analysis_card(price, charts.box_by_category(df, sel), table_format={"p": "{:.2e}", "ε²": "{:.3f}", "H": "{:.1f}"})
with t5:
    st.caption("Zaman serileri işlem tarihi içeren kaynaklardan gelir; ürün filtreleri bu sekmeyi etkilemez.")
    for name, label, color in (("uci_aylik", "UK Online Retail (GBP)", charts.AQUA), ("olist_aylik", "Olist (BRL)", charts.BLUE)):
        monthly = ui.load_table(name)
        result = eda.price_history(monthly, label)
        ui.analysis_card(result, charts.time_series(monthly, "ay", "medyan_fiyat", f"Aylık medyan birim fiyat - {label}",
                                                    "Medyan birim fiyat", color), show_table=False)
        st.plotly_chart(charts.time_series(monthly, "ay", "ciro", f"Aylık ciro - {label}", "Ciro", color), width="stretch")
