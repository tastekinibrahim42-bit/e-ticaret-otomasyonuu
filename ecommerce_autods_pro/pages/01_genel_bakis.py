import streamlit as st

from src.analytics import eda
from src.analytics.eda import num
from src.visualization import charts, ui

ui.page_header("TicaretPulse - Genel Bakış",
               "E-ticaret otomasyonu: müşteri davranış analizi, dinamik fiyatlandırma ve ürün öneri sistemi")
if not ui.data_ready():
    st.stop()
meta, products, research = ui.load_json("meta.json"), ui.load_table("urunler"), ui.load_json("arastirma.json")

st.markdown(ui.badge(True) + " Aşağıdaki tüm sayılar işlenmiş veri dosyalarından hesaplanır.", unsafe_allow_html=True)
st.write("")
ui.kpi_row([
    ("Toplam kayıt", num(meta["toplam_kayit"]), "ürün + işlem satırı (gerçek + sentetik)"),
    ("Benzersiz ürün", num(meta["benzersiz_urun"]), "gerçek, tekilleştirilmiş"),
    ("Gerçek veri", num(meta["gercek_kayit"]), f"{num(meta['gercek_urun'])} ürün + {num(meta['gercek_islem'])} işlem"),
    ("Sentetik veri", num(meta["sentetik_kayit"]), "yalnız kural motoru demosu"),
])
st.write("")
ui.kpi_row([
    ("Pazaryeri", num(meta["pazaryeri_sayisi"]), "veri kaynağı pazaryeri"),
    ("Kategori", num(meta["kategori_sayisi"]), f"{num(meta['alt_kategori_sayisi'])} alt kategori"),
    ("Son veri güncellemesi", ui.fmt_date(meta.get("son_veri_guncellemesi")), "son başarılı toplama"),
    ("Son model eğitimi", ui.fmt_date(meta.get("son_model_egitimi")), "tüm modeller"),
])
st.write("")
left, right = st.columns(2)
market = eda.marketplace_distribution(products)
with left:
    st.plotly_chart(charts.donut(market["tablo"], "Pazaryeri", "Ürün sayısı", "Pazaryerine göre benzersiz ürün",
                                 charts.MARKET_COLORS), width="stretch")
with right:
    cats = eda.category_distribution(products)["tablo"].head(10)
    st.plotly_chart(charts.bar_h(cats, "Ürün sayısı", "Ana kategori", "En büyük 10 ana kategori", "Ürün sayısı"),
                    width="stretch")

st.subheader("Araştırma sorularının durumu")
for q in research.get("sorular", []):
    st.markdown(f"**{q['kod']} - {q['karar']}**  \n{q['soru']}")
st.caption("Ayrıntılı yöntem, istatistik ve sınırlılıklar için 'Araştırma Soruları ve Bulgular' sayfasına bakın.")

st.subheader("Veri hakkında açık not")
st.markdown(
    "- Gerçek veriler lisanslı açık veri setlerinden gelir: UCI Online Retail II (işlem), Olist (ürün + sipariş), "
    "Turkish E-Commerce Product Returns (Trendyol ürün ve yorumları).\n"
    "- Pazaryerlerinden canlı otomatik tarama yapılmadı; ayrıntı 'Veri Kaynakları' sayfasındadır.\n"
    "- Sentetik veri yalnızca 'Dinamik Fiyatlandırma' sayfasındaki rakip fiyat kural motoru demosunda kullanılır ve "
    "hiçbir istatistiksel sonuca dahil edilmez.")
