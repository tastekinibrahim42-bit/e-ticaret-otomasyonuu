import streamlit as st

from src.analytics.eda import num, pct
from src.visualization import charts, ui

ui.page_header("Anomali Tespiti", "Isolation Forest ve Autoencoder ile olağandışı müşteri davranış profilleri")
if not ui.data_ready():
    st.stop()
cust, a = ui.load_table("musteriler"), ui.load_json("model_sonuclari.json")["anomali"]
st.markdown(ui.badge(True) + " UCI Online Retail II müşteri davranışları", unsafe_allow_html=True)
st.warning("Veride dolandırıcılık veya kötüye kullanım etiketi yoktur. Aşağıdaki işaretler yalnızca istatistiksel olarak "
           "olağandışı profillerdir (çoğu büyük toptancı müşteri). Hiçbiri dolandırıcılık tespiti olarak yorumlanamaz.")
ui.kpi_row([
    ("Müşteri", num(a["musteri_sayisi"]), "davranış matrisi"),
    ("Isolation Forest", num(a["iso_anomali"]), f"beklenen oran {pct(a['kontaminasyon'])}"),
    ("Autoencoder", num(a["ae_anomali"]), "yeniden kurma hatası üst dilimi"),
    ("İki yöntem ortak", num(a["ortak_anomali"]), f"Jaccard {num(a['jaccard'], 2)}"),
])
st.write("")
with st.sidebar:
    st.markdown("### Filtreler")
    states = ["İki yöntem de olağandışı", "Yalnız Isolation Forest", "Yalnız Autoencoder", "Olağan"]
    sel = st.multiselect("Durum", states, default=states, key="an_state", placeholder="Tümü")
    countries = st.multiselect("Ülke", list(cust["ulke"].value_counts().index), key="an_country", placeholder="Tümü")
view = cust[cust["durum"].isin(sel)] if sel else cust
if countries:
    view = view[view["ulke"].isin(countries)]
colors = {"Olağan": charts.STATUS["neutral"], "Yalnız Isolation Forest": charts.BLUE,
          "Yalnız Autoencoder": charts.YELLOW, "İki yöntem de olağandışı": charts.ORANGE}
st.plotly_chart(charts.category_scatter(view, "iso_skor", "ae_hata", "durum", "Isolation Forest skoru ve Autoencoder yeniden kurma hatası",
                                        "Isolation Forest skoru (yüksek = daha olağandışı)", "Autoencoder hatası (log ölçek)", colors,
                                        max_points=4000, hover=["frequency", "monetary", "en_sapan_ozellik"]).update_yaxes(type="log"),
                width="stretch")
st.markdown(
    f'<div class="tp-card"><h5>Amaç</h5><p>Tipik müşteri davranışından belirgin sapan profilleri incelemeye aday olarak işaretlemek.</p>'
    f'<h5>Yöntem</h5><p>Özellikler: {", ".join(a["ozellikler"])} (log dönüşümlü, RobustScaler). '
    f'{"; ".join(f"{k}: {v}" for k, v in a["parametreler"].items())}.</p>'
    f'<h5>Kullanılan kayıt sayısı</h5><p>{num(a["musteri_sayisi"])} müşteri</p>'
    f'<h5>Sayısal bulgular</h5><ul><li>Her iki yöntemin de işaretlediği müşteri: {num(a["ortak_anomali"])}.</li>'
    f'<li>Yöntemlerin örtüşmesi (Jaccard): {num(a["jaccard"], 2)}.</li></ul>'
    f'<h5>Akademik yorum</h5><p>İki yöntemin örtüşmesi düşüktür; her yöntem farklı türde sapmayı yakalar. '
    f'Etiket olmadığı için doğruluk, kesinlik veya duyarlılık hesaplanamaz; işaretler hipotez üretmek içindir.</p>'
    f'<h5>Ticari anlamı</h5><p>Ortak işaretlenen profiller elle incelemeye öncelik verilecek küçük bir liste sunar '
    f'(örneğin kurumsal alıcılar, olağandışı iptal oranı).</p>'
    f'<h5>Sınırlılıklar</h5><p>Kontaminasyon oranı ({pct(a["kontaminasyon"])}) varsayımdır; işaretlenen müşteri sayısını doğrudan belirler. '
    f'Sonuç bir doğruluk ölçüsü taşımaz.</p></div>', unsafe_allow_html=True)
flagged = view[view["durum"] != "Olağan"].sort_values("iso_skor", ascending=False)
st.subheader(f"Olağandışı işaretlenen profiller ({num(len(flagged))})")
st.dataframe(flagged[["musteri_id", "ulke", "durum", "en_sapan_ozellik", "frequency", "monetary", "ortalama_sepet",
                      "maks_fatura_tutari", "iptal_orani", "iso_skor", "ae_hata"]].head(500)
             .style.format({"monetary": "{:,.0f}", "ortalama_sepet": "{:,.0f}", "maks_fatura_tutari": "{:,.0f}",
                            "iptal_orani": "{:.1%}", "iso_skor": "{:.3f}", "ae_hata": "{:.3f}"}),
             width="stretch", hide_index=True)
