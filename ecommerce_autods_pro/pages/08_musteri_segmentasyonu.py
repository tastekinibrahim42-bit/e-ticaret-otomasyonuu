import streamlit as st

from src.analytics.eda import num, pct
from src.models.rfm import SEGMENT_ORDER
from src.visualization import charts, ui

ui.page_header("Müşteri Segmentasyonu", "RFM skorları, kural tabanlı segmentler ve K-Means kümeleri")
if not ui.data_ready():
    st.stop()
st.markdown(ui.badge(True) + " UCI Online Retail II müşteri işlemleri (GBP)", unsafe_allow_html=True)
cust, k_eval, models = ui.load_table("musteriler"), ui.load_table("kmeans_k"), ui.load_json("model_sonuclari.json")

with st.sidebar:
    st.markdown("### Filtreler")
    countries = cust["ulke"].value_counts()
    sel_country = st.multiselect("Ülke", list(countries.index), key="seg_country", placeholder="Tümü")
    sel_seg = st.multiselect("RFM segmenti", SEGMENT_ORDER, key="seg_seg", placeholder="Tümü")
    max_rec = st.slider("En fazla recency (gün)", 0, int(cust["recency"].max()), int(cust["recency"].max()), key="seg_rec")
view = cust[cust["recency"] <= max_rec]
if sel_country:
    view = view[view["ulke"].isin(sel_country)]
if sel_seg:
    view = view[view["segment"].isin(sel_seg)]
if view.empty:
    st.warning("Seçili filtrelerle müşteri yok.")
    st.stop()

ui.kpi_row([
    ("Müşteri", num(len(view)), f"toplam {num(len(cust))}"),
    ("Medyan recency", f"{num(view['recency'].median(), 0)} gün", "son alışverişten beri"),
    ("Medyan fatura", num(view["frequency"].median(), 0), "müşteri başına"),
    ("Medyan harcama", f"{num(view['monetary'].median())} GBP", "gözlenen toplam"),
])
st.write("")
seg = view.groupby("segment").agg(musteri=("musteri_id", "size"), ciro=("monetary", "sum"), ort_ciro=("monetary", "mean"),
                                  medyan_ciro=("monetary", "median"), ort_recency=("recency", "mean"),
                                  ort_frequency=("frequency", "mean")).reindex(SEGMENT_ORDER).dropna(how="all").reset_index()
seg["musteri_payi"], seg["ciro_payi"] = seg["musteri"] / seg["musteri"].sum(), seg["ciro"] / seg["ciro"].sum()
left, right = st.columns(2)
with left:
    st.plotly_chart(charts.bar_h(seg, "musteri", "segment", "Segmentlere göre müşteri sayısı", "Müşteri"), width="stretch")
with right:
    st.plotly_chart(charts.bar_h(seg, "ort_ciro", "segment", "Müşteri başına ortalama gözlenen harcama (GBP)",
                                 "Ortalama harcama (GBP)", color=charts.AQUA), width="stretch")
top = seg.loc[seg["ort_ciro"].idxmax()]
st.markdown(
    f'<div class="tp-card"><h5>Amaç</h5><p>Öneri formundaki gösterge paneli sorusu: hangi müşteri segmenti en yüksek '
    f'yaşam boyu değere sahip?</p><h5>Yöntem</h5><p>Recency, frequency ve monetary değerleri beşte birlik dilimlere '
    f'(1-5) ayrıldı; segmentler skor kurallarıyla atandı. Yaşam boyu değer için tahmin modeli kullanılmadı; '
    f'gözlenen iki yıllık toplam harcama gösterildi.</p><h5>Kullanılan kayıt sayısı</h5><p>{num(len(view))} müşteri</p>'
    f'<h5>Sayısal bulgular</h5><ul><li>En yüksek ortalama harcama: {top["segment"]} ({num(top["ort_ciro"])} GBP; '
    f'medyan {num(top["medyan_ciro"])} GBP).</li><li>Bu segment müşterilerin {pct(top["musteri_payi"])} kadarını, '
    f'cironun {pct(top["ciro_payi"])} kadarını oluşturuyor.</li></ul>'
    f'<h5>Akademik yorum</h5><p>Ciro az sayıda müşteride yoğunlaşmıştır (Pareto benzeri). Ortalama ile medyan arasındaki '
    f'fark, segment içinde de birkaç çok büyük (toptancı) müşterinin bulunduğunu gösterir.</p>'
    f'<h5>Ticari anlamı</h5><p>Elde tutma bütçesi önce yüksek değerli segmente, geri kazanım kampanyaları "Riskli" segmente yönlendirilebilir.</p>'
    f'<h5>Sınırlılıklar</h5><p>Segment sınırları dilim tabanlıdır ve veriye görelidir. Gözlenen harcama gelecekteki değeri garanti etmez; '
    f'kâr marjı bilinmediği için değer ciro cinsindendir.</p></div>', unsafe_allow_html=True)
st.dataframe(seg.rename(columns={"segment": "Segment", "musteri": "Müşteri", "ciro": "Toplam ciro", "ort_ciro": "Ort. harcama",
                                 "medyan_ciro": "Medyan harcama", "ort_recency": "Ort. recency", "ort_frequency": "Ort. fatura",
                                 "musteri_payi": "Müşteri payı", "ciro_payi": "Ciro payı"})
             .style.format({"Müşteri payı": "{:.1%}", "Ciro payı": "{:.1%}"}, precision=1, thousands=".", decimal=","),
             width="stretch", hide_index=True)

st.subheader("K-Means kümeleme")
info = models["rfm"]
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(charts.time_series(k_eval, "k", "inertia", "Dirsek yöntemi (küme içi kareler toplamı)", "Atalet").update_traces(
        hovertemplate="k = %{x}<br>Atalet: %{y:,.0f}<extra></extra>").update_xaxes(title="Küme sayısı (k)", dtick=1),
        width="stretch")
with c2:
    st.plotly_chart(charts.bar_v(k_eval, "k", "silhouette", "Siluet skoru", "Siluet", fmt=".3f").update_xaxes(title="Küme sayısı (k)"),
                    width="stretch")
names = sorted(view["kume"].dropna().unique())
st.plotly_chart(charts.category_scatter(view, "pca_1", "pca_2", "kume", f"K-Means (k = {info['k']}) kümeleri, 2 boyutlu PCA uzayı",
                                        "1. temel bileşen", "2. temel bileşen", dict(zip(names, charts.SERIES)),
                                        hover=["recency", "frequency", "monetary"]), width="stretch")
best_overall = k_eval.loc[k_eval["silhouette"].idxmax()]
st.markdown(
    f'<div class="tp-card"><h5>Yöntem</h5><p>log(1+R), log(1+F), log(1+M) standartlaştırıldı; k = 2-8 için K-Means çalıştırıldı. '
    f'Segment kullanılabilirliği için k, 3-6 aralığında en yüksek siluet skoruna göre seçildi.</p>'
    f'<h5>Sayısal bulgular</h5><ul><li>Seçilen k = {info["k"]}, siluet {num(info["silhouette"], 3)}.</li>'
    f'<li>Tüm aralıkta en yüksek siluet k = {int(best_overall["k"])} ({num(best_overall["silhouette"], 3)}).</li>'
    f'<li>İki PCA bileşeni varyansın {pct(sum(info["pca_aciklanan_varyans"]))} kadarını açıklıyor.</li></ul>'
    f'<h5>Akademik yorum</h5><p>Siluet değerleri orta düzeydedir; müşteriler keskin ayrışan gruplar yerine sürekli bir '
    f'yelpaze oluşturur. Kümeler doğal sınıflar değil, kullanışlı bir bölümlemedir.</p>'
    f'<h5>Sınırlılıklar</h5><p>K-Means küresel kümeler varsayar ve başlangıç değerlerine duyarlıdır (10 başlangıç, sabit tohum kullanıldı).</p></div>',
    unsafe_allow_html=True)
st.dataframe(ui.load_table("kume_ozet")[["kume", "musteri_sayisi", "ort_recency", "ort_frequency", "ort_monetary", "toplam_ciro"]]
             .style.format(precision=1, thousands=".", decimal=","), width="stretch", hide_index=True)
