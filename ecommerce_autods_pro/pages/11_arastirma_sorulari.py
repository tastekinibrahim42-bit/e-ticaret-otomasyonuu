import pandas as pd
import streamlit as st

from src.analytics.eda import num
from src.visualization import charts, ui

ui.page_header("Araştırma Soruları ve Bulgular", "Proje öneri formundaki özgün sorular ve veriye dayalı yanıtları")
if not ui.data_ready():
    st.stop()
research, models = ui.load_json("arastirma.json"), ui.load_json("model_sonuclari.json")
st.markdown(f"Sorular **{research['form_kaynagi']}** belgesinden değiştirilmeden alınmıştır. "
            f"Yanıtlar {ui.fmt_date(research['uretim_zamani'])} tarihli boru hattı çıktılarından üretilir.")
st.dataframe(pd.DataFrame([{"Kod": q["kod"], "Araştırma sorusu": q["soru"], "Sonuç": q["karar"]} for q in research["sorular"]]),
             width="stretch", hide_index=True)


def figure(kind: str):
    if kind == "roc":
        metrics = ui.load_table("churn_metrikler")
        best = metrics[metrics["model"] == models["churn"]["en_iyi_model"]].iloc[0]
        return charts.roc_curve(ui.load_table("churn_roc"), best["roc_auc"], models["churn"]["en_iyi_model"])
    if kind == "esneklik":
        elas = ui.load_table("esneklik")
        return charts.histogram(elas["esneklik"].clip(-8, 4), f"Ürün bazında fiyat esnekliği (n = {num(len(elas))})",
                                "Esneklik (log-log eğim; -8 ve 4 dışı uçlar sınıra toplandı)", vline=-1, vline_label="e = -1")
    cf = models["oneri"]["cf"]
    comp = pd.DataFrame({"Ölçüt": [f"İsabet@{cf['k']}", f"Kesinlik@{cf['k']}"],
                         "cf": [cf["cf_isabet_orani"] * 100, cf["cf_precision"] * 100],
                         "pop": [cf["pop_isabet_orani"] * 100, cf["pop_precision"] * 100]})
    return charts.grouped_bar(comp, "Ölçüt", {"cf": "Ürün tabanlı işbirlikçi filtreleme", "pop": "Popülerlik (referans)"},
                              "Öneri yöntemlerinin karşılaştırması (zamansal test)", "Yüzde (%)", fmt=".1f")


for tab, q in zip(st.tabs([q["kod"] for q in research["sorular"]] + ["Ek keşif soruları"]), research["sorular"] + [None]):
    with tab:
        if q is None:
            st.caption("Bu sorular öneri formunda yer almaz; EDA bulgularıyla yanıtlanan ek keşif sorularıdır.")
            for item in research["ek_kesif"]:
                st.markdown(f"**{item['soru']}** - _{item['durum']}_  \n{item['cevap']}")
                for line in item["kanit"]:
                    st.markdown(f"- {line}")
            continue
        st.markdown(f"### {q['kod']} - {q['karar']}")
        st.markdown(f'<div class="tp-card"><h5>1. Orijinal araştırma sorusu</h5><p><b>{q["soru"]}</b></p>'
                    f'<h5>2. Kullanılan veri seti</h5><p>{q["veri_seti"]}</p>'
                    f'<h5>3. Araştırma yöntemi</h5><p>{q["yontem"]}</p>'
                    f'<h5>4. Örneklem büyüklüğü</h5><p>{q["orneklem"]}</p></div>', unsafe_allow_html=True)
        st.markdown("**5. İlgili grafik**")
        st.plotly_chart(figure(q["grafik"]), width="stretch")
        stats_html = "".join(f"<li>{s}</li>" for s in q["istatistik"])
        st.markdown(f'<div class="tp-card"><h5>6. İstatistiksel sonuç</h5><ul>{stats_html}</ul>'
                    f'<h5>7. Bulguların açıklaması</h5><p>{q["bulgular"]}</p>'
                    f'<h5>8. Araştırma sorusunun cevabı</h5><p><b>{q["cevap"]}</b></p>'
                    f'<h5>9. Sınırlılıklar</h5><p>{q["sinirliliklar"]}</p>'
                    f'<h5>10. Sonuç ve öneriler</h5><p>{q["oneri"]}</p></div>', unsafe_allow_html=True)
