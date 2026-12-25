import pandas as pd
import streamlit as st

from src.analytics.eda import num, pct
from src.visualization import charts, ui

ui.page_header("Makine Öğrenmesi", "Model kartları: eğitim verisi, özellikler, parametreler, doğrulama, metrikler, sınırlılıklar")
if not ui.data_ready():
    st.stop()
m = ui.load_json("model_sonuclari.json")
trained = ui.fmt_date(m["egitim_tarihi"])
st.markdown(ui.badge(True) + f" Tüm modeller UCI Online Retail II ile eğitildi. Son eğitim: **{trained}**", unsafe_allow_html=True)


def card(title: str, rows: dict) -> None:
    body = "".join(f"<h5>{k}</h5><p>{v}</p>" for k, v in rows.items())
    st.markdown(f'<div class="tp-card"><p><b>{title}</b></p>{body}</div>', unsafe_allow_html=True)


t1, t2, t3, t4 = st.tabs(["Churn tahmini", "Harcama tahmini", "Öneri sistemi", "Tüm modeller (özet)"])
churn, info = m["churn"], m["churn"]["bilgi"]
metrics = ui.load_table("churn_metrikler")
with t1:
    best = metrics[metrics["model"] == churn["en_iyi_model"]].iloc[0]
    ui.kpi_row([("En iyi model", churn["en_iyi_model"], "ROC-AUC'ye göre"),
                ("ROC-AUC", num(best["roc_auc"], 3), f"%95 GA {num(best['auc_ci_alt'], 3)} - {num(best['auc_ci_ust'], 3)}"),
                ("F1", num(best["f1"], 3), f"kesinlik {num(best['precision'], 3)}, duyarlılık {num(best['recall'], 3)}"),
                ("Test müşterisi", num(info["test_n"]), f"terk oranı {pct(info['test_churn_orani'])}")])
    st.write("")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.roc_curve(ui.load_table("churn_roc"), best["roc_auc"], churn["en_iyi_model"]), width="stretch")
    with right:
        st.plotly_chart(charts.bar_h(ui.load_table("churn_onem"), "onem", "ozellik", "Öznitelik önemleri (en iyi model)",
                                     "Göreli önem", fmt=".3f"), width="stretch")
    st.plotly_chart(charts.bar_h(metrics, "roc_auc", "model", "Modellerin ROC-AUC karşılaştırması (zaman dışı test)", "ROC-AUC",
                                 fmt=".3f", height=300), width="stretch")
    st.dataframe(metrics.rename(columns={"model": "Model", "roc_auc": "ROC-AUC", "auc_ci_alt": "GA alt", "auc_ci_ust": "GA üst",
                                         "pr_auc": "PR-AUC", "accuracy": "Doğruluk", "precision": "Kesinlik", "recall": "Duyarlılık", "f1": "F1"})
                 .style.format(precision=3, decimal=",", na_rep="-"), width="stretch", hide_index=True)
    card("Model kartı - müşteri terk (churn) tahmini", {
        "Eğitim veri seti": f"UCI Online Retail II; eğitim kesimi {info['egitim_kesim']} ({num(info['egitim_n'])} müşteri), "
                            f"test kesimi {info['test_kesim']} ({num(info['test_n'])} müşteri). Son 365 günde alışveriş yapmış müşteriler.",
        "Hedef": f"Kesim tarihinden sonraki {info['pencere_gun']} günde hiç alışveriş yapmama (1 = terk).",
        "Kullanılan özellikler": ", ".join(info["ozellikler"]) + " (log dönüşümlü).",
        "Model parametreleri": "; ".join(f"{k}: {v}" for k, v in info["parametreler"].items()),
        "Eğitim ve test yöntemi": "Zaman dışı doğrulama. Öznitelikler yalnız kesim öncesinden, hedef yalnız kesim sonrasından üretilir; "
                                  "test etiket penceresi eğitimde hiç kullanılmaz (veri sızıntısı önlemi).",
        "Model sınırlılıkları": "Terk, sözleşmesiz ortamda gözlenmez; 183 gün alışveriş yapmama olarak tanımlandı. Tek perakendeci, 2009-2011. "
                                "Formda planlanan XGBoost yerine eşdeğer bir gradient boosting (scikit-learn HistGB) kullanıldı.",
        "Son eğitim tarihi": trained,
    })
with t2:
    s = churn["harcama"]
    ui.kpi_row([("Spearman ρ", num(s["spearman"], 3), f"basit yöntem {num(s['spearman_naif'], 3)}"),
                ("R² (log)", num(s["r2_log"], 3), "test dönemi"),
                ("MAE", f"{num(s['mae'], 0)} GBP", f"basit yöntem {num(s['mae_naif'], 0)} GBP"),
                ("Medyan gerçek harcama", f"{num(s['medyan_gercek'])} GBP", "183 gün")])
    card("Model kartı - gelecek dönem harcama tahmini (RFM'nin parasal boyutu)", {
        "Eğitim veri seti": "Churn modeliyle aynı müşteri anlık görüntüleri.",
        "Hedef": "Kesim sonrası 183 gündeki toplam harcama (log1p dönüşümlü).",
        "Kullanılan özellikler": ", ".join(info["ozellikler"]) + ".",
        "Model parametreleri": "HistGradientBoostingRegressor: 200 iterasyon, öğrenme oranı 0,05, max_depth=4.",
        "Eğitim ve test yöntemi": "Zaman dışı doğrulama; basit referans = geçmiş günlük ortalama harcama × 183.",
        "Performans yorumu": "Harcama sıralaması orta-güçlü düzeyde öngörülebilir, tutar tahmini ise basit yöntemden belirgin "
                             "biçimde iyi değildir. Model dilim/sıralama amaçlı kullanılmalıdır.",
        "Model sınırlılıkları": "Harcama dağılımı çok çarpıktır; birkaç toptancı müşteri MAE değerini büyütür.",
        "Son eğitim tarihi": trained,
    })
with t3:
    rec, cf = m["oneri"], m["oneri"]["cf"]
    ui.kpi_row([("Birliktelik kuralı", num(rec["kural"].get("kural_sayisi", 0)), f"{num(rec['kural']['sik_kume_sayisi'])} sık küme"),
                (f"İsabet@{cf['k']} (CF)", pct(cf["cf_isabet_orani"]), f"popülerlik {pct(cf['pop_isabet_orani'])}"),
                (f"Kesinlik@{cf['k']} (CF)", pct(cf["cf_precision"], 2), f"popülerlik {pct(cf['pop_precision'], 2)}"),
                ("Değerlendirilen müşteri", num(cf["degerlendirilen_musteri"]), f"ayrım {rec['ayrim_tarihi']}")])
    st.write("")
    comp = pd.DataFrame({"Ölçüt": [f"İsabet@{cf['k']}", f"Kesinlik@{cf['k']}"],
                         "cf": [cf["cf_isabet_orani"] * 100, cf["cf_precision"] * 100],
                         "pop": [cf["pop_isabet_orani"] * 100, cf["pop_precision"] * 100]})
    st.plotly_chart(charts.grouped_bar(comp, "Ölçüt", {"cf": "Ürün tabanlı işbirlikçi filtreleme", "pop": "Popülerlik (referans)"},
                                       "Öneri yöntemlerinin karşılaştırması (sonraki dönemde ilk kez alınan ürünler)", "Yüzde (%)", fmt=".1f"),
                    width="stretch")
    rules = ui.load_table("kurallar")
    min_lift = st.slider("En az lift", 1.0, float(rules["lift"].quantile(0.95)), 5.0, 0.5)
    shown = rules[rules["lift"] >= min_lift][["oncul_ad", "ardil_ad", "destek", "guven", "lift"]]
    st.caption(f"{num(len(shown))} kural (en yüksek lift'e göre ilk 500 kural içinden).")
    st.dataframe(shown.rename(columns={"oncul_ad": "Sepette varsa", "ardil_ad": "Önerilen", "destek": "Destek", "guven": "Güven", "lift": "Lift"})
                 .style.format({"Destek": "{:.3f}", "Güven": "{:.2f}", "Lift": "{:.1f}"}), width="stretch", hide_index=True, height=360)
    val = rec["dogrulama"]
    card("Model kartı - çapraz satış öneri sistemi", {
        "Eğitim veri seti": f"UCI Online Retail II, {rec['ayrim_tarihi']} öncesi: {num(rec['kural']['sepet_sayisi'])} sepet.",
        "Kullanılan özellikler": "Fatura-ürün birlikteliği (kurallar); müşteri-ürün satın alma matrisi (işbirlikçi filtreleme).",
        "Model parametreleri": f"FP-Growth: en az destek {pct(rec['kural']['min_destek'])}, en az güven {pct(rec['kural']['min_guven'])}, "
                               "en çok 3 ürünlü kümeler. CF: ikili matris, kosinüs benzerliği, en az 5 müşterinin aldığı ürünler.",
        "Eğitim ve test yöntemi": "Zamansal ayrım. Hedef: müşterinin test döneminde ilk kez aldığı ürünler.",
        "Performans": (f"Kural güveni eğitimde {pct(val['egitim_guven_ort'])}, testte {pct(val['test_guven_ort'])} "
                       f"(ρ = {num(val['korelasyon'], 2)}, {val['n']} kural)." if val.get("n") else "Kural doğrulaması yapılamadı."),
        "Model sınırlılıkları": "Çevrim dışı değerlendirme; satış artışı ölçülmedi. Derin öğrenme tabanlı öneri (NCF) kurulmadı.",
        "Son eğitim tarihi": trained,
    })
with t4:
    a, e = m["anomali"], m["esneklik"]
    st.dataframe(pd.DataFrame([
        ("RFM + K-Means", "Müşteri segmentasyonu", f"{num(m['rfm']['musteri_sayisi'])} müşteri", f"k = {m['rfm']['k']}, siluet {num(m['rfm']['silhouette'], 3)}"),
        ("Churn sınıflandırma", churn["en_iyi_model"], f"{num(info['test_n'])} test müşterisi", f"ROC-AUC {num(best['roc_auc'], 3)}"),
        ("Harcama regresyonu", "HistGB regresyon", f"{num(info['test_n'])} test müşterisi", f"Spearman {num(churn['harcama']['spearman'], 3)}"),
        ("Anomali tespiti", "Isolation Forest + Autoencoder", f"{num(a['musteri_sayisi'])} müşteri", f"yöntem örtüşmesi (Jaccard) {num(a['jaccard'], 2)}"),
        ("Birliktelik kuralları", "FP-Growth", f"{num(m['oneri']['kural']['sepet_sayisi'])} sepet", f"{num(m['oneri']['kural'].get('kural_sayisi', 0))} kural"),
        ("İşbirlikçi filtreleme", "Ürün tabanlı kosinüs", f"{num(cf['degerlendirilen_musteri'])} müşteri", f"isabet@10 {pct(cf['cf_isabet_orani'])}"),
        ("Fiyat esnekliği", "Log-log regresyon", f"{num(e['ozet']['urun_sayisi'])} ürün", f"geri test iyileşmesi {pct(e['geri_test']['iyilesme_orani'])}"),
    ], columns=["Model", "Yöntem", "Veri", "Temel metrik"]), width="stretch", hide_index=True)
    st.caption("Sentetik veriyle eğitilen hiçbir model yoktur. RFM ve churn yalnızca gerçek müşteri işlem geçmişiyle kurulmuştur.")
