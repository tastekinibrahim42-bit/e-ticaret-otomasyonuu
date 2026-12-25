import pandas as pd
import streamlit as st

from config import settings
from src.analytics.eda import num, pct
from src.analytics.stats import format_p
from src.pricing.autods_engine import AutoDSEngine, PricingRuleConfig
from src.visualization import charts, ui

ui.page_header("Dinamik Fiyatlandırma", "Gerçek satışlardan fiyat esnekliği + sentetik katalogda kural motoru demosu")
if not ui.data_ready():
    st.stop()
elas, scen, models = ui.load_table("esneklik"), ui.load_table("esneklik_senaryo"), ui.load_json("model_sonuclari.json")
summary, back = models["esneklik"]["ozet"], models["esneklik"]["geri_test"]

tab_real, tab_demo = st.tabs(["Fiyat esnekliği (gerçek veri)", "Kural motoru (sentetik demo)"])
with tab_real:
    st.markdown(ui.badge(True) + " UCI Online Retail II, haftalık ürün satışları (GBP)", unsafe_allow_html=True)
    st.write("")
    ui.kpi_row([
        ("Modellenen ürün", num(summary["urun_sayisi"]), f"{num(summary['hafta_gozlem'])} ürün-hafta"),
        ("Medyan esneklik", num(summary["medyan_esneklik"], 2), "fiyat %1 artınca adet değişimi (%)"),
        ("Negatif ve anlamlı", pct(summary["anlamli_negatif_orani"]), "p < 0,05"),
        ("Geri test iyileşmesi", pct(back["iyilesme_orani"]), f"fiyatsız referansa göre, {format_p(back['wilcoxon_p'])}"),
    ])
    st.write("")
    cats = sorted(elas["ana_kategori"].dropna().unique())
    sel = st.multiselect("Ana kategori", cats, key="el_cat", placeholder="Tümü")
    view = elas[elas["ana_kategori"].isin(sel)] if sel else elas
    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.histogram(view["esneklik"].clip(-8, 4), f"Ürün bazında fiyat esnekliği (n = {num(len(view))})",
                                         "Esneklik (log-log eğim; -8 ve 4 dışı uçlar sınıra toplandı)", vline=-1,
                                         vline_label="e = -1"), width="stretch")
    with right:
        s = scen.assign(etiket=[f"{d:+.0%}" for d in scen["fiyat_degisimi"]], etki=scen["medyan_gelir_etkisi"] * 100)
        st.plotly_chart(charts.bar_v(s, "etiket", "etki", "Fiyat değişiminin medyan gelir etkisi (sabit esneklik varsayımı)",
                                     "Medyan gelir değişimi (%)", fmt=".1f"), width="stretch")
    st.markdown(
        f'<div class="tp-card"><h5>Yöntem</h5><p>Her ürün için haftalık toplam adet ile ortalama birim fiyat arasında '
        f'log-log doğrusal regresyon kuruldu; eğim fiyat esnekliğidir. En az 20 haftası olan ürünler alındı.</p>'
        f'<h5>Doğrulama</h5><p>Esneklikler {back["ayrim_tarihi"]} öncesinde tahmin edildi, sonrasındaki '
        f'{num(back["n"])} ürün-hafta gözleminde adet tahmini hatası {num(back["model_mae_log"], 3)} (log MAE); '
        f'fiyatı kullanmayan referansın hatası {num(back["referans_mae_log"], 3)}. '
        f'Ürünlerin {pct(back["model_daha_iyi_urun_orani"])} kadarında model daha iyi.</p>'
        f'<h5>Sınırlılıklar</h5><p>Maliyet ve rakip fiyat verisi yoktur; kâr değil gelir incelenir. Esneklikler '
        f'gözlemseldir: toptan satışta büyük alımlara düşük birim fiyat uygulanması (miktar iskontosu) esnekliği '
        f'olduğundan büyük gösterebilir. Sonuçlar nedensel değildir.</p></div>', unsafe_allow_html=True)

    st.subheader("Ürün bazında fiyat simülatörü")
    options = view.dropna(subset=["urun_adi"]).sort_values("ort_haftalik_adet", ascending=False).head(500)
    labels = {f"{r.urun_adi} ({r.stok_kodu})": r for r in options.itertuples()}
    if labels:
        row = labels[st.selectbox("Ürün (haftalık satışa göre ilk 500)", list(labels))]
        c1, c2 = st.columns(2)
        delta = c1.slider("Fiyat değişimi (%)", -30, 30, -10, 1) / 100
        cost_share = c2.slider("Varsayılan birim maliyet (mevcut fiyatın %'si) - kullanıcı varsayımı", 10, 95, 60, 5) / 100
        new_price = row.ort_fiyat * (1 + delta)
        qty_ratio = (1 + delta) ** row.esneklik
        base_profit = row.ort_fiyat * (1 - cost_share) * row.ort_haftalik_adet
        new_profit = (new_price - row.ort_fiyat * cost_share) * row.ort_haftalik_adet * qty_ratio
        ui.kpi_row([
            ("Esneklik", num(row.esneklik, 2), f"{format_p(row.p)}, R² {num(row.r2, 2)}, {row.hafta_sayisi} hafta"),
            ("Yeni fiyat", f"{num(new_price)} GBP", f"mevcut ortalama {num(row.ort_fiyat)} GBP"),
            ("Tahmini adet değişimi", pct(qty_ratio - 1), "haftalık"),
            ("Tahmini gelir değişimi", pct((1 + delta) * qty_ratio - 1), "haftalık"),
            ("Tahmini kâr değişimi", pct(new_profit / base_profit - 1) if base_profit > 0 else "-", "maliyet varsayımına bağlı"),
        ])
        st.caption(f"Yön önerisi: **{row.oneri}**. Kâr hesabı yalnızca seçtiğiniz maliyet varsayımıyla geçerlidir; veri setinde maliyet yoktur.")
    st.dataframe(view[["stok_kodu", "urun_adi", "ana_kategori", "hafta_sayisi", "ort_fiyat", "ort_haftalik_adet",
                       "esneklik", "p", "r2", "oneri"]].sort_values("ort_haftalik_adet", ascending=False).head(300)
                 .style.format({"ort_fiyat": "{:.2f}", "ort_haftalik_adet": "{:.1f}", "esneklik": "{:.2f}", "p": "{:.3f}", "r2": "{:.2f}"}),
                 width="stretch", hide_index=True)

with tab_demo:
    st.markdown(ui.badge(False) + " Bu sekmedeki ürünler, maliyetler ve rakip fiyatları üretilmiştir; gerçek pazar verisi değildir.",
                unsafe_allow_html=True)
    st.info("Amaç yalnızca kural motorunun mantığını göstermektir. Buradaki hiçbir sayı araştırma bulgusu olarak kullanılmaz. "
            "'BuyBox tahmini' yalnızca fiyat kıyasıdır; gerçek BuyBox kazanımı satıcı puanı, teslimat ve stok gibi "
            "etkenlere bağlıdır ve bu veride gözlenmez.")
    c1, c2, c3 = st.columns(3)
    target = c1.slider("Hedef net kâr marjı (%)", 10.0, 45.0, 22.0, 1.0)
    floor = c2.slider("En düşük kâr marjı (%)", 5.0, 25.0, 10.0, 0.5)
    undercut = c3.slider("Rakibin altına inme (%)", 0.5, 5.0, 1.0, 0.5)
    demo = pd.read_csv(settings.DATA_DIR / "synthetic" / "simulated_products.csv")
    engine = AutoDSEngine(PricingRuleConfig(target_margin_pct=target, min_margin_pct=floor, undercut_step_pct=undercut))
    out = engine.evaluate_catalog(demo)
    out["buybox_tahmini"] = out["buybox_status"].map({"BuyBox Kazanıldı": "Fiyatta önde (tahmin)", "Rakip Daha Ucuz": "Rakip daha ucuz"})
    kpis = engine.summarize_kpis(out)
    ui.kpi_row([("Demo ürün", num(kpis["total_products"]), "sentetik"), ("Ort. net marj", f"%{num(kpis['avg_margin_pct'], 1)}", "kural hesabı"),
                ("Fiyatta önde olan", f"%{num(kpis['buybox_win_rate_pct'], 1)}", "BuyBox tahmini"),
                ("Uyarı", num(kpis["critical_alerts"]), "stok / marj kuralı")])
    st.dataframe(out[["product_id", "title", "marketplace", "supplier_cost", "current_price", "competitor_min_price",
                      "recommended_price", "net_margin_pct", "buybox_tahmini", "alert_status"]],
                 width="stretch", hide_index=True, height=380)
