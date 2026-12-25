import pandas as pd
import streamlit as st

from config import settings
from src.analytics.eda import num
from src.collectors.open_data import load_manifest
from src.visualization import ui

ui.page_header("Veri Kaynakları", "Kaynaklar, lisanslar, kayıt sayıları ve erişilemeyen kaynaklar")
if not ui.data_ready():
    st.stop()
meta, quality = ui.load_json("meta.json"), ui.load_json("kalite.json")
st.markdown(ui.badge(True), unsafe_allow_html=True)
rows = []
counts = {"uci_online_retail_ii": f"{num(meta['gercek_islem'])} temiz işlem satırı (ham {num(meta['ham_islem'])}); {num(meta['kaynak_bazinda_urun'].get('UCI Online Retail II', 0))} ürün",
          "olist": f"{num(meta['kaynak_bazinda_urun'].get('Olist Brazilian E-Commerce (Kaggle)', 0))} ürün",
          "tr_pazaryeri_yorum": f"{num(meta['kaynak_bazinda_urun'].get('Turkish E-Commerce Product Returns (Hugging Face)', 0))} ürün (30.411 yorum satırından)"}
for key, spec in settings.OPEN_SOURCES.items():
    rows.append({"Kaynak": spec["title"], "Tür": spec["kind"], "Lisans": spec["license"], "Kayıt": counts[key],
                 "Bağlantı": spec["homepage"], "Atıf": spec["citation"]})
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
             column_config={"Bağlantı": st.column_config.LinkColumn()})
st.caption("Olist verisi Hugging Face üzerindeki aynı lisanslı (CC BY-NC-SA 4.0) bir kopyadan indirilmiştir; özgün kaynak Kaggle'dır. "
           "Ticari olmayan akademik kullanım lisans kapsamındadır.")

st.subheader("Sentetik veri")
st.markdown(ui.badge(False), unsafe_allow_html=True)
st.markdown(f"- `data/synthetic/simulated_products.csv`: {num(quality['sentetik']['urun'])} üretilmiş ürün (rakip fiyatı ve maliyet dahil).\n"
            f"- `data/synthetic/ecommerce_transactions.csv`: {num(quality['sentetik']['islem'])} üretilmiş sipariş (projenin ilk sürümünden).\n"
            "- Kullanım: yalnızca kural motoru demosu. Hiçbir EDA, model veya araştırma sonucunda kullanılmaz.")

st.subheader("Pazaryerlerinden doğrudan veri toplama durumu")
probe = ui.load_json("pazaryeri_erisim.json")
if probe:
    st.dataframe(pd.DataFrame(probe).rename(columns={"pazaryeri": "Pazaryeri", "url": "Yoklanan adres", "kontrol_zamani": "Kontrol zamanı",
                                                     "http_durumu": "HTTP durumu", "erisim": "robots.txt erişimi"}),
                 width="stretch", hide_index=True)
st.markdown("""
- Trendyol, Hepsiburada, N11 ve Cimri'den **otomatik ürün taraması yapılmadı**. Yalnızca `robots.txt` adresleri birer kez yoklandı.
- Bu sitelerin kullanım koşulları otomatik veri toplamayı sınırlar; bazıları otomatik istekleri reddeder (HTTP 403). Erişim engelleri aşılmaya çalışılmadı.
- Türkiye pazaryeri verisi olarak, Trendyol ürün ve yorumlarını içeren CC BY 4.0 lisanslı açık veri seti kullanıldı.
- Güncel ve çok pazaryerli Türkiye verisi için izinli yol: pazaryerlerinin resmi satıcı/iş ortağı API'leri (yetki gerektirir).
- Sonuç: 13.000 benzersiz gerçek ürün hedefi aşıldı; 50.000 hedefine ulaşılamadı. Kayıt sayısı uydurma veriyle artırılmadı.
""")
st.subheader("İndirilen ham dosyalar")
files = load_manifest().get("files", {})
if files:
    st.dataframe(pd.DataFrame([{"Dosya": k, "Lisans": v["license"], "Boyut (MB)": round(v["bytes"] / 1e6, 2),
                                "İndirme zamanı": v["downloaded_at"], "SHA-256": v["sha256"][:16] + "..."} for k, v in files.items()]),
                 width="stretch", hide_index=True)
