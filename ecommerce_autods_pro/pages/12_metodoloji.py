import pandas as pd
import streamlit as st

from config import settings
from src.visualization import ui

ui.page_header("Proje Metodolojisi", "Veri toplama, temizleme, analiz ve modelleme adımları")
st.markdown("""
#### İş akışı
1. **Toplama** - lisanslı açık veri setleri `src/collectors` ile indirilir; her dosyanın SHA-256 özeti ve indirme zamanı kaydedilir. Doğrulanmış dosya yeniden indirilmez.
2. **Temizleme** - `src/preprocessing`: tip standardizasyonu, tekrar temizleme, iptallerin ayrılması, hatalı fiyat/adet ayıklama, IQR ile aykırı değer **işaretleme** (silme yok), kural tabanlı kategori ve marka standardizasyonu. Ham dosyalar değişmez.
3. **Analiz** - `src/analytics`: betimsel istatistikler, Spearman korelasyonu (güven aralıklı), Kruskal-Wallis testi ve etki büyüklüğü.
4. **Modelleme** - `src/models` ve `src/pricing`: RFM, K-Means, churn, anomali, öneri, fiyat esnekliği. Tüm değerlendirmeler zamansal ayrımla yapılır.
5. **Araştırma soruları** - `src/research`: sonuç metinleri hesaplanan metriklerden üretilir.
6. **Sunum** - bu site yalnızca `data/processed` altındaki hazır çıktıları okur.

#### İlkeler
- Sentetik veri gerçek veriden ayrı klasörde tutulur ve hiçbir istatistiğe karışmaz.
- Eksik alanlar tahminle doldurulmaz.
- Korelasyon nedensellik olarak sunulmaz; büyük örneklemde p değeri yerine etki büyüklüğü yorumlanır.
- Para birimleri farklı olduğu için fiyat analizleri pazaryeri içinde yapılır.
- Etiketsiz anomaliler dolandırıcılık olarak adlandırılmaz.
""")
st.subheader("Modül yapısı")
st.dataframe(pd.DataFrame([
    ("config/", "Yollar, veri kaynakları, sabitler"), ("src/collectors/", "Açık veri indirme, erişim yoklama, eski tarayıcı"),
    ("src/preprocessing/", "Temizleme, kategori eşleme, aykırı değer, dönüşüm kaydı"), ("src/analytics/", "EDA ve istatistik yardımcıları"),
    ("src/visualization/", "Grafik üreticileri ve arayüz bileşenleri"), ("src/models/", "RFM, churn, anomali, öneri"),
    ("src/pricing/", "Fiyat esnekliği ve kural motoru"), ("src/research/", "Araştırma soruları ve rapor üretimi"),
    ("src/database/", "Parquet/JSON okuma-yazma, meta veri"), ("pages/", "Web sitesi sayfaları"),
    ("scripts/", "Boru hattı komutu"), ("tests/", "Birim ve veri doğrulama testleri"),
    ("notebooks/", "Bağımsız EDA defteri"), ("reports/", "Akademik raporlar ve veri sözlüğü"),
], columns=["Klasör", "Görev"]), width="stretch", hide_index=True)
path = settings.REPORTS_DIR / "Proje_Metodolojisi.md"
if path.exists():
    with st.expander("Proje_Metodolojisi.md (tam metin)"):
        st.markdown(path.read_text(encoding="utf-8"))
