"""TicaretPulse - e-ticaret veri madenciliği ve görselleştirme paneli.

Bu dosya yalnızca gezinmeyi kurar. Sayfalar pages/ altındadır ve data/processed
içindeki hazır çıktıları okur; uygulama açılırken veri toplanmaz, model eğitilmez.
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="TicaretPulse", page_icon="📊", layout="wide", initial_sidebar_state="auto")

PAGES = {
    "Genel": [
        st.Page("pages/01_genel_bakis.py", title="Genel Bakış", icon="🏠", default=True),
        st.Page("pages/02_veri_merkezi.py", title="Veri Merkezi", icon="🗂️"),
    ],
    "Analiz": [
        st.Page("pages/03_pazaryeri_analizi.py", title="Pazaryeri Analizi", icon="🏬"),
        st.Page("pages/04_kategori_analizi.py", title="Kategori Analizi", icon="🧩"),
        st.Page("pages/05_eda.py", title="Keşifsel Veri Analizi (EDA)", icon="🔎"),
        st.Page("pages/06_fiyat_karsilastirmasi.py", title="Fiyat Karşılaştırması", icon="⚖️"),
    ],
    "Modeller": [
        st.Page("pages/07_dinamik_fiyatlandirma.py", title="Dinamik Fiyatlandırma", icon="💹"),
        st.Page("pages/08_musteri_segmentasyonu.py", title="Müşteri Segmentasyonu", icon="🎯"),
        st.Page("pages/09_makine_ogrenmesi.py", title="Makine Öğrenmesi", icon="🤖"),
        st.Page("pages/10_anomali_tespiti.py", title="Anomali Tespiti", icon="🛡️"),
    ],
    "Akademik": [
        st.Page("pages/11_arastirma_sorulari.py", title="Araştırma Soruları ve Bulgular", icon="🎓"),
        st.Page("pages/12_metodoloji.py", title="Proje Metodolojisi", icon="🧪"),
        st.Page("pages/13_veri_kaynaklari.py", title="Veri Kaynakları", icon="📚"),
        st.Page("pages/14_sistem_durumu.py", title="Sistem Durumu", icon="⚙️"),
    ],
}

st.navigation(PAGES).run()
