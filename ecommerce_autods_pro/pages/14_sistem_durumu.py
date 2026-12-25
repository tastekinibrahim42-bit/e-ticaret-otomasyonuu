import platform

import pandas as pd
import streamlit as st

from config import settings
from src.analytics.eda import num
from src.database import store
from src.visualization import ui

ui.page_header("Sistem Durumu", "Veri güncelliği, boru hattı geçmişi, test sonuçları ve sürümler")
if not ui.data_ready():
    st.stop()
meta = ui.load_json("meta.json")
ui.kpi_row([
    ("Son veri güncellemesi", ui.fmt_date(meta.get("son_veri_guncellemesi")), "açık kaynak indirme"),
    ("Son boru hattı", ui.fmt_date(meta.get("son_boru_hatti")), f"{meta.get('boru_hatti_suresi_sn', '-')} sn sürdü"),
    ("Son model eğitimi", ui.fmt_date(meta.get("son_model_egitimi")), "tüm modeller"),
    ("İşlenmiş dosya", num(len(list(settings.PROCESSED_DIR.glob('*')))), "data/processed"),
])
st.write("")
st.info("Bu site açılırken veri toplamaz ve model eğitmez; yalnızca hazır dosyaları okur. Güncelleme, zamanlanmış "
        "GitHub Actions iş akışıyla (`.github/workflows/veri-guncelleme.yml`) veya `python scripts/run_pipeline.py --collect` ile yapılır.")

st.subheader("Güncelleme geçmişi")
history = store.read_json(settings.LOGS_DIR / "guncelleme_gecmisi.json", default=[])
if history:
    st.dataframe(pd.DataFrame(history).iloc[::-1].head(30), width="stretch", hide_index=True)
else:
    st.caption("Kayıt yok.")

st.subheader("Test sonuçları")
tests = store.read_json(settings.REPORTS_DIR / "test_sonuclari.json", default=None)
if tests:
    ui.kpi_row([("Çalışan test", num(tests["toplam"]), ui.fmt_date(tests["zaman"])), ("Başarılı", num(tests["basarili"]), ""),
                ("Başarısız", num(tests["basarisiz"]), ""), ("Süre", f"{tests['sure_sn']} sn", "")])
else:
    st.caption("Test sonucu dosyası yok (`pytest` çalıştırılınca oluşur).")

st.subheader("İşlenmiş dosyalar")
st.dataframe(pd.DataFrame([{"Dosya": p.name, "Boyut (KB)": round(p.stat().st_size / 1024, 1),
                            "Değişiklik": pd.Timestamp(p.stat().st_mtime, unit="s").strftime("%d.%m.%Y %H:%M")}
                           for p in sorted(settings.PROCESSED_DIR.glob("*"))]), width="stretch", hide_index=True)
st.subheader("Sürümler")
import plotly, sklearn  # noqa: E402,E401
st.write({"Python": platform.python_version(), "Streamlit": st.__version__, "pandas": pd.__version__,
          "scikit-learn": sklearn.__version__, "plotly": plotly.__version__})
