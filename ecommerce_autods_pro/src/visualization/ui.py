"""Streamlit ortak bileşenleri: tema, veri yükleme, filtreler, KPI ve analiz kartı."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config import settings
from src.analytics.eda import num
from src.database import store

CSS = """
<style>
.stApp { background-color: #0B0F19; color: #E5E7EB; }
section[data-testid="stSidebar"] { background-color: #0F1624; border-right: 1px solid #1F2937; }
.tp-header { background: linear-gradient(135deg, #111827 0%, #1E293B 100%); border: 1px solid #263248;
  border-radius: 14px; padding: 18px 24px; margin-bottom: 16px; }
.tp-title { font-size: 1.5rem; font-weight: 700; color: #F9FAFB; margin: 0; letter-spacing: -0.02em; }
.tp-sub { font-size: 0.92rem; color: #9CA3AF; margin-top: 4px; }
.kpi-card { background: #111827; border: 1px solid #1F2937; border-radius: 12px; padding: 14px 16px; height: 100%; }
.kpi-label { font-size: 0.74rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.05em; }
.kpi-value { font-size: 1.4rem; font-weight: 700; color: #F9FAFB; margin-top: 4px; overflow-wrap: anywhere; }
.kpi-note { font-size: 0.78rem; color: #9CA3AF; margin-top: 2px; }
.tp-badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
.tp-real { background: #0b3d1a; color: #86efac; border: 1px solid #166534; }
.tp-synth { background: #4a3206; color: #fcd34d; border: 1px solid #92400e; }
.tp-card { background: #111827; border: 1px solid #1F2937; border-radius: 12px; padding: 14px 18px; margin: 6px 0 18px 0; }
.tp-card h5 { color: #93C5FD; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; margin: 10px 0 2px 0; }
.tp-card p, .tp-card li { color: #D1D5DB; font-size: 0.93rem; line-height: 1.5; }
</style>
"""


def page_header(title: str, subtitle: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="tp-header"><div class="tp-title">{title}</div><div class="tp-sub">{subtitle}</div></div>',
                unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "") -> None:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
                f'<div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple]) -> None:
    for col, item in zip(st.columns(len(items)), items):
        with col:
            kpi(*item)


def badge(real: bool = True) -> str:
    return ('<span class="tp-badge tp-real">GERÇEK VERİ</span>' if real
            else '<span class="tp-badge tp-synth">SENTETİK DEMO VERİSİ</span>')


def fmt_date(value) -> str:
    if not value:
        return "-"
    return pd.Timestamp(value).tz_convert("Europe/Istanbul").strftime("%d.%m.%Y %H:%M")


@st.cache_data(show_spinner=False)
def load_table(name: str) -> pd.DataFrame:
    return store.read_table(name)


@st.cache_data(show_spinner=False)
def load_json(name: str):
    return store.read_json(settings.PROCESSED_DIR / name, default={})


def data_ready() -> bool:
    if store.table_exists("urunler"):
        return True
    st.error("İşlenmiş veri bulunamadı. Önce `python scripts/run_pipeline.py --collect` komutunu çalıştırın.")
    return False


def product_filters(df: pd.DataFrame, key: str = "f") -> pd.DataFrame:
    """Kenar çubuğu filtreleri. Seçimler sayfalar arasında korunur."""
    with st.sidebar:
        st.markdown("### Filtreler")
        markets = sorted(df["pazaryeri"].unique())
        sel_m = st.multiselect("Pazaryeri", markets, default=st.session_state.get(f"{key}_m_v", markets), key=f"{key}_m", placeholder="Tümü")
        st.session_state[f"{key}_m_v"] = sel_m
        out = df[df["pazaryeri"].isin(sel_m)] if sel_m else df
        sources = sorted(out["veri_kaynagi"].unique())
        sel_s = st.multiselect("Veri kaynağı", sources, key=f"{key}_s", placeholder="Tümü")
        if sel_s:
            out = out[out["veri_kaynagi"].isin(sel_s)]
        sel_c = st.multiselect("Ana kategori", sorted(out["ana_kategori"].unique()), key=f"{key}_c", placeholder="Tümü")
        if sel_c:
            out = out[out["ana_kategori"].isin(sel_c)]
        sel_a = st.multiselect("Alt kategori", sorted(out["alt_kategori"].unique()), key=f"{key}_a", placeholder="Tümü")
        if sel_a:
            out = out[out["alt_kategori"].isin(sel_a)]
        brands = sorted(out["marka"].dropna().unique())
        sel_b = st.multiselect("Marka", brands, key=f"{key}_b", help="Marka yalnızca Trendyol kayıtlarında vardır.", placeholder="Tümü")
        if sel_b:
            out = out[out["marka"].isin(sel_b)]
        if out["para_birimi"].nunique() == 1 and len(out) > 1:
            low, high = float(out["guncel_fiyat"].min()), float(out["guncel_fiyat"].quantile(0.99))
            if high > low:
                rng = st.slider(f"Fiyat aralığı ({out['para_birimi'].iloc[0]})", low, high, (low, high), key=f"{key}_p",
                                help="Üst sınır 99. yüzdeliktir; tam aralık seçiliyken daha pahalı ürünler de dahildir.")
                if rng != (low, high):
                    out = out[out["guncel_fiyat"].between(*rng)]
        else:
            st.caption("Fiyat aralığı filtresi tek pazaryeri seçildiğinde açılır (para birimleri farklı).")
        st.caption(f"Seçili kayıt: **{num(len(out))}** / {num(len(df))}")
    if out.empty:
        st.warning("Seçili filtrelerle eşleşen kayıt yok. Filtreleri genişletin.")
        st.stop()
    return out


def analysis_card(result: dict, figure=None, show_table: bool = True, table_format: dict | None = None,
                  key: str | None = None) -> None:
    """Grafik + amaç, yöntem, örneklem, bulgular, yorum, ticari anlam, sınırlılıklar."""
    st.subheader(result["baslik"])
    if figure is not None:
        st.plotly_chart(figure, width="stretch", key=key or f"kart_{result['id']}_{result['baslik']}")
    findings = "".join(f"<li>{b}</li>" for b in result["bulgular"])
    st.markdown(
        f'<div class="tp-card"><h5>Amaç</h5><p>{result["amac"]}</p>'
        f'<h5>Yöntem</h5><p>{result["yontem"]}</p>'
        f'<h5>Kullanılan kayıt sayısı</h5><p>{num(result["n"])}</p>'
        f'<h5>Sayısal bulgular</h5><ul>{findings}</ul>'
        f'<h5>Akademik yorum</h5><p>{result["yorum"]}</p>'
        f'<h5>Ticari anlamı</h5><p>{result["ticari"]}</p>'
        f'<h5>Sınırlılıklar</h5><p>{result["sinirlilik"]}</p></div>', unsafe_allow_html=True)
    table = result.get("tablo")
    if show_table and table is not None and len(table):
        with st.expander("Tabloyu göster"):
            st.dataframe(table.style.format(table_format or {}, precision=3, thousands=".", decimal=","),
                         width="stretch", hide_index=not isinstance(table.index, pd.MultiIndex) and table.index.dtype != object)
