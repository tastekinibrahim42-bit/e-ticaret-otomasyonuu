"""Plotly grafik üreticileri. Tüm grafikler Türkçe etiketli ve tek temalıdır.

Renk kuralları: pazaryeri renkleri sabittir (filtre değişse de aynı kalır);
büyüklük tek renk tonuyla, yön (pozitif/negatif) iki kutuplu skala ile gösterilir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SURFACE = "#111827"
INK = "#E5E7EB"
INK_2 = "#9CA3AF"
GRID = "#263043"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
MARKET_COLORS = {"Olist (Brezilya)": BLUE, "Trendyol": ORANGE, "UK Online Retail": AQUA}
SEQUENTIAL = ["#0f4a96", "#1b64be", "#338ced", "#6aabf1", "#b6d5f8"]
DIVERGING = [[0.0, "#e76624"], [0.5, "#383838"], [1.0, "#338ced"]]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d", "neutral": "#6B7280"}


def style(fig: go.Figure, title: str | None = None, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        font=dict(color=INK, size=13), title=dict(text=title, font=dict(size=15), x=0.01) if title else None,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None, font=dict(color=INK_2)),
        hoverlabel=dict(bgcolor="#1F2937", font_color=INK), separators=",.",
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#474747", tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#474747", tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    return fig


def _sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed)


def donut(table: pd.DataFrame, names: str, values: str, title: str, color_map: dict | None = None) -> go.Figure:
    colors = [color_map.get(n, STATUS["neutral"]) for n in table[names]] if color_map else SERIES
    fig = go.Figure(go.Pie(labels=table[names], values=table[values], hole=0.58, sort=False,
                           marker=dict(colors=colors, line=dict(color=SURFACE, width=2)),
                           textinfo="label+percent", textfont=dict(color=INK),
                           hovertemplate="%{label}<br>%{value:,} kayıt (%{percent})<extra></extra>"))
    return style(fig, title, legend=False)


def bar_h(table: pd.DataFrame, value: str, label: str, title: str, value_title: str, color: str = BLUE,
          fmt: str = ",.0f", height: int | None = None) -> go.Figure:
    data = table.sort_values(value)
    fig = go.Figure(go.Bar(x=data[value], y=data[label], orientation="h", marker=dict(color=color, cornerradius=4),
                           text=data[value], texttemplate=f"%{{x:{fmt}}}", textposition="outside", cliponaxis=False,
                           hovertemplate=f"%{{y}}<br>{value_title}: %{{x:{fmt}}}<extra></extra>"))
    top = float(data[value].max()) if len(data) else 1.0
    fig.update_xaxes(title=value_title, range=[0, top * 1.15 if top > 0 else 1])  # dış etiket kırpılmasın
    fig.update_layout(bargap=0.25)
    return style(fig, title, height=height or max(300, 26 * len(data) + 90), legend=False)


def bar_v(table: pd.DataFrame, x: str, y: str, title: str, y_title: str, color=BLUE, fmt: str = ",.2f") -> go.Figure:
    fig = go.Figure(go.Bar(x=table[x], y=table[y], marker=dict(color=color, cornerradius=4),
                           texttemplate=f"%{{y:{fmt}}}", textposition="outside", cliponaxis=False,
                           hovertemplate=f"%{{x}}<br>{y_title}: %{{y:{fmt}}}<extra></extra>"))
    fig.update_yaxes(title=y_title)
    fig.update_xaxes(type="category")
    return style(fig, title, legend=False)


def price_histograms(df: pd.DataFrame) -> go.Figure:
    """Pazaryeri başına log10 fiyat histogramı (küçük çoklular; eksenler bağımsız)."""
    markets = [m for m in MARKET_COLORS if m in set(df["pazaryeri"])]
    fig = make_subplots(rows=1, cols=max(len(markets), 1), subplot_titles=[
        f"{m} ({df.loc[df['pazaryeri'] == m, 'para_birimi'].iloc[0]})" for m in markets])
    for i, market in enumerate(markets, start=1):
        price = df.loc[df["pazaryeri"] == market, "guncel_fiyat"].dropna()
        fig.add_trace(go.Histogram(x=np.log10(price), nbinsx=40, marker=dict(color=MARKET_COLORS[market], line=dict(color=SURFACE, width=1)),
                                   name=market, hovertemplate="log10 fiyat %{x}<br>%{y:,} ürün<extra></extra>"), row=1, col=i)
        ticks = np.arange(np.floor(np.log10(price.min())), np.ceil(np.log10(price.max())) + 1)
        fig.update_xaxes(tickvals=ticks, ticktext=[f"{10 ** t:g}" for t in ticks], title="Fiyat (log ölçek)", row=1, col=i)
    fig.update_yaxes(title="Ürün sayısı", col=1)
    return style(fig, "Fiyat dağılımı (pazaryeri bazında, logaritmik eksen)", height=360, legend=False)


def box_by_category(df: pd.DataFrame, market: str) -> go.Figure:
    grp = df[df["pazaryeri"] == market]
    order = grp.groupby("ana_kategori", observed=True)["guncel_fiyat"].median().sort_values().index.tolist()
    fig = go.Figure()
    for cat in order:
        values = grp.loc[grp["ana_kategori"] == cat, "guncel_fiyat"]
        if len(values) < 20:
            continue
        fig.add_trace(go.Box(x=values, name=cat, orientation="h", marker_color=MARKET_COLORS.get(market, BLUE),
                             line=dict(width=1.5), boxpoints=False, hoverinfo="x+name"))
    fig.update_xaxes(type="log", title=f"Fiyat ({grp['para_birimi'].iloc[0] if len(grp) else ''}, log ölçek)")
    return style(fig, f"Ana kategoriye göre fiyat dağılımı - {market}", height=max(320, 28 * len(fig.data) + 110), legend=False)


def heatmap(matrix: pd.DataFrame, title: str, zmin: float = -1, zmax: float = 1, diverging: bool = True,
            fmt: str = ".2f", colorbar: str = "ρ") -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=matrix.to_numpy(), x=list(matrix.columns), y=list(matrix.index), zmin=zmin, zmax=zmax,
        colorscale=DIVERGING if diverging else [[0, "#0e3d7e"], [1, "#b6d5f8"]], xgap=2, ygap=2,
        text=matrix.to_numpy(), texttemplate=f"%{{text:{fmt}}}", textfont=dict(color="#ffffff"),
        colorbar=dict(title=colorbar, thickness=12), hovertemplate="%{y} - %{x}: %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, height=max(320, 40 * len(matrix) + 120), legend=False)


def scatter_relation(df: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, log_x: bool = True,
                     log_y: bool = False, max_points: int = 2500) -> go.Figure:
    data = df.dropna(subset=[x, y])
    markets = [m for m in MARKET_COLORS if m in set(data["pazaryeri"])]
    fig = make_subplots(rows=1, cols=max(len(markets), 1), subplot_titles=[
        f"{m} (n = {int((data['pazaryeri'] == m).sum()):,})".replace(",", ".") for m in markets])
    for i, market in enumerate(markets, start=1):
        grp = _sample(data[data["pazaryeri"] == market], max_points)
        fig.add_trace(go.Scattergl(x=grp[x], y=grp[y], mode="markers", name=market,
                                   marker=dict(color=MARKET_COLORS[market], size=5, opacity=0.45),
                                   hovertemplate=f"{x_title}: %{{x:,.2f}}<br>{y_title}: %{{y:,.2f}}<extra></extra>"), row=1, col=i)
        fig.update_xaxes(type="log" if log_x else "linear", title=x_title, row=1, col=i)
        fig.update_yaxes(type="log" if log_y else "linear", row=1, col=i)
    fig.update_yaxes(title=y_title, col=1)
    note = f" - pazaryeri başına en çok {max_points:,} rastgele nokta çizildi".replace(",", ".")
    return style(fig, f"{x_title} ve {y_title.lower()}{note}", height=380, legend=False)


def treemap(df: pd.DataFrame) -> go.Figure:
    data = df.groupby(["ana_kategori", "alt_kategori"], observed=True).size().reset_index(name="urun")
    fig = px.treemap(data, path=["ana_kategori", "alt_kategori"], values="urun", color="urun",
                     color_continuous_scale=["#0e3d7e", "#338ced", "#b6d5f8"])
    fig.update_traces(marker=dict(line=dict(color=SURFACE, width=2)),
                      hovertemplate="%{label}<br>%{value:,} ürün<extra></extra>", textinfo="label+value")
    fig.update_coloraxes(colorbar=dict(title="Ürün", thickness=12))
    return style(fig, "Ana ve alt kategori ağaç haritası (alan = ürün sayısı)", height=480, legend=False)


def time_series(table: pd.DataFrame, x: str, y: str, title: str, y_title: str, color: str = BLUE) -> go.Figure:
    fig = go.Figure(go.Scatter(x=table[x], y=table[y], mode="lines+markers", line=dict(color=color, width=2),
                               marker=dict(size=7), hovertemplate=f"%{{x|%Y-%m}}<br>{y_title}: %{{y:,.2f}}<extra></extra>"))
    fig.update_yaxes(title=y_title, rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    return style(fig, title, height=320, legend=False)


def multi_line(table: pd.DataFrame, x: str, y: str, group: str, title: str, y_title: str) -> go.Figure:
    fig = go.Figure()
    for i, (name, grp) in enumerate(table.groupby(group, observed=True)):
        fig.add_trace(go.Scatter(x=grp[x], y=grp[y], mode="lines", name=str(name),
                                 line=dict(color=SERIES[i % len(SERIES)], width=2)))
    fig.update_yaxes(title=y_title, rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    return style(fig, title, height=360)


def roc_curve(roc: pd.DataFrame, auc: float, model: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"{model} (AUC {auc:.3f})".replace(".", ","),
                             line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Rastgele tahmin (AUC 0,5)",
                             line=dict(color=INK_2, width=1.5, dash="dash")))
    fig.update_xaxes(title="Yanlış pozitif oranı", range=[0, 1])
    fig.update_yaxes(title="Doğru pozitif oranı (duyarlılık)", range=[0, 1.02])
    return style(fig, "ROC eğrisi - zaman dışı test dönemi", height=380)


def grouped_bar(table: pd.DataFrame, x: str, columns: dict[str, str], title: str, y_title: str, fmt: str = ".3f") -> go.Figure:
    fig = go.Figure()
    for i, (col, label) in enumerate(columns.items()):
        fig.add_trace(go.Bar(x=table[x], y=table[col], name=label, marker=dict(color=SERIES[i], cornerradius=4),
                             texttemplate=f"%{{y:{fmt}}}", textposition="outside", cliponaxis=False))
    fig.update_yaxes(title=y_title)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    return style(fig, title, height=380)


def histogram(values: pd.Series, title: str, x_title: str, color: str = BLUE, bins: int = 50,
              vline: float | None = None, vline_label: str = "") -> go.Figure:
    fig = go.Figure(go.Histogram(x=values, nbinsx=bins, marker=dict(color=color, line=dict(color=SURFACE, width=1)),
                                 hovertemplate=f"{x_title}: %{{x}}<br>%{{y:,}} kayıt<extra></extra>"))
    if vline is not None:
        fig.add_vline(x=vline, line=dict(color=INK, width=1.5, dash="dash"), annotation_text=vline_label,
                      annotation_font_color=INK)
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title="Kayıt sayısı")
    return style(fig, title, height=340, legend=False)


def category_scatter(df: pd.DataFrame, x: str, y: str, color: str, title: str, x_title: str, y_title: str,
                     color_map: dict, max_points: int = 3000, hover: list[str] | None = None) -> go.Figure:
    fig = go.Figure()
    total = len(df)
    data = _sample(df, max_points)
    for name, hex_color in color_map.items():
        grp = data[data[color] == name]
        if grp.empty:
            continue
        custom = grp[hover].to_numpy() if hover else None
        template = f"{x_title}: %{{x:.3f}}<br>{y_title}: %{{y:.3f}}"
        if hover:
            template += "".join(f"<br>{h}: %{{customdata[{i}]}}" for i, h in enumerate(hover))
        fig.add_trace(go.Scattergl(x=grp[x], y=grp[y], mode="markers", name=name, customdata=custom,
                                   marker=dict(color=hex_color, size=6, opacity=0.6, line=dict(color=SURFACE, width=0.5)),
                                   hovertemplate=template + "<extra>" + name + "</extra>"))
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=y_title)
    suffix = "" if total <= max_points else f" - {max_points:,} rastgele nokta".replace(",", ".")
    return style(fig, title + suffix, height=440)
