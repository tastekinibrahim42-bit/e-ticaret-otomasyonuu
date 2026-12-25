"""Yeniden çalıştırılabilir keşifsel veri analizi (EDA).

Her fonksiyon filtrelenmiş ürün tablosunu alır ve aynı yapıda bir sonuç döndürür:
amaç, yöntem, kullanılan kayıt sayısı, tablo, sayısal bulgular, akademik yorum,
ticari anlam ve sınırlılıklar. Metinlerdeki sayılar her çağrıda veriden hesaplanır.

Fiyatlar üç farklı para birimindedir (TRY, BRL, GBP). Bu yüzden fiyat içeren
tüm analizler pazaryeri içinde yapılır; pazaryerleri arası ham fiyat kıyaslanmaz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.stats import correlation, describe_numeric, format_p, kruskal_test, strength_label
from src.preprocessing.outliers import iqr_summary

NUMERIC = {"guncel_fiyat": "Güncel fiyat", "onceki_fiyat": "Önceki fiyat", "indirim_orani": "İndirim oranı",
           "urun_puani": "Ürün puanı", "yorum_sayisi": "Yorum sayısı"}
CURRENCY_NOTE = ("Pazaryerlerinin para birimleri farklıdır (TRY, BRL, GBP) ve dönemleri ayrıdır; "
                 "ham fiyatlar pazaryerleri arasında doğrudan kıyaslanamaz.")


def num(value, digits: int = 2) -> str:
    """Türkçe sayı biçimi: binlik nokta, ondalık virgül."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    if isinstance(value, (int, np.integer)) or digits == 0:
        return f"{int(round(float(value))):,}".replace(",", ".")
    text = f"{float(value):,.{digits}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(value, digits: int = 1) -> str:
    return "-" if value is None or not np.isfinite(value) else f"%{num(value * 100, digits)}"


def _result(**kwargs) -> dict:
    kwargs.setdefault("tablo", None)
    kwargs.setdefault("bulgular", [])
    return kwargs


def _markets(df: pd.DataFrame) -> list[str]:
    return list(df["pazaryeri"].dropna().unique())


def overview(df: pd.DataFrame) -> dict:
    table = pd.DataFrame({"Sütun": df.columns, "Veri tipi": [str(t) for t in df.dtypes],
                          "Dolu kayıt": df.notna().sum().to_numpy(),
                          "Benzersiz değer": [df[c].nunique() for c in df.columns]})
    return _result(
        id="boyut", baslik="Veri seti boyutu ve veri tipleri",
        amac="Analize giren verinin kapsamını ve sütun yapısını ortaya koymak.",
        yontem="Satır/sütun sayımı, sütun bazında veri tipi, dolu kayıt ve benzersiz değer sayısı.",
        n=len(df), tablo=table,
        bulgular=[f"{num(len(df))} ürün kaydı, {df.shape[1]} sütun.",
                  f"{df['pazaryeri'].nunique()} pazaryeri, {df['ana_kategori'].nunique()} ana kategori, "
                  f"{df['alt_kategori'].nunique()} alt kategori, {num(df['marka'].nunique())} marka."],
        yorum="Veri seti ürün düzeyindedir; her satır tek bir benzersiz ürünü temsil eder. Sayısal alanlar "
              "(fiyat, puan, yorum, indirim) ile kategorik alanlar (pazaryeri, kategori, marka) ayrıdır.",
        ticari="Kapsam, hangi pazaryeri ve kategoriler için sonuç üretilebileceğini belirler.",
        sinirlilik="Kayıtlar üç açık veri setinden gelir; güncel canlı pazaryeri taraması değildir.")


def missing(df: pd.DataFrame) -> dict:
    by_market = df.groupby("pazaryeri", observed=True).agg(lambda s: s.isna().mean()).T
    table = pd.DataFrame({"Sütun": df.columns, "Eksik kayıt": df.isna().sum().to_numpy(),
                          "Eksik oranı": df.isna().mean().to_numpy()})
    table = table.sort_values("Eksik oranı", ascending=False).reset_index(drop=True)
    full = table[table["Eksik oranı"] == 0]["Sütun"].tolist()
    worst = table.iloc[0]
    return _result(
        id="eksik", baslik="Eksik veri analizi",
        amac="Hangi alanların hangi oranda boş olduğunu ve bunun analizleri nasıl sınırladığını göstermek.",
        yontem="Sütun bazında eksik kayıt sayısı ve oranı; pazaryerine göre kırılım.",
        n=len(df), tablo=table, ek_tablo=by_market,
        bulgular=[f"En çok eksik alan: {worst['Sütun']} ({pct(worst['Eksik oranı'])}).",
                  f"Tam dolu sütun sayısı: {len(full)} / {len(table)}."],
        yorum="Eksiklik rastgele değildir; kaynağın yapısından kaynaklanır (örneğin Olist ürün adı ve marka "
              "yayımlamaz, UCI verisinde puan ve yorum yoktur, hiçbir kaynakta stok bilgisi yoktur). "
              "Eksik değerler tahminle doldurulmamıştır.",
        ticari="Puan/yorum içeren analizler yalnızca bu alanları sağlayan pazaryerleri için geçerlidir.",
        sinirlilik="Yapısal eksiklik nedeniyle bazı karşılaştırmalar tüm pazaryerlerinde yapılamaz.")


def duplicates(df: pd.DataFrame) -> dict:
    dup_id = int(df["urun_id"].duplicated().sum())
    named = df.dropna(subset=["urun_adi"])
    dup_name = named[named.duplicated(subset=["pazaryeri", "urun_adi", "marka"], keep=False)]
    table = dup_name.groupby("pazaryeri", observed=True).agg(
        ayni_adli_kayit=("urun_id", "size"), farkli_ad=("urun_adi", "nunique")).reset_index()
    return _result(
        id="tekrar", baslik="Tekrarlanan kayıt analizi",
        amac="Aynı ürünün birden fazla kez sayılıp sayılmadığını denetlemek.",
        yontem="Ürün kimliğinde tam tekrar sayımı; adı bilinen ürünlerde pazaryeri + ad + marka eşleşmesi.",
        n=len(df), tablo=table,
        bulgular=[f"Aynı ürün kimliğine sahip kayıt: {num(dup_id)}.",
                  f"Adı ve markası aynı olup kimliği farklı kayıt: {num(len(dup_name))} "
                  f"({num(dup_name['urun_adi'].nunique())} farklı ad)."],
        yorum="Kimlik düzeyinde tekrar yoktur. Aynı ada sahip farklı kimlikler çoğunlukla aynı modelin renk veya "
              "beden varyantlarıdır; ayrı ürün olarak korunmuştur.",
        ticari="Varyantların ayrı sayılması ürün çeşitliliğini olduğundan yüksek gösterebilir.",
        sinirlilik="Ad eşleşmesi yalnızca ürün adı yayımlayan kaynaklarda yapılabilir.")


def descriptives(df: pd.DataFrame) -> dict:
    rows = []
    for market, grp in df.groupby("pazaryeri", observed=True):
        for col, label in NUMERIC.items():
            stats_ = describe_numeric(grp[col])
            if stats_["n"]:
                rows.append({"Pazaryeri": market, "Değişken": label, **stats_})
    table = pd.DataFrame(rows).rename(columns={
        "n": "N", "ortalama": "Ortalama", "medyan": "Medyan", "std": "Std. sapma", "min": "Min",
        "q1": "Q1", "q3": "Q3", "max": "Maks", "carpiklik": "Çarpıklık", "basiklik": "Basıklık"})
    price = table[table["Değişken"] == "Güncel fiyat"]
    findings = [f"{r['Pazaryeri']}: fiyat ortalaması {num(r['Ortalama'])}, medyanı {num(r['Medyan'])}, "
                f"standart sapması {num(r['Std. sapma'])}; çarpıklık {num(r['Çarpıklık'])}, basıklık {num(r['Basıklık'])}."
                for _, r in price.iterrows()]
    skewed = bool((price["Çarpıklık"] > 1).all()) if len(price) else False
    return _result(
        id="betimsel", baslik="Betimsel istatistikler, çarpıklık ve basıklık",
        amac="Sayısal değişkenlerin merkezini, yayılımını ve dağılım biçimini özetlemek.",
        yontem="Pazaryeri bazında N, ortalama, medyan, standart sapma, çeyrekler, çarpıklık ve (fazlalık) basıklık.",
        n=len(df), tablo=table, bulgular=findings,
        yorum=("Fiyat dağılımları tüm pazaryerlerinde sağa çarpıktır (ortalama > medyan, çarpıklık > 1); "
               "az sayıda pahalı ürün ortalamayı yukarı çeker. " if skewed else
               "Fiyat dağılımlarının biçimi pazaryerine göre değişmektedir. ")
              + "Bu nedenle merkez ölçüsü olarak medyan, ilişki ölçüsü olarak sıra tabanlı Spearman tercih edilmiştir.",
        ticari="Ortalama fiyat tipik ürünü temsil etmez; fiyat konumlandırmasında medyan ve çeyrekler kullanılmalıdır.",
        sinirlilik=CURRENCY_NOTE)


def price_distribution(df: pd.DataFrame) -> dict:
    rows = []
    for market, grp in df.groupby("pazaryeri", observed=True):
        price = grp["guncel_fiyat"].dropna()
        rows.append({"Pazaryeri": market, "Para birimi": grp["para_birimi"].iloc[0], "N": len(price),
                     "P10": price.quantile(0.1), "Medyan": price.median(), "P90": price.quantile(0.9),
                     "P90 / P10": price.quantile(0.9) / price.quantile(0.1)})
    table = pd.DataFrame(rows)
    return _result(
        id="fiyat_dagilimi", baslik="Fiyat dağılımları",
        amac="Her pazaryerinde fiyatların hangi aralıkta yoğunlaştığını görmek.",
        yontem="Pazaryeri bazında logaritmik eksenli histogram; 10., 50. ve 90. yüzdelikler.",
        n=int(df["guncel_fiyat"].notna().sum()), tablo=table,
        bulgular=[f"{r['Pazaryeri']} ({r['Para birimi']}): ürünlerin %80'i {num(r['P10'])} ile {num(r['P90'])} "
                  f"arasında; medyan {num(r['Medyan'])}; P90/P10 oranı {num(r['P90 / P10'], 1)}."
                  for _, r in table.iterrows()],
        yorum="Fiyatlar logaritmik ölçekte çana yakın, doğrusal ölçekte sağa çarpıktır (log-normal benzeri). "
              "P90/P10 oranı fiyat yelpazesinin genişliğini gösterir.",
        ticari="Geniş fiyat yelpazesi olan pazaryerinde tek bir fiyat stratejisi yerine dilim bazlı strateji gerekir.",
        sinirlilik=CURRENCY_NOTE)


def _distribution(df: pd.DataFrame, col: str, label: str, top: int | None = None) -> pd.DataFrame:
    counts = df[col].dropna().value_counts()
    table = pd.DataFrame({label: counts.index, "Ürün sayısı": counts.to_numpy(),
                          "Pay": counts.to_numpy() / max(counts.sum(), 1)})
    return table.head(top) if top else table


def category_distribution(df: pd.DataFrame) -> dict:
    table = _distribution(df, "ana_kategori", "Ana kategori")
    top3 = table.head(3)
    return _result(
        id="kategori_dagilimi", baslik="Kategori dağılımları",
        amac="Ürünlerin ana ve alt kategorilere nasıl dağıldığını göstermek.",
        yontem="Ana kategori bazında ürün sayısı ve pay; alt kategori kırılımı ağaç haritası ile.",
        n=len(df), tablo=table,
        bulgular=[f"{len(table)} ana kategori var. İlk üç: "
                  + ", ".join(f"{r['Ana kategori']} ({pct(r['Pay'])})" for _, r in top3.iterrows()) + ".",
                  f"'Diğer' kategorisinin payı: {pct(float(table.loc[table['Ana kategori'] == 'Diğer', 'Pay'].sum()))}."],
        yorum="Dağılım dengesizdir; birkaç kategori kataloğun büyük bölümünü oluşturur. Kategori karşılaştırmalarında "
              "küçük kategorilerin örneklem büyüklüğü dikkate alınmalıdır.",
        ticari="Yoğun kategorilerde rekabet ve ürün çeşitliliği yüksektir; seyrek kategoriler niş fırsat olabilir.",
        sinirlilik="Trendyol ve UCI kategorileri ürün adından kural tabanlı türetilmiştir; hatalı atama olabilir.")


def brand_distribution(df: pd.DataFrame) -> dict:
    branded = df.dropna(subset=["marka"])
    table = _distribution(branded, "marka", "Marka", top=20)
    share5 = float(table.head(5)["Pay"].sum()) if len(table) else float("nan")
    return _result(
        id="marka_dagilimi", baslik="Marka dağılımları",
        amac="Kataloğun hangi markalarda yoğunlaştığını belirlemek.",
        yontem="Marka bilgisi olan ürünlerde marka bazında ürün sayısı ve pay (ilk 20).",
        n=len(branded), tablo=table,
        bulgular=([f"Marka bilgisi olan {num(len(branded))} ürün, {num(branded['marka'].nunique())} marka.",
                   f"İlk 5 marka ürünlerin {pct(share5)} kadarını oluşturuyor."] if len(branded) else
                  ["Seçili veride marka bilgisi yok."]),
        yorum="Marka dağılımı yoğunlaşmıştır; az sayıda marka kataloğun çoğunu oluşturur.",
        ticari="Yüksek marka yoğunlaşması, fiyat karşılaştırmalarında marka etkisinin baskın olabileceğini gösterir.",
        sinirlilik="Marka yalnızca Trendyol kaynaklı kayıtlarda vardır; Olist ve UCI marka yayımlamaz.")


def marketplace_distribution(df: pd.DataFrame) -> dict:
    table = df.groupby("pazaryeri", observed=True).agg(
        urun=("urun_id", "size"), para_birimi=("para_birimi", "first"), medyan_fiyat=("guncel_fiyat", "median"),
        ort_puan=("urun_puani", "mean"), medyan_yorum=("yorum_sayisi", "median"),
        kategori=("ana_kategori", "nunique"), satici=("satici", "nunique"), donem=("kaynak_donemi", "first"),
    ).reset_index().rename(columns={
        "pazaryeri": "Pazaryeri", "urun": "Ürün sayısı", "para_birimi": "Para birimi", "medyan_fiyat": "Medyan fiyat",
        "ort_puan": "Ortalama puan", "medyan_yorum": "Medyan yorum", "kategori": "Ana kategori",
        "satici": "Satıcı sayısı", "donem": "Veri dönemi"})
    table["Pay"] = table["Ürün sayısı"] / table["Ürün sayısı"].sum()
    return _result(
        id="pazaryeri", baslik="Pazaryeri dağılımı ve karşılaştırması",
        amac="Pazaryerlerinin katalog büyüklüğü, puan ve yapı bakımından farklarını özetlemek.",
        yontem="Pazaryeri bazında ürün sayısı, pay, medyan fiyat (kendi para biriminde), ortalama puan, satıcı sayısı.",
        n=len(df), tablo=table,
        bulgular=[f"{r['Pazaryeri']}: {num(r['Ürün sayısı'])} ürün ({pct(r['Pay'])}), "
                  f"medyan fiyat {num(r['Medyan fiyat'])} {r['Para birimi']}, "
                  f"ortalama puan {num(r['Ortalama puan'])}." for _, r in table.iterrows()],
        yorum="Pazaryerleri ülke, dönem ve ürün yapısı bakımından farklıdır; karşılaştırma betimseldir. "
              "Puan ölçekleri (1-5) ortak olduğu için puan karşılaştırılabilir, fiyat karşılaştırılamaz.",
        ticari="Puan ortalaması ve satıcı sayısı, pazaryerindeki rekabet yoğunluğu hakkında fikir verir.",
        sinirlilik=CURRENCY_NOTE + " Aynı ürün farklı pazaryerlerinde eşleştirilemediği için ürün bazlı fiyat farkı ölçülemez.")


def outliers(df: pd.DataFrame) -> dict:
    rows = []
    for market, grp in df.groupby("pazaryeri", observed=True):
        for col in ("guncel_fiyat", "yorum_sayisi"):
            summary = iqr_summary(grp[col])
            if summary["n"]:
                rows.append({"Pazaryeri": market, "Değişken": NUMERIC[col], "N": summary["n"],
                             "Alt sınır": summary["alt_sinir"], "Üst sınır": summary["ust_sinir"],
                             "Aykırı sayısı": summary["aykiri_sayisi"], "Aykırı oranı": summary["aykiri_orani"]})
    table = pd.DataFrame(rows)
    price = table[table["Değişken"] == "Güncel fiyat"]
    return _result(
        id="aykiri", baslik="IQR aykırı değer analizi",
        amac="Uç fiyat ve yorum değerlerinin sayısını ve sınırlarını belirlemek.",
        yontem="Pazaryeri içinde Q1 - 1,5×IQR ve Q3 + 1,5×IQR sınırları; sınır dışı kayıtlar işaretlenir, silinmez.",
        n=len(df), tablo=table,
        bulgular=[f"{r['Pazaryeri']}: fiyat üst sınırı {num(r['Üst sınır'])}, "
                  f"{num(r['Aykırı sayısı'])} aykırı ürün ({pct(r['Aykırı oranı'])})." for _, r in price.iterrows()],
        yorum="Aykırı değerlerin tamamına yakını üst uçtadır ve gerçek pahalı ürünleri temsil eder; hata değildir. "
              "Bu yüzden veri setinden çıkarılmamış, sıra tabanlı (dayanıklı) yöntemler kullanılmıştır.",
        ticari="Üst uç ürünler ciroda orantısız paya sahip olabilir; ayrı bir fiyat diliminde izlenmelidir.",
        sinirlilik="IQR kuralı çarpık dağılımlarda üst uçta fazla sayıda gözlemi aykırı sayar.")


def correlations(df: pd.DataFrame, market: str) -> dict:
    grp = df[df["pazaryeri"] == market]
    cols = [c for c in NUMERIC if grp[c].notna().sum() >= 30 and grp[c].nunique() > 1]
    matrix = grp[cols].corr(method="spearman") if len(cols) >= 2 else pd.DataFrame()
    matrix = matrix.rename(index=NUMERIC, columns=NUMERIC)
    findings = []
    if not matrix.empty:
        pairs = matrix.where(np.triu(np.ones(matrix.shape, dtype=bool), k=1)).stack()
        for (a, b), value in pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(3).items():
            findings.append(f"{a} - {b}: ρ = {num(value)} ({strength_label(value)}).")
    return _result(
        id="korelasyon", baslik=f"Korelasyon matrisi - {market}",
        amac="Sayısal değişkenler arasındaki monoton ilişkilerin yönünü ve gücünü görmek.",
        yontem="Spearman sıra korelasyonu (çarpık dağılımlara ve aykırı değerlere dayanıklı), ısı haritası.",
        n=len(grp), tablo=matrix, bulgular=findings or ["Bu pazaryerinde korelasyon için yeterli sayısal alan yok."],
        yorum="Katsayılar ilişkinin gücünü gösterir, nedenselliği göstermez. Önceki fiyat ile güncel fiyat arasındaki "
              "yüksek korelasyon aynı ürünün iki fiyatı olmasından kaynaklanan beklenen bir sonuçtur.",
        ticari="Zayıf korelasyonlar, fiyatın tek başına puanı veya ilgiyi açıklamadığını gösterir.",
        sinirlilik="Korelasyon nedensellik değildir; kategori ve marka gibi karıştırıcı etkenler kontrol edilmemiştir.")


def relation(df: pd.DataFrame, x: str, y: str) -> dict:
    """İki sayısal değişken arasındaki ilişki, pazaryeri bazında Spearman."""
    rows = []
    for market, grp in df.groupby("pazaryeri", observed=True):
        res = correlation(grp[x], grp[y])
        if res["yeterli"]:
            rows.append({"Pazaryeri": market, "N": res["n"], "Spearman ρ": res["r"], "GA alt": res["ci_low"],
                         "GA üst": res["ci_high"], "p": res["p"], "Düzey": strength_label(res["r"])})
    table = pd.DataFrame(rows)
    lx, ly = NUMERIC[x], NUMERIC[y]
    meta = {
        ("guncel_fiyat", "urun_puani"): ("fiyat_puan", "Pahalı ürünlerin daha yüksek puan alıp almadığını incelemek.",
                                         "Fiyat, müşteri memnuniyetinin güvenilir bir göstergesi olarak kullanılamaz."),
        ("guncel_fiyat", "yorum_sayisi"): ("fiyat_yorum", "Fiyat düzeyi ile ürünün gördüğü ilgi (yorum sayısı) arasındaki ilişkiyi incelemek.",
                                           "Yorum sayısı talebin dolaylı göstergesidir; ucuz ürünlerin daha çok yorum alması hacim etkisine işaret eder."),
        ("indirim_orani", "urun_puani"): ("indirim_puan", "İndirim oranı ile ürün puanı arasında ilişki olup olmadığını incelemek.",
                                          "İndirim kararı ürün puanına göre verilecekse ilişkinin gücü küçük olduğu için tek ölçüt olmamalıdır."),
    }.get((x, y), (f"{x}_{y}", f"{lx} ile {ly} arasındaki ilişkiyi incelemek.", "İlişkinin gücü karar için tek başına yeterli değildir."))
    findings = [f"{r['Pazaryeri']}: ρ = {num(r['Spearman ρ'], 3)} (%95 GA {num(r['GA alt'], 3)} ; {num(r['GA üst'], 3)}), "
                f"{format_p(r['p'])}, n = {num(r['N'])} - {r['Düzey']} ilişki." for _, r in table.iterrows()]
    if table.empty:
        comment = "Seçili veride bu iki alanı birlikte içeren yeterli kayıt yok; sonuç üretilmedi."
    else:
        strongest = table.loc[table["Spearman ρ"].abs().idxmax()]
        direction = "negatif" if strongest["Spearman ρ"] < 0 else "pozitif"
        comment = (f"En belirgin ilişki {strongest['Pazaryeri']} verisinde ve {direction} yönlüdür "
                   f"(ρ = {num(strongest['Spearman ρ'], 3)}, {strongest['Düzey']}). Örneklem büyük olduğu için küçük "
                   "katsayılar da istatistiksel olarak anlamlı çıkabilir; yorumda p değeri değil etki büyüklüğü esas alınmalıdır.")
    return _result(
        id=meta[0], baslik=f"{lx} ve {ly.lower()} ilişkisi", amac=meta[1],
        yontem="Pazaryeri içinde Spearman sıra korelasyonu, Fisher z dönüşümüyle %95 güven aralığı; saçılım grafiği.",
        n=int(table["N"].sum()) if len(table) else 0, tablo=table, bulgular=findings or ["Yeterli veri yok."],
        yorum=comment, ticari=meta[2],
        sinirlilik="Kesitsel veridir; ilişki nedensellik göstermez. Trendyol setindeki yorum sayısı ürünün toplam yorumu "
                   "değil, veri setindeki yorum örneklemidir. Olist'te indirim, ardışık iki satış fiyatı farkından türetilmiştir.")


def category_price(df: pd.DataFrame) -> dict:
    rows, tests = [], []
    for market, grp in df.groupby("pazaryeri", observed=True):
        test = kruskal_test(grp, "guncel_fiyat", "ana_kategori")
        if not test["yeterli"]:
            continue
        medians = grp.groupby("ana_kategori", observed=True)["guncel_fiyat"].agg(["median", "size"])
        medians = medians[medians["size"] >= 20].sort_values("median", ascending=False)
        tests.append({"Pazaryeri": market, "N": test["n"], "Kategori sayısı": test["k"], "H": test["H"],
                      "p": test["p"], "ε²": test["epsilon2"], "Etki": strength_label(np.sqrt(test["epsilon2"])),
                      "En pahalı": medians.index[0], "En ucuz": medians.index[-1],
                      "Medyan oranı": medians["median"].iloc[0] / medians["median"].iloc[-1]})
        for cat, row in medians.iterrows():
            rows.append({"Pazaryeri": market, "Ana kategori": cat, "Medyan fiyat": row["median"], "Ürün sayısı": int(row["size"])})
    table = pd.DataFrame(tests)
    return _result(
        id="kategori_fiyat", baslik="Kategoriler arası fiyat farklılıkları",
        amac="Ana kategorilerin fiyat düzeylerinin birbirinden farklı olup olmadığını sınamak.",
        yontem="Pazaryeri içinde Kruskal-Wallis H testi (en az 20 ürünlü kategoriler), etki büyüklüğü ε²; kutu grafiği.",
        n=int(table["N"].sum()) if len(table) else 0, tablo=table, ek_tablo=pd.DataFrame(rows),
        bulgular=[f"{r['Pazaryeri']}: H = {num(r['H'], 1)}, {format_p(r['p'])}, ε² = {num(r['ε²'], 3)}; "
                  f"en pahalı kategori {r['En pahalı']}, en ucuz {r['En ucuz']} (medyan oranı {num(r['Medyan oranı'], 1)} kat)."
                  for _, r in table.iterrows()] or ["Test için yeterli kategori yok."],
        yorum="Kategoriler arasında fiyat düzeyi farkı istatistiksel olarak anlamlıdır. ε² değeri, fiyat sıralamasındaki "
              "değişkenliğin ne kadarının kategoriyle ilişkili olduğunu gösterir; kategori içi yayılım yine de geniştir.",
        ticari="Fiyat kıyaslamaları ve fiyatlandırma kuralları kategori bazında tanımlanmalıdır.",
        sinirlilik="Test farkın varlığını gösterir, hangi kategori çiftlerinin farklı olduğunu göstermez. " + CURRENCY_NOTE)


def price_history(monthly: pd.DataFrame, label: str) -> dict:
    """monthly: ay, medyan_fiyat, ciro, adet sütunları."""
    monthly = monthly.sort_values("ay")
    first, last = monthly.iloc[0], monthly.iloc[-1]
    change = last["medyan_fiyat"] / first["medyan_fiyat"] - 1
    trend = correlation(pd.Series(range(len(monthly))), monthly["medyan_fiyat"].reset_index(drop=True))
    return _result(
        id="fiyat_zaman", baslik=f"Tarihsel fiyat değişimi - {label}",
        amac="Satış fiyatlarının zaman içindeki seyrini ve mevsimselliği incelemek.",
        yontem="Aylık medyan birim fiyat ve aylık ciro zaman serisi; ay sırası ile fiyat arasında Spearman eğilim testi.",
        n=int(monthly["satir"].sum()) if "satir" in monthly else len(monthly), tablo=monthly,
        bulgular=[f"{len(monthly)} aylık dönem ({first['ay']:%Y-%m} / {last['ay']:%Y-%m}).",
                  f"Aylık medyan birim fiyat {num(first['medyan_fiyat'])} değerinden {num(last['medyan_fiyat'])} değerine "
                  f"geldi ({pct(change)}).",
                  f"Eğilim: ρ = {num(trend['r'], 2)}, {format_p(trend['p'])}." if trend["yeterli"] else "Eğilim testi için ay sayısı yetersiz.",
                  f"En yüksek cirolu ay: {monthly.loc[monthly['ciro'].idxmax(), 'ay']:%Y-%m}."],
        yorum="Medyan birim fiyat, satılan ürün karmasına bağlıdır; değişim tek tek ürünlerin zamlanmasından çok "
              "satılan ürün bileşimindeki kaymayı yansıtabilir. Ciro serisi belirgin mevsimsellik gösterir.",
        ticari="Mevsimsel zirveler stok ve kampanya planlaması için; fiyat eğilimi fiyat güncelleme sıklığı için girdidir.",
        sinirlilik="Tarihsel seri yalnızca işlem tarihi içeren kaynaklarda (UCI, Olist) vardır; Trendyol seti tek zaman kesitidir. "
                   "İlk ve son aylar eksik ay olabilir.")
