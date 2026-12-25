"""Akademik teslim dosyalarını işlenmiş çıktılardan üretir (reports/ klasörü).

Rapor metinlerindeki tüm sayılar data/processed altındaki dosyalardan okunur.
"""
from __future__ import annotations

import pandas as pd

from config import settings
from src.analytics import eda
from src.analytics.eda import num, pct
from src.database import store

P = settings.PROCESSED_DIR
R = settings.REPORTS_DIR

DICTIONARY = [
    ("urunler", "urun_id", "metin", "Kaynak önekli benzersiz ürün kimliği (TY-, OL-, UK-)", "Tümü"),
    ("urunler", "urun_adi", "metin", "Ürün adı", "Trendyol, UCI (Olist yayımlamaz)"),
    ("urunler", "marka", "metin", "Standartlaştırılmış marka", "Yalnız Trendyol"),
    ("urunler", "ana_kategori", "kategori", "Ana kategori (Olist: eşleme tablosu; diğerleri: ürün adından kural tabanlı)", "Tümü"),
    ("urunler", "alt_kategori", "kategori", "Alt kategori", "Tümü"),
    ("urunler", "pazaryeri", "kategori", "Verinin ait olduğu pazaryeri/mağaza", "Tümü"),
    ("urunler", "guncel_fiyat", "sayı", "Son gözlenen satış fiyatı (Trendyol: yorum satırlarındaki fiyatın medyanı)", "Tümü"),
    ("urunler", "onceki_fiyat", "sayı", "Güncel fiyattan önceki farklı satış fiyatı; yoksa boş", "Olist, UCI"),
    ("urunler", "indirim_orani", "oran 0-1", "(önceki - güncel) / önceki; fiyat düşmediyse 0; önceki fiyat yoksa boş", "Olist, UCI"),
    ("urunler", "para_birimi", "metin", "TRY, BRL veya GBP; fiyatlar dönüştürülmez", "Tümü"),
    ("urunler", "urun_puani", "sayı 1-5", "Trendyol: yayımlanan ürün ortalaması; Olist: ürünü içeren siparişlerin puan ortalaması", "Trendyol, Olist"),
    ("urunler", "yorum_sayisi", "sayı", "Olist: değerlendirilen sipariş sayısı; Trendyol: veri setindeki yorum satırı sayısı (toplam yorum değil)", "Trendyol, Olist"),
    ("urunler", "stok_durumu", "metin", "Hiçbir kaynakta yoktur; boş bırakılmıştır", "Yok"),
    ("urunler", "satici", "metin", "Satıcı kimliği (anonim/numaralı)", "Tümü"),
    ("urunler", "urun_baglantisi", "metin", "Ürün sayfası adresi", "Yalnız Trendyol"),
    ("urunler", "veri_kaynagi", "metin", "Açık veri setinin adı", "Tümü"),
    ("urunler", "veri_turu", "metin", "gercek / sentetik (katalogda yalnız gercek)", "Tümü"),
    ("urunler", "veri_toplama_tarihi", "tarih (UTC)", "Açık veri dosyasının bu sistem tarafından indirildiği an", "Tümü"),
    ("urunler", "son_guncelleme_tarihi", "tarih (UTC)", "Kaynağın son başarılı güncellenme anı", "Tümü"),
    ("urunler", "kaynak_donemi", "metin", "Verinin ait olduğu gerçek dönem", "Tümü"),
    ("urunler", "farkli_fiyat_sayisi", "sayı", "Ürün için gözlenen farklı fiyat sayısı", "Tümü"),
    ("urunler", "fiyat_aykiri", "mantıksal", "Pazaryeri içinde 1,5×IQR dışında mı (silinmez)", "Tümü"),
    ("musteriler", "musteri_id", "tam sayı", "Anonim müşteri numarası", "UCI"),
    ("musteriler", "recency", "gün", "Son alışverişten veri sonuna kadar geçen gün", "UCI"),
    ("musteriler", "frequency", "sayı", "Benzersiz fatura sayısı", "UCI"),
    ("musteriler", "monetary", "GBP", "Gözlenen toplam harcama", "UCI"),
    ("musteriler", "r_skor / f_skor / m_skor", "1-5", "Beşte birlik dilim skorları", "UCI"),
    ("musteriler", "segment", "kategori", "RFM skor kurallarıyla atanan segment", "UCI"),
    ("musteriler", "kume", "kategori", "K-Means küme adı", "UCI"),
    ("musteriler", "churn_olasiligi", "olasılık", "Test kesiminde en iyi modelin terk olasılığı (o tarihte aktif müşteriler)", "UCI"),
    ("musteriler", "iso_skor / ae_hata", "sayı", "Isolation Forest skoru ve Autoencoder yeniden kurma hatası", "UCI"),
    ("musteriler", "durum", "kategori", "Olağan / hangi yöntem(ler)in olağandışı işaretlediği", "UCI"),
    ("islemler (yerel)", "fatura_no, stok_kodu, adet, tarih, birim_fiyat, tutar", "karışık", "Temizlenmiş satış satırları; depoya konmaz, boru hattı yeniden üretir", "UCI"),
    ("esneklik", "esneklik", "sayı", "Haftalık log(adet) - log(fiyat) regresyon eğimi", "UCI"),
    ("kurallar", "destek / guven / lift", "sayı", "FP-Growth birliktelik kuralı ölçüleri", "UCI"),
]


def _table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def cell(value):
        if isinstance(value, float):
            return "-" if pd.isna(value) else format(value, floatfmt).replace(".", ",")
        return str(value)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _card(result: dict) -> str:
    return (f"### {result['baslik']}\n\n- **Amaç:** {result['amac']}\n- **Yöntem:** {result['yontem']}\n"
            f"- **Kullanılan kayıt:** {num(result['n'])}\n- **Sayısal bulgular:**\n"
            + "\n".join(f"  - {b}" for b in result["bulgular"])
            + f"\n- **Akademik yorum:** {result['yorum']}\n- **Ticari anlamı:** {result['ticari']}\n"
              f"- **Sınırlılıklar:** {result['sinirlilik']}\n")


def quality_report() -> str:
    q, log = store.read_json(P / "kalite.json"), store.read_json(P / "donusum_kaydi.json")
    products = store.read_table("urunler")
    i = q["islem"]
    steps = pd.DataFrame(log)[["sira", "kaynak", "adim", "kayit_once", "kayit_sonra", "etkilenen_kayit", "aciklama"]]
    missing = eda.missing(products)["tablo"]
    missing["Eksik oranı"] = missing["Eksik oranı"].map(lambda v: pct(v))
    return f"""# Veri Kalite Raporu

Üretim zamanı: {store.now_iso()} (UTC). Tüm sayılar boru hattı çıktılarından okunmuştur.

## 1. Özet

| Veri | Kayıt | Tür |
|---|---|---|
| Benzersiz ürün (birleşik katalog) | {num(q['urun']['toplam'])} | Gerçek |
| Temiz işlem satırı (UCI Online Retail II) | {num(i['temiz_satir'])} | Gerçek |
| Sentetik ürün (demo) | {num(q['sentetik']['urun'])} | Sentetik |
| Sentetik işlem (demo) | {num(q['sentetik']['islem'])} | Sentetik |

Pazaryerine göre ürün: {', '.join(f'{k} {num(v)}' for k, v in q['urun']['pazaryeri'].items())}.

## 2. İşlem verisi (UCI Online Retail II)

| Adım | Satır |
|---|---|
| Ham satır | {num(i['ham_satir'])} |
| Tam tekrar (çıkarıldı) | {num(i['tam_tekrar_satir'])} |
| İptal/iade (ayrı tabloya alındı) | {num(i['iptal_satir'])} |
| Ürün dışı stok kodu (çıkarıldı) | {num(i['urun_disi_kod_satir'])} |
| Hatalı adet/fiyat (çıkarıldı) | {num(i['gecersiz_adet_fiyat_satir'])} |
| Müşteri kimliği eksik (işaretlendi, silinmedi) | {num(i['musterisiz_satir'])} |
| Tutarı IQR dışı (işaretlendi, silinmedi) | {num(i['tutar_aykiri'])} |
| **Temiz satış satırı** | **{num(i['temiz_satir'])}** |

Dönem: {i['ilk_tarih'][:10]} / {i['son_tarih'][:10]}; {num(i['benzersiz_musteri'])} müşteri, {num(i['benzersiz_fatura'])} fatura, {num(i['benzersiz_urun'])} ürün, {i['ulke_sayisi']} ülke.

## 3. Ürün kataloğu eksik veri

{_table(missing)}

Eksiklik yapısaldır (kaynak o alanı yayımlamıyor). Eksik değerler tahminle doldurulmamıştır.
'Diğer' kategorisine düşen ürün oranı: {pct(q['urun']['diger_kategori_orani'])}. Fiyatı aykırı işaretlenen ürün: {num(q['urun']['fiyat_aykiri'])}.

## 4. Dönüşüm kaydı

{_table(steps)}

## 5. Bilinen kalite sınırlılıkları

- Trendyol ve UCI kategorileri ürün adından kural tabanlı türetilmiştir; elle doğrulanmış bir etiket seti yoktur.
- Trendyol setindeki yorum sayısı ürünün toplam yorumu değil, veri setindeki (iade temalı) yorum örneklemidir.
- Olist'te indirim oranı, ardışık iki satış fiyatının farkından türetilmiştir; ilan edilmiş kampanya indirimi değildir.
- Üç kaynağın ülkesi, dönemi ve para birimi farklıdır; fiyatlar birleştirilmemiştir.
"""


def research_report() -> str:
    r = store.read_json(P / "arastirma.json")
    parts = [f"# Araştırma Soruları ve Bulgular\n\nKaynak: {r['form_kaynagi']}. Sorular değiştirilmeden alınmıştır. "
             f"Üretim zamanı: {r['uretim_zamani']} (UTC).\n\n"
             + _table(pd.DataFrame([{"Kod": q["kod"], "Sonuç": q["karar"], "Soru": q["soru"]} for q in r["sorular"]]))]
    for q in r["sorular"]:
        parts.append(
            f"\n## {q['kod']} - {q['karar']}\n\n1. **Orijinal araştırma sorusu:** {q['soru']}\n"
            f"2. **Kullanılan veri seti:** {q['veri_seti']}\n3. **Araştırma yöntemi:** {q['yontem']}\n"
            f"4. **Örneklem büyüklüğü:** {q['orneklem']}\n"
            f"5. **İlgili grafik:** web sitesi, 'Araştırma Soruları ve Bulgular' sayfası, {q['kod']} sekmesi; defterde ilgili bölüm.\n"
            f"6. **İstatistiksel sonuç:**\n" + "\n".join(f"   - {s}" for s in q["istatistik"])
            + f"\n7. **Bulguların açıklaması:** {q['bulgular']}\n8. **Araştırma sorusunun cevabı:** {q['cevap']}\n"
              f"9. **Sınırlılıklar:** {q['sinirliliklar']}\n10. **Sonuç ve öneriler:** {q['oneri']}\n")
    parts.append("\n## Ek keşif soruları (form dışı)\n")
    for item in r["ek_kesif"]:
        parts.append(f"**{item['soru']}** - {item['durum']}. {item['cevap']}\n" + "\n".join(f"- {k}" for k in item["kanit"]) + "\n")
    parts.append("\nNot: Hiçbir sonuç nedensellik iddiası taşımaz; korelasyonlar ilişki ölçüsüdür.\n")
    return "\n".join(parts)


def model_report() -> str:
    m = store.read_json(P / "model_sonuclari.json")
    metrics = store.read_table("churn_metrikler").rename(columns={
        "model": "Model", "roc_auc": "ROC-AUC", "auc_ci_alt": "GA alt", "auc_ci_ust": "GA üst", "pr_auc": "PR-AUC",
        "accuracy": "Doğruluk", "precision": "Kesinlik", "recall": "Duyarlılık", "f1": "F1"})
    info, s, a, o, e = m["churn"]["bilgi"], m["churn"]["harcama"], m["anomali"], m["oneri"], m["esneklik"]
    k_eval = store.read_table("kmeans_k")
    return f"""# Model Performans Raporu

Son eğitim: {m['egitim_tarihi']} (UTC). Tüm modeller gerçek veriyle (UCI Online Retail II) eğitilmiştir; sentetik veriyle eğitilen model yoktur.

## 1. RFM ve K-Means

- Eğitim verisi: {num(m['rfm']['musteri_sayisi'])} müşteri. Özellikler: log(1+recency), log(1+frequency), log(1+monetary), standartlaştırılmış.
- Parametreler: K-Means, n_init=10, random_state=42; k, 3-6 aralığında en yüksek siluete göre seçildi.
- Sonuç: k = {m['rfm']['k']}, siluet {num(m['rfm']['silhouette'], 3)}; iki PCA bileşeni varyansın {pct(sum(m['rfm']['pca_aciklanan_varyans']))} kadarını açıklar.
- Segment dağılımı: {', '.join(f'{k} {num(v)}' for k, v in m['rfm']['segmentler'].items())}.

{_table(k_eval)}

Sınırlılık: siluet değerleri orta düzeydedir; kümeler keskin ayrışmaz.

## 2. Churn tahmini

- Eğitim: kesim {info['egitim_kesim']}, {num(info['egitim_n'])} müşteri (terk oranı {pct(info['egitim_churn_orani'])}).
- Test: kesim {info['test_kesim']}, {num(info['test_n'])} müşteri (terk oranı {pct(info['test_churn_orani'])}). Hedef penceresi {info['pencere_gun']} gün.
- Özellikler: {', '.join(info['ozellikler'])}.
- Parametreler: {'; '.join(f'{k}: {v}' for k, v in info['parametreler'].items())}.
- Yöntem: zaman dışı doğrulama; test etiket penceresi eğitimde kullanılmaz. ROC-AUC güven aralığı 500 bootstrap örneğiyle.
- En iyi model: {m['churn']['en_iyi_model']}.

{_table(metrics)}

Sınırlılık: terk, 183 gün alışveriş yapmama olarak tanımlanmıştır; tek perakendeci, 2009-2011.

## 3. Gelecek dönem harcama tahmini

- Spearman ρ = {num(s['spearman'], 3)} (basit yöntem {num(s['spearman_naif'], 3)}); R² (log) = {num(s['r2_log'], 3)}.
- MAE = {num(s['mae'], 0)} GBP (basit yöntem {num(s['mae_naif'], 0)} GBP); test dönemi medyan harcama {num(s['medyan_gercek'])} GBP.
- Yorum: sıralama öngörülebilir, tutar tahmini basit yöntemi geçmez.

## 4. Anomali tespiti (etiketsiz)

- Veri: {num(a['musteri_sayisi'])} müşteri; özellikler: {', '.join(a['ozellikler'])}.
- Parametreler: {'; '.join(f'{k}: {v}' for k, v in a['parametreler'].items())}.
- Isolation Forest {num(a['iso_anomali'])}, Autoencoder {num(a['ae_anomali'])}, ortak {num(a['ortak_anomali'])} müşteri; Jaccard {num(a['jaccard'], 2)}.
- Etiket olmadığı için doğruluk metriği hesaplanamaz. İşaretler dolandırıcılık anlamına gelmez.

## 5. Öneri sistemi

- FP-Growth: {num(o['kural']['sepet_sayisi'])} sepet, {num(o['kural']['urun_sayisi'])} sık ürün, {num(o['kural']['sik_kume_sayisi'])} sık küme, {num(o['kural'].get('kural_sayisi', 0))} kural.
- Kural kararlılığı: eğitim güveni {pct(o['dogrulama']['egitim_guven_ort'])}, test güveni {pct(o['dogrulama']['test_guven_ort'])}, ρ = {num(o['dogrulama']['korelasyon'], 2)} ({o['dogrulama']['n']} kural).
- İşbirlikçi filtreleme (ayrım {o['ayrim_tarihi']}, {num(o['cf']['degerlendirilen_musteri'])} müşteri): isabet@10 {pct(o['cf']['cf_isabet_orani'])} (popülerlik {pct(o['cf']['pop_isabet_orani'])}); kesinlik@10 {pct(o['cf']['cf_precision'], 2)} (popülerlik {pct(o['cf']['pop_precision'], 2)}).
- Sınırlılık: çevrim dışı değerlendirme; satış artışı ölçülmemiştir. NCF kurulmamıştır.

## 6. Fiyat esnekliği

- {num(e['ozet']['urun_sayisi'])} ürün; medyan esneklik {num(e['ozet']['medyan_esneklik'], 2)}; negatif ve anlamlı oran {pct(e['ozet']['anlamli_negatif_orani'])}.
- Geri test (ayrım {e['geri_test']['ayrim_tarihi']}): model log-MAE {num(e['geri_test']['model_mae_log'], 3)}, referans {num(e['geri_test']['referans_mae_log'], 3)}; iyileşme {pct(e['geri_test']['iyilesme_orani'])}.
- Sınırlılık: gözlemsel tahmin; miktar iskontosu nedeniyle esneklik olduğundan büyük görünebilir. Maliyet ve rakip fiyatı yoktur.

## 7. BuyBox

Gerçek BuyBox kazanım verisi yoktur. Sitedeki 'BuyBox tahmini' yalnızca sentetik demo katalogdaki fiyat kıyasıdır ve model performansı olarak raporlanmaz.
"""


def methodology() -> str:
    meta = store.read_meta()
    return f"""# Proje Metodolojisi

## 1. Amaç ve kapsam

TicaretPulse; e-ticaret verisinde müşteri davranışı, fiyatlandırma ve ürün önerisi sorularını veri madenciliği yöntemleriyle inceleyen, sonuçları etkileşimli bir web panelinde sunan bir dönem projesidir. Araştırma soruları Ek A - Konu Öneri Formu'ndan alınmıştır.

## 2. Veri

| Kaynak | Lisans | Kullanım |
|---|---|---|
| UCI Online Retail II | CC BY 4.0 | Müşteri, sipariş ve fiyat geçmişi; tüm modeller |
| Olist Brazilian E-Commerce | CC BY-NC-SA 4.0 | Ürün kataloğu, puan, fiyat geçmişi |
| Turkish E-Commerce Product Returns | CC BY 4.0 | Trendyol ürün, marka, fiyat, puan |

Toplam {num(meta['gercek_urun'])} benzersiz gerçek ürün ve {num(meta['gercek_islem'])} temiz işlem satırı. Formdaki B planı (açık veri setleri) uygulanmıştır: pazaryerlerinden otomatik tarama, kullanım koşulları ve erişim engelleri nedeniyle yapılmamıştır.

## 3. Ön işleme

Tip standardizasyonu; tam tekrarların çıkarılması; iptallerin ayrı tabloya alınması; hatalı fiyat/adet satırlarının ayıklanması; aykırı değerlerin 1,5×IQR ile işaretlenmesi (silinmez); kural tabanlı kategori eşleme; marka yazımının standartlaştırılması. Her adım dönüşüm kaydına yazılır, ham dosyalar değişmez.

## 4. Analiz yöntemleri

- Betimsel istatistikler, çarpıklık ve basıklık.
- İlişkiler: Spearman sıra korelasyonu, Fisher z ile %95 güven aralığı. Dağılımlar çarpık olduğu için Pearson kullanılmamıştır.
- Grup farkları: Kruskal-Wallis H testi, etki büyüklüğü ε².
- Büyük örneklemlerde yorum p değerine değil etki büyüklüğüne dayanır.

## 5. Modelleme ve doğrulama

Tüm modeller zamansal ayrımla doğrulanır; rastgele bölme kullanılmaz, çünkü gelecekteki bilginin eğitime sızmasına yol açar.

- Churn: öznitelikler kesim öncesi, hedef kesim sonrası 183 gün; eğitim ve test farklı kesimlerde.
- Öneri: kurallar ve benzerlikler ayrım tarihinden önce öğrenilir; hedef, sonraki dönemde ilk kez alınan ürünlerdir.
- Fiyat esnekliği: ilk dönemde tahmin, sonraki dönemde geri test.
- Anomali: etiketsizdir; iki yöntemin örtüşmesi raporlanır, doğruluk iddia edilmez.

## 6. Yazılım mimarisi

`config/` ayarlar; `src/collectors` toplama; `src/preprocessing` temizleme; `src/analytics` EDA; `src/models` ve `src/pricing` modeller; `src/research` araştırma soruları ve raporlar; `src/database` dosya katmanı; `src/visualization` grafikler; `pages/` web sayfaları; `scripts/run_pipeline.py` tek komutla tüm akış; `tests/` otomatik testler.

Web sitesi veri toplamaz ve model eğitmez; yalnızca `data/processed` çıktılarını okur.

## 7. Yeniden üretilebilirlik

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py --collect --probe --reports
pytest
streamlit run app.py
```

Rastgelelik içeren tüm adımlarda sabit tohum (42) kullanılır.

## 8. Etik ve sınırlılıklar

- Veriler anonimdir; kişisel veri işlenmez.
- Sentetik veri gerçek veriyle karıştırılmaz ve hiçbir bulguda kullanılmaz.
- Veriler farklı ülke ve dönemlere aittir; güncel Türkiye pazarına genellenemez.
- Bulgular gözlemseldir; nedensellik iddiası taşımaz.
"""


def update_report() -> str:
    meta = store.read_meta()
    history = store.read_json(settings.LOGS_DIR / "guncelleme_gecmisi.json", default=[]) or []
    manifest = store.read_json(settings.RAW_DIR / "_manifest.json", default={}) or {}
    probe = store.read_json(P / "pazaryeri_erisim.json", default=[]) or []
    tests = store.read_json(R / "test_sonuclari.json", default={}) or {}
    files = pd.DataFrame([{"Dosya": k, "Lisans": v["license"], "MB": round(v["bytes"] / 1e6, 2), "İndirme (UTC)": v["downloaded_at"]}
                          for k, v in manifest.get("files", {}).items()])
    hist = pd.DataFrame(history[-10:])
    return f"""# Güncelleme Raporu

## Son durum

- Son başarılı veri güncellemesi: {meta.get('son_veri_guncellemesi')} (UTC)
- Son boru hattı çalışması: {meta.get('son_boru_hatti')} (UTC), süre {meta.get('boru_hatti_suresi_sn')} sn
- Son model eğitimi: {meta.get('son_model_egitimi')} (UTC)
- Testler: {tests.get('basarili', '-')} başarılı, {tests.get('basarisiz', '-')} başarısız ({tests.get('zaman', '-')})

## İndirilen kaynak dosyaları

{_table(files) if len(files) else 'Kayıt yok.'}

## Pazaryeri erişim yoklaması (yalnız robots.txt, veri çekilmedi)

{_table(pd.DataFrame(probe)) if probe else 'Yoklama yapılmadı.'}

## Son çalıştırmalar

{_table(hist) if len(hist) else 'Kayıt yok.'}

## Güncelleme düzeni

- Zamanlanmış iş: `.github/workflows/veri-guncelleme.yml` (haftalık, ücretsiz GitHub Actions).
- Artımlı: SHA-256 özeti değişmeyen dosya yeniden indirilmez.
- Başarısız istek en çok {settings.MAX_RETRIES} kez, artan beklemeyle tekrar denenir; 4xx yanıtlarında tekrar denenmez.
- Çıktılar atomik yazılır; hata durumunda önceki işlenmiş veri yerinde kalır ve hata `logs/` altına kaydedilir.
- Testler geçmeden güncellenmiş veri depoya gönderilmez.
"""


def presentation_summary() -> str:
    meta, r, m = store.read_meta(), store.read_json(P / "arastirma.json"), store.read_json(P / "model_sonuclari.json")
    best = next(x for x in m["churn"]["metrikler"] if x["model"] == m["churn"]["en_iyi_model"])
    cf = m["oneri"]["cf"]
    lines = "\n".join(f"- **{q['kod']} ({q['karar']}):** {q['cevap']}" for q in r["sorular"])
    return f"""# Sunum Özeti - TicaretPulse

## Tek cümle

Gerçek açık e-ticaret verileriyle ({num(meta['gercek_urun'])} ürün, {num(meta['gercek_islem'])} işlem satırı) öneri formundaki üç araştırma sorusu yanıtlandı; sonuçlar 14 sayfalı etkileşimli bir panelde sunuluyor.

## Danışman taleplerinin karşılığı

| Talep | Yapılan |
|---|---|
| EDA'ya devam | 15 analiz; her biri amaç, yöntem, n, bulgu, yorum, ticari anlam ve sınırlılık içeriyor |
| Toplanan verinin görselleştirilmesi | Donut, çubuk, histogram, kutu, ısı haritası, saçılım, zaman serisi, ağaç haritası; hepsi filtrelenebilir |
| Güncel ve kullanılabilir veri | Lisanslı üç açık veri seti; sentetik veri bulgulardan çıkarıldı |
| Anlaşılır veri ve grafik | Türkçe etiketler, her grafiğin altında yorum, veri sözlüğü |
| Modüler yapı | config / collectors / preprocessing / analytics / models / pricing / research / database / visualization |
| Araştırma sorularının yanıtlanması | Üç soru için on başlıklı yanıt; ayrı sayfa ve rapor |

## Araştırma soruları

{lines}

## Öne çıkan sayılar

- Churn: {m['churn']['en_iyi_model']}, ROC-AUC {num(best['roc_auc'], 3)} (%95 GA {num(best['auc_ci_alt'], 3)} - {num(best['auc_ci_ust'], 3)}), zaman dışı test.
- Öneri: isabet@10 {pct(cf['cf_isabet_orani'])}, popülerlik referansı {pct(cf['pop_isabet_orani'])}.
- Fiyat esnekliği: {num(m['esneklik']['ozet']['urun_sayisi'])} ürün, geri testte {pct(m['esneklik']['geri_test']['iyilesme_orani'])} hata azalması.
- K-Means: k = {m['rfm']['k']}, siluet {num(m['rfm']['silhouette'], 3)}.

## Dürüstçe söylenmesi gerekenler

- Trendyol, Hepsiburada ve N11'den canlı tarama yapılmadı; Türkiye verisi açık bir Trendyol veri setinden geliyor.
- Rakip fiyatı ve maliyet verisi yok; dinamik fiyatlandırma sorusu bu yüzden kısmen yanıtlandı.
- Öneri sisteminin satışı artırdığı ölçülmedi; bunun için canlı deney gerekir.
- İlk sürümdeki veriler sentetikti; artık yalnızca kural motoru demosunda ve açıkça etiketli olarak duruyor.

## Önerilen sunum akışı (10 dakika)

1. Genel Bakış: veri kapsamı, gerçek/sentetik ayrımı (1 dk)
2. EDA: fiyat dağılımı, kategori farkları, korelasyonlar (3 dk)
3. Araştırma Soruları: AS1, AS2, AS3 (4 dk)
4. Metodoloji ve sınırlılıklar (1 dk)
5. Sorular (1 dk)
"""


def write_all() -> list[str]:
    R.mkdir(parents=True, exist_ok=True)
    outputs = {
        "Veri_Kalite_Raporu.md": quality_report(), "Arastirma_Sorulari_ve_Bulgular.md": research_report(),
        "Model_Performans_Raporu.md": model_report(), "Proje_Metodolojisi.md": methodology(),
        "Guncelleme_Raporu.md": update_report(), "Sunum_Ozeti.md": presentation_summary(),
    }
    for name, text in outputs.items():
        (R / name).write_text(text, encoding="utf-8")
    pd.DataFrame(DICTIONARY, columns=["tablo", "alan", "tip", "aciklama", "bulundugu_kaynaklar"]).to_csv(
        R / "Veri_Sozlugu.csv", index=False, encoding="utf-8-sig")
    return sorted(outputs) + ["Veri_Sozlugu.csv"]
