# TicaretPulse

E-ticaret otomasyonu: müşteri davranış analizi, dinamik fiyatlandırma ve ürün öneri sistemi.
Veri Madenciliği ve Veri Görselleştirme dönem projesi.

Canlı site: https://ticaretpulse.streamlit.app

## Ne yapar

- Lisanslı açık e-ticaret verilerini toplar, temizler ve tek bir ürün kataloğunda birleştirir.
- 15 başlıkta keşifsel veri analizi yapar; her analiz amaç, yöntem, örneklem, bulgu, yorum, ticari anlam ve sınırlılık içerir.
- RFM, K-Means, churn tahmini, anomali tespiti, birliktelik kuralları, işbirlikçi filtreleme ve fiyat esnekliği modellerini zamansal doğrulamayla kurar.
- Proje öneri formundaki üç araştırma sorusunu veriye dayalı olarak yanıtlar.
- Sonuçları 14 sayfalı, filtrelenebilir bir Streamlit panelinde sunar.

## Veri

| Kaynak | Lisans | İçerik |
|---|---|---|
| UCI Online Retail II | CC BY 4.0 | 1.067.371 ham işlem satırı, 2009-2011 |
| Olist Brazilian E-Commerce | CC BY-NC-SA 4.0 | 32.951 ürün, sipariş ve değerlendirmeler |
| Turkish E-Commerce Product Returns | CC BY 4.0 | 7.869 Trendyol ürünü, marka, fiyat, puan |

Güncel sayılar sitenin Genel Bakış sayfasında ve `data/processed/meta.json` dosyasındadır.

Önemli notlar:

- Trendyol, Hepsiburada, N11 ve Cimri'den otomatik tarama **yapılmaz**. Kullanım koşulları ve erişim engelleri nedeniyle yalnızca açık veri setleri kullanılır.
- `data/synthetic/` altındaki dosyalar üretilmiş demo verisidir; yalnızca kural motoru demosunda kullanılır, hiçbir analize girmez.
- Fiyatlar üç farklı para birimindedir ve dönüştürülmez; fiyat analizleri pazaryeri içinde yapılır.

## Kurulum

```bash
cd ecommerce_autods_pro
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

python scripts/run_pipeline.py --collect --probe --reports   # veri indir, temizle, modelle, raporla
python -m pytest                                              # testler
streamlit run app.py                                          # paneli aç
```

Depoda işlenmiş çıktılar (`data/processed`) hazır geldiği için panel, boru hattı çalıştırılmadan da açılır.

## Klasör yapısı

```
ecommerce_autods_pro/
  app.py                 gezinme
  pages/                 14 sayfa
  config/                yollar, veri kaynakları, sabitler
  src/collectors/        açık veri indirme (kaldığı yerden devam, SHA-256 denetimi)
  src/preprocessing/     temizleme, kategori eşleme, aykırı değer, dönüşüm kaydı
  src/analytics/         EDA ve istatistik
  src/visualization/     grafikler ve arayüz bileşenleri
  src/models/            RFM, churn, anomali, öneri
  src/pricing/           fiyat esnekliği, kural motoru
  src/research/          araştırma soruları, rapor üretimi
  src/database/          Parquet/JSON katmanı
  scripts/               run_pipeline.py, build_notebook.py
  data/raw/              ham indirmeler (depoya konmaz; manifest konur)
  data/processed/        panelin okuduğu çıktılar
  data/synthetic/        sentetik demo verisi
  notebooks/             TicaretPulse_EDA.ipynb
  reports/               akademik raporlar, veri sözlüğü
  tests/                 otomatik testler
```

## Akademik çıktılar

`notebooks/TicaretPulse_EDA.ipynb` ve `reports/` altında: Veri_Kalite_Raporu.md, Arastirma_Sorulari_ve_Bulgular.md,
Model_Performans_Raporu.md, Veri_Sozlugu.csv, Proje_Metodolojisi.md, Guncelleme_Raporu.md, Sunum_Ozeti.md.

## Otomatik güncelleme

`.github/workflows/veri-guncelleme.yml` haftada bir veriyi yeniler, boru hattını ve testleri çalıştırır;
testler geçerse güncel çıktıları depoya yazar. Panel açılırken veri toplanmaz.

## Atıf

- Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
- Olist & Sionek, A. (2018). Brazilian E-Commerce Public Dataset by Olist. Kaggle.
- EgehanK (2026). Turkish E-Commerce Product Returns Dataset. Hugging Face.
