# Güncelleme Raporu

## Son durum

- Son başarılı veri güncellemesi: 2026-12-25T10:32:39+00:00 (UTC)
- Son boru hattı çalışması: 2026-12-25T10:54:30+00:00 (UTC), süre 18.4 sn
- Son model eğitimi: 2026-12-25T10:54:15+00:00 (UTC)
- Testler: 41 başarılı, 0 başarısız (2026-12-25T10:54:39+00:00)

## İndirilen kaynak dosyaları

| Dosya | Lisans | MB | İndirme (UTC) |
|---|---|---|---|
| uci_online_retail_ii/online_retail_ii.zip | CC BY 4.0 | 45,620 | 2026-12-25T10:07:20+00:00 |
| olist/products.parquet | CC BY-NC-SA 4.0 | 1,410 | 2026-12-25T10:07:24+00:00 |
| olist/order_items.parquet | CC BY-NC-SA 4.0 | 6,390 | 2026-12-25T10:07:29+00:00 |
| olist/orders.parquet | CC BY-NC-SA 4.0 | 10,220 | 2026-12-25T10:07:33+00:00 |
| olist/reviews.parquet | CC BY-NC-SA 4.0 | 9,440 | 2026-12-25T10:07:37+00:00 |
| olist/sellers.parquet | CC BY-NC-SA 4.0 | 0,140 | 2026-12-25T10:07:40+00:00 |
| olist/customers.parquet | CC BY-NC-SA 4.0 | 7,020 | 2026-12-25T10:07:44+00:00 |
| olist/payments.parquet | CC BY-NC-SA 4.0 | 3,830 | 2026-12-25T10:07:48+00:00 |
| olist/category_translation.parquet | CC BY-NC-SA 4.0 | 0,000 | 2026-12-25T10:07:50+00:00 |
| tr_pazaryeri_yorum/train.parquet | CC BY 4.0 | 3,030 | 2026-12-25T10:07:53+00:00 |

## Pazaryeri erişim yoklaması (yalnız robots.txt, veri çekilmedi)

| pazaryeri | url | kontrol_zamani | http_durumu | erisim |
|---|---|---|---|---|
| Trendyol | https://www.trendyol.com/robots.txt | 2026-12-25T10:20:07+00:00 | 200 | acik |
| Hepsiburada | https://www.hepsiburada.com/robots.txt | 2026-12-25T10:20:10+00:00 | 200 | acik |
| N11 | https://www.n11.com/robots.txt | 2026-12-25T10:20:12+00:00 | 403 | reddedildi |
| Cimri | https://www.cimri.com/robots.txt | 2026-12-25T10:20:14+00:00 | 200 | acik |

## Son çalıştırmalar

| zaman | durum | sure_sn | gercek_urun | gercek_islem |
|---|---|---|---|---|
| 2026-12-25T10:20:34+00:00 | basarili | 26,500 | 45527 | 1003214 |
| 2026-12-25T10:29:00+00:00 | basarili | 18,200 | 45527 | 1003214 |
| 2026-12-25T10:29:36+00:00 | basarili | 19,500 | 45527 | 1003214 |
| 2026-12-25T10:31:43+00:00 | basarili | 16,100 | 45527 | 1003214 |
| 2026-12-25T10:54:30+00:00 | basarili | 18,400 | 45527 | 1003214 |

## Güncelleme düzeni

- Zamanlanmış iş: `.github/workflows/veri-guncelleme.yml` (haftalık, ücretsiz GitHub Actions).
- Artımlı: SHA-256 özeti değişmeyen dosya yeniden indirilmez.
- Başarısız istek en çok 3 kez, artan beklemeyle tekrar denenir; 4xx yanıtlarında tekrar denenmez.
- Çıktılar atomik yazılır; hata durumunda önceki işlenmiş veri yerinde kalır ve hata `logs/` altına kaydedilir.
- Testler geçmeden güncellenmiş veri depoya gönderilmez.
