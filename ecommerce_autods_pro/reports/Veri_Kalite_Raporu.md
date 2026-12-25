# Veri Kalite Raporu

Üretim zamanı: 2026-12-25T10:54:40+00:00 (UTC). Tüm sayılar boru hattı çıktılarından okunmuştur.

## 1. Özet

| Veri | Kayıt | Tür |
|---|---|---|
| Benzersiz ürün (birleşik katalog) | 45.527 | Gerçek |
| Temiz işlem satırı (UCI Online Retail II) | 1.003.214 | Gerçek |
| Sentetik ürün (demo) | 96 | Sentetik |
| Sentetik işlem (demo) | 6.500 | Sentetik |

Pazaryerine göre ürün: Olist (Brezilya) 32.951, Trendyol 7.869, UK Online Retail 4.707.

## 2. İşlem verisi (UCI Online Retail II)

| Adım | Satır |
|---|---|
| Ham satır | 1.067.371 |
| Tam tekrar (çıkarıldı) | 34.335 |
| İptal/iade (ayrı tabloya alındı) | 19.104 |
| Ürün dışı stok kodu (çıkarıldı) | 4.790 |
| Hatalı adet/fiyat (çıkarıldı) | 5.928 |
| Müşteri kimliği eksik (işaretlendi, silinmedi) | 226.637 |
| Tutarı IQR dışı (işaretlendi, silinmedi) | 82.133 |
| **Temiz satış satırı** | **1.003.214** |

Dönem: 2009-12-01 / 2011-12-09; 5.852 müşteri, 39.516 fatura, 4.707 ürün, 43 ülke.

## 3. Ürün kataloğu eksik veri

| Sütun | Eksik kayıt | Eksik oranı |
|---|---|---|
| stok_durumu | 45527 | %100,0 |
| marka | 37660 | %82,7 |
| urun_baglantisi | 37658 | %82,7 |
| onceki_fiyat | 35386 | %77,7 |
| indirim_orani | 35386 | %77,7 |
| urun_adi | 32951 | %72,4 |
| urun_puani | 4870 | %10,7 |
| yorum_sayisi | 4869 | %10,7 |
| farkli_fiyat_sayisi | 0 | %0,0 |
| kaynak_donemi | 0 | %0,0 |
| son_guncelleme_tarihi | 0 | %0,0 |
| veri_toplama_tarihi | 0 | %0,0 |
| veri_turu | 0 | %0,0 |
| veri_kaynagi | 0 | %0,0 |
| urun_id | 0 | %0,0 |
| satici | 0 | %0,0 |
| para_birimi | 0 | %0,0 |
| guncel_fiyat | 0 | %0,0 |
| pazaryeri | 0 | %0,0 |
| alt_kategori | 0 | %0,0 |
| ana_kategori | 0 | %0,0 |
| fiyat_aykiri | 0 | %0,0 |

Eksiklik yapısaldır (kaynak o alanı yayımlamıyor). Eksik değerler tahminle doldurulmamıştır.
'Diğer' kategorisine düşen ürün oranı: %5,7. Fiyatı aykırı işaretlenen ürün: 3.720.

## 4. Dönüşüm kaydı

| sira | kaynak | adim | kayit_once | kayit_sonra | etkilenen_kayit | aciklama |
|---|---|---|---|---|---|---|
| 1 | UCI Online Retail II | tip_standardizasyonu | 1067371 | 1067371 | 0 | Tarih datetime, adet/fiyat sayısal, stok kodu büyük harf, müşteri kimliği tam sayı yapıldı. |
| 2 | UCI Online Retail II | tekrar_temizleme | 1067371 | 1033036 | 34335 | Tüm sütunları aynı olan tekrar satırlar çıkarıldı (ilk kayıt korundu). |
| 3 | UCI Online Retail II | iptal_ayirma | 1033036 | 1013932 | 19104 | Fatura numarası 'C' ile başlayan iptal/iade satırları ayrı tabloya alındı. |
| 4 | UCI Online Retail II | urun_disi_kodlar | 1013932 | 1009142 | 4790 | Kargo, banka masrafı, düzeltme gibi ürün olmayan stok kodları çıkarıldı. |
| 5 | UCI Online Retail II | hatali_fiyat_adet | 1009142 | 1003214 | 5928 | Adedi veya birim fiyatı sıfır/negatif olan satırlar hatalı kabul edilip çıkarıldı. |
| 6 | UCI Online Retail II | eksik_musteri | 1003214 | 1003214 | 226637 | Müşteri kimliği eksik satırlar silinmedi; 'musteri_var' bayrağı ile işaretlendi ve yalnızca müşteri bazlı analizlerin dışında tutuldu. |
| 7 | UCI Online Retail II | iqr_isaretleme | 1003214 | 1003214 | 82133 | Adet, birim fiyat ve tutar için 1,5×IQR dışındaki değerler bayraklandı; silinmedi. |
| 8 | Turkish E-Commerce Product Returns (Hugging Face) | urun_bazinda_birlestirme | 30411 | 7869 | 22542 | Yorum satırları ürün kimliğine (URL içindeki -p- numarası) göre tek ürün kaydına indirildi. |
| 9 | Turkish E-Commerce Product Returns (Hugging Face) | kategori_esleme | 7869 | 7869 | 7730 | Ürün adı ve markadan anahtar kelime kurallarıyla ana/alt kategori atandı; eşleşmeyenler 'Diğer' kaldı. |
| 10 | Olist Brazilian E-Commerce (Kaggle) | fiyatsiz_urunler | 32951 | 32951 | 0 | Hiç satış satırı (dolayısıyla fiyatı) olmayan ürünler katalog dışında bırakıldı. |
| 11 | Olist Brazilian E-Commerce (Kaggle) | kategori_esleme | 32951 | 32951 | 31211 | 74 Olist kategorisi eşleme tablosuyla Türkçe ana/alt kategoriye çevrildi. |
| 12 | UCI Online Retail II | urun_bazinda_birlestirme | 1003214 | 4707 | 998507 | Temiz satış satırları stok koduna göre tek ürün kaydına indirildi. |
| 13 | UCI Online Retail II | kategori_esleme | 4707 | 4707 | 3980 | Ürün açıklamasındaki anahtar kelimelerle ana/alt kategori atandı; eşleşmeyenler 'Diğer' kaldı. |
| 14 | Birleşik katalog | tekillestirme | 45527 | 45527 | 0 | Aynı ürün kimliğine sahip kayıtlar tekilleştirildi. |
| 15 | Birleşik katalog | hatali_fiyat | 45527 | 45527 | 0 | Fiyatı eksik, sıfır veya negatif olan ürünler çıkarıldı. |
| 16 | Birleşik katalog | iqr_isaretleme | 45527 | 45527 | 3720 | Fiyat aykırı değerleri pazaryeri içinde 1,5×IQR ile bayraklandı; silinmedi. |

## 5. Bilinen kalite sınırlılıkları

- Trendyol ve UCI kategorileri ürün adından kural tabanlı türetilmiştir; elle doğrulanmış bir etiket seti yoktur.
- Trendyol setindeki yorum sayısı ürünün toplam yorumu değil, veri setindeki (iade temalı) yorum örneklemidir.
- Olist'te indirim oranı, ardışık iki satış fiyatının farkından türetilmiştir; ilan edilmiş kampanya indirimi değildir.
- Üç kaynağın ülkesi, dönemi ve para birimi farklıdır; fiyatlar birleştirilmemiştir.
