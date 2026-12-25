# Sunum Özeti - TicaretPulse

## Tek cümle

Gerçek açık e-ticaret verileriyle (45.527 ürün, 1.003.214 işlem satırı) öneri formundaki üç araştırma sorusu yanıtlandı; sonuçlar 14 sayfalı etkileşimli bir panelde sunuluyor.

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

- **AS1 (Kısmen evet):** Kısmen evet. Terk riski, yalnızca geçmiş satın alma davranışından kabul edilebilir düzeyde tahmin edilebilmektedir (en iyi model Random Forest: ROC-AUC 0,774, %95 GA 0,761 - 0,787). Bu, tek başına recency kuralının (0,730) üzerindedir; ancak temel model olan lojistik regresyon (0,772) ile fark küçüktür. Gelecek dönem harcaması (RFM'nin parasal boyutu) sıralama olarak orta-güçlü düzeyde öngörülebilmektedir (Spearman ρ = 0,57), fakat tutar tahmininin hatası yüksektir (R² = 0,27; ortalama mutlak hata 823 GBP, basit geçmiş-ortalama yönteminin hatası 803 GBP). Model, tutar tahmininde basit yöntemi geçememiştir; bu yüzden 'doğru tahmin' ifadesi harcama tutarı için desteklenmemektedir.
- **AS2 (Kısmen):** Kısmen. Geçmiş satış verisinden ürün bazında fiyat-talep ilişkisini öğrenen bir model kurulabilmiştir: 2.926 ürünün %85,5 kadarında esneklik negatif ve anlamlıdır (medyan -2,37). Model, sonraki dönemde haftalık satış adedini fiyatı kullanmayan referansa göre %13,8 daha düşük hatayla tahmin etmiştir (p < 0,001). Ancak sorunun iki bileşeni gerçek veriyle yanıtlanamamıştır: (1) rakip fiyat hareketleri hiçbir gerçek veri setinde yoktur, (2) maliyet verisi olmadığı için kâr değil yalnızca gelir incelenebilmiştir. Rakip fiyatına dayalı kural motoru yalnızca sentetik demo katalogda çalıştırılmıştır ve kanıt değeri taşımaz.
- **AS3 (Kısmen evet):** Kısmen evet. Öneri otomasyonu kurulabilmiştir: FP-Growth 937 birliktelik kuralı üretmiş, bu kuralların güveni sonraki dönemde de korunmuştur (eğitim %57,5, test %56,1; ρ = 0,81). Ürün tabanlı işbirlikçi filtreleme, müşterinin sonraki dönemde ilk kez aldığı ürünleri ilk 10 öneride müşterilerin %36,1 kadarı için yakalamıştır; en popüler ürünleri öneren referans %29,2 düzeyindedir (p < 0,001). Bununla birlikte önerilerin çapraz satışı gerçekten ARTIRDIĞI gösterilememiştir: bu, öneri gösterilen ve gösterilmeyen müşterilerin karşılaştırıldığı canlı bir deney gerektirir; elimizdeki veri geçmişe dönüktür.

## Öne çıkan sayılar

- Churn: Random Forest, ROC-AUC 0,774 (%95 GA 0,761 - 0,787), zaman dışı test.
- Öneri: isabet@10 %36,1, popülerlik referansı %29,2.
- Fiyat esnekliği: 2.926 ürün, geri testte %13,8 hata azalması.
- K-Means: k = 4, siluet 0,366.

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
