# Araştırma Soruları ve Bulgular

Kaynak: Ek A - Konu Öneri Formu (Veri Madenciliği ve Veri Görselleştirme Dönem Projesi). Sorular değiştirilmeden alınmıştır. Üretim zamanı: 2026-12-25T10:54:30+00:00 (UTC).

| Kod | Sonuç | Soru |
|---|---|---|
| AS1 | Kısmen evet | E-ticaret platformundaki müşteri satın alma geçmişi ve etkileşim verileri kullanılarak müşteri terk riski (Churn) ve RFM değerleri doğru tahmin edilebilir mi? |
| AS2 | Kısmen | Geçmiş satış verileri ve rakip fiyat hareketleri analiz edilerek satış miktarını ve kârı optimize eden otomatik dinamik fiyatlandırma modeli oluşturulabilir mi? |
| AS3 | Kısmen evet | Birliktelik kuralı madenciliği (Apriori/FP-Growth) ve işbirlikçi filtreleme ile çapraz satışları (Cross-selling) artıran öneri otomasyonu kurulabilir mi? |

## AS1 - Kısmen evet

1. **Orijinal araştırma sorusu:** E-ticaret platformundaki müşteri satın alma geçmişi ve etkileşim verileri kullanılarak müşteri terk riski (Churn) ve RFM değerleri doğru tahmin edilebilir mi?
2. **Kullanılan veri seti:** UCI Online Retail II (gerçek, 2009-12 / 2011-12, İngiltere merkezli çevrim içi perakendeci)
3. **Araştırma yöntemi:** RFM skorlama ve K-Means kümeleme; terk tahmini için zaman dışı doğrulama: öznitelikler kesim tarihinden önceki işlemlerden, hedef sonraki 183 günden üretildi. Eğitim ve test farklı kesim tarihleri kullanır. Lojistik regresyon (temel model), Random Forest ve Gradient Boosting karşılaştırıldı; ROC-AUC için bootstrap %95 güven aralığı hesaplandı. Gelecek dönem harcaması için Gradient Boosting regresyonu kuruldu.
4. **Örneklem büyüklüğü:** Eğitim: 4.236 müşteri (kesim 2010-12-09); test: 4.326 müşteri (kesim 2011-06-09). RFM tablosu: 5.852 müşteri.
5. **İlgili grafik:** web sitesi, 'Araştırma Soruları ve Bulgular' sayfası, AS1 sekmesi; defterde ilgili bölüm.
6. **İstatistiksel sonuç:**
   - Random Forest: ROC-AUC 0,774 (%95 GA 0,761 - 0,787), PR-AUC 0,690, F1 0,701, kesinlik 0,596, duyarlılık 0,851.
   - Lojistik regresyon (temel model): ROC-AUC 0,772; yalnız recency: 0,730.
   - Test dönemi terk oranı %42,6; eğitim dönemi %52,8.
   - Gelecek harcama: Spearman ρ = 0,573, R² (log) = 0,266, MAE = 823 GBP (basit yöntem 803 GBP, ρ = 0,572).
   - K-Means: k = 4, siluet skoru 0,366.
7. **Bulguların açıklaması:** Terk olasılığını en çok belirleyen öznitelikler toplam harcama, fatura sayısı ve son 90 gün harcamasıdır. Karmaşık modeller temel modele göre sınırlı kazanç sağlamıştır; bilgi büyük ölçüde RFM değişkenlerinde toplanmıştır.
8. **Araştırma sorusunun cevabı:** Kısmen evet. Terk riski, yalnızca geçmiş satın alma davranışından kabul edilebilir düzeyde tahmin edilebilmektedir (en iyi model Random Forest: ROC-AUC 0,774, %95 GA 0,761 - 0,787). Bu, tek başına recency kuralının (0,730) üzerindedir; ancak temel model olan lojistik regresyon (0,772) ile fark küçüktür. Gelecek dönem harcaması (RFM'nin parasal boyutu) sıralama olarak orta-güçlü düzeyde öngörülebilmektedir (Spearman ρ = 0,57), fakat tutar tahmininin hatası yüksektir (R² = 0,27; ortalama mutlak hata 823 GBP, basit geçmiş-ortalama yönteminin hatası 803 GBP). Model, tutar tahmininde basit yöntemi geçememiştir; bu yüzden 'doğru tahmin' ifadesi harcama tutarı için desteklenmemektedir.
9. **Sınırlılıklar:** Veri tek bir İngiliz perakendeciye aittir ve 2009-2011 dönemini kapsar; Türkiye pazarına genellenemez. Sözleşmesiz ortamda 'terk' gözlenmez, 183 gün alışveriş yapmama olarak tanımlanmıştır. Müşteri kimliği olmayan satırlar (%22,8) analiz dışıdır. Etkileşim verisi (tıklama, sepet) yoktur; yalnızca satın alma vardır.
10. **Sonuç ve öneriler:** Terk skoru kampanya önceliklendirmesinde kullanılabilir; tutar tahmini yerine harcama sıralaması (dilimler) kullanılmalıdır. Güncel ve yerel işlem verisiyle model yeniden doğrulanmalıdır.


## AS2 - Kısmen

1. **Orijinal araştırma sorusu:** Geçmiş satış verileri ve rakip fiyat hareketleri analiz edilerek satış miktarını ve kârı optimize eden otomatik dinamik fiyatlandırma modeli oluşturulabilir mi?
2. **Kullanılan veri seti:** UCI Online Retail II (gerçek, 2009-12 / 2011-12, İngiltere merkezli çevrim içi perakendeci); rakip fiyat kuralları için sentetik demo katalog (kanıt olarak kullanılmadı)
3. **Araştırma yöntemi:** Ürün bazında haftalık toplam adet ve ortalama birim fiyat üzerinden log-log doğrusal regresyon (esneklik = eğim). En az 20 haftası ve yeterli fiyat değişkenliği olan ürünler alındı. Zamansal geri test: esneklikler ilk dönemde tahmin edildi, sonraki dönemde adet tahmini hatası fiyatsız referansla Wilcoxon işaretli sıra testiyle karşılaştırıldı. Gelir etkisi sabit esneklik varsayımıyla hesaplandı.
4. **Örneklem büyüklüğü:** 2.926 ürün, 172.205 ürün-hafta gözlemi; geri test: 2.214 ürün, 40.940 ürün-hafta.
5. **İlgili grafik:** web sitesi, 'Araştırma Soruları ve Bulgular' sayfası, AS2 sekmesi; defterde ilgili bölüm.
6. **İstatistiksel sonuç:**
   - Medyan esneklik -2,37 (çeyrekler -3,50 ; -1,54).
   - Negatif ve anlamlı (p < 0,05) esneklik oranı %85,5; esnek talep (e < -1) oranı %82,5.
   - Geri test (ayrım 2011-06-06): model hatası 0,855, referans 0,992 (log adet MAE); iyileşme %13,8; ürünlerin %72,6 kadarında model daha iyi; Wilcoxon p < 0,001.
   - %10 fiyat indirimi senaryosu: medyan gelir etkisi %18,0, geliri artan ürün oranı %96,5 (sabit esneklik varsayımı).
7. **Bulguların açıklaması:** Ürünlerin büyük çoğunluğunda fiyat düştükçe satılan adet artmaktadır ve ilişki sonraki dönemde de geçerlidir. Esneklik değerleri mutlak olarak yüksektir; bunun önemli bir nedeni toptan satışta büyük alımlara düşük birim fiyat uygulanmasıdır (miktar iskontosu), yani adet de fiyatı etkiler.
8. **Araştırma sorusunun cevabı:** Kısmen. Geçmiş satış verisinden ürün bazında fiyat-talep ilişkisini öğrenen bir model kurulabilmiştir: 2.926 ürünün %85,5 kadarında esneklik negatif ve anlamlıdır (medyan -2,37). Model, sonraki dönemde haftalık satış adedini fiyatı kullanmayan referansa göre %13,8 daha düşük hatayla tahmin etmiştir (p < 0,001). Ancak sorunun iki bileşeni gerçek veriyle yanıtlanamamıştır: (1) rakip fiyat hareketleri hiçbir gerçek veri setinde yoktur, (2) maliyet verisi olmadığı için kâr değil yalnızca gelir incelenebilmiştir. Rakip fiyatına dayalı kural motoru yalnızca sentetik demo katalogda çalıştırılmıştır ve kanıt değeri taşımaz.
9. **Sınırlılıklar:** Rakip fiyatı ve maliyet verisi yoktur; kâr optimizasyonu ve rakibe göre fiyatlama doğrulanamamıştır. Esneklik tahminleri gözlemseldir: miktar iskontosu, mevsimsellik ve kampanyalar kontrol edilmediği için nedensel etki olarak yorumlanamaz ve olduğundan büyük görünebilir. Sabit esneklik varsayımı büyük fiyat değişimlerinde geçerli olmayabilir.
10. **Sonuç ve öneriler:** Model, fiyat değişikliği adaylarını sıralamak için kullanılabilir; kesin fiyat kararı kontrollü fiyat denemeleriyle (A/B) doğrulanmalıdır. Kâr optimizasyonu için ürün maliyetleri, rakip fiyat modülü için izinli bir fiyat kaynağı (resmi satıcı API'si) gereklidir.


## AS3 - Kısmen evet

1. **Orijinal araştırma sorusu:** Birliktelik kuralı madenciliği (Apriori/FP-Growth) ve işbirlikçi filtreleme ile çapraz satışları (Cross-selling) artıran öneri otomasyonu kurulabilir mi?
2. **Kullanılan veri seti:** UCI Online Retail II (gerçek, 2009-12 / 2011-12, İngiltere merkezli çevrim içi perakendeci)
3. **Araştırma yöntemi:** Fatura bazlı sepetlerde FP-Growth ile sık ürün kümeleri ve kurallar (destek, güven, lift). Ürün tabanlı işbirlikçi filtreleme: müşteri-ürün ikili matrisi üzerinde kosinüs benzerliği. Zamansal değerlendirme: kurallar ve benzerlikler ayrım tarihinden önce öğrenildi; sonraki dönemde müşterinin ilk kez aldığı ürünler hedef alındı. İki yöntemin isabetleri eşleştirilmiş McNemar (binom) testiyle karşılaştırıldı.
4. **Örneklem büyüklüğü:** 32.579 eğitim sepeti, 695 sık ürün; öneri değerlendirmesi: 2.195 müşteri, 3.971 ürün.
5. **İlgili grafik:** web sitesi, 'Araştırma Soruları ve Bulgular' sayfası, AS3 sekmesi; defterde ilgili bölüm.
6. **İstatistiksel sonuç:**
   - FP-Growth: en az destek %1,0, en az güven %30,0; 1.381 sık küme, 937 kural (lift ≥ 1).
   - Kural kararlılığı (200 kural): eğitim güveni %57,5, test güveni %56,1, Spearman ρ = 0,81.
   - İsabet@10: işbirlikçi filtreleme %36,1, popülerlik %29,2; Kesinlik@10: %6,10 ve %4,14.
   - McNemar: yalnız CF isabetli 355, yalnız popülerlik isabetli 204 müşteri; p < 0,001.
7. **Bulguların açıklaması:** En güçlü kurallar aynı ürün ailesinin varyantları (aynı serinin farklı renk/desenleri) arasındadır. Kişiselleştirilmiş öneri popülerlik referansını geçmektedir; ancak mutlak kesinlik düşüktür, çünkü katalog geniştir ve hedef yalnızca yeni ürünlerdir.
8. **Araştırma sorusunun cevabı:** Kısmen evet. Öneri otomasyonu kurulabilmiştir: FP-Growth 937 birliktelik kuralı üretmiş, bu kuralların güveni sonraki dönemde de korunmuştur (eğitim %57,5, test %56,1; ρ = 0,81). Ürün tabanlı işbirlikçi filtreleme, müşterinin sonraki dönemde ilk kez aldığı ürünleri ilk 10 öneride müşterilerin %36,1 kadarı için yakalamıştır; en popüler ürünleri öneren referans %29,2 düzeyindedir (p < 0,001). Bununla birlikte önerilerin çapraz satışı gerçekten ARTIRDIĞI gösterilememiştir: bu, öneri gösterilen ve gösterilmeyen müşterilerin karşılaştırıldığı canlı bir deney gerektirir; elimizdeki veri geçmişe dönüktür.
9. **Sınırlılıklar:** Değerlendirme çevrim dışıdır; satış artışı (nedensel etki) ölçülmemiştir. Formda planlanan derin öğrenme tabanlı öneri (NCF) kurulmamıştır. Puan/yorum gibi açık geri bildirim yoktur; yalnızca satın alma (örtük geri bildirim) kullanılmıştır. Veri toptan ağırlıklı tek bir perakendeciye aittir.
10. **Sonuç ve öneriler:** Kurallar 'birlikte alınanlar' bileşeninde, işbirlikçi filtreleme kişisel önerilerde kullanılabilir. Çapraz satış etkisi için kontrol gruplu canlı deney kurulmalıdır.


## Ek keşif soruları (form dışı)

**Ürün kategorileri arasında fiyat farklılıkları var mıdır?** - Yanıtlandı. Evet; her üç pazaryerinde kategoriler arası fiyat farkı anlamlıdır, etki büyüklüğü küçüktür.
- Olist (Brezilya): H = 1.600,7, p < 0,001, ε² = 0,049; en pahalı kategori Mobilya, en ucuz Elektronik (medyan oranı 4,4 kat).
- Trendyol: H = 312,5, p < 0,001, ε² = 0,040; en pahalı kategori Spor ve Outdoor, en ucuz Anne ve Bebek (medyan oranı 3,5 kat).
- UK Online Retail: H = 226,0, p < 0,001, ε² = 0,048; en pahalı kategori Yapı Market ve Bahçe, en ucuz Kırtasiye ve Ofis (medyan oranı 2,7 kat).

**İndirim oranı ile ürün puanı arasında ilişki var mıdır?** - Yanıtlandı (tek kaynak). İlişki yok denecek kadar zayıftır; yalnızca Olist verisinde sınanabilmiştir.
- Olist (Brezilya): ρ = -0,039 (%95 GA -0,065 ; -0,014), p = 0,003, n = 5.900 - yok denecek kadar zayıf ilişki.

**Ürün fiyatı ile yorum sayısı arasında ilişki var mıdır?** - Yanıtlandı. İlişki yok denecek kadar zayıftır ve yönü pazaryerine göre değişmektedir.
- Olist (Brezilya): ρ = -0,030 (%95 GA -0,040 ; -0,019), p < 0,001, n = 32.789 - yok denecek kadar zayıf ilişki.
- Trendyol: ρ = 0,068 (%95 GA 0,046 ; 0,090), p < 0,001, n = 7.869 - yok denecek kadar zayıf ilişki.

**Aynı ürünün fiyatı pazaryerleri arasında nasıl değişmektedir?** - Yanıtlanamadı. Üç kaynakta ortak ürün kimliği (barkod) yoktur ve ülke/para birimleri farklıdır; aynı ürün eşleştirilemedi.
- Trendyol, Hepsiburada ve N11'den otomatik veri toplanmadı; Hepsiburada ve N11 otomatik erişimi reddetti (HTTP 403).


Not: Hiçbir sonuç nedensellik iddiası taşımaz; korelasyonlar ilişki ölçüsüdür.
