# Model Performans Raporu

Son eğitim: 2026-12-25T10:54:15+00:00 (UTC). Tüm modeller gerçek veriyle (UCI Online Retail II) eğitilmiştir; sentetik veriyle eğitilen model yoktur.

## 1. RFM ve K-Means

- Eğitim verisi: 5.852 müşteri. Özellikler: log(1+recency), log(1+frequency), log(1+monetary), standartlaştırılmış.
- Parametreler: K-Means, n_init=10, random_state=42; k, 3-6 aralığında en yüksek siluete göre seçildi.
- Sonuç: k = 4, siluet 0,366; iki PCA bileşeni varyansın %95,1 kadarını açıklar.
- Segment dağılımı: Kayıp / Uyuyan 1.894, Sadık Müşteriler 1.401, Şampiyonlar 1.280, Riskli (Kazanılmalı) 830, Yeni / Potansiyel 447.

| k | inertia | silhouette |
|---|---|---|
| 2 | 8572,745 | 0,444 |
| 3 | 6358,499 | 0,351 |
| 4 | 4948,335 | 0,366 |
| 5 | 4128,217 | 0,339 |
| 6 | 3578,145 | 0,337 |
| 7 | 3204,687 | 0,303 |
| 8 | 2915,615 | 0,295 |

Sınırlılık: siluet değerleri orta düzeydedir; kümeler keskin ayrışmaz.

## 2. Churn tahmini

- Eğitim: kesim 2010-12-09, 4.236 müşteri (terk oranı %52,8).
- Test: kesim 2011-06-09, 4.326 müşteri (terk oranı %42,6). Hedef penceresi 183 gün.
- Özellikler: Son alışverişten beri geçen gün, Fatura sayısı, Toplam harcama, Ortalama sepet tutarı, Müşteri yaşı (gün), Ürün çeşidi, Son 90 gün harcama, Son 90 gün fatura, Ortalama alışveriş aralığı (gün), İptal fatura sayısı.
- Parametreler: Lojistik Regresyon: StandardScaler + L2, class_weight=balanced, max_iter=2000; Random Forest: 300 ağaç, max_depth=8, min_samples_leaf=5, class_weight=balanced; Gradient Boosting (HistGB): 200 iterasyon, öğrenme oranı 0,05, max_depth=4.
- Yöntem: zaman dışı doğrulama; test etiket penceresi eğitimde kullanılmaz. ROC-AUC güven aralığı 500 bootstrap örneğiyle.
- En iyi model: Random Forest.

| Model | ROC-AUC | GA alt | GA üst | PR-AUC | Doğruluk | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|---|---|---|---|---|
| Lojistik Regresyon (temel model) | 0,772 | 0,759 | 0,785 | 0,693 | 0,691 | 0,608 | 0,771 | 0,680 |
| Random Forest | 0,774 | 0,761 | 0,787 | 0,690 | 0,690 | 0,596 | 0,851 | 0,701 |
| Gradient Boosting (HistGB) | 0,768 | 0,756 | 0,782 | 0,687 | 0,675 | 0,582 | 0,841 | 0,688 |
| Yalnız recency (kural tabanlı referans) | 0,730 | - | - | 0,643 | - | - | - | - |

Sınırlılık: terk, 183 gün alışveriş yapmama olarak tanımlanmıştır; tek perakendeci, 2009-2011.

## 3. Gelecek dönem harcama tahmini

- Spearman ρ = 0,573 (basit yöntem 0,572); R² (log) = 0,266.
- MAE = 823 GBP (basit yöntem 803 GBP); test dönemi medyan harcama 183,59 GBP.
- Yorum: sıralama öngörülebilir, tutar tahmini basit yöntemi geçmez.

## 4. Anomali tespiti (etiketsiz)

- Veri: 5.852 müşteri; özellikler: Fatura sayısı, Toplam harcama, Ortalama sepet, Ürün çeşidi, Satır başına ortalama adet, En yüksek fatura tutarı, İptal fatura oranı.
- Parametreler: Isolation Forest: 200 ağaç, contamination=0.05; Autoencoder: MLP 7-8-3-8-7, tanh, erken durdurma; eşik = hata dağılımının üst yüzdeliği.
- Isolation Forest 293, Autoencoder 293, ortak 94 müşteri; Jaccard 0,19.
- Etiket olmadığı için doğruluk metriği hesaplanamaz. İşaretler dolandırıcılık anlamına gelmez.

## 5. Öneri sistemi

- FP-Growth: 32.579 sepet, 695 sık ürün, 1.381 sık küme, 937 kural.
- Kural kararlılığı: eğitim güveni %57,5, test güveni %56,1, ρ = 0,81 (200 kural).
- İşbirlikçi filtreleme (ayrım 2011-09-09, 2.195 müşteri): isabet@10 %36,1 (popülerlik %29,2); kesinlik@10 %6,10 (popülerlik %4,14).
- Sınırlılık: çevrim dışı değerlendirme; satış artışı ölçülmemiştir. NCF kurulmamıştır.

## 6. Fiyat esnekliği

- 2.926 ürün; medyan esneklik -2,37; negatif ve anlamlı oran %85,5.
- Geri test (ayrım 2011-06-06): model log-MAE 0,855, referans 0,992; iyileşme %13,8.
- Sınırlılık: gözlemsel tahmin; miktar iskontosu nedeniyle esneklik olduğundan büyük görünebilir. Maliyet ve rakip fiyatı yoktur.

## 7. BuyBox

Gerçek BuyBox kazanım verisi yoktur. Sitedeki 'BuyBox tahmini' yalnızca sentetik demo katalogdaki fiyat kıyasıdır ve model performansı olarak raporlanmaz.
