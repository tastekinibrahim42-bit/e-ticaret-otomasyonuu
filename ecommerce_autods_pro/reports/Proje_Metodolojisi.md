# Proje Metodolojisi

## 1. Amaç ve kapsam

TicaretPulse; e-ticaret verisinde müşteri davranışı, fiyatlandırma ve ürün önerisi sorularını veri madenciliği yöntemleriyle inceleyen, sonuçları etkileşimli bir web panelinde sunan bir dönem projesidir. Araştırma soruları Ek A - Konu Öneri Formu'ndan alınmıştır.

## 2. Veri

| Kaynak | Lisans | Kullanım |
|---|---|---|
| UCI Online Retail II | CC BY 4.0 | Müşteri, sipariş ve fiyat geçmişi; tüm modeller |
| Olist Brazilian E-Commerce | CC BY-NC-SA 4.0 | Ürün kataloğu, puan, fiyat geçmişi |
| Turkish E-Commerce Product Returns | CC BY 4.0 | Trendyol ürün, marka, fiyat, puan |

Toplam 45.527 benzersiz gerçek ürün ve 1.003.214 temiz işlem satırı. Formdaki B planı (açık veri setleri) uygulanmıştır: pazaryerlerinden otomatik tarama, kullanım koşulları ve erişim engelleri nedeniyle yapılmamıştır.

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
