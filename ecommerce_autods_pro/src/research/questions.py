"""Proje öneri formundaki araştırma sorularının veriye dayalı yanıtları.

Sorular Ek A - Konu Öneri Formu'ndan değiştirilmeden alınmıştır. Yanıt metinleri
hesaplanan metriklere göre üretilir; eşikler aşağıda açıkça tanımlıdır.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from src.analytics.eda import num, pct
from src.analytics.stats import format_p

FORM_SOURCE = "Ek A - Konu Öneri Formu (Veri Madenciliği ve Veri Görselleştirme Dönem Projesi)"

QUESTIONS = {
    "AS1": "E-ticaret platformundaki müşteri satın alma geçmişi ve etkileşim verileri kullanılarak müşteri terk "
           "riski (Churn) ve RFM değerleri doğru tahmin edilebilir mi?",
    "AS2": "Geçmiş satış verileri ve rakip fiyat hareketleri analiz edilerek satış miktarını ve kârı optimize eden "
           "otomatik dinamik fiyatlandırma modeli oluşturulabilir mi?",
    "AS3": "Birliktelik kuralı madenciliği (Apriori/FP-Growth) ve işbirlikçi filtreleme ile çapraz satışları "
           "(Cross-selling) artıran öneri otomasyonu kurulabilir mi?",
}
UCI = "UCI Online Retail II (gerçek, 2009-12 / 2011-12, İngiltere merkezli çevrim içi perakendeci)"


def _auc_level(auc: float) -> str:
    if auc >= 0.9:
        return "çok yüksek"
    if auc >= 0.8:
        return "iyi"
    if auc >= 0.7:
        return "kabul edilebilir"
    if auc >= 0.6:
        return "zayıf"
    return "yetersiz"


def answer_rq1(churn: dict, rfm_info: dict) -> dict:
    metrics = churn["metrics"]
    best = metrics[metrics["model"] == churn["best_model"]].iloc[0]
    base = metrics[metrics["model"].str.startswith("Lojistik")].iloc[0]
    recency = metrics[metrics["model"].str.startswith("Yalnız")].iloc[0]
    info, spend = churn["info"], churn["spend"]
    level = _auc_level(best["roc_auc"])
    churn_ok = best["roc_auc"] >= 0.7
    spend_ok = spend["spearman"] >= 0.5
    spend_beats_naive = spend["mae"] < spend["mae_naif"]
    verdict = "Kısmen evet" if churn_ok and spend_ok else ("Evet" if churn_ok else "Hayır")
    answer = (
        f"{verdict}. Terk riski, yalnızca geçmiş satın alma davranışından {level} düzeyde tahmin edilebilmektedir "
        f"(en iyi model {churn['best_model']}: ROC-AUC {num(best['roc_auc'], 3)}, %95 GA {num(best['auc_ci_alt'], 3)} - "
        f"{num(best['auc_ci_ust'], 3)}). Bu, tek başına recency kuralının ({num(recency['roc_auc'], 3)}) üzerindedir; "
        f"ancak temel model olan lojistik regresyon ({num(base['roc_auc'], 3)}) ile fark küçüktür. "
        f"Gelecek dönem harcaması (RFM'nin parasal boyutu) sıralama olarak orta-güçlü düzeyde öngörülebilmektedir "
        f"(Spearman ρ = {num(spend['spearman'], 2)}), fakat tutar tahmininin hatası yüksektir "
        f"(R² = {num(spend['r2_log'], 2)}; ortalama mutlak hata {num(spend['mae'], 0)} GBP, "
        f"basit geçmiş-ortalama yönteminin hatası {num(spend['mae_naif'], 0)} GBP). "
        + ("Model, basit yöntemi tutar tahmininde geçmektedir." if spend_beats_naive else
           "Model, tutar tahmininde basit yöntemi geçememiştir; bu yüzden 'doğru tahmin' ifadesi harcama tutarı için desteklenmemektedir.")
    )
    return {
        "kod": "AS1", "soru": QUESTIONS["AS1"], "veri_seti": UCI,
        "yontem": "RFM skorlama ve K-Means kümeleme; terk tahmini için zaman dışı doğrulama: öznitelikler kesim tarihinden "
                  "önceki işlemlerden, hedef sonraki 183 günden üretildi. Eğitim ve test farklı kesim tarihleri kullanır. "
                  "Lojistik regresyon (temel model), Random Forest ve Gradient Boosting karşılaştırıldı; ROC-AUC için "
                  "bootstrap %95 güven aralığı hesaplandı. Gelecek dönem harcaması için Gradient Boosting regresyonu kuruldu.",
        "orneklem": f"Eğitim: {num(info['egitim_n'])} müşteri (kesim {info['egitim_kesim']}); "
                    f"test: {num(info['test_n'])} müşteri (kesim {info['test_kesim']}). "
                    f"RFM tablosu: {num(rfm_info['musteri_sayisi'])} müşteri.",
        "grafik": "roc",
        "istatistik": [
            f"{churn['best_model']}: ROC-AUC {num(best['roc_auc'], 3)} (%95 GA {num(best['auc_ci_alt'], 3)} - {num(best['auc_ci_ust'], 3)}), "
            f"PR-AUC {num(best['pr_auc'], 3)}, F1 {num(best['f1'], 3)}, kesinlik {num(best['precision'], 3)}, duyarlılık {num(best['recall'], 3)}.",
            f"Lojistik regresyon (temel model): ROC-AUC {num(base['roc_auc'], 3)}; yalnız recency: {num(recency['roc_auc'], 3)}.",
            f"Test dönemi terk oranı {pct(info['test_churn_orani'])}; eğitim dönemi {pct(info['egitim_churn_orani'])}.",
            f"Gelecek harcama: Spearman ρ = {num(spend['spearman'], 3)}, R² (log) = {num(spend['r2_log'], 3)}, MAE = {num(spend['mae'], 0)} GBP "
            f"(basit yöntem {num(spend['mae_naif'], 0)} GBP, ρ = {num(spend['spearman_naif'], 3)}).",
            f"K-Means: k = {rfm_info['k']}, siluet skoru {num(rfm_info['silhouette'], 3)}.",
        ],
        "bulgular": "Terk olasılığını en çok belirleyen öznitelikler toplam harcama, fatura sayısı ve son 90 gün harcamasıdır. "
                    "Karmaşık modeller temel modele göre sınırlı kazanç sağlamıştır; bilgi büyük ölçüde RFM değişkenlerinde toplanmıştır.",
        "cevap": answer, "karar": verdict,
        "sinirliliklar": "Veri tek bir İngiliz perakendeciye aittir ve 2009-2011 dönemini kapsar; Türkiye pazarına genellenemez. "
                         "Sözleşmesiz ortamda 'terk' gözlenmez, 183 gün alışveriş yapmama olarak tanımlanmıştır. Müşteri kimliği "
                         "olmayan satırlar (%22,8) analiz dışıdır. Etkileşim verisi (tıklama, sepet) yoktur; yalnızca satın alma vardır.",
        "oneri": "Terk skoru kampanya önceliklendirmesinde kullanılabilir; tutar tahmini yerine harcama sıralaması (dilimler) "
                 "kullanılmalıdır. Güncel ve yerel işlem verisiyle model yeniden doğrulanmalıdır.",
    }


def answer_rq2(elasticity_summary: dict, backtest: dict, scenarios: list[dict]) -> dict:
    improved = backtest.get("n", 0) > 0 and backtest["iyilesme_orani"] > 0 and backtest["wilcoxon_p"] < 0.05
    cut10 = next((s for s in scenarios if abs(s["fiyat_degisimi"] + 0.10) < 1e-9), None)
    answer = (
        "Kısmen. Geçmiş satış verisinden ürün bazında fiyat-talep ilişkisini öğrenen bir model kurulabilmiştir: "
        f"{num(elasticity_summary['urun_sayisi'])} ürünün {pct(elasticity_summary['anlamli_negatif_orani'])} kadarında "
        f"esneklik negatif ve anlamlıdır (medyan {num(elasticity_summary['medyan_esneklik'], 2)}). "
        + (f"Model, sonraki dönemde haftalık satış adedini fiyatı kullanmayan referansa göre {pct(backtest['iyilesme_orani'])} "
           f"daha düşük hatayla tahmin etmiştir ({format_p(backtest['wilcoxon_p'])}). " if improved else
           "Model sonraki dönemde referansa göre anlamlı bir iyileşme göstermemiştir. ")
        + "Ancak sorunun iki bileşeni gerçek veriyle yanıtlanamamıştır: (1) rakip fiyat hareketleri hiçbir gerçek veri "
          "setinde yoktur, (2) maliyet verisi olmadığı için kâr değil yalnızca gelir incelenebilmiştir. Rakip fiyatına "
          "dayalı kural motoru yalnızca sentetik demo katalogda çalıştırılmıştır ve kanıt değeri taşımaz."
    )
    return {
        "kod": "AS2", "soru": QUESTIONS["AS2"], "veri_seti": UCI + "; rakip fiyat kuralları için sentetik demo katalog (kanıt olarak kullanılmadı)",
        "yontem": "Ürün bazında haftalık toplam adet ve ortalama birim fiyat üzerinden log-log doğrusal regresyon "
                  "(esneklik = eğim). En az 20 haftası ve yeterli fiyat değişkenliği olan ürünler alındı. Zamansal geri test: "
                  "esneklikler ilk dönemde tahmin edildi, sonraki dönemde adet tahmini hatası fiyatsız referansla "
                  "Wilcoxon işaretli sıra testiyle karşılaştırıldı. Gelir etkisi sabit esneklik varsayımıyla hesaplandı.",
        "orneklem": f"{num(elasticity_summary['urun_sayisi'])} ürün, {num(elasticity_summary['hafta_gozlem'])} ürün-hafta gözlemi; "
                    f"geri test: {num(backtest.get('urun_sayisi', 0))} ürün, {num(backtest.get('n', 0))} ürün-hafta.",
        "grafik": "esneklik",
        "istatistik": [
            f"Medyan esneklik {num(elasticity_summary['medyan_esneklik'], 2)} (çeyrekler {num(elasticity_summary['q1'], 2)} ; {num(elasticity_summary['q3'], 2)}).",
            f"Negatif ve anlamlı (p < 0,05) esneklik oranı {pct(elasticity_summary['anlamli_negatif_orani'])}; "
            f"esnek talep (e < -1) oranı {pct(elasticity_summary['esnek_orani'])}.",
            f"Geri test (ayrım {backtest.get('ayrim_tarihi', '-')}): model hatası {num(backtest.get('model_mae_log', float('nan')), 3)}, "
            f"referans {num(backtest.get('referans_mae_log', float('nan')), 3)} (log adet MAE); iyileşme {pct(backtest.get('iyilesme_orani', float('nan')))}; "
            f"ürünlerin {pct(backtest.get('model_daha_iyi_urun_orani', float('nan')))} kadarında model daha iyi; Wilcoxon {format_p(backtest.get('wilcoxon_p', float('nan')))}.",
        ] + ([f"%10 fiyat indirimi senaryosu: medyan gelir etkisi {pct(cut10['medyan_gelir_etkisi'])}, "
              f"geliri artan ürün oranı {pct(cut10['geliri_artan_urun_orani'])} (sabit esneklik varsayımı)."] if cut10 else []),
        "bulgular": "Ürünlerin büyük çoğunluğunda fiyat düştükçe satılan adet artmaktadır ve ilişki sonraki dönemde de geçerlidir. "
                    "Esneklik değerleri mutlak olarak yüksektir; bunun önemli bir nedeni toptan satışta büyük alımlara düşük birim "
                    "fiyat uygulanmasıdır (miktar iskontosu), yani adet de fiyatı etkiler.",
        "cevap": answer, "karar": "Kısmen",
        "sinirliliklar": "Rakip fiyatı ve maliyet verisi yoktur; kâr optimizasyonu ve rakibe göre fiyatlama doğrulanamamıştır. "
                         "Esneklik tahminleri gözlemseldir: miktar iskontosu, mevsimsellik ve kampanyalar kontrol edilmediği için "
                         "nedensel etki olarak yorumlanamaz ve olduğundan büyük görünebilir. Sabit esneklik varsayımı büyük fiyat "
                         "değişimlerinde geçerli olmayabilir.",
        "oneri": "Model, fiyat değişikliği adaylarını sıralamak için kullanılabilir; kesin fiyat kararı kontrollü fiyat "
                 "denemeleriyle (A/B) doğrulanmalıdır. Kâr optimizasyonu için ürün maliyetleri, rakip fiyat modülü için izinli "
                 "bir fiyat kaynağı (resmi satıcı API'si) gereklidir.",
    }


def answer_rq3(rule_info: dict, validation: dict, cf: dict) -> dict:
    cf_hits, pop_hits = np.array(cf["cf_hits"]), np.array(cf["pop_hits"])
    b, c = int((cf_hits & ~pop_hits).sum()), int((~cf_hits & pop_hits).sum())
    p_mcnemar = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c > 0 else float("nan")
    better = cf["cf_isabet_orani"] > cf["pop_isabet_orani"] and p_mcnemar < 0.05
    stable = validation.get("n", 0) > 0 and validation["korelasyon"] >= 0.5
    answer = (
        ("Kısmen evet. " if better and stable else "Kısmen. ")
        + f"Öneri otomasyonu kurulabilmiştir: FP-Growth {num(rule_info.get('kural_sayisi', 0))} birliktelik kuralı üretmiş, "
        + (f"bu kuralların güveni sonraki dönemde de korunmuştur (eğitim {pct(validation['egitim_guven_ort'])}, "
           f"test {pct(validation['test_guven_ort'])}; ρ = {num(validation['korelasyon'], 2)}). " if validation.get("n") else "")
        + f"Ürün tabanlı işbirlikçi filtreleme, müşterinin sonraki dönemde ilk kez aldığı ürünleri ilk {cf['k']} öneride "
          f"müşterilerin {pct(cf['cf_isabet_orani'])} kadarı için yakalamıştır; en popüler ürünleri öneren referans "
          f"{pct(cf['pop_isabet_orani'])} düzeyindedir ({format_p(p_mcnemar)}). "
          "Bununla birlikte önerilerin çapraz satışı gerçekten ARTIRDIĞI gösterilememiştir: bu, öneri gösterilen ve "
          "gösterilmeyen müşterilerin karşılaştırıldığı canlı bir deney gerektirir; elimizdeki veri geçmişe dönüktür."
    )
    return {
        "kod": "AS3", "soru": QUESTIONS["AS3"], "veri_seti": UCI,
        "yontem": "Fatura bazlı sepetlerde FP-Growth ile sık ürün kümeleri ve kurallar (destek, güven, lift). Ürün tabanlı "
                  "işbirlikçi filtreleme: müşteri-ürün ikili matrisi üzerinde kosinüs benzerliği. Zamansal değerlendirme: "
                  "kurallar ve benzerlikler ayrım tarihinden önce öğrenildi; sonraki dönemde müşterinin ilk kez aldığı "
                  "ürünler hedef alındı. İki yöntemin isabetleri eşleştirilmiş McNemar (binom) testiyle karşılaştırıldı.",
        "orneklem": f"{num(rule_info['sepet_sayisi'])} eğitim sepeti, {num(rule_info['urun_sayisi'])} sık ürün; "
                    f"öneri değerlendirmesi: {num(cf['degerlendirilen_musteri'])} müşteri, {num(cf['urun_sayisi'])} ürün.",
        "grafik": "oneri",
        "istatistik": [
            f"FP-Growth: en az destek {pct(rule_info['min_destek'])}, en az güven {pct(rule_info['min_guven'])}; "
            f"{num(rule_info['sik_kume_sayisi'])} sık küme, {num(rule_info.get('kural_sayisi', 0))} kural (lift ≥ 1).",
            (f"Kural kararlılığı ({validation['n']} kural): eğitim güveni {pct(validation['egitim_guven_ort'])}, "
             f"test güveni {pct(validation['test_guven_ort'])}, Spearman ρ = {num(validation['korelasyon'], 2)}."
             if validation.get("n") else "Kural kararlılığı hesaplanamadı (yeterli test sepeti yok)."),
            f"İsabet@{cf['k']}: işbirlikçi filtreleme {pct(cf['cf_isabet_orani'])}, popülerlik {pct(cf['pop_isabet_orani'])}; "
            f"Kesinlik@{cf['k']}: {pct(cf['cf_precision'], 2)} ve {pct(cf['pop_precision'], 2)}.",
            f"McNemar: yalnız CF isabetli {num(b)}, yalnız popülerlik isabetli {num(c)} müşteri; {format_p(p_mcnemar)}.",
        ],
        "bulgular": "En güçlü kurallar aynı ürün ailesinin varyantları (aynı serinin farklı renk/desenleri) arasındadır. "
                    "Kişiselleştirilmiş öneri popülerlik referansını geçmektedir; ancak mutlak kesinlik düşüktür, "
                    "çünkü katalog geniştir ve hedef yalnızca yeni ürünlerdir.",
        "cevap": answer, "karar": "Kısmen evet" if better and stable else "Kısmen",
        "sinirliliklar": "Değerlendirme çevrim dışıdır; satış artışı (nedensel etki) ölçülmemiştir. Formda planlanan derin "
                         "öğrenme tabanlı öneri (NCF) kurulmamıştır. Puan/yorum gibi açık geri bildirim yoktur; yalnızca "
                         "satın alma (örtük geri bildirim) kullanılmıştır. Veri toptan ağırlıklı tek bir perakendeciye aittir.",
        "oneri": "Kurallar 'birlikte alınanlar' bileşeninde, işbirlikçi filtreleme kişisel önerilerde kullanılabilir. "
                 "Çapraz satış etkisi için kontrol gruplu canlı deney kurulmalıdır.",
    }


def exploratory(eda_results: dict) -> list[dict]:
    """Form dışı ek keşif soruları (EDA bulgularından). Araştırma sorularının yerine geçmez."""
    def lines(key):
        return eda_results[key]["bulgular"]
    return [
        {"soru": "Ürün kategorileri arasında fiyat farklılıkları var mıdır?", "durum": "Yanıtlandı",
         "cevap": "Evet; her üç pazaryerinde kategoriler arası fiyat farkı anlamlıdır, etki büyüklüğü küçüktür.",
         "kanit": lines("kategori_fiyat")},
        {"soru": "İndirim oranı ile ürün puanı arasında ilişki var mıdır?", "durum": "Yanıtlandı (tek kaynak)",
         "cevap": "İlişki yok denecek kadar zayıftır; yalnızca Olist verisinde sınanabilmiştir.", "kanit": lines("indirim_puan")},
        {"soru": "Ürün fiyatı ile yorum sayısı arasında ilişki var mıdır?", "durum": "Yanıtlandı",
         "cevap": "İlişki yok denecek kadar zayıftır ve yönü pazaryerine göre değişmektedir.", "kanit": lines("fiyat_yorum")},
        {"soru": "Aynı ürünün fiyatı pazaryerleri arasında nasıl değişmektedir?", "durum": "Yanıtlanamadı",
         "cevap": "Üç kaynakta ortak ürün kimliği (barkod) yoktur ve ülke/para birimleri farklıdır; aynı ürün eşleştirilemedi.",
         "kanit": ["Trendyol, Hepsiburada ve N11'den otomatik veri toplanmadı; Hepsiburada ve N11 otomatik erişimi reddetti (HTTP 403)."]},
    ]
