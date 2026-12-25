# Banka Müşteri Churn Analizi

Pamukkale Üniversitesi Yönetim Bilişim Sistemleri lisans tezi kapsamında hazırlanmıştır.

Türkiye değerlerine kalibre edilmiş 42.000 müşterilik sentetik bir banka veri seti üretilir ve müşterilerin 6 ay içinde bankadan ayrılma riski beş modelle tahmin edilir. Gerçek banka verisi KVKK ve banka sırrı nedeniyle paylaşılamadığı için sentetik veri kullanılmıştır.

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| `01_sentetik_veri_uretimi.ipynb` | Simülatör, Gaussian Copula / TVAE / CTGAN karşılaştırması, veri üretimi |
| `02_churn_analizi.py` | Model karşılaştırması, SHAP, risk dilimleri, adalet denetimi |
| `03_mantik_denetimi.py` | İş kurallarının denetimi |
| `04_bagimsiz_dogrulama.py` | Aynı kuralların ayrı kodla satır satır doğrulanması |

## Sonuçlar

| Model | Test AUC | PR-AUC |
| --- | --- | --- |
| **Lojistik regresyon** | **0,794** | **0,369** |
| LightGBM | 0,789 | 0,365 |
| XGBoost | 0,789 | 0,365 |
| HistGradientBoosting | 0,787 | 0,362 |
| Random Forest | 0,784 | 0,364 |

- En riskli %10'luk dilimde churn oranı ortalamanın yaklaşık 3,8 katıdır (LightGBM).
- Öne çıkan değişkenler: kredi skoru, hesap bakiyesi ve başarısız işlem oranı.

## Çalıştırma

    pip install -r requirements.txt

1. `01_sentetik_veri_uretimi.ipynb` dosyasını Colab'da çalıştırın.
2. Oluşan veri dosyasıyla analizi ve denetimleri çalıştırın:

        python 02_churn_analizi.py banka_churn_sentetik_v6_dogal.csv
        python 03_mantik_denetimi.py banka_churn_sentetik_v6_dogal.csv
        python 04_bagimsiz_dogrulama.py banka_churn_sentetik_v6_dogal.csv

CTGAN eğitimi donanıma göre küçük farklar üretir. Veri yeniden üretilirse sonuçlar tablodan biraz sapabilir (örneğin bir tekrarda lojistik regresyon AUC'si 0,784 çıkmıştır). Tablodaki değerler tezde kullanılan veri dosyasına aittir. Bu veri dosyası henüz depoda yoktur.

## Sınırlılıklar

Churn etiketi, tasarlanan bir risk kuralı ve rastgele bir şokla üretilmiştir. Sonuçlar yöntemin çalıştığını gösterir; gerçek banka müşterilerinin ayrılma nedenlerini kanıtlamaz.
