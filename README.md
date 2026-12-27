# Müşteri Ayrılma Tahmini — Makine Öğrenmesi Final Ödevi

Türkiye Yapay Zeka Akademisi final ödevi. Bu çalışma 240 satırlık **sentetik** müşteri verisinde `churn` (0 = kalır, 1 = ayrılır) değişkenini tahmin eden bir ikili sınıflandırma projesidir. Gerçek müşteri verisi kullanılmamıştır.

## Dosyalar

- `final_odevi.py`: Uçtan uca makine öğrenmesi akışı.
- `musteri_ayrilma_odev_verisi.csv`: 240 satırlık sentetik veri.
- `requirements.txt`: Gerekli Python paketleri.

## Çalıştırma

Dosyaları aynı klasöre koyun ve terminalde çalıştırın:

```powershell
py -m pip install -r requirements.txt
py final_odevi.py
```

`py` bulunmazsa aynı Python ortamını kullanarak `python` komutunu deneyin.

## Yöntem

Veri incelenir; eksik değerler, veri tipleri, temel istatistikler ve eğitim kümesindeki IQR aykırılıkları raporlanır. `musteri_id` tahminde kullanılmaz. `abonelik_yili` ve `destek_talebi_var_mi` özellikleri üretilir. %60 eğitim, %20 validation, %20 test ayrımı `stratify` ile yapılır.

Sayısal eksikler medyanla, kategorik eksikler en sık değerle doldurulur; sayısallar ölçeklenir ve kategorikler One-Hot Encoding ile dönüştürülür. `SelectKBest` sekiz dönüştürülmüş özellik seçer. Ön işleme ve seçim `Pipeline` içindedir; beş katlı çapraz doğrulama sırasında yalnızca ilgili eğitim katından öğrenilir.

Logistic Regression, KNN ve Random Forest eğitim verisinde çapraz doğrulama, ayrı validation verisinde F1 ile karşılaştırılır. Validation F1'a göre seçilen model için küçük bir Grid Search yapılır. Ayar validation F1'ı iyileştirmezse başlangıç modeli kullanılır. En son test kümesinde tek değerlendirme yapılır. Validation verisindeki permütasyon önemleri açıklanabilirlik için raporlanır.

## Bu çalıştırmanın sonuçları

| Model | 5 katlı CV ortalama F1 | Validation F1 |
| --- | ---: | ---: |
| Logistic Regression | 0,514 | 0,343 |
| KNN | 0,532 | 0,381 |
| Random Forest | 0,562 | 0,324 |

Validation sonucunda KNN seçildi. Grid Search en iyi ayarı `n_neighbors=9`, `weights=distance` buldu (CV F1: 0,572); fakat ayarlı modelin validation F1'ı 0,350 olduğundan başlangıç KNN modeli korundu.

| Test accuracy | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: |
| 0,438 | 0,364 | 0,381 | 0,372 |

Test confusion matrix: `[[13, 14], [13, 8]]` (satırlar gerçek, sütunlar tahmin; sıra 0, 1). Ayrılan 21 müşteriden 8'i doğru tespit edildi. Validation permütasyon ölçümünde `destek_talebi_sayisi` ve `uyelik_tipi` daha belirgin görünse de küçük veri ve örnekleme belirsizliği nedeniyle bunu kesin etki olarak yorumlamıyoruz. Bu sentetik veri üzerindeki başarı gerçek müşterilere genellenemez.
