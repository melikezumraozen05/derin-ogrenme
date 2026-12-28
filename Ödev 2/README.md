# Ödev 2 · Diyabet tahmini için derin öğrenme

[Python kodu](odev2.py) · [Deney sonuçları](sonuclar.csv)

![Altı deneyin F1 ve duyarlılık karşılaştırması, referans modelin karışıklık matrisi](deney_karsilastirmasi.png)

## Amaç
Dersin deep1.py örneğindeki beş değişikliğin sınıflandırma performansına etkisini incelemek. Her deney referans modelle ayrı ayrı karşılaştırılır.

## Çalıştırma
Python 3.11 veya 3.12 ortamında:
```bash
pip install tensorflow pandas numpy scikit-learn matplotlib
python odev2.py
```
Ders Drive'ındaki [diabetes_prediction_dataset.csv](https://drive.google.com/file/d/1CrL6QiqxSL3DnbCJ-4KphuWZZZZgpHX0/view) dosyasını odev2.py ile aynı dizine koyun. Alternatif olarak DIABETES_CSV ortam değişkeniyle konum belirtilebilir.
Kod sonuclar.csv ve confusion_matrix.png üretir.

## Model
128, 64, 32 nöronlu ReLU katmanları; ilk iki gizli katmandan sonra 0.2 dropout; Adam; 10 epoch; 64 batch size; 0.2 validation_split. Random seed 42, deneylerin tekrarlanabilirliği için eklenmiştir.

## Deneyler
1. Referans: drop_first=True, %80/%20 stratified ayrım, StandardScaler, sigmoid, binary crossentropy.
2. drop_first=False: kategorilerin tamamı tutulur, giriş boyutu artar.
3. 5-fold: StratifiedKFold ile beş ayrı model eğitilir; her örnek bir kez test edilir. Sonuçlar birleştirilmiş test dışı tahminlerden hesaplanır. Test örnek sayısı diğer deneylerden farklı olduğundan ham matris sayıları doğrudan karşılaştırılmaz.
4. No scaler: ölçeklendirme kaldırılır; büyük sayısal değerler optimizasyonu etkileyebilir.
5. Softmax: iki çıkış nöronu, one-hot hedefler ve categorical crossentropy kullanılır. Tek nöronlu softmax daima 1 üretir. Loss değişikliği bu gösterim uyarlaması için gereklidir.
6. MSE: sigmoid korunur, kayıp fonksiyonu mean squared error olarak değiştirilir.

## Metrikler
- TN: diyabet olmayan ve doğru tahmin edilen.
- FP: diyabet olmadığı halde diyabet tahmini yapılan.
- FN: diyabet olduğu halde negatif tahmin edilen.
- TP: diyabetli ve doğru tahmin edilen.
- Precision = TP/(TP+FP).
- Recall = TP/(TP+FN).
- Specificity = TN/(TN+FP).
- F1 = 2*Precision*Recall/(Precision+Recall).
- ROC AUC: farklı eşiklerde pozitif ve negatif sınıfları ayırma gücü; olasılıklarla hesaplanır.

## Sonuçların yorumlanması
Recall yükselirse kaçırılan pozitiflerin oranı azalır. Specificity yükselirse yanlış pozitif oranı düşer. F1, precision ve recall dengesini gösterir. AUC yüksekliği sıralama başarısını gösterir. K-fold daha kapsamlı bir değerlendirme sağlar ancak otomatik olarak daha yüksek performans anlamına gelmez. Deneysel sonuçlar çalıştırılmadan hangi modelin en iyi olduğu söylenemez.

## Gerçek deney sonuçları (Google Colab, 29.11.2026)

| Deney | F1 | AUC | Precision | Specificity | Recall |
|---|---:|---:|---:|---:|---:|
| Referans | 0.8010 | 0.9771 | 0.9731 | 0.9983 | 0.6806 |
| Drop first False | 0.7919 | 0.9765 | 0.9669 | 0.9979 | 0.6706 |
| 5 Fold | 0.7968 | 0.9759 | 0.9829 | 0.9989 | 0.6699 |
| No scaler | 0.5291 | 0.9626 | 0.9935 | 0.9998 | 0.3606 |
| Softmax | 0.8032 | 0.9770 | 0.9724 | 0.9982 | 0.6841 |
| MSE | 0.8004 | 0.9751 | 0.9812 | 0.9988 | 0.6759 |

Referans model 543 pozitif örneği kaçırdı. Drop first=False ile bu sayı 560 oldu; tüm kategorilerin tutulması bu çalıştırmada avantaj sağlamadı. 5-fold tüm 100.000 örnek için test dışı tahmin üretir; diğer deneylerde test seti 20.000 örnektir. Bu nedenle ham sayılar değil oranlar kıyaslanmalıdır. Ölçeklendirme kaldırıldığında 1087 pozitif kaçırıldı ve recall %36,06'ya geriledi. Yüksek precision tek başına yeterli değildir. Softmax en yüksek F1 ve recall değerini verdi, fakat referansla farkı küçüktür. MSE referansa yakın F1 verdi, AUC biraz düştü. Tek çalıştırma ile küçük farkların istatistiksel anlamlı olduğu ileri sürülemez. Veri setinde pozitif oranı %8,5 olduğundan accuracy tek başına yanıltıcı olabilir.

Ham sonuçlar: [sonuclar.csv](sonuclar.csv). Kod confusion_matrix.png dosyasını da üretmektedir. Bu çalışma eğitim amaçlıdır, klinik tanı aracı değildir.
