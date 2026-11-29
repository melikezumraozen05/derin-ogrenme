# Ödev 2 – Diyabet Tahmini için Derin Öğrenme (DNN)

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

## Durum
Kod hazırlanmıştır. TensorFlow çalıştırma ortamı bulunmadığından gerçek deney çıktıları henüz üretilmemiştir; sayısal sonuçlar uydurulmamıştır. Çalıştırma sonrası CSV ve grafik eklenmelidir. Bu çalışma eğitim amaçlıdır, klinik tanı aracı değildir.
