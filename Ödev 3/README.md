# Ödev 3 · IMDb duygu analizi

[IMDb duygu analizi notebook'u](IMDb_Puan_Tahmini.ipynb)

Kaggle'daki İngilizce IMDb yorumları olumlu (1) veya olumsuz (0) olarak sınıflandırılır. Yorumlar, eğitim verisinden oluşturulan 10.000 kelimelik sözlükle sayısallaştırılır ve iki gizli katmanlı Keras modeli kullanılır.

| Deney | Epoch | Batch size |
| --- | ---: | ---: |
| Referans | 4 | 512 |
| Epoch artırıldı | 8 | 512 |
| Batch size azaltıldı | 4 | 128 |

Referans model doğrulama F1'ine göre seçildi ve testte **0,8905 F1** elde etti. Epoch sayısının artırılması ve batch size'ın küçültülmesi bu çalıştırmada test F1'ini düşürdü. Çalıştırma adımları ve bütün metrikler notebook'ta yer alıyor.

![IMDb deneylerinin karışıklık matrisleri](karisiklik_matrisleri.png)
