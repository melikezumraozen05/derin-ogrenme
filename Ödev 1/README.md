# Ödev 1 · Keras ile regresyon ve meta-parametre analizi

Keras ağı, giriş değerinden y = 1 + sin(πp/4) fonksiyonunu öğrenir. Altı deney grubunda bir ayar değiştirilir. Her grupta en düşük MSE veren ayar bir sonraki grupta kullanılır. Eğitimde 201 örnek, 300 epoch, batch size 201 ve seed 21 kullanılmıştır. MSE ve R² eğitim verisi üzerinde hesaplanmıştır.

- [Python kodu](melike_regresyon_odev1.py)
- [Ödev raporu](%C3%B6dev1_rapor_melike.docx)
- [Rapordaki 25 deneyin sonuç tablosu](sonuclar/rapor_sonuclari.csv)

## Deney grafikleri

Aşağıdaki grafikler Word raporundan alınmıştır. Her grafik ilgili grubun en düşük MSE değerini veren ayarını gösterir. Dördüncü ve beşinci deney için raporda aynı grafik kullanılmıştır.

| Karşılaştırılan ayar | En düşük MSE veren değer | Grafik |
| --- | --- | --- |
| Aktivasyon fonksiyonu | Hiperbolik tanjant | [Grafiği aç](grafikler/aktivasyon.png) |
| Öğrenme oranı | 0,1 | [Grafiği aç](grafikler/ogrenme_orani.png) |
| Optimizer | Adam | [Grafiği aç](grafikler/optimizer.png) |
| Başlangıç dağılımı | Normal | [Grafiği aç](grafikler/baslangic_dagilimi_ve_katman_sayisi.png) |
| Gizli katman sayısı | 1 | [Grafiği aç](grafikler/baslangic_dagilimi_ve_katman_sayisi.png) |
| Gizli nöron sayısı | 5 | [Grafiği aç](grafikler/noron_sayisi.png) |

## Çalıştırma

```powershell
pip install -r requirements.txt
python melike_regresyon_odev1.py
```

Kod yeni çalıştırmanın sonuçlarını `sonuclar/` ve `grafikler/` altına yazar. Rapordan aktarılan CSV ayrı bir dosya olarak saklanır. Ödev yönergesindeki hedef formülünde geçen `y`, kodda giriş değişkeni `p` olarak yorumlanmıştır.
