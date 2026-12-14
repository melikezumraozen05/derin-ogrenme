# Karaciğer hastalığı sınıflandırması

Indian Liver Patient Records verisinde iki gizli katmanlı yapay sinir ağı (ANN), Lojistik Regresyon ve Random Forest modellerini karşılaştıran Türkçe Jupyter çalışması. Ana dosya [karaciger_siniflandirma.ipynb](karaciger_siniflandirma.ipynb).

## Çalıştırma

Proje klasöründe Python 3.11 veya üzeriyle aşağıdaki PowerShell komutlarını çalıştırın. Notebook açıldığında tüm hücreleri sırayla çalıştırın.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook karaciger_siniflandirma.ipynb
```

## Veri ve değerlendirme

[CSV dosyası](data/indian_liver_patient.csv) özgün sütun adlarını ve etiketleri içerir. Notebook birebir tekrarları çıkarır, sınıf oranlarını koruyarak bir test kümesi ayırır ve kalan kayıtlar üzerinde beş katlı çapraz doğrulama yapar. Model seçme ölçütü, iki sınıfın duyarlılıklarının ortalaması olan dengeli doğruluktur.

Veri kaynağı Bendi Ramana ve N. Venkateswarlu tarafından paylaşılan *ILPD (Indian Liver Patient Dataset)* koleksiyonudur. Verinin lisansı [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [UCI veri kaydı](https://doi.org/10.24432/C5D02C) · [Kaggle veri seti](https://www.kaggle.com/datasets/uciml/indian-liver-patient-records) · [Başvurulan Kaggle çalışması](https://www.kaggle.com/code/serkanpeldek/en-yi-s-n-fland-r-c-n-n-bulunmas/input)
