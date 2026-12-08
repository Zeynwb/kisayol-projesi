# Öğrenci Açıklamalarında Kavram Yanılgısı Tespiti: Kısayol Öğrenme Analizi

NLP dersi projesi. MAP – Charting Student Math Misunderstandings (Kaggle) veri setinde, modellerin öğrenci açıklamasını mı okuduğunu yoksa soru/şık kısayolunu mu kullandığını ölçer.

## Klasörler

| Klasör | İçerik |
| --- | --- |
| `data/raw/` | `train.csv` (Kaggle'dan indirilir, depoya konmaz) |
| `src/` | Deney kodları |
| `results/` | Sonuç tabloları (CSV) |
| `figures/` | Rapor ve sunum grafikleri |
| `notebooks/` | Colab / Jupyter defterleri (DistilBERT) |
| `app/` | Streamlit arayüzü |

## Kurulum

```
conda create -n kisayol python=3.11 -y
conda activate kisayol
pip install -r requirements.txt
```

## Çalıştırma

```
python src/veri_kontrol.py data/raw/train.csv     # veri ve soru bağımlılığı kontrolü
python src/deney.py data/raw/train.csv --seed 42  # tek seed, tüm testler
python src/seed_tekrar.py data/raw/train.csv      # 5 seed, results/ altına CSV
```
