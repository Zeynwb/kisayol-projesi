"""T06 - TF-IDF deneylerini 5 farklı seed ile tekrarlar.

Çıktılar:
  results/tfidf_seedler_ham.csv   her seed için tüm metrikler
  results/tfidf_seed_ozet.csv     ortalama ve standart sapma

Kullanım (proje klasöründen):  python src/seed_tekrar.py data/raw/train.csv
"""
import argparse
import os
import pandas as pd
from deney import veri_hazirla, calistir

SEEDLER = [42, 7, 123, 2024, 31415]

ap = argparse.ArgumentParser()
ap.add_argument("veri", nargs="?", default="data/raw/train.csv")
ap.add_argument("--cikti", default="results")
a = ap.parse_args()
os.makedirs(a.cikti, exist_ok=True)

m = veri_hazirla(pd.read_csv(a.veri))
sonuclar = []
for sd in SEEDLER:
    print(f"Seed {sd} çalışıyor...")
    sonuclar.append(calistir(m, sd))

ham = pd.DataFrame(sonuclar)
ham.to_csv(os.path.join(a.cikti, "tfidf_seedler_ham.csv"), index=False)

metrik = ham.drop(columns=["seed", "n_egitim", "n_test"])
ozet = pd.DataFrame({"ortalama": metrik.mean(), "std": metrik.std(ddof=1)})
ozet.index.name = "metrik"
ozet.to_csv(os.path.join(a.cikti, "tfidf_seed_ozet.csv"))

pd.set_option("display.width", 120)
print("\n=== 5 seed özeti (ortalama ± std) ===")
for k, r in ozet.iterrows():
    if k.endswith("|n"):
        print(f"{k:<45} {r['ortalama']:.0f}")
    else:
        print(f"{k:<45} {r['ortalama']:.3f} ± {r['std']:.3f}")
