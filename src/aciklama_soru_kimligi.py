"""Açıklama metni, öğrencinin hangi soruyu cevapladığını ele veriyor mu?

Yalnızca StudentExplanation ile QuestionId (15 soru) tahmin edilir. Yüksek doğruluk, "yalnızca açıklama"
modelinin de soru kimliği kısayolundan tamamen arınmış olmadığını gösterir.

Kullanım:  python src/aciklama_soru_kimligi.py data/raw/train.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from deney import veri_hazirla, model_kur

m = veri_hazirla(pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/raw/train.csv"))
r = []
for s in [42, 7, 123]:
    tr, te = train_test_split(m, test_size=0.2, random_state=s, stratify=m["Misconception"])
    p = model_kur().fit(tr["E"], tr["QuestionId"].astype(str)).predict(te["E"])
    r.append(accuracy_score(te["QuestionId"].astype(str), p))
print("Açıklamadan soru kimliği (15 soru) accuracy:", np.round(r, 3), "| ortalama", round(float(np.mean(r)), 3))
print("Şans düzeyi (en sık soru):", round(float(m["QuestionId"].value_counts(normalize=True).iloc[0]), 3))
