"""Streamlit uygulamasının kullandığı modeli ve soru listesini üretir.

Model: soru+şık (QA) ve açıklama (E) için ayrı TF-IDF + tek Logistic Regression
(src/katki_analizi.py ile aynı kurulum). Böylece her tahmin, soru+şık katkısı ve açıklama katkısı
olarak ikiye ayrılabilir. Uygulama için verinin tamamıyla eğitilir; rapordaki sayılar ise
test bölmelerinden gelir (results/ klasörü).

Kullanım (proje klasöründen):  python app/hazirla_model.py data/raw/train.csv
Çıktı:   app/model/model.joblib, app/model/sorular.json
"""
import json
import os
import sys

import joblib
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd  # noqa: E402
from deney import veri_hazirla  # noqa: E402

veri = sys.argv[1] if len(sys.argv) > 1 else "data/raw/train.csv"
cikti = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(cikti, exist_ok=True)

ham = pd.read_csv(veri)
m = veri_hazirla(ham)


def vek():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


vq, ve = vek().fit(m["QA"]), vek().fit(m["E"])
X = hstack([vq.transform(m["QA"]), ve.transform(m["E"])]).tocsr()
lr = LogisticRegression(max_iter=3000, C=5, class_weight="balanced").fit(X, m["Misconception"])

# Açıklamaya bakmayan kural: soru+şık grubunun en sık yanılgısı
kural = (m.groupby(["QuestionId", "MC_Answer"])["Misconception"]
           .agg(lambda s: s.value_counts().index[0]))
kural = {f"{q}||{a}": y for (q, a), y in kural.items()}

joblib.dump({"vq": vq, "ve": ve, "lr": lr, "kural": kural}, os.path.join(cikti, "model.joblib"),
            compress=3)

# Soru listesi: metin, şıklar ve her sorunun yanılgı etiketleri
sorular = []
for q, g in ham.groupby("QuestionId"):
    sorular.append({
        "id": int(q),
        "metin": g["QuestionText"].iloc[0],
        "siklar": sorted(g["MC_Answer"].unique().tolist()),
        "yanilgilar": sorted(g["Misconception"].dropna().unique().tolist()),
    })
json.dump(sorular, open(os.path.join(cikti, "sorular.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("Model ve soru listesi yazıldı:", cikti, "| sınıf sayısı:", len(lr.classes_))
