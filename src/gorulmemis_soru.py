"""T07 - Gorulmemis soru deneyi (TF-IDF + Logistic Regression).

Soru: Model, egitimde hic gormedigi bir soruda da dogru yanilgiyi bulabiliyor mu?
Yalnizca birden fazla soruda gecen 3 yanilgi kullanilir: Incomplete, Irrelevant, WNB.
Bir-soru-disarida (leave-one-question-out): her turda bir soru tamamen test kumesine ayrilir,
model kalan sorularla egitilir. Boylece "soru metni -> yanilgi" kisayolu kullanilamaz.

Girdiler: Yalnizca soru (Q), Soru + sik (QA), Yalnizca aciklama (E), Soru + sik + aciklama (QAE)
Referans: egitim kumesinin cogunluk sinifi (soru gorulmedigi icin soru+sik kurali uygulanamaz).
Test kumesinde en az 2 yanilgi sinifi olan sorular raporlanir (tek sinifli soruda F1 anlamsiz).
Logistic Regression deterministik oldugu icin seed sonucu degistirmez; tek tur yeterlidir.

Kullanim (proje klasorunden):  python src/gorulmemis_soru.py data/raw/train.csv
Cikti: results/gorulmemis_soru.csv, results/gorulmemis_soru_karisiklik.csv
"""
import argparse
import os
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from deney import veri_hazirla, model_kur, GIRDILER

ap = argparse.ArgumentParser()
ap.add_argument("veri", nargs="?", default="data/raw/train.csv")
ap.add_argument("--cikti", default="results")
a = ap.parse_args()
os.makedirs(a.cikti, exist_ok=True)

m = veri_hazirla(pd.read_csv(a.veri))
cok_soru = m.groupby("Misconception")["QuestionId"].nunique()
siniflar = sorted(cok_soru[cok_soru > 1].index)            # Incomplete, Irrelevant, WNB
d = m[m["Misconception"].isin(siniflar)].reset_index(drop=True)
print("Siniflar:", siniflar)
print(pd.crosstab(d["QuestionId"], d["Misconception"]), "\n")

satir, kar = [], []
for qid, te in d.groupby("QuestionId"):
    if te["Misconception"].nunique() < 2:
        continue
    tr = d[d["QuestionId"] != qid]
    y = te["Misconception"]
    cogunluk = tr["Misconception"].value_counts().index[0]
    p0 = [cogunluk] * len(te)
    satir.append(dict(soru=qid, girdi="Cogunluk sinifi (referans)", n_test=len(te),
                      acc=accuracy_score(y, p0), f1=f1_score(y, p0, average="macro", labels=sorted(y.unique()))))
    for ad, sutun in GIRDILER:
        p = model_kur().fit(tr[sutun], tr["Misconception"]).predict(te[sutun])
        satir.append(dict(soru=qid, girdi=ad, n_test=len(te), acc=accuracy_score(y, p),
                          f1=f1_score(y, p, average="macro", labels=sorted(y.unique()))))
        cm = pd.DataFrame(confusion_matrix(y, p, labels=siniflar), index=siniflar, columns=siniflar)
        cm = cm.stack().rename("n").reset_index().rename(columns={"level_0": "gercek", "level_1": "tahmin"})
        cm.insert(0, "girdi", ad); cm.insert(0, "soru", qid)
        kar.append(cm)

r = pd.DataFrame(satir)
# sorular arasi ortalama (her soru esit agirlik) ve orneklerle agirlikli ortalama
ozet = r.groupby("girdi").apply(lambda g: pd.Series(dict(
    acc_ort=g.acc.mean(), f1_ort=g.f1.mean(),
    acc_agirlikli=(g.acc * g.n_test).sum() / g.n_test.sum(), n_soru=len(g)))).reset_index()
r.to_csv(os.path.join(a.cikti, "gorulmemis_soru.csv"), index=False, encoding="utf-8-sig")
pd.concat(kar).to_csv(os.path.join(a.cikti, "gorulmemis_soru_karisiklik.csv"), index=False, encoding="utf-8-sig")
ozet.to_csv(os.path.join(a.cikti, "gorulmemis_soru_ozet.csv"), index=False, encoding="utf-8-sig")

pd.set_option("display.width", 140)
print(r.round(3).to_string(index=False))
print("\n=== Sorular arasi ozet ===")
print(ozet.round(3).to_string(index=False))
