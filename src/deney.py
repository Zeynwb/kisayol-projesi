"""Kısayol öğrenme deneyi - TF-IDF + Logistic Regression.

Testler:
  1) Girdi ayrıştırması (ablation) + soru+şık çoğunluk kuralı referansı
  2) Belirsiz alt küme (soru+şık grubunda en sık yanılgı < %90)
  3a) Karşı-olgusal A: açıklama aynı, soru+şık başka bir soruyla değiştirildi
  3b) Karşı-olgusal B: soru+şık aynı, açıklama aynı sorudaki farklı yanılgılı bir açıklamayla değiştirildi

Tek seed:  python src/deney.py data/raw/train.csv --seed 42
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score

MIN_ORNEK = 20   # bundan az örneği olan yanılgılar çıkarılır
ESIK = 0.90      # belirsiz grup eşiği
ANAHTAR = ["QuestionId", "MC_Answer"]
GIRDILER = [("Yalnızca soru", "Q"), ("Soru + şık", "QA"),
            ("Yalnızca açıklama", "E"), ("Soru + şık + açıklama", "QAE")]


def veri_hazirla(df):
    m = df.dropna(subset=["Misconception"]).copy()
    m = m.drop_duplicates(["QuestionId", "MC_Answer", "StudentExplanation", "Misconception"])
    sayim = m["Misconception"].value_counts()
    m = m[m["Misconception"].isin(sayim[sayim >= MIN_ORNEK].index)].reset_index(drop=True)
    # Wrong_fraction (33471) ve Wrong_Fraction (31777) farklı sorulara ait; birleştirilmez.
    m["Q"] = m["QuestionText"]
    m["QA"] = m["QuestionText"] + " [CEVAP] " + m["MC_Answer"]
    m["E"] = m["StudentExplanation"]
    m["QAE"] = m["QA"] + " [ACIKLAMA] " + m["StudentExplanation"]
    return m


def model_kur():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=5, class_weight="balanced"),
    )


def olc(y, p):
    return accuracy_score(y, p), f1_score(y, p, average="macro")


def calistir(m, seed):
    """Tüm testleri tek bir seed ile çalıştırır, sonuçları düz bir sözlük olarak döndürür."""
    rng = np.random.default_rng(seed)
    tr, te = train_test_split(m, test_size=0.2, random_state=seed, stratify=m["Misconception"])
    s = {"seed": seed, "n_egitim": len(tr), "n_test": len(te)}

    # 1) Girdi ayrıştırması
    modeller = {}
    for ad, sutun in GIRDILER:
        mdl = model_kur().fit(tr[sutun], tr["Misconception"])
        modeller[sutun] = mdl
        s[f"T1|{ad}|acc"], s[f"T1|{ad}|f1"] = olc(te["Misconception"], mdl.predict(te[sutun]))

    cogunluk = tr.groupby(ANAHTAR)["Misconception"].agg(lambda x: x.value_counts().index[0])
    genel = tr["Misconception"].value_counts().index[0]

    def kural(d):
        return [cogunluk.get(k, genel) for k in zip(d["QuestionId"], d["MC_Answer"])]

    s["T1|Soru+şık çoğunluk kuralı|acc"], s["T1|Soru+şık çoğunluk kuralı|f1"] = olc(te["Misconception"], kural(te))

    # 2) Belirsiz alt küme
    saflik = tr.groupby(ANAHTAR)["Misconception"].agg(lambda x: x.value_counts(normalize=True).iloc[0])
    belirsiz = set(saflik[saflik < ESIK].index)
    zor = te[[k in belirsiz for k in zip(te["QuestionId"], te["MC_Answer"])]]
    s["T2|n"] = len(zor)
    s["T2|Soru+şık çoğunluk kuralı|acc"], s["T2|Soru+şık çoğunluk kuralı|f1"] = olc(zor["Misconception"], kural(zor))
    for ad, sutun in GIRDILER[1:]:
        s[f"T2|{ad}|acc"], s[f"T2|{ad}|f1"] = olc(zor["Misconception"], modeller[sutun].predict(zor[sutun]))

    # 3a) Karşı-olgusal A
    qa_havuz = m[["QuestionId", "QA"]].drop_duplicates("QA")
    yeni_qa, yeni_qid = [], []
    for qid in te["QuestionId"]:
        aday = qa_havuz[qa_havuz["QuestionId"] != qid]
        sec = aday.iloc[rng.integers(len(aday))]
        yeni_qa.append(sec["QA"]); yeni_qid.append(sec["QuestionId"])
    cf_metin = pd.Series(yeni_qa, index=te.index) + " [ACIKLAMA] " + te["StudentExplanation"]
    orj = modeller["QAE"].predict(te["QAE"])
    cf = modeller["QAE"].predict(cf_metin)
    soru_etiket = m.groupby("QuestionId")["Misconception"].apply(set).to_dict()
    s["T3a|tahmin_degisti"] = np.mean(orj != cf)
    s["T3a|yeni_soruya_gecti"] = np.mean([p in soru_etiket[q] for p, q in zip(cf, yeni_qid)])
    s["T3a|gercek_etikette_kaldi"] = np.mean(cf == te["Misconception"].values)

    # 3b) Karşı-olgusal B (açıklama havuzu test kümesi: model bunları eğitimde görmedi)
    havuz = te.groupby("QuestionId")
    yeni_E, yeni_y, gecerli = [], [], []
    for qid, y in zip(te["QuestionId"], te["Misconception"]):
        aday = havuz.get_group(qid)
        aday = aday[aday["Misconception"] != y]
        if len(aday) == 0:
            yeni_E.append(None); yeni_y.append(None); gecerli.append(False); continue
        sec = aday.iloc[rng.integers(len(aday))]
        yeni_E.append(sec["StudentExplanation"]); yeni_y.append(sec["Misconception"]); gecerli.append(True)
    gecerli = np.array(gecerli)
    t3 = te[gecerli]
    metin = t3["QA"] + " [ACIKLAMA] " + pd.Series(yeni_E, index=te.index)[gecerli]
    yeni_y = np.array(yeni_y, dtype=object)[gecerli]
    p3 = modeller["QAE"].predict(metin)
    s["T3b|n"] = len(t3)
    s["T3b|yeni_aciklamaya_gecti"] = np.mean(p3 == yeni_y)
    s["T3b|eski_etikette_kaldi"] = np.mean(p3 == t3["Misconception"].values)
    return s


def yazdir(s):
    print(f"Seed {s['seed']} | Eğitim {s['n_egitim']} | Test {s['n_test']}")
    for test in ["T1", "T2"]:
        print(f"\n{test}" + (f" (n = {s['T2|n']})" if test == "T2" else ""))
        adlar = sorted({k.split("|")[1] for k in s if k.startswith(test + "|") and k.count("|") == 2})
        for ad in adlar:
            print(f"  {ad:<30} Acc {s[f'{test}|{ad}|acc']:.3f}  Macro-F1 {s[f'{test}|{ad}|f1']:.3f}")
    print("\nKarşı-olgusal")
    for k, v in s.items():
        if k.startswith("T3"):
            print(f"  {k:<32} {v:.3f}" if isinstance(v, float) else f"  {k:<32} {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("veri", nargs="?", default="data/raw/train.csv")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    yazdir(calistir(veri_hazirla(pd.read_csv(a.veri)), a.seed))
