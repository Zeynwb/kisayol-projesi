"""T14 - Karar katkısı: TF-IDF + LR modelinin tahmini ne kadar soru+şıktan, ne kadar açıklamadan geliyor?

Soru+şık ve açıklama AYRI vektörleştiricilerle kodlanır, tek bir LR eğitilir. Böylece her sınıfın skoru
  skor_c = b_c + w_c(QA) · x(QA) + w_c(E) · x(E)
olarak iki parçaya ayrılabilir. Her test örneği için:
  - Tahmin edilen sınıf ile ikinci en yüksek sınıf arasındaki fark (karar payı) iki parçaya bölünür.
  - Model içinden yalnızca QA parçası (+ sabit) kullanılsaydı aynı tahmin çıkar mıydı? Yalnızca E parçası?

Çıktılar: results/katki_ozet.csv, results/katki_kelimeler.csv, figures/katki_payi.png
Kullanım:  python src/katki_analizi.py data/raw/train.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from deney import veri_hazirla, ANAHTAR, ESIK

veri = sys.argv[1] if len(sys.argv) > 1 else "data/raw/train.csv"
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
m = veri_hazirla(pd.read_csv(veri))


def vek():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


satirlar, paylar_hepsi, kelime_satir = [], {}, []
for sd in [42, 7, 123]:
    tr, te = train_test_split(m, test_size=0.2, random_state=sd, stratify=m["Misconception"])
    vq, ve = vek().fit(tr["QA"]), vek().fit(tr["E"])
    from scipy.sparse import hstack
    Xtr = hstack([vq.transform(tr["QA"]), ve.transform(tr["E"])]).tocsr()
    lr = LogisticRegression(max_iter=2000, C=5, class_weight="balanced").fit(Xtr, tr["Misconception"])
    nq = len(vq.vocabulary_)
    Wq, We, b = lr.coef_[:, :nq], lr.coef_[:, nq:], lr.intercept_

    saflik = tr.groupby(ANAHTAR)["Misconception"].agg(lambda x: x.value_counts(normalize=True).iloc[0])
    belirsiz = set(saflik[saflik < ESIK].index)

    for alt_ad, d in [("Tüm test", te),
                      ("Belirsiz alt küme", te[[k in belirsiz for k in zip(te["QuestionId"], te["MC_Answer"])]])]:
        Sq = vq.transform(d["QA"]) @ Wq.T
        Se = ve.transform(d["E"]) @ We.T
        S = Sq + Se + b
        sinif = lr.classes_
        p = S.argmax(1)
        ikinci = np.argsort(S, axis=1)[:, -2]
        r = np.arange(len(d))
        dq = Sq[r, p] - Sq[r, ikinci]
        de = Se[r, p] - Se[r, ikinci]
        pay_e = de / (dq + de)   # karar payının açıklamadan gelen kısmı (toplam pay > 0)
        satirlar.append({
            "seed": sd, "alt_kume": alt_ad, "n": len(d),
            "acc": accuracy_score(d["Misconception"], sinif[p]),
            "f1": f1_score(d["Misconception"], sinif[p], average="macro"),
            "yalniz_QA_parcasi_ayni_tahmin": np.mean((Sq + b).argmax(1) == p),
            "yalniz_E_parcasi_ayni_tahmin": np.mean((Se + b).argmax(1) == p),
            "karar_payinda_E_orani_medyan": float(np.median(pay_e)),
            "E_payi_QA_payindan_buyuk": float(np.mean(de > dq)),
        })
        paylar_hepsi.setdefault(alt_ad, []).extend(np.clip(pay_e, -0.5, 1.5).tolist())

    if sd == 42:
        aq, ae = np.array(vq.get_feature_names_out()), np.array(ve.get_feature_names_out())
        for c in ["SwapDividend", "FlipChange", "Mult", "WNB", "Incomplete"]:
            i = list(lr.classes_).index(c)
            kelime_satir.append({"yanilgi": c,
                                 "en_guclu_QA_ifadeleri": ", ".join(aq[np.argsort(Wq[i])[-6:][::-1]]),
                                 "en_guclu_E_ifadeleri": ", ".join(ae[np.argsort(We[i])[-8:][::-1]])})

df = pd.DataFrame(satirlar)
ozet = df.drop(columns="seed").groupby("alt_kume").agg(["mean", "std"]).round(3)
ozet.to_csv("results/katki_ozet.csv")
pd.DataFrame(kelime_satir).to_csv("results/katki_kelimeler.csv", index=False)
pd.set_option("display.width", 220)
print(df.drop(columns="seed").groupby("alt_kume").mean().round(3).T.to_string())
print()
for r in kelime_satir:
    print(f"{r['yanilgi']}\n  QA: {r['en_guclu_QA_ifadeleri']}\n  E : {r['en_guclu_E_ifadeleri']}")

ort = df.drop(columns="seed").groupby("alt_kume").mean()
sd_ = df.drop(columns="seed").groupby("alt_kume").std()
alt = ["Tüm test", "Belirsiz alt küme"]
olcu = [("yalniz_QA_parcasi_ayni_tahmin", "Yalnızca soru+şık parçası", "#4472C4"),
        ("yalniz_E_parcasi_ayni_tahmin", "Yalnızca açıklama parçası", "#ED7D31")]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
x = np.arange(len(alt))
for j, (k, etiket, renk) in enumerate(olcu):
    v = [ort.loc[a, k] for a in alt]
    e = [sd_.loc[a, k] for a in alt]
    ax.bar(x + (j - 0.5) * 0.36, v, 0.34, yerr=e, capsize=3, label=etiket, color=renk)
    for xi, vi, ei in zip(x + (j - 0.5) * 0.36, v, e):
        ax.text(xi, vi + ei + 0.02, f"%{vi*100:.0f}", ha="center", fontsize=10)
ax.set_xticks(x, [f"{a}\n(n≈{ort.loc[a, 'n']:.0f})" for a in alt])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Tam modelle aynı tahmin oranı")
ax.set_title("TF-IDF + LR: modelin içinden tek parça kullanılsaydı\naynı karar çıkar mıydı? (3 seed ortalaması ± std)")
ax.legend(loc="upper right", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/katki_payi.png", dpi=160)
