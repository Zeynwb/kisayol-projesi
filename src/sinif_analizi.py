"""T12 - TF-IDF tam modelin (soru + şık + açıklama) sınıf bazında başarısı ve karmaşıklık matrisi.

3 seed (42, 7, 123) ortalaması. Her sınıf için ayrıca "açıklamaya bakmayan kural" ile fark verilir:
tam modelin kuraldan daha iyi olduğu sınıflar, açıklamanın gerçekten bilgi taşıdığı sınıflardır.

Çıktılar:
  results/sinif_basari_tfidf.csv
  figures/karmasiklik_tfidf_seed42.png

Kullanım:  python src/sinif_analizi.py data/raw/train.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from deney import veri_hazirla, model_kur, ANAHTAR

veri = sys.argv[1] if len(sys.argv) > 1 else "data/raw/train.csv"
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
m = veri_hazirla(pd.read_csv(veri))
siniflar = sorted(m["Misconception"].unique())
soru = m.groupby("Misconception")["QuestionId"].agg(lambda s: s.mode().iloc[0])

tablolar, cm42 = [], None
for sd in [42, 7, 123]:
    tr, te = train_test_split(m, test_size=0.2, random_state=sd, stratify=m["Misconception"])
    p = model_kur().fit(tr["QAE"], tr["Misconception"]).predict(te["QAE"])
    cog = tr.groupby(ANAHTAR)["Misconception"].agg(lambda x: x.value_counts().index[0])
    genel = tr["Misconception"].value_counts().index[0]
    k = [cog.get(t, genel) for t in zip(te["QuestionId"], te["MC_Answer"])]
    P, R, F, N = precision_recall_fscore_support(te["Misconception"], p, labels=siniflar, zero_division=0)
    _, _, Fk, _ = precision_recall_fscore_support(te["Misconception"], k, labels=siniflar, zero_division=0)
    tablolar.append(pd.DataFrame({"precision": P, "recall": R, "f1": F, "f1_kural": Fk, "n_test": N}, index=siniflar))
    if sd == 42:
        cm42 = confusion_matrix(te["Misconception"], p, labels=siniflar)

ort = sum(tablolar) / len(tablolar)
ort["f1_fark_model_eksi_kural"] = ort["f1"] - ort["f1_kural"]
ort["soru"] = soru.reindex(ort.index)
ort["n_toplam"] = m["Misconception"].value_counts().reindex(ort.index)
ort = ort.sort_values("f1_fark_model_eksi_kural", ascending=False)
ort.index.name = "yanilgi"
ort.round(3).to_csv("results/sinif_basari_tfidf.csv")

pd.set_option("display.width", 160)
print(ort[["soru", "n_toplam", "precision", "recall", "f1", "f1_kural", "f1_fark_model_eksi_kural"]].round(3).to_string())
print(f"\nModelin kuraldan >= 0,05 F1 daha iyi olduğu sınıf: {(ort['f1_fark_model_eksi_kural'] >= 0.05).sum()} / {len(ort)}")
print(f"Farkın |0,05|'ten küçük olduğu sınıf: {(ort['f1_fark_model_eksi_kural'].abs() < 0.05).sum()} / {len(ort)}")
print(f"Modelin kuraldan kötü olduğu sınıf (<= -0,05): {(ort['f1_fark_model_eksi_kural'] <= -0.05).sum()} / {len(ort)}")

# Karmaşıklık matrisi (seed 42), satır normalize, sınıflar soruya göre sıralı: blok yapısı soru bağımlılığını gösterir
sira = sorted(siniflar, key=lambda c: (soru[c], c))
idx = [siniflar.index(c) for c in sira]
cm = cm42[np.ix_(idx, idx)].astype(float)
cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(11, 10))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(sira)), [f"{c} ({soru[c]})" for c in sira], rotation=90, fontsize=7)
ax.set_yticks(range(len(sira)), [f"{c} ({soru[c]})" for c in sira], fontsize=7)
ax.set_xlabel("Tahmin edilen yanılgı (soru)")
ax.set_ylabel("Gerçek yanılgı (soru)")
ax.set_title("TF-IDF + LR, soru + şık + açıklama · seed 42 · satır oranları\nSınıflar soruya göre sıralı")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig("figures/karmasiklik_tfidf_seed42.png", dpi=160)
dis = cm42.sum() - np.trace(cm42)
ayni_soru = sum(cm42[i, j] for i in range(len(siniflar)) for j in range(len(siniflar))
                if i != j and soru[siniflar[i]] == soru[siniflar[j]])
print(f"\nSeed 42 hatalarından aynı soru içindeki karışma oranı: {ayni_soru / dis:.3f} ({ayni_soru}/{dis})")
