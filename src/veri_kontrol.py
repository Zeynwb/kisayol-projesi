# MAP veri seti - kavram yanılgısı / soru bağımlılığı kontrolü
# Kullanım (Anaconda Prompt):  python veri_kontrol.py train.csv
import sys
import pandas as pd

yol = sys.argv[1] if len(sys.argv) > 1 else "train.csv"
df = pd.read_csv(yol)

print("Boyut:", df.shape)
print("\nEksik değerler:\n", df.isna().sum())
print("\nFarklı soru sayısı:", df["QuestionId"].nunique())
print("\nCategory dağılımı:\n", df["Category"].value_counts())

tekrar = df.duplicated(["QuestionId", "MC_Answer", "StudentExplanation"]).sum()
print("\nTekrarlanan (soru+şık+açıklama) satır:", tekrar)

# Her yanılgı kaç örnek ve kaç farklı soruda geçiyor?
m = df.dropna(subset=["Misconception"])
tablo = (m.groupby("Misconception")
           .agg(ornek=("row_id", "size"), soru_sayisi=("QuestionId", "nunique"))
           .sort_values("ornek", ascending=False))
print("\nYanılgı başına örnek ve soru sayısı:\n", tablo.to_string())
print("\nBirden fazla soruda geçen yanılgı:",
      (tablo["soru_sayisi"] > 1).sum(), "/", len(tablo))

for y in tablo[tablo["soru_sayisi"] > 1].index:
    print(f"  {y}: {m[m.Misconception == y].groupby('QuestionId').size().to_dict()}")

# Kısayol (hile) testi: açıklamayı hiç okumadan çoğunluk tahmini
def cogunluk_dogrulugu(anahtar):
    saf = m.groupby(anahtar)["Misconception"].agg(
        lambda s: s.value_counts(normalize=True).iloc[0])
    n = m.groupby(anahtar).size()
    return (saf * n).sum() / n.sum()

print("\nAçıklama okunmadan, sadece soru ile doğruluk:",
      round(cogunluk_dogrulugu("QuestionId"), 3))
print("Açıklama okunmadan, soru + seçilen şık ile doğruluk:",
      round(cogunluk_dogrulugu(["QuestionId", "MC_Answer"]), 3))

# Etiket yazım tutarsızlığı kontrolü (ör. Wrong_fraction / Wrong_Fraction)
kucuk = tablo.index.str.lower()
print("\nBüyük/küçük harf farkıyla çakışan etiketler:",
      list(tablo.index[kucuk.duplicated(keep=False)]))
