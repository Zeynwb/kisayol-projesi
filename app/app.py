"""Kısayol Öğrenme Analizi - Streamlit arayüzü.

Yerelde çalıştırma (proje klasöründen):  streamlit run app/app.py
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import hstack

KOK = Path(__file__).resolve().parent.parent
MODEL = KOK / "app" / "model"

st.set_page_config(page_title="Kısayol Öğrenme Analizi", page_icon="🔍", layout="wide")


@st.cache_resource
def yukle():
    paket = joblib.load(MODEL / "model.joblib")
    sorular = json.load(open(MODEL / "sorular.json", encoding="utf-8"))
    return paket, {s["id"]: s for s in sorular}


paket, SORULAR = yukle()
VQ, VE, LR, KURAL = paket["vq"], paket["ve"], paket["lr"], paket["kural"]
SINIFLAR = LR.classes_
NQ = len(VQ.vocabulary_)
WQ, WE, B = LR.coef_[:, :NQ], LR.coef_[:, NQ:], LR.intercept_
E_ADLAR = VE.get_feature_names_out()


def latex(s):
    """\\( ... \\) ifadelerini Streamlit'in formül biçimine ($...$, içte boşluksuz) çevirir."""
    return re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda m: "$" + m.group(1) + "$", s)


def duz(s):
    """Açılır listeler için formülsüz, okunur metin: \\frac{1}{2} -> 1/2, \\div -> ÷."""
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", s)
    for k, v in {"\\div": "÷", "\\times": "×", "\\square": "□", "\\(": "", "\\)": ""}.items():
        s = s.replace(k, v)
    return re.sub(r"\s+", " ", s).strip()


def qa_metni(qid, sik):
    return SORULAR[qid]["metin"] + " [CEVAP] " + sik


def analiz(qid, sik, aciklama):
    """Tahmin, olasılıklar, kural ve soru+şık / açıklama katkı ayrışımı."""
    xq = VQ.transform([qa_metni(qid, sik)])
    xe = VE.transform([aciklama])
    sq = (xq @ WQ.T).ravel()
    se = (xe @ WE.T).ravel()
    s = sq + se + B
    p = np.exp(s - s.max())
    p /= p.sum()
    sira = np.argsort(s)[::-1]
    i1 = sira[0]
    kural = KURAL.get(f"{qid}||{sik}", None)
    # Karşılaştırma sınıfı: tahmin kuraldan farklıysa kuralın sınıfı, aynıysa ikinci en olası sınıf
    ik = int(np.where(SINIFLAR == kural)[0][0]) if kural in SINIFLAR and SINIFLAR[i1] != kural else sira[1]
    dq, de = sq[i1] - sq[ik], se[i1] - se[ik]
    pay_e = float(abs(de) / (abs(dq) + abs(de))) if (abs(dq) + abs(de)) > 0 else 0.0
    # Açıklamadaki kelimelerin tahmin edilen sınıfa katkısı
    idx = xe.indices
    katkilar = xe.data * WE[i1, idx]
    en_iyi = [(E_ADLAR[j], float(k)) for j, k in sorted(zip(idx, katkilar), key=lambda t: -t[1])[:5] if k > 0]
    return {
        "tahmin": SINIFLAR[i1],
        "olasilik": float(p[i1]),
        "ilk3": [(SINIFLAR[i], float(p[i])) for i in sira[:3]],
        "kural": kural or "—",
        "yalniz_qa": SINIFLAR[int(np.argmax(sq + B))],
        "yalniz_e": SINIFLAR[int(np.argmax(se + B))],
        "pay_e": pay_e,
        "kelimeler": en_iyi,
    }


def soru_secici(anahtar, varsayilan=31774):
    ids = list(SORULAR)
    qid = st.selectbox(
        "Soru", ids, index=ids.index(varsayilan), key=f"{anahtar}_soru",
        format_func=lambda q: f"{q} · {duz(SORULAR[q]['metin'])[:80]}")
    st.markdown(latex(SORULAR[qid]["metin"]))
    sik = st.radio("Öğrencinin seçtiği şık", SORULAR[qid]["siklar"], key=f"{anahtar}_sik",
                   format_func=latex, horizontal=True)
    return qid, sik


def sonuc_goster(r, qid):
    c1, c2, c3 = st.columns(3)
    c1.metric("Model tahmini", r["tahmin"], f"olasılık %{r['olasilik'] * 100:.0f}", delta_color="off")
    c2.metric("Açıklamaya bakmayan kural", r["kural"])
    c3.metric("Kararda açıklamanın payı", f"%{r['pay_e'] * 100:.0f}")
    if r["tahmin"] == r["kural"]:
        st.info("Model, açıklamaya hiç bakmayan kuralla **aynı** sonuca vardı.")
    else:
        st.success("Model, kuraldan **farklı** bir sonuca vardı: karar açıklamadan etkilenmiş.")
    if r["tahmin"] not in SORULAR[qid]["yanilgilar"]:
        st.warning("Tahmin edilen yanılgı bu soruda hiç görülmemiş bir etiket.")
    with st.expander("Ayrıntılar"):
        st.write("**En olası 3 yanılgı**")
        st.dataframe(pd.DataFrame(r["ilk3"], columns=["Yanılgı", "Olasılık"]).style.format({"Olasılık": "{:.1%}"}),
                     hide_index=True, width="stretch")
        st.write(f"Modelin içinden **yalnızca soru+şık** parçası kullanılsaydı: `{r['yalniz_qa']}`")
        st.write(f"Modelin içinden **yalnızca açıklama** parçası kullanılsaydı: `{r['yalniz_e']}`")
        if r["kelimeler"]:
            st.write("Tahmini en çok destekleyen açıklama ifadeleri: " +
                     ", ".join(f"`{k}`" for k, _ in r["kelimeler"]))


st.title("Öğrenci açıklamaları gerçekten okunuyor mu?")
st.caption("MAP – Charting Student Math Misunderstandings verisinde kısayol öğrenme analizi · TF-IDF + Logistic Regression")

sekme1, sekme2, sekme3, sekme4 = st.tabs(["Tahmin", "Karşı-olgusal deney", "Bulgular", "Proje hakkında"])

with sekme1:
    st.subheader("Bir öğrenci cevabını sınıflandır")
    qid, sik = soru_secici("t")
    aciklama = st.text_area("Öğrencinin açıklaması (İngilizce)", "Because half of 6 is 3.", key="t_aciklama")
    if st.button("Tahmin et", type="primary", key="t_dugme") and aciklama.strip():
        sonuc_goster(analiz(qid, sik, aciklama), qid)
    st.caption("Model yalnızca yanılgı türünü ayırt eder; cevabın doğru olup olmadığına karar vermez.")

with sekme2:
    st.subheader("Bir şeyi değiştir, tahmin değişiyor mu?")
    st.write("Soldaki cevabın yalnızca **bir** parçasını değiştir. Model açıklamayı gerçekten okuyorsa, "
             "açıklama değişince tahmin de değişmeli.")
    mod = st.radio("Neyi değiştirelim?", ["Açıklamayı değiştir (soru aynı)", "Soruyu değiştir (açıklama aynı)"],
                   horizontal=True)
    a, b = st.columns(2)
    with a:
        st.markdown("#### A · Orijinal")
        qa_, sa_ = soru_secici("a")
        ea_ = st.text_area("Açıklama", "Because half of 6 is 3.", key="a_aciklama")
    with b:
        st.markdown("#### B · Değiştirilmiş")
        if mod.startswith("Açıklamayı"):
            qb_, sb_ = qa_, sa_
            st.markdown(f"Soru ve şık A ile aynı: **{qa_}**, {latex(sa_)}")
            eb_ = st.text_area("Yeni açıklama", "Because 6 divided by 2 is 3.", key="b_aciklama")
        else:
            qb_, sb_ = soru_secici("b", varsayilan=31778)
            eb_ = ea_
            st.markdown(f"Açıklama A ile aynı: *{ea_}*")
    if st.button("Karşılaştır", type="primary", key="k_dugme"):
        ra, rb = analiz(qa_, sa_, ea_), analiz(qb_, sb_, eb_)
        with a:
            sonuc_goster(ra, qa_)
        with b:
            sonuc_goster(rb, qb_)
        if ra["tahmin"] == rb["tahmin"]:
            st.error(f"Tahmin **değişmedi** ({ra['tahmin']}).")
        else:
            st.success(f"Tahmin değişti: **{ra['tahmin']} → {rb['tahmin']}**")

with sekme3:
    st.subheader("Ana bulgular (test kümesi, 3 seed ortalaması)")
    k = pd.read_csv(KOK / "results" / "karsilastirma_3seed.csv", index_col=0)
    satirlar = {
        "T1|Soru+şık çoğunluk kuralı|acc": "Açıklamaya bakmayan kural – accuracy",
        "T1|Soru + şık + açıklama|acc": "Tam model – accuracy",
        "T1|Soru + şık + açıklama|f1": "Tam model – Macro-F1",
        "T2|Soru + şık + açıklama|acc": "Belirsiz alt kümede tam model – accuracy",
        "T3b|yeni_aciklamaya_gecti": "Açıklama değişince yeni etikete geçme oranı",
        "T3b|eski_etikette_kaldi": "Açıklama değişince eski etikette kalma oranı",
    }
    t = k.loc[[s for s in satirlar if s in k.index], ["TFIDF", "DistilBERT"]].rename(index=satirlar)
    st.dataframe(t.style.format("{:.3f}"), width="stretch")
    st.markdown("**Okuma:** DistilBERT daha yüksek accuracy alıyor ama açıklama değiştirildiğinde vakaların "
                "yaklaşık yarısında tahminini değiştirmiyor; yani kısayola TF-IDF'ten daha çok dayanıyor.")
    c1, c2 = st.columns(2)
    for c, dosya, baslik in [(c1, "katki_payi.png", "Karar nereden geliyor?"),
                            (c2, "karmasiklik_tfidf_seed42.png", "Hatalar aynı soru içinde kalıyor")]:
        yol = KOK / "figures" / dosya
        if yol.exists():
            c.markdown(f"**{baslik}**")
            c.image(str(yol), width="stretch")

with sekme4:
    st.markdown("""
**Soru:** Öğrenci açıklamalarından kavram yanılgısı tespit eden modeller açıklamayı mı okuyor,
yoksa hangi soruya hangi şıkkın verildiğine bakarak mı karar veriyor?

**Neden önemli:** Veri setindeki 35 yanılgının 32'si yalnızca tek bir soruda geçiyor. Açıklamaya hiç
bakmadan, yalnızca soru ve şıkla yanılgı %92 doğrulukla tahmin edilebiliyor.

**Nasıl ölçtük:** Girdi ayrıştırması, kısayolun işe yaramadığı belirsiz alt küme, açıklama ya da soru
değiştirilerek yapılan karşı-olgusal testler ve eğitimde hiç görülmemiş soru deneyi.

**Bu arayüzdeki model:** Verinin tamamıyla eğitilmiş TF-IDF + Logistic Regression. Soru+şık ve açıklama
ayrı vektörleştirildiği için her kararın ne kadarının açıklamadan geldiği hesaplanabiliyor.
Bulgular sekmesindeki sayılar ise eğitimde kullanılmayan test kümelerinden geliyor.

Kod: [github.com/Zeynwb/kisayol-projesi](https://github.com/Zeynwb/kisayol-projesi) · Zeyneb Akkurt · NLP dersi projesi, 2026
""")
