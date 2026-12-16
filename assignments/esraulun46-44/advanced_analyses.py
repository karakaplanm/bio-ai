#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 Ileri Gen-Hastalik Analizleri (Advanced Gene-Disease Analyses)
-------------------------------------------------------------------------------
 Ders   : Biyolojide Yapay Zeka (Bio-AI)
 Proje  : #6 - Gen-Hastalik Iliskisi  (ileri analiz eklentisi)
 Ogrenci: Esra Ulun
-------------------------------------------------------------------------------
 Bu modul, temel `gene_disease_analyzer.py` arama aracinin uzerine GERCEK VERI
 ve makine ogrenmesi tabanli COK SAYIDA ANALIZ SONUCU ekler:

   A) GERCEK Gen-Hastalik Iliski Skorlari (Open Targets Platform)
      - Open Targets GraphQL API'sinden cekilmis, kanita dayali birliktelik
        (association) skorlari. Her gen icin en guclu hastalik iliskileri.
   B) Hiyerarsik Kumeleme (Hierarchical Clustering / Dendrogram)
      - TF-IDF kozinus uzakliklarindan genlerin biyolojik aileler halinde
        otomatik kumelenmesi.
   C) PCA ile Boyut Indirgeme (2B gorsellestirme)
      - Genlerin anlamsal uzaydaki dagiliminin kategoriye gore renklendirilmesi.
   D) Denetimli Siniflandirma (Supervised ML, Leave-One-Out CV)
      - Yalnizca metinsel ozniteliklerden (TF-IDF) bir genin hangi biyolojik
        sisteme ait oldugunun tahmin edilmesi ve dogruluk olcumu.
   E) Betimsel Istatistikler
      - Kalitim modeli, kromozom konumu ve mutasyon mekanizmasi dagilimlari.

 Ciktilar:
   - advanced_analysis_report.png  (6 panelli ozet gorsel)
   - open_targets_associations.csv (gercek OT iliski skorlari tablosu)
   - Konsola yazilan sayisal sonuclar (siniflandirma dogrulugu vb.)

 Not: Open Targets verileri 2026 yili itibariyle API'den cekilip buraya
 gomulmustur; boylece modul internet baglantisi olmadan tekrar calistirilabilir.
 Egitim amaclidir, klinik karar icin kullanilamaz.
===============================================================================
"""

import csv
from collections import Counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, confusion_matrix
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

from gene_disease_analyzer import GENE_DB, GeneDiseaseAI


# -----------------------------------------------------------------------------
# A. GERCEK VERI: Open Targets Platform gen-hastalik iliski skorlari
#    Kaynak: https://platform.opentargets.org (GraphQL API, associatedDiseases)
#    Her kayit: (hastalik adi, birliktelik skoru 0-1)
# -----------------------------------------------------------------------------
OT_ASSOCIATIONS = {
    "HBB": [("beta thalassemia", 0.842), ("sickle cell disease", 0.813),
            ("dominant beta-thalassemia", 0.790), ("hemoglobin M disease", 0.774),
            ("anemia", 0.773), ("beta-thalassemia HBB/LCRB", 0.768)],
    "CFTR": [("cystic fibrosis", 0.921), ("CBAVD from CFTR mutation", 0.824),
             ("hereditary chronic pancreatitis", 0.718), ("bronchiectasis 1", 0.697),
             ("absence of vas deferens", 0.596), ("bronchiectasis", 0.579)],
    "F8": [("hemophilia A", 0.912), ("hemophilia", 0.728), ("hemophilia B", 0.695),
           ("X-linked thrombophilia (F8)", 0.659), ("hemorrhage", 0.583),
           ("immune system disorder", 0.570)],
    "F9": [("hemophilia B", 0.890), ("hemophilia A", 0.763),
           ("X-linked thrombophilia (F9)", 0.747), ("X-linked warfarin sensitivity", 0.694),
           ("hemorrhage", 0.581), ("venous thromboembolism", 0.540)],
    "DMD": [("Duchenne muscular dystrophy", 0.868), ("Becker muscular dystrophy", 0.825),
            ("dilated cardiomyopathy 3B", 0.786), ("muscular dystrophy", 0.660),
            ("progressive muscular dystrophy", 0.642), ("dilated cardiomyopathy", 0.628)],
    "HTT": [("Huntington disease", 0.690), ("Lopes-Maciel-Rodan syndrome", 0.664),
            ("juvenile Huntington disease", 0.567), ("neurodegenerative disease", 0.508),
            ("neurodevelopmental disorder", 0.370), ("type 2 diabetes mellitus", 0.362)],
    "BRCA1": [("breast cancer", 0.844), ("hereditary breast ovarian cancer", 0.828),
              ("Fanconi anemia group S", 0.817), ("ovarian cancer", 0.811),
              ("breast neoplasm", 0.800), ("familial breast-ovarian cancer 1", 0.799)],
    "TP53": [("Li-Fraumeni syndrome", 0.876), ("hepatocellular carcinoma", 0.797),
             ("head and neck squamous cell carcinoma", 0.777), ("choroid plexus papilloma", 0.766),
             ("colorectal cancer", 0.750), ("basal cell carcinoma 7", 0.740)],
    "LDLR": [("familial hypercholesterolemia 1", 0.877), ("hypercholesterolemia", 0.847),
             ("familial hypercholesterolemia", 0.821), ("coronary artery disorder", 0.763),
             ("homozygous familial hypercholesterolemia", 0.762), ("metabolic disease", 0.745)],
    "PAH": [("phenylketonuria", 0.893), ("hyperphenylalaninemia (BH4 def.)", 0.679),
            ("hereditary disease", 0.553), ("BH4-deficient hyperphenylalaninemia A", 0.538),
            ("primary pulmonary hypertension 1", 0.463), ("perisylvian polymicrogyria", 0.416)],
    "G6PD": [("nonspherocytic hemolytic anemia (G6PD def.)", 0.851), ("anemia (phenotype)", 0.776),
             ("G6PD deficiency", 0.686), ("hereditary disease", 0.535),
             ("infection", 0.488), ("non-autoimmune hemolytic anemia", 0.479)],
    "FMR1": [("fragile X syndrome", 0.803), ("fragile X tremor/ataxia (FXTAS)", 0.665),
             ("premature ovarian failure 1", 0.621), ("intellectual disability", 0.509),
             ("hereditary disease", 0.469), ("type 2 diabetes mellitus", 0.302)],
    "HEXA": [("Tay-Sachs disease", 0.863), ("hereditary disease", 0.541),
             ("Tay-Sachs disease B1 variant", 0.475), ("Tay-Sachs disease AB variant", 0.463),
             ("Tay-Sachs disease juvenile", 0.453), ("GM2 gangliosidosis", 0.376)],
    "MECP2": [("Rett syndrome", 0.882), ("X-linked ID-psychosis-macroorchidism", 0.812),
              ("severe neonatal encephalopathy", 0.792), ("X-linked ID Lubs type", 0.760),
              ("atypical Rett syndrome", 0.730), ("Angelman syndrome", 0.636)],
}

# Mutasyon mekanizmasi taksonomisi (elle derlenmis, mekanizma metninden)
MUTATION_TYPE = {
    "HBB": "Nokta mutasyonu", "CFTR": "Yanlis katlanma (delF508)",
    "F8": "Inversiyon / cesitli", "F9": "Islev kaybi mutasyonu",
    "DMD": "Delesyon (cerceve kaymasi)", "HTT": "Tekrar genislemesi (CAG)",
    "BRCA1": "Islev kaybi mutasyonu", "TP53": "Islev kaybi mutasyonu",
    "LDLR": "Reseptor mutasyonu", "PAH": "Enzim eksikligi",
    "G6PD": "Enzim eksikligi", "FMR1": "Tekrar genislemesi (CGG)",
    "HEXA": "Enzim eksikligi", "MECP2": "Islev kaybi mutasyonu",
}

# Ust (coarse) biyolojik sistem etiketi - denetimli siniflandirma hedefi
SYSTEM_LABEL = {
    "HBB": "Hematoloji", "F8": "Hematoloji", "F9": "Hematoloji", "G6PD": "Hematoloji",
    "BRCA1": "Onkoloji", "TP53": "Onkoloji",
    "DMD": "Noroloji", "HTT": "Noroloji", "FMR1": "Noroloji",
    "HEXA": "Noroloji", "MECP2": "Noroloji",
    "CFTR": "Metabolik/Diger", "LDLR": "Metabolik/Diger", "PAH": "Metabolik/Diger",
}


# -----------------------------------------------------------------------------
# YARDIMCI: Open Targets tablosunu CSV'ye yaz
# -----------------------------------------------------------------------------
def ot_csv_yaz(dosya="open_targets_associations.csv"):
    with open(dosya, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gen", "hastalik", "open_targets_skoru"])
        for gen, kayitlar in OT_ASSOCIATIONS.items():
            for hastalik, skor in kayitlar:
                w.writerow([gen, hastalik, skor])
    print(f" [A] Open Targets iliski tablosu yazildi: {dosya} "
          f"({sum(len(v) for v in OT_ASSOCIATIONS.values())} satir)")


# -----------------------------------------------------------------------------
# ANALIZ A: En guclu gen-hastalik iliskileri (gercek OT skorlari)
# -----------------------------------------------------------------------------
def analiz_ot_en_guclu():
    print("\n" + "=" * 70)
    print(" [A] GERCEK GEN-HASTALIK ILISKILERI (Open Targets, en yuksek skor)")
    print("=" * 70)
    satirlar = []
    for gen, kayitlar in OT_ASSOCIATIONS.items():
        hastalik, skor = kayitlar[0]
        satirlar.append((gen, hastalik, skor))
    satirlar.sort(key=lambda x: x[2], reverse=True)
    for gen, hastalik, skor in satirlar:
        cubuk = "#" * int(round(skor * 30))
        print(f"  {gen:<6} {skor:.3f} {cubuk:<30} {hastalik}")
    return satirlar


# -----------------------------------------------------------------------------
# ANALIZ D: Denetimli siniflandirma (TF-IDF -> biyolojik sistem), LOO-CV
# -----------------------------------------------------------------------------
def analiz_siniflandirma(ai):
    print("\n" + "=" * 70)
    print(" [D] DENETIMLI SINIFLANDIRMA - Metinden biyolojik sistem tahmini")
    print("     Model: Multinomial Naive Bayes | Dogrulama: Leave-One-Out CV")
    print("=" * 70)

    X = ai.matrix.toarray()
    genler = ai.gene_ids
    y = np.array([SYSTEM_LABEL[g] for g in genler])

    loo = LeaveOneOut()
    tahminler = np.empty(len(y), dtype=object)
    for egit_idx, test_idx in loo.split(X):
        clf = MultinomialNB(alpha=0.1)
        clf.fit(X[egit_idx], y[egit_idx])
        tahminler[test_idx[0]] = clf.predict(X[test_idx])[0]

    dogruluk = accuracy_score(y, tahminler)
    print(f"\n  Leave-One-Out dogruluk: {dogruluk*100:.1f}% "
          f"({int(dogruluk*len(y))}/{len(y)} dogru)")
    print("\n  Gen bazinda tahminler:")
    for g, gercek, tahmin in zip(genler, y, tahminler):
        isaret = "OK " if gercek == tahmin else "!! "
        print(f"   {isaret}{g:<6} gercek={gercek:<16} tahmin={tahmin}")

    etiketler = sorted(set(y))
    cm = confusion_matrix(y, tahminler, labels=etiketler)
    return dogruluk, etiketler, cm, y, tahminler


# -----------------------------------------------------------------------------
# ANALIZ E: Betimsel istatistikler
# -----------------------------------------------------------------------------
def analiz_istatistik():
    print("\n" + "=" * 70)
    print(" [E] BETIMSEL ISTATISTIKLER")
    print("=" * 70)

    kalitim = Counter(g["kalitim"] for g in GENE_DB.values())
    mekanizma = Counter(MUTATION_TYPE.values())

    def kromozom_tipi(konum):
        return "X kromozomu" if konum.startswith("X") else "Otozom"
    krom = Counter(kromozom_tipi(g["kromozom"]) for g in GENE_DB.values())

    print("\n  Kalitim modeli dagilimi:")
    for k, v in kalitim.most_common():
        print(f"    {k:<24} {v}")
    print("\n  Kromozom tipi:")
    for k, v in krom.most_common():
        print(f"    {k:<24} {v}")
    print("\n  Mutasyon mekanizmasi:")
    for k, v in mekanizma.most_common():
        print(f"    {k:<28} {v}")
    return kalitim, krom, mekanizma


# -----------------------------------------------------------------------------
# GORSELLESTIRME: 6 panelli ozet rapor
# -----------------------------------------------------------------------------
def rapor_gorseli(ai, ot_siralama, clf_sonuc, istatistik,
                  dosya="advanced_analysis_report.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(" ! matplotlib bulunamadi; gorsel atlandi.")
        return None

    genler = ai.gene_ids
    kategori_renk = {}
    palet = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, sl in enumerate(sorted(set(SYSTEM_LABEL.values()))):
        kategori_renk[sl] = palet[i]

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Gen-Hastalik Iliskisi: Ileri Analiz Raporu (Esra Ulun)",
                 fontsize=16, fontweight="bold")

    # --- Panel A: OT en guclu iliski skorlari ---
    ax = axes[0, 0]
    gns = [r[0] for r in ot_siralama][::-1]
    skr = [r[2] for r in ot_siralama][::-1]
    renkler = [kategori_renk[SYSTEM_LABEL[g]] for g in gns]
    ax.barh(gns, skr, color=renkler)
    for i, (g, s) in enumerate(zip(gns, skr)):
        ax.text(s + 0.01, i, f"{s:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_title("A) En Guclu Gen-Hastalik Iliskisi\n(Open Targets skoru)", fontsize=11)
    ax.set_xlabel("Birliktelik skoru (0-1)")

    # --- Panel B: Hiyerarsik kumeleme dendrogrami ---
    ax = axes[0, 1]
    uzaklik = 1.0 - ai.similarity
    np.fill_diagonal(uzaklik, 0.0)
    uzaklik = (uzaklik + uzaklik.T) / 2.0
    Z = linkage(squareform(uzaklik, checks=False), method="average")
    dendrogram(Z, labels=genler, ax=ax, leaf_font_size=9,
               color_threshold=0.7 * max(Z[:, 2]))
    ax.set_title("B) Hiyerarsik Kumeleme\n(TF-IDF kozinus uzakligi)", fontsize=11)
    ax.set_ylabel("Uzaklik")

    # --- Panel C: PCA 2B projeksiyon ---
    ax = axes[0, 2]
    X = ai.matrix.toarray()
    coords = PCA(n_components=2, random_state=0).fit_transform(X)
    for sl in sorted(set(SYSTEM_LABEL.values())):
        idx = [i for i, g in enumerate(genler) if SYSTEM_LABEL[g] == sl]
        ax.scatter(coords[idx, 0], coords[idx, 1], s=90,
                   color=kategori_renk[sl], label=sl, edgecolors="k", linewidths=0.5)
    for i, g in enumerate(genler):
        ax.annotate(g, (coords[i, 0], coords[i, 1]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_title("C) PCA Projeksiyonu\n(anlamsal uzay, sisteme gore renk)", fontsize=11)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.legend(fontsize=7, loc="best")

    # --- Panel D: Siniflandirma karisiklik matrisi ---
    ax = axes[1, 0]
    dogruluk, etiketler, cm, _, _ = clf_sonuc
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(etiketler))); ax.set_yticks(range(len(etiketler)))
    ax.set_xticklabels(etiketler, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(etiketler, fontsize=8)
    for i in range(len(etiketler)):
        for j in range(len(etiketler)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    ax.set_title(f"D) Siniflandirma Karisiklik Matrisi\nLOO dogruluk: {dogruluk*100:.0f}%",
                 fontsize=11)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek")

    # --- Panel E: Kalitim modeli dagilimi ---
    ax = axes[1, 1]
    kalitim, krom, mekanizma = istatistik
    kl = list(kalitim.keys()); kv = list(kalitim.values())
    ax.bar(range(len(kl)), kv, color="#4C72B0")
    ax.set_xticks(range(len(kl)))
    ax.set_xticklabels(kl, rotation=30, ha="right", fontsize=8)
    ax.set_title("E) Kalitim Modeli Dagilimi", fontsize=11)
    ax.set_ylabel("Gen sayisi")

    # --- Panel F: Mutasyon mekanizmasi dagilimi ---
    ax = axes[1, 2]
    ml = list(mekanizma.keys()); mv = list(mekanizma.values())
    sira = np.argsort(mv)
    ml = [ml[i] for i in sira]; mv = [mv[i] for i in sira]
    ax.barh(range(len(ml)), mv, color="#C44E52")
    ax.set_yticks(range(len(ml)))
    ax.set_yticklabels(ml, fontsize=8)
    ax.set_title("F) Mutasyon Mekanizmasi Dagilimi", fontsize=11)
    ax.set_xlabel("Gen sayisi")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(dosya, dpi=150)
    plt.close(fig)
    print(f"\n [GORSEL] 6 panelli rapor kaydedildi: {dosya}")
    return dosya


# -----------------------------------------------------------------------------
# ANA AKIS
# -----------------------------------------------------------------------------
def main():
    print("#" * 70)
    print("#  ILERI GEN-HASTALIK ANALIZLERI")
    print("#" * 70)

    ai = GeneDiseaseAI(GENE_DB)

    ot_csv_yaz()
    ot_siralama = analiz_ot_en_guclu()
    clf_sonuc = analiz_siniflandirma(ai)
    istatistik = analiz_istatistik()
    rapor_gorseli(ai, ot_siralama, clf_sonuc, istatistik)

    print("\n Tum ileri analizler tamamlandi.\n")


if __name__ == "__main__":
    main()
