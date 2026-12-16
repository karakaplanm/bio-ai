#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 Gen -> Hastalik -> Ilac Zinciri (Gene -> Disease -> Drug Chain)
-------------------------------------------------------------------------------
 Ders   : Biyolojide Yapay Zeka (Bio-AI)
 Proje  : #6 - Gen-Hastalik Iliskisi  (gen-hastalik-ilac zinciri eklentisi)
 Ogrenci: Esra Ulun
-------------------------------------------------------------------------------
 Bu modul, her gen icin BIYOLOJIK ZINCIRI tamamlar:

        GEN  ---->  HASTALIK  ---->  HEDEFLI ILAC (klinik asama)

 Yani "bu gen bozuldugunda hangi hastalik olur ve bu hedefe yonelik hangi
 ilaclar gelistirilmistir?" sorusunu yanitlar.

 Veri kaynagi:
   Open Targets Platform (drugAndClinicalCandidates) + ChEMBL.
   Yalnizca ILGILI geni DOGRUDAN hedefleyen, ana hastalikla eslesen ilaclar
   elle secilmistir (klinik calismalardaki alakasiz endikasyonlar ayiklanmistir).
   Veriler 2026 itibariyle API'den cekilip gomulmustur; modul internet
   gerektirmez. Egitim amaclidir, klinik/tedavi karari icin kullanilamaz.
===============================================================================
"""

import csv
from collections import Counter

# -----------------------------------------------------------------------------
# GERCEK VERI: gen -> (ilac, modalite, hedef hastalik, klinik asama)
#   Asama etiketleri: "Onayli", "Faz 3", "Faz 2", "Geri cekildi"
#   (Open Targets APPROVAL/PHASE_4 -> Onayli; WITHDRAWAL -> Geri cekildi)
# -----------------------------------------------------------------------------
GENE_DRUG_CHAIN = {
    "HBB": [
        ("Lovotibeglogene autotemcel", "Gen tedavisi", "Orak hucre hastaligi", "Onayli"),
        ("Betibeglogene autotemcel", "Gen tedavisi", "Beta-talasemi", "Onayli"),
        ("Voxelotor", "Kucuk molekul", "Orak hucre hastaligi", "Geri cekildi"),
    ],
    "CFTR": [
        ("Ivacaftor", "Kucuk molekul (potansiyator)", "Kistik fibroz", "Onayli"),
        ("Lumacaftor", "Kucuk molekul (korektor)", "Kistik fibroz", "Onayli"),
        ("Elexacaftor", "Kucuk molekul (korektor)", "Kistik fibroz", "Onayli"),
    ],
    "F8": [
        ("Efanesoctocog alfa", "Protein (rFVIII)", "Hemofili A", "Onayli"),
        ("Turoctocog alfa", "Protein (rFVIII)", "Hemofili A", "Onayli"),
        ("Giroctocogene fitelparvovec", "Gen tedavisi", "Hemofili A", "Faz 3"),
    ],
    "F9": [
        ("Etranacogene dezaparvovec", "Gen tedavisi", "Hemofili B", "Onayli"),
        ("Nonacog beta pegol", "Protein (rFIX)", "Hemofili B", "Onayli"),
        ("Eftrenonacog alfa", "Protein (rFIX)", "Hemofili B", "Onayli"),
    ],
    "DMD": [
        ("Delandistrogene moxeparvovec", "Gen tedavisi", "Duchenne MD", "Onayli"),
        ("Eteplirsen", "Oligonukleotit (ekzon atlama)", "Duchenne MD", "Onayli"),
        ("Casimersen", "Oligonukleotit (ekzon atlama)", "Duchenne MD", "Onayli"),
    ],
    "TP53": [
        ("Eprenetapopt", "Kucuk molekul (p53 restorasyonu)", "Miyelodisplastik sendrom", "Faz 3"),
        ("Idasanutlin", "Kucuk molekul (MDM2 inhibitoru)", "Akut miyeloid losemi", "Faz 3"),
        ("Navtemadlin", "Kucuk molekul (MDM2 inhibitoru)", "Miyelofibroz", "Faz 3"),
    ],
    "HTT": [
        ("Tominersen", "Oligonukleotit (antisens)", "Huntington hastaligi", "Faz 3"),
    ],
    "PAH": [
        ("Sapropterin", "Kucuk molekul (BH4 kofaktoru)", "Fenilketonuri", "Onayli"),
    ],
}

# Geni DOGRUDAN hedefleyen onayli ilac bulunmayan genler (durust not)
NO_DIRECT_DRUG = {
    "BRCA1": "Tedavi PARP inhibitorleri (olaparib vb.) ile saglanir; hedef PARP enzimi, BRCA1 degil (sentetik oldurumluk).",
    "LDLR": "Tedavi statinler (hedef HMGCR) ve PCSK9 inhibitorleri (hedef PCSK9) uzerinden; LDLR dogrudan hedeflenmez.",
    "G6PD": "Dogrudan hedefli ilac yok; yonetim tetikleyicilerden (bazi ilac/bakla) kacinma ve destek tedavisidir.",
    "FMR1": "Onaylanmis hedefe yonelik ilac yok; destekleyici ve semptomatik tedavi uygulanir.",
    "HEXA": "Onaylanmis hedefe yonelik ilac yok; arastirma asamasinda enzim/gen tedavileri vardir.",
    "MECP2": "Onaylanmis hedefe yonelik ilac yok (trofinetid dolayli etkilidir); destek tedavisi esastir.",
}

ASAMA_RENK = {
    "Onayli": "#2E7D32",        # yesil
    "Faz 3": "#F9A825",         # turuncu
    "Faz 2": "#FBC02D",         # sari
    "Geri cekildi": "#9E9E9E",  # gri
}
ASAMA_SIRA = {"Onayli": 3, "Faz 3": 2, "Faz 2": 1, "Geri cekildi": 0}


# -----------------------------------------------------------------------------
# CSV cikti
# -----------------------------------------------------------------------------
def zincir_csv_yaz(dosya="gene_disease_drug_chain.csv"):
    with open(dosya, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gen", "hastalik", "ilac", "modalite", "klinik_asama"])
        for gen, kayitlar in GENE_DRUG_CHAIN.items():
            for ilac, modalite, hastalik, asama in kayitlar:
                w.writerow([gen, hastalik, ilac, modalite, asama])
    n = sum(len(v) for v in GENE_DRUG_CHAIN.values())
    print(f" [CSV] Gen-hastalik-ilac zinciri yazildi: {dosya} ({n} ilac kaydi)")


# -----------------------------------------------------------------------------
# Metinsel zincir ciktisi
# -----------------------------------------------------------------------------
def zincir_yazdir():
    print("\n" + "=" * 74)
    print(" GEN  ->  HASTALIK  ->  HEDEFLI ILAC  (klinik asama)")
    print("=" * 74)
    for gen, kayitlar in GENE_DRUG_CHAIN.items():
        hastaliklar = sorted({k[2] for k in kayitlar})
        print(f"\n  {gen}  ->  {', '.join(hastaliklar)}")
        for ilac, modalite, hastalik, asama in kayitlar:
            print(f"        -> {ilac:<32} [{asama:<12}] {modalite}")

    print("\n" + "-" * 74)
    print(" DOGRUDAN HEDEFLI ONAYLI ILACI OLMAYAN GENLER")
    print("-" * 74)
    for gen, not_ in NO_DIRECT_DRUG.items():
        print(f"  {gen}: {not_}")


# -----------------------------------------------------------------------------
# GORSEL 1: Uc sutunlu zincir diyagrami (gen -> hastalik -> ilac)
# -----------------------------------------------------------------------------
def zincir_diyagrami(dosya="gene_disease_drug_chain.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        print(" ! matplotlib bulunamadi; diyagram atlandi.")
        return None

    # Satirlari (gen, hastalik, ilac, asama) duzine olarak ac.
    # Ayni hastaligin satirlari bitisik olsun ki hastalik etiketleri cakismasin.
    satirlar = []
    for gen, kayitlar in GENE_DRUG_CHAIN.items():
        for ilac, modalite, hastalik, asama in sorted(kayitlar, key=lambda k: k[2]):
            satirlar.append((gen, hastalik, ilac, asama))

    n = len(satirlar)
    ys = list(range(n, 0, -1))  # yukaridan asagiya

    # Gen ve hastalik dugumlerinin y konumu = ait olduklari satirlarin ortalamasi
    def ortalama_y(anahtar_idx, deger):
        idxs = [ys[i] for i, s in enumerate(satirlar) if s[anahtar_idx] == deger]
        return sum(idxs) / len(idxs)

    gen_y, has_y = {}, {}
    for s in satirlar:
        gen_y.setdefault(s[0], ortalama_y(0, s[0]))
    # hastalik dugumunu gen+hastalik cifti olarak ayristir (ayni hastalik adi
    # farkli genlerde cakismasin)
    for s in satirlar:
        key = (s[0], s[1])
        if key not in has_y:
            idxs = [ys[i] for i, t in enumerate(satirlar) if (t[0], t[1]) == key]
            has_y[key] = sum(idxs) / len(idxs)

    fig, ax = plt.subplots(figsize=(14, 0.52 * n + 2.2))
    x_gen, x_has, x_ilac = 0.0, 1.0, 2.0

    # Kenarlar: gen -> hastalik
    for (g, h), yh in has_y.items():
        ax.plot([x_gen + 0.18, x_has - 0.02], [gen_y[g], yh],
                color="#B0BEC5", lw=1.2, zorder=1)
    # Kenarlar: hastalik -> ilac
    for i, (g, h, ilac, asama) in enumerate(satirlar):
        ax.plot([x_has + 0.02, x_ilac - 0.02], [has_y[(g, h)], ys[i]],
                color=ASAMA_RENK.get(asama, "#B0BEC5"), lw=1.8, zorder=1)

    # Dugumler: genler
    for g, y in gen_y.items():
        ax.scatter(x_gen, y, s=620, color="#1565C0", zorder=3, edgecolors="k")
        ax.text(x_gen, y, g, ha="center", va="center", color="white",
                fontsize=8, fontweight="bold", zorder=4)
    # Dugumler: hastaliklar
    for (g, h), y in has_y.items():
        ax.text(x_has, y, h, ha="center", va="center", fontsize=7.5, zorder=4,
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFF3E0", ec="#FB8C00"))
    # Dugumler: ilaclar
    for i, (g, h, ilac, asama) in enumerate(satirlar):
        ax.text(x_ilac + 0.03, ys[i], ilac, ha="left", va="center", fontsize=8,
                zorder=4,
                bbox=dict(boxstyle="round,pad=0.25",
                          fc=ASAMA_RENK.get(asama, "#ECEFF1"), ec="none", alpha=0.85),
                color="white" if asama != "Faz 2" else "black")

    # Sutun basliklari
    ax.text(x_gen, n + 1, "GEN", ha="center", fontsize=12, fontweight="bold", color="#1565C0")
    ax.text(x_has, n + 1, "HASTALIK", ha="center", fontsize=12, fontweight="bold", color="#FB8C00")
    ax.text(x_ilac + 0.3, n + 1, "HEDEFLI ILAC", ha="center", fontsize=12, fontweight="bold", color="#2E7D32")

    # Efsane (klinik asama)
    efsane = [Line2D([0], [0], color=c, lw=4, label=a) for a, c in ASAMA_RENK.items()]
    ax.legend(handles=efsane, title="Klinik asama", loc="lower center",
              ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.06))

    ax.set_xlim(-0.35, 3.4)
    ax.set_ylim(0, n + 1.8)
    ax.axis("off")
    ax.set_title("Gen -> Hastalik -> Ilac Zinciri (gercek veri: Open Targets / ChEMBL)",
                 fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(dosya, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f" [GORSEL] Zincir diyagrami kaydedildi: {dosya}")
    return dosya


# -----------------------------------------------------------------------------
# GORSEL 2: Tedavi modalitesi ve klinik asama ozetleri
# -----------------------------------------------------------------------------
def modalite_analizi(dosya="drug_modality_report.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(" ! matplotlib bulunamadi; modalite grafigi atlandi.")
        return None

    def modalite_sinifi(m):
        m = m.lower()
        if "gen tedavisi" in m: return "Gen tedavisi"
        if "oligonukleotit" in m: return "Oligonukleotit"
        if "protein" in m: return "Protein / rekombinant faktor"
        if "kucuk molekul" in m: return "Kucuk molekul"
        if "antibody" in m or "antikor" in m: return "Antikor"
        return "Diger"

    modalite = Counter()
    asama = Counter()
    for kayitlar in GENE_DRUG_CHAIN.values():
        for ilac, m, hastalik, a in kayitlar:
            modalite[modalite_sinifi(m)] += 1
            asama[a] += 1

    print("\n [ANALIZ] Tedavi modalitesi dagilimi:")
    for k, v in modalite.most_common():
        print(f"    {k:<30} {v}")
    print(" [ANALIZ] Klinik asama dagilimi:")
    for k, v in sorted(asama.items(), key=lambda x: -ASAMA_SIRA.get(x[0], 0)):
        print(f"    {k:<30} {v}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Modalite
    ml = list(modalite.keys()); mv = list(modalite.values())
    sira = sorted(range(len(mv)), key=lambda i: mv[i])
    ml = [ml[i] for i in sira]; mv = [mv[i] for i in sira]
    ax1.barh(ml, mv, color="#5E35B1")
    for i, v in enumerate(mv):
        ax1.text(v + 0.05, i, str(v), va="center", fontsize=9)
    ax1.set_title("Tedavi Modalitesi Dagilimi\n(gen-hastalik-ilac zinciri)", fontsize=11)
    ax1.set_xlabel("Ilac sayisi")

    # Asama
    al = sorted(asama.keys(), key=lambda a: ASAMA_SIRA.get(a, 0))
    av = [asama[a] for a in al]
    ax2.bar(al, av, color=[ASAMA_RENK.get(a, "#90A4AE") for a in al])
    for i, v in enumerate(av):
        ax2.text(i, v + 0.05, str(v), ha="center", fontsize=9)
    ax2.set_title("Klinik Gelistirme Asamasi Dagilimi", fontsize=11)
    ax2.set_ylabel("Ilac sayisi")

    fig.tight_layout()
    fig.savefig(dosya, dpi=150)
    plt.close(fig)
    print(f" [GORSEL] Modalite/asama ozeti kaydedildi: {dosya}")
    return dosya


# -----------------------------------------------------------------------------
# ANA AKIS
# -----------------------------------------------------------------------------
def main():
    print("#" * 74)
    print("#  GEN -> HASTALIK -> ILAC ZINCIRI")
    print("#" * 74)

    zincir_csv_yaz()
    zincir_yazdir()
    print()
    zincir_diyagrami()
    modalite_analizi()
    print("\n Zincir analizi tamamlandi.\n")


if __name__ == "__main__":
    main()
