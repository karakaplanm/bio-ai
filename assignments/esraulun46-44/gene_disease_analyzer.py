#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 Yapay Zeka ile Gen-Hastalik Iliskisi Analizi
 (AI-Powered Gene-Disease Relationship Analysis)
-------------------------------------------------------------------------------
 Ders   : Biyolojide Yapay Zeka (Artificial Intelligence in Biology - Bio-AI)
 Proje  : #6 - Gen-Hastalik Iliskisi (Cok Kolay)
 Ogrenci: Esra Ulun
-------------------------------------------------------------------------------
 Amac:
   Kullanici bir gen secer. Sistem bu genin:
     1) Hangi hastaliklarla iliskili oldugunu,
     2) Biyolojik gorevini (fonksiyonunu),
     3) Ilgili molekuler mekanizmalari,
     4) Kalitim modelini ve kromozom konumunu
   gosterir.

 Yapay Zeka Gorevi (Gene-Disease Relationship Analysis):
   Her gen; fonksiyonu, iliskili hastaliklari ve mekanizmalarini birlestiren
   bir "biyolojik metin belgesi" olarak temsil edilir. Bu belgeler
   TF-IDF vektorlerine donusturulur ve genler arasi KOZINUS BENZERLIGI
   (cosine similarity) hesaplanir. Boylece:
     * Secilen bir gene "biyolojik olarak en benzer" genler siralanir
       (ortak mekanizma / hastalik kategorisi cikarimi),
     * Serbest metin sorgusu (orn. "kanan bozuklugu", "akciger")
       ile en ilgili genler bulunabilir (anlamsal arama).
   Bu, denetimsiz (unsupervised) klasik bir NLP / bilgi-geri-getirme
   yaklasimidir ve harici internet baglantisi gerektirmez.
===============================================================================
"""

import sys
import textwrap

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------------------------------------------------
# 1. BILGI TABANI (Curated Gene Knowledge Base)
#    Veriler guncel tibbi genetik kaynaklarindan (OMIM, Ensembl, UniProt)
#    derlenmistir. Egitim amaclidir; klinik karar icin kullanilmaz.
# -----------------------------------------------------------------------------
GENE_DB = {
    "HBB": {
        "ad": "Hemoglobin Beta Zinciri (Beta-globin)",
        "protein": "Hemoglobin beta alt birimi",
        "kromozom": "11p15.4",
        "kalitim": "Otozomal resesif",
        "gorev": (
            "Eritrositlerde oksijen tasiyan hemoglobin molekulunun beta "
            "globin zincirini kodlar. Iki alfa ve iki beta zinciri bir araya "
            "gelerek fonksiyonel hemoglobin A (HbA) tetramerini olusturur."
        ),
        "hastaliklar": ["Orak hucre anemisi", "Beta-talasemi", "HbC hastaligi"],
        "mekanizma": (
            "Tek nukleotid mutasyonu (GAG->GTG, Glu6Val) beta zincirinde "
            "anormal HbS uretir; dusuk oksijende hemoglobin polimerlesir ve "
            "eritrositler orak seklini alir, tikaniklik ve hemoliz olur. "
            "Beta-talasemide ise beta zinciri uretimi azalir/durur, "
            "zincir dengesizligi ve ineffektif eritropoez gorulur."
        ),
        "kategori": "Hematoloji / kan hastaligi",
    },
    "CFTR": {
        "ad": "Kistik Fibroz Transmembran Iletkenlik Regulatoru",
        "protein": "CFTR klor iyon kanali (ABC tasiyici ailesi)",
        "kromozom": "7q31.2",
        "kalitim": "Otozomal resesif",
        "gorev": (
            "Epitel hucre zarinda cAMP ile duzenlenen bir klor (ve bikarbonat) "
            "kanalidir. Mukus ve salgilarin su-tuz dengesini ayarlayarak "
            "akiskanligini korur."
        ),
        "hastaliklar": ["Kistik fibroz", "Konjenital bilateral vaz deferens yoklugu"],
        "mekanizma": (
            "En sik mutasyon olan F508del, proteinin yanlis katlanmasina ve "
            "hucre yuzeyine ulasamadan yikilmasina yol acar. Klor tasinimi "
            "bozulunca salgilar koyulasir; akcigerde tekrarlayan enfeksiyon, "
            "pankreas yetmezligi ve sindirim sorunlari gelisir."
        ),
        "kategori": "Solunum / metabolik kanal hastaligi",
    },
    "F8": {
        "ad": "Pihtilasma Faktoru VIII",
        "protein": "Koagulasyon faktoru VIII (anti-hemofilik faktor)",
        "kromozom": "Xq28",
        "kalitim": "X'e bagli resesif",
        "gorev": (
            "Kan pihtilasma kaskadinda faktor IXa icin kofaktor olarak gorev "
            "yapar; faktor X'in aktivasyonunu hizlandirarak trombin ve "
            "fibrin olusumunu saglar."
        ),
        "hastaliklar": ["Hemofili A"],
        "mekanizma": (
            "F8 genindeki mutasyonlar (ozellikle intron 22 inversiyonu) "
            "faktor VIII eksikligine veya islevsizligine yol acar. Pihtilasma "
            "kaskadi yavaslar; eklem ici ve kas ici uzamis kanamalar gorulur."
        ),
        "kategori": "Hematoloji / kanama bozuklugu",
    },
    "F9": {
        "ad": "Pihtilasma Faktoru IX",
        "protein": "Koagulasyon faktoru IX (Christmas faktoru)",
        "kromozom": "Xq27.1",
        "kalitim": "X'e bagli resesif",
        "gorev": (
            "K vitaminine bagimli bir serin proteazdir; aktif formu (IXa), "
            "faktor VIII ile birlikte faktor X'i aktive ederek pihtilasmayi "
            "surdurur."
        ),
        "hastaliklar": ["Hemofili B"],
        "mekanizma": (
            "F9 mutasyonlari faktor IX uretimini/islevini azaltir. Klinik "
            "tablo Hemofili A'ya benzer: uzamis kanama ve hemartroz."
        ),
        "kategori": "Hematoloji / kanama bozuklugu",
    },
    "DMD": {
        "ad": "Distrofin",
        "protein": "Distrofin (sitoskeletal baglanti proteini)",
        "kromozom": "Xp21.2-p21.1",
        "kalitim": "X'e bagli resesif",
        "gorev": (
            "Kas lifi zarini (sarkolemma) hucre iskeletine ve hucre disi "
            "matrikse baglayan buyuk yapisal proteindir; kasilma sirasinda "
            "zar butunlugunu korur."
        ),
        "hastaliklar": ["Duchenne musküler distrofi", "Becker musküler distrofi"],
        "mekanizma": (
            "Cerceve kaymasina yol acan delesyonlar distrofini tamamen yok "
            "eder (Duchenne); cerceveyi koruyan mutasyonlar kismi islevli "
            "protein birakir (Becker, daha hafif). Distrofin yoklugunda kas "
            "lifleri tekrarlayan hasarla yikilir ve bagla/yagla yer degistirir."
        ),
        "kategori": "Noromuskuler hastalik",
    },
    "HTT": {
        "ad": "Huntingtin",
        "protein": "Huntingtin proteini",
        "kromozom": "4p16.3",
        "kalitim": "Otozomal dominant",
        "gorev": (
            "Norbonlerde vezikul tasinimi, aksonal transport ve hucre sagkalimi "
            "sinyallerinde rol oynayan bir iskele proteinidir."
        ),
        "hastaliklar": ["Huntington hastaligi"],
        "mekanizma": (
            "1. ekzondaki CAG tekrar dizisinin anormal uzamasi (>36 tekrar) "
            "uzun poliglutamin kuyruklu toksik protein uretir. Bu protein "
            "birikerek striatum norbonlerini oldurur; istemsiz hareketler "
            "(kore), bilissel ve psikiyatrik bozulma gorulur."
        ),
        "kategori": "Norodejeneratif hastalik",
    },
    "BRCA1": {
        "ad": "Meme Kanseri Tip 1 Duyarlilik Proteini",
        "protein": "BRCA1 (E3 ubikitin ligaz / DNA onarim faktoru)",
        "kromozom": "17q21.31",
        "kalitim": "Otozomal dominant (tumor baskilayici)",
        "gorev": (
            "Cift zincir DNA kirilmalarinin homolog rekombinasyonla hatasiz "
            "onarilmasini saglar; hucre dongusu kontrol noktalarini duzenler "
            "ve genom butunlugunu korur."
        ),
        "hastaliklar": ["Kalitsal meme kanseri", "Yumurtalik (over) kanseri"],
        "mekanizma": (
            "Germ hattindaki islev kaybi mutasyonlari DNA onarimini bozar. "
            "Ikinci alelin de kaybiyla (Knudson iki-vurus) hucreler mutasyon "
            "biriktirir ve kansere donusur."
        ),
        "kategori": "Onkoloji / tumor baskilayici",
    },
    "TP53": {
        "ad": "Tumor Proteini P53 (Genomun Bekcisi)",
        "protein": "p53 transkripsiyon faktoru",
        "kromozom": "17p13.1",
        "kalitim": "Otozomal dominant (Li-Fraumeni)",
        "gorev": (
            "DNA hasarinda hucre dongusunu durduran, onarimi tetikleyen veya "
            "onarilamayan hucreyi apoptoza goturen ana tumor baskilayici "
            "transkripsiyon faktorudur."
        ),
        "hastaliklar": ["Li-Fraumeni sendromu", "Cok sayida kanser turu"],
        "mekanizma": (
            "p53'un mutasyonu hasarli hucrelerin cogalmasini durduramaz; "
            "kontrolsuz bolunme ve genom karararsizligi kansere zemin "
            "hazirlar. Insan kanserlerinin yaklasik yarisinda TP53 mutasyonu "
            "bulunur."
        ),
        "kategori": "Onkoloji / tumor baskilayici",
    },
    "LDLR": {
        "ad": "Dusuk Yogunluklu Lipoprotein Reseptoru",
        "protein": "LDL reseptoru",
        "kromozom": "19p13.2",
        "kalitim": "Otozomal dominant",
        "gorev": (
            "Karaciger basta olmak uzere hucrelerin kandan LDL-kolesterolu "
            "reseptor araciligiyla iceri almasini (endositoz) saglar; kan "
            "kolesterol duzeyini duzenler."
        ),
        "hastaliklar": ["Ailesel hiperkolesterolemi"],
        "mekanizma": (
            "Reseptor mutasyonlari LDL'nin kandan temizlenmesini bozar; "
            "kan kolesterolu erken yaslardan yukselir, damar sertligi ve "
            "erken koroner kalp hastaligi riski artar."
        ),
        "kategori": "Metabolik / kardiyovaskuler",
    },
    "PAH": {
        "ad": "Fenilalanin Hidroksilaz",
        "protein": "Fenilalanin hidroksilaz enzimi",
        "kromozom": "12q23.2",
        "kalitim": "Otozomal resesif",
        "gorev": (
            "Fenilalanin aminoasidini tirozine ceviren karaciger enzimidir; "
            "aminoasit metabolizmasinin kilit basamagini yurutur."
        ),
        "hastaliklar": ["Fenilketonuri (PKU)"],
        "mekanizma": (
            "Enzim eksikligi fenilalaninin kanda ve beyinde birikmesine yol "
            "acar; tedavi edilmezse beyin gelisimini bozar ve zihinsel "
            "engele neden olur. Diyetle fenilalanin kisitlanarak onlenebilir."
        ),
        "kategori": "Metabolik enzim hastaligi",
    },
    "G6PD": {
        "ad": "Glukoz-6-Fosfat Dehidrogenaz",
        "protein": "G6PD enzimi",
        "kromozom": "Xq28",
        "kalitim": "X'e bagli resesif",
        "gorev": (
            "Pentoz fosfat yolunun ilk enziminidir; NADPH ureterek "
            "eritrositleri oksidatif strese karsi korur."
        ),
        "hastaliklar": ["G6PD eksikligi", "Favizm", "Hemolitik anemi"],
        "mekanizma": (
            "Enzim eksikliginde NADPH azalir; bakla, bazi ilaclar veya "
            "enfeksiyon gibi oksidatif tetikleyiciler eritrositlerde hasara "
            "ve ani hemolize (hemolitik anemi) yol acar."
        ),
        "kategori": "Hematoloji / metabolik enzim",
    },
    "FMR1": {
        "ad": "Frajil X Zihinsel Gerilik 1 Proteini",
        "protein": "FMRP (RNA baglayici protein)",
        "kromozom": "Xq27.3",
        "kalitim": "X'e bagli (tekrar genisleme)",
        "gorev": (
            "Norbonlarda sinaptik proteinlerin mRNA tasinimini ve cevirisini "
            "duzenler; sinaps gelisimi ve ogrenme icin gereklidir."
        ),
        "hastaliklar": ["Frajil X sendromu", "FXTAS (tremor/ataksi sendromu)"],
        "mekanizma": (
            "Promotor bolgesindeki CGG tekrarinin asiri uzamasi (>200) geni "
            "susturur (metilasyon); FMRP uretilmez, sinaptik duzenleme "
            "bozulur. Kalitsal zihinsel engelin en sik tek-gen nedenidir."
        ),
        "kategori": "Norogelisimsel hastalik",
    },
    "HEXA": {
        "ad": "Hekzozaminidaz A (Alfa Alt Birimi)",
        "protein": "Lizozomal hekzozaminidaz A enzimi",
        "kromozom": "15q23",
        "kalitim": "Otozomal resesif",
        "gorev": (
            "Lizozomlarda GM2 gangliozidini parcalayan enzimin alfa alt "
            "birimini kodlar; sinir hucrelerinde lipid yikiminda gorev alir."
        ),
        "hastaliklar": ["Tay-Sachs hastaligi", "GM2 gangliozidozu"],
        "mekanizma": (
            "Enzim eksikliginde GM2 gangliozidi norbonlarda birikir; "
            "ilerleyici norodejenerasyon, kas gucsuzlugu ve erken olumle "
            "sonuclanir."
        ),
        "kategori": "Lizozomal depo hastaligi",
    },
    "MECP2": {
        "ad": "Metil-CpG Baglayan Protein 2",
        "protein": "MeCP2 transkripsiyon duzenleyicisi",
        "kromozom": "Xq28",
        "kalitim": "X'e bagli dominant",
        "gorev": (
            "Metillenmis DNA'ya baglanarak gen ifadesini (ozellikle beyinde) "
            "acip kapatan epigenetik bir duzenleyicidir; norbon olgunlasmasi "
            "icin gereklidir."
        ),
        "hastaliklar": ["Rett sendromu"],
        "mekanizma": (
            "Islev kaybi mutasyonlari norbonlarda gen duzenlemesini bozar; "
            "genellikle kiz cocuklarinda normal gelisimin ardindan gerileme, "
            "el becerisi kaybi ve hareket bozuklugu gorulur."
        ),
        "kategori": "Norogelisimsel / epigenetik hastalik",
    },
}


# -----------------------------------------------------------------------------
# 2. YAPAY ZEKA MOTORU: TF-IDF + Kozinus Benzerligi
# -----------------------------------------------------------------------------
class GeneDiseaseAI:
    """
    Her geni biyolojik bir metin belgesine donusturur, TF-IDF ile vektorler
    ve genler arasi anlamsal benzerligi (cosine similarity) hesaplar.
    """

    def __init__(self, gene_db):
        self.gene_db = gene_db
        self.gene_ids = list(gene_db.keys())
        self.documents = [self._gene_to_document(g) for g in self.gene_ids]

        # Turkce icin basit, kucuk bir "stop word" listesi
        self.stop_words = [
            "ve", "ile", "bir", "bu", "icin", "olarak", "gibi", "veya",
            "da", "de", "en", "cok", "the", "of", "and",
        ]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=self.stop_words,
            ngram_range=(1, 2),
            min_df=1,
        )
        self.matrix = self.vectorizer.fit_transform(self.documents)
        # Genler arasi benzerlik matrisi (NxN)
        self.similarity = cosine_similarity(self.matrix)

    def _gene_to_document(self, gene_id):
        g = self.gene_db[gene_id]
        # Kategori, hastalik ve kalitim bilgisi genleri biyolojik sinifa gore
        # gruplamada en belirleyici sinyaldir; bu alanlari tekrar ederek
        # (agirliklandirarak) benzerlik olcumunde one cikariyoruz.
        parts = [
            gene_id,
            g["ad"],
            g["protein"],
            g["gorev"],
            g["mekanizma"],
            " ".join([g["kategori"]] * 5),
            " ".join(g["hastaliklar"] * 3),
            g["kalitim"],
        ]
        return " ".join(parts)

    def benzer_genler(self, gene_id, top_n=3):
        """Secilen gene biyolojik olarak en benzer genleri dondurur."""
        idx = self.gene_ids.index(gene_id)
        scores = list(enumerate(self.similarity[idx]))
        scores = [(i, s) for i, s in scores if i != idx]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [(self.gene_ids[i], float(s)) for i, s in scores[:top_n]]

    def sorgu_ara(self, query, top_n=3):
        """Serbest metin sorgusuna en ilgili genleri dondurur (anlamsal arama)."""
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
        return [(self.gene_ids[i], float(s)) for i, s in ranked[:top_n] if s > 0]


# -----------------------------------------------------------------------------
# 3. GORUNTULEME YARDIMCILARI
# -----------------------------------------------------------------------------
def _wrap(text, indent="   "):
    return textwrap.fill(
        text, width=74, initial_indent=indent, subsequent_indent=indent
    )


def gen_profili_yazdir(gene_id, ai):
    g = GENE_DB[gene_id]
    cizgi = "=" * 78
    print("\n" + cizgi)
    print(f" GEN: {gene_id}  -  {g['ad']}")
    print(cizgi)
    print(f" Protein        : {g['protein']}")
    print(f" Kromozom       : {g['kromozom']}")
    print(f" Kalitim modeli : {g['kalitim']}")
    print(f" Kategori       : {g['kategori']}")

    print("\n [BIYOLOJIK GOREV]")
    print(_wrap(g["gorev"]))

    print("\n [ILISKILI HASTALIKLAR]")
    for h in g["hastaliklar"]:
        print(f"   - {h}")

    print("\n [MOLEKULER MEKANIZMA]")
    print(_wrap(g["mekanizma"]))

    # ---- Yapay Zeka ciktisi ----
    print("\n [YAPAY ZEKA - ILISKI ANALIZI]")
    print(_wrap(
        "TF-IDF + kozinus benzerligi ile biyolojik olarak en yakin genler "
        "(ortak mekanizma / hastalik kategorisi):"
    ))
    for bg, skor in ai.benzer_genler(gene_id, top_n=3):
        ortak = GENE_DB[bg]["kategori"]
        print(f"   - {bg:<6} (benzerlik: {skor:.2f})  ->  {ortak}")
    print(cizgi)


def benzerlik_haritasi_ciz(ai, dosya="gene_similarity_heatmap.png"):
    """Genler arasi kozinus benzerlik matrisini isi haritasi olarak kaydeder."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(" ! matplotlib bulunamadi; isi haritasi atlandi.")
        return None

    etiketler = ai.gene_ids
    M = ai.similarity
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(M, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(etiketler)))
    ax.set_yticks(range(len(etiketler)))
    ax.set_xticklabels(etiketler, rotation=90, fontsize=9)
    ax.set_yticklabels(etiketler, fontsize=9)
    for i in range(len(etiketler)):
        for j in range(len(etiketler)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < 0.6 else "black", fontsize=6)
    ax.set_title("Gen-Gen Biyolojik Benzerligi (TF-IDF + Kozinus)", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Benzerlik")
    fig.tight_layout()
    fig.savefig(dosya, dpi=150)
    plt.close(fig)
    print(f" Isi haritasi kaydedildi: {dosya}")
    return dosya


# -----------------------------------------------------------------------------
# 4. ETKILESIMLI MENU
# -----------------------------------------------------------------------------
def menu_goster():
    print("\n" + "-" * 78)
    print(" MEVCUT GENLER")
    print("-" * 78)
    satir = []
    for i, gid in enumerate(GENE_DB.keys(), 1):
        satir.append(f"{i:>2}) {gid:<7}")
        if i % 4 == 0:
            print("  " + "".join(satir))
            satir = []
    if satir:
        print("  " + "".join(satir))
    print("\n  S) Serbest metin sorgusu (orn: 'kanama bozuklugu')")
    print("  Q) Cikis")


def interaktif():
    ai = GeneDiseaseAI(GENE_DB)
    gen_listesi = list(GENE_DB.keys())

    print("\n" + "#" * 78)
    print("#  YAPAY ZEKA ILE GEN-HASTALIK ILISKISI ANALIZI")
    print("#  Bir gen secin; sistem gorevini, hastaliklari ve mekanizmalari")
    print("#  gostersin ve benzer genleri analiz etsin.")
    print("#" * 78)

    while True:
        menu_goster()
        secim = input("\n Seciminiz: ").strip()

        if secim.lower() in ("q", "quit", "cikis"):
            print("\n Gorusmek uzere!\n")
            break

        if secim.lower() == "s":
            sorgu = input(" Arama metni: ").strip()
            if not sorgu:
                continue
            print(f"\n '{sorgu}' icin en ilgili genler:")
            sonuc = ai.sorgu_ara(sorgu, top_n=5)
            if not sonuc:
                print("   Eslesme bulunamadi.")
            for gid, skor in sonuc:
                hast = ", ".join(GENE_DB[gid]["hastaliklar"])
                print(f"   - {gid:<6} (ilgi: {skor:.2f})  ->  {hast}")
            continue

        # Numarayla veya gen adiyla secim
        secilen = None
        if secim.isdigit():
            idx = int(secim) - 1
            if 0 <= idx < len(gen_listesi):
                secilen = gen_listesi[idx]
        elif secim.upper() in GENE_DB:
            secilen = secim.upper()

        if secilen is None:
            print("  ! Gecersiz secim, tekrar deneyin.")
            continue

        gen_profili_yazdir(secilen, ai)


# -----------------------------------------------------------------------------
# 5. OTOMATIK DEMO (menusuz, non-interaktif ortamlar / Colab icin)
# -----------------------------------------------------------------------------
def demo():
    ai = GeneDiseaseAI(GENE_DB)
    print("\n" + "#" * 78)
    print("#  OTOMATIK DEMO - Ornek genler: HBB, CFTR, F8")
    print("#" * 78)

    for gid in ["HBB", "CFTR", "F8"]:
        gen_profili_yazdir(gid, ai)

    print("\n" + "#" * 78)
    print("#  ANLAMSAL ARAMA ORNEKLERI (Yapay Zeka)")
    print("#" * 78)
    for sorgu in ["kanama bozuklugu", "kanser DNA onarim", "akciger mukus"]:
        print(f"\n Sorgu: '{sorgu}'")
        for gid, skor in ai.sorgu_ara(sorgu, top_n=3):
            print(f"   - {gid:<6} (ilgi: {skor:.2f})")

    print("\n" + "#" * 78)
    print("#  GORSELLESTIRME")
    print("#" * 78)
    benzerlik_haritasi_ciz(ai)

    print("\n Demo tamamlandi. Etkilesimli mod icin:  python gene_disease_analyzer.py -i\n")


# -----------------------------------------------------------------------------
# 6. GIRIS NOKTASI
# -----------------------------------------------------------------------------
def main():
    # -i / --interactive bayragi varsa menuyu, yoksa demoyu calistir.
    if any(arg in ("-i", "--interactive") for arg in sys.argv[1:]):
        try:
            interaktif()
        except (EOFError, KeyboardInterrupt):
            print("\n Cikis yapildi.\n")
    else:
        demo()


if __name__ == "__main__":
    main()
