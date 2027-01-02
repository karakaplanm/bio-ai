# Veri Sözlüğü (`data/gut_microbiome_cohort.csv`)

Bu klasör, **Mikrobiyom / Bağırsak Florası Hastalık Sınıflandırması** projesinde kullanılan kompozisyonel bağırsak mikrobiyomu kohortunu (`1.200` örnek × `28` sütun) içerir.

> **Bilimsel Şeffaflık Notu:** Bu veri seti gerçek hasta veya klinik kayıt verisi içermez; literatürdeki bağırsak mikrobiyomu disbiyozis örüntüleri (*F. prausnitzii* / *A. muciniphila* azalması, *Escherichia-Shigella* / *Fusobacterium* / *R. gnavus* artışı, sıfır-şişkinlik, yakın tarihli antibiyotik karıştırıcı etkisi ve yüksek lifli beslenmenin SCFA üreticilerine etkisi) temel alınarak deterministik Dirichlet örneklemesi (`seed=2026`) ile simüle edilmiştir. Eğitim ve metodoloji doğrulaması amaçlıdır.

## Sütun Açıklamaları

| Sütun | Tip | Açıklama |
|---|---|---|
| `sample_id` | string | Benzersiz örnek kimliği (`MB_0001` – `MB_1200`) |
| `age` | float | Yaş (18 – 80) |
| `bmi` | float | Vücut kitle indeksi (kg/m²) |
| `antibiotic_recent` | binary | Son 3 ayda antibiyotik kullanımı (`0`/`1`) — bilinen mikrobiyom karıştırıcısı (confounder) |
| `diet_fiber_score` | float | Lifli beslenme skoru (`1.0` – `10.0`) |
| `sequencing_depth` | int | 16S rRNA okuma derinliği (12.000 – 120.000) |
| **SCFA üretici faydalı taksonlar (6)** | float | `faecalibacterium_prausnitzii`, `roseburia_intestinalis`, `eubacterium_rectale`, `akkermansia_muciniphila`, `bifidobacterium_longum`, `bacteroides_thetaiotaomicron` |
| **Çekirdek / genel taksonlar (6)** | float | `bacteroides_vulgatus`, `blautia_obeum`, `prevotella_copri`, `ruminococcus_bromii`, `alistipes_putredinis`, `parabacteroides_distasonis` |
| **Fırsatçı / patobiyont taksonlar (6)** | float | `escherichia_shigella`, `fusobacterium_nucleatum`, `klebsiella_pneumoniae`, `ruminococcus_gnavus`, `veillonella_parvula`, `clostridioides_difficile` |
| **Nötr kontrol taksonları (2)** | float | `lactococcus_ctrl`, `halomonas_ctrl` (hastalık sınıfından bağımsız; XAI doğrulama kontrolü) |
| `status` | int | **Hedef sınıf kodu:** `0 = Saglikli`, `1 = IBD`, `2 = Obezite_Metabolik` |
| `status_label` | string | Okunabilir sınıf etiketi *(özellik olarak kullanılmaz)* |

> **Kompozisyonel Kısıt:** Her satırdaki 20 taksonun göreli bollukları negatif değildir (`>= 0`) ve toplamları **`1.000000`**'a eşittir.
