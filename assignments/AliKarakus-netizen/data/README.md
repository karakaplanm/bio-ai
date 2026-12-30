# Veri Sözlüğü (`data/amr_ecoli_cohort.csv`)

Bu klasör, projede doğrudan kullanılan **literatür temelli sentetik *Escherichia coli* AMR kohortunu** (`1.500` izolat × `28` sütun) içerir.

> **Bilimsel Şeffaflık Notu:** Bu veri seti gerçek hasta veya klinik kayıt verisi içermez; *E. coli* direnç mekanizmaları (plazmid ko-oküransı, sınıf 1 integron bağlantısı, sıralı `gyrA → parC` mutasyonu, sessiz gen olasılığı ve ölçüm gürültüsü) temel alınarak deterministik (`seed=42`) olarak simüle edilmiştir. Eğitim ve metodoloji doğrulaması amaçlıdır.

## Sütun Açıklamaları

| Sütun | Tip | Açıklama |
|---|---|---|
| `isolate_id` | string | Benzersiz izolat kimliği (`EC_0001` – `EC_1500`) |
| `isolation_source` | kategori | `Klinik_Hastane`, `Klinik_Ayaktan`, `Cevre_Su`, `Gida_Hayvan` |
| `gc_content` | float | Genomik GC içeriği (`%48.5` – `%53.2`) |
| `plasmid_count` | int | İzolatta saptanan plazmid sayısı (`0` – `6`) |
| `integron_detected` | binary | Sınıf 1 integron (`intI1`) varlığı (`0`/`1`) |
| `bla_tem`, `bla_ctxm`, `bla_ndm`, `ampc_promoter` | binary | β-laktam direnç belirteçleri (`0`/`1`) |
| `gyra_s83l`, `parc_s80i`, `qnrs` | binary | Florokinolon direnç belirteçleri (`0`/`1`) |
| `aac6_ib`, `aph3_ia` | binary | Aminoglikozit direnç genleri (`0`/`1`) |
| `teta`, `sul1`, `dfra1` | binary | Tetrasiklin, sülfonamid ve trimetoprim direnç genleri (`0`/`1`) |
| `acrab_efflux`, `ompf_loss`, `mara_overexp` | binary | Efluks pompası, porin kaybı ve düzenleyici belirteçler (`0`/`1`) |
| `housekeeping_var1`, `neutral_snp2` | binary | Dirençle ilişkisiz nötr kontrol değişkenleri (`0`/`1`) |
| `res_beta_lactam` | binary | β-laktam (AMP/CTX) fenotipik direnç etiketi (`0`/`1`) *(özellik olarak kullanılmaz)* |
| `res_fluoroquinolone` | binary | Florokinolon (CIP) fenotipik direnç etiketi (`0`/`1`) *(özellik olarak kullanılmaz)* |
| `res_aminoglycoside` | binary | Aminoglikozit (GEN) fenotipik direnç etiketi (`0`/`1`) *(özellik olarak kullanılmaz)* |
| `res_tetracycline` | binary | Tetrasiklin (TET) fenotipik direnç etiketi (`0`/`1`) *(özellik olarak kullanılmaz)* |
| `n_resistant_classes` | int | Dirençli olunan toplam antibiyotik sınıfı sayısı (`0` – `4`) *(özellik olarak kullanılmaz)* |
| `amr_profile` | int | **Ana hedef sınıf:** `0 = S` (duyarlı), `1 = SR` (1–2 sınıf dirençli), `2 = MDR` (≥3 sınıf dirençli) |
