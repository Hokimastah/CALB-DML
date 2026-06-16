# CALB-DML LO2LN

**CALB-DML LO2LN** adalah framework eksperimental untuk **medical class-incremental learning** berbasis kode LO2LN. Repository ini dibuat agar bisa dipasang seperti library, dijalankan lewat `python -m inclearn`, serta memuat beberapa skenario pembanding yang disesuaikan dengan dua paper utama:

1. **LO2LN: Leveraging Old Knowledge to Continually Learn New Classes in Medical Images**
2. **Addressing Imbalance for Class Incremental Learning in Medical Image Classification**

Fokus repository ini bukan mengganti backbone. Semua skenario utama tetap memakai **dynamic ResNet-18 pretrained ImageNet**, cosine classifier, memory replay, dan class order seperti protokol LO2LN. Dengan begitu, eksperimen tetap fair dan tidak mudah dikritik sebagai unggul karena backbone yang lebih kuat.

---

## 1. Ide akhir repository

Paper imbalance terbaru memakai loss total:

```text
L_all = L_cbc + lambda_d * L_dm + lambda_k * L_kd
```

Dengan komponen:

| Komponen | Fungsi |
|---|---|
| `L_cbc` | CIL-balanced classification loss untuk mengurangi bias kelas lama, kelas baru, mayoritas, dan minoritas |
| `L_dm` | Distribution margin loss untuk mengurangi overlap distribusi kelas lama dan baru |
| `L_kd` | Knowledge distillation loss untuk mempertahankan prediksi model lama |

Repository ini menambahkan ide final kita:

> **Adaptive loss balancing**, yaitu bobot loss dibuat adaptif terhadap kondisi training, terutama ketika old-class confidence turun atau old-new overlap meningkat.

Versi adaptifnya:

```text
L_CALB = L_cbc(alpha_t) + lambda_d_t * L_dm + lambda_k_t * L_kd
```

Parameter adaptif:

| Parameter | Sinyal adaptasi | Tujuan |
|---|---|---|
| `lambda_k_t` | confidence drop pada old memory samples | memperkuat distillation ketika old class mulai lupa |
| `lambda_d_t` | margin violation old-vs-new | memperkuat distribution margin ketika overlap tinggi |
| `alpha_t` | old-new confidence gap | mengatur tekanan old-new dalam CIL-balanced loss |

---

## 2. Metode yang tersedia

Repository ini menyediakan lima skenario utama per dataset.

| Method | Isi |
|---|---|
| `lo2ln_baseline` | LO2LN asli: class-balanced focal loss, auxiliary loss, distillation, margin ranking loss |
| `cbdm_fixed` | Reproduksi plug-in paper imbalance: CIL-balanced loss + distribution margin + KD fixed |
| `calb_kd` | `cbdm_fixed` + adaptive `lambda_k` berdasarkan confidence drop |
| `calb_kd_dm` | `cbdm_fixed` + adaptive `lambda_k` dan adaptive `lambda_d` |
| `calb_full` | adaptive `lambda_k`, adaptive `lambda_d`, dan adaptive `alpha` |

Rekomendasi awal: mulai dari `cbdm_fixed` dan `calb_kd`. Jangan langsung menilai `calb_full`, karena `alpha` paling sensitif.

---

## 3. Struktur repository

```text
CALB_DML_LO2LN/
├── inclearn/                         # framework continual learning utama
│   ├── models/der.py                 # LO2LN/DER + CALB-DML extensions
│   ├── lib/losses/                   # loss tambahan dan loss bawaan
│   └── ...
├── options/
│   ├── calb_dml/
│   │   ├── ham10000/
│   │   │   ├── lo2ln_baseline.yaml
│   │   │   ├── cbdm_fixed.yaml
│   │   │   ├── calb_kd.yaml
│   │   │   ├── calb_kd_dm.yaml
│   │   │   └── calb_full.yaml
│   │   ├── colorectal/
│   │   │   ├── lo2ln_baseline.yaml
│   │   │   ├── cbdm_fixed.yaml
│   │   │   ├── calb_kd.yaml
│   │   │   ├── calb_kd_dm.yaml
│   │   │   └── calb_full.yaml
│   │   └── settings/
│   │       ├── ham10000_3plus1.yaml
│   │       ├── ham10000_3plus2.yaml
│   │       ├── colorectal_4plus1.yaml
│   │       └── colorectal_4plus2.yaml
│   └── data/                         # class order dari LO2LN
├── scripts/
│   ├── run_scenarios.py              # runner skenario dari scenario_matrix.csv
│   └── summarize_results.py          # ringkas hasil JSON
├── scenario_matrix.csv
├── pyproject.toml
└── README.md
```

---

## 4. Instalasi

### 4.1 Buat environment

```bash
conda create -n calb-dml python=3.9 -y
conda activate calb-dml
```

### 4.2 Install PyTorch

Sesuaikan dengan CUDA di mesinmu. Contoh untuk CUDA 11.8:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Untuk CPU:

```bash
pip install torch torchvision
```

### 4.3 Install repository sebagai library

Dari root repository:

```bash
pip install -e .
```

Setelah itu, command berikut bisa dipakai:

```bash
python -m inclearn --help
calb-dml-train --help
calb-dml-scenarios --help
calb-dml-summarize --help
```

---

## 5. Persiapan dataset

Repository ini mengikuti struktur dataset dari LO2LN.

### 5.1 CCH5000 atau colorectal

Letakkan data di:

```text
data/colorectal/
├── train.csv
├── test.csv
└── images/ atau folder gambar sesuai path di CSV
```

Contoh command memakai `--data-path data/colorectal`.

### 5.2 HAM10000

Letakkan data di:

```text
data/ham10000/
├── train.csv
├── val.csv
└── images/ atau folder gambar sesuai path di CSV
```

Contoh command memakai `--data-path data/ham10000`.

Catatan: file CSV bawaan LO2LN sudah ada sebagai template metadata. Gambar asli dataset tetap perlu disiapkan sendiri.

---

## 6. Cara menjalankan eksperimen manual

### 6.1 LO2LN baseline pada HAM10000 3+2

```bash
python -m inclearn \
  --options \
    options/calb_dml/ham10000/lo2ln_baseline.yaml \
    options/calb_dml/settings/ham10000_3plus2.yaml \
    options/data/ham10000_3orders.yaml \
  --data-path data/ham10000 \
  --device 0 \
  --label ham10000_3plus2_lo2ln_baseline
```

### 6.2 Paper imbalance comparator fixed pada HAM10000 3+2

```bash
python -m inclearn \
  --options \
    options/calb_dml/ham10000/cbdm_fixed.yaml \
    options/calb_dml/settings/ham10000_3plus2.yaml \
    options/data/ham10000_3orders.yaml \
  --data-path data/ham10000 \
  --device 0 \
  --label ham10000_3plus2_cbdm_fixed
```

### 6.3 CALB-KD pada HAM10000 3+2

```bash
python -m inclearn \
  --options \
    options/calb_dml/ham10000/calb_kd.yaml \
    options/calb_dml/settings/ham10000_3plus2.yaml \
    options/data/ham10000_3orders.yaml \
  --data-path data/ham10000 \
  --device 0 \
  --label ham10000_3plus2_calb_kd
```

### 6.4 CALB-KD-DM pada CCH5000 4+2

```bash
python -m inclearn \
  --options \
    options/calb_dml/colorectal/calb_kd_dm.yaml \
    options/calb_dml/settings/colorectal_4plus2.yaml \
    options/data/colorectal_3orders.yaml \
  --data-path data/colorectal \
  --device 0 \
  --label colorectal_4plus2_calb_kd_dm
```

---

## 7. Cara menjalankan dari scenario matrix

Lihat semua skenario:

```bash
cat scenario_matrix.csv
```

Dry run satu skenario:

```bash
python scripts/run_scenarios.py \
  --scenario ham10000_3plus2_calb_kd \
  --data-path data/ham10000 \
  --device 0 \
  --dry-run
```

Jalankan satu skenario:

```bash
python scripts/run_scenarios.py \
  --scenario ham10000_3plus2_calb_kd \
  --data-path data/ham10000 \
  --device 0
```

Jalankan semua skenario HAM10000 3+2:

```bash
python scripts/run_scenarios.py \
  --contains ham10000_3plus2 \
  --data-path data/ham10000 \
  --device 0
```

---

## 8. Ringkasan hasil

Setelah training, hasil JSON biasanya berada di folder `results/`. Untuk merangkum:

```bash
python scripts/summarize_results.py results
```

Output berupa CSV ringkas:

```text
label,n,final_acc,incremental_acc,forgetting,old_acc,new_acc
...
```

---

## 9. Penjelasan parameter utama

### 9.1 CIL-balanced loss

```yaml
cil_balanced_loss:
  enabled: true
  alpha: 0.5
  apply_to_pretrain: false
```

| Parameter | Makna |
|---|---|
| `alpha` | scale factor untuk kelas lama |
| `apply_to_pretrain` | jika true, CIL-balanced CE juga dipakai pada task awal |

Efek `alpha`:

| Nilai | Dampak |
|---|---|
| lebih kecil | old class lebih ditekankan, forgetting bisa turun, new learning bisa terganggu |
| lebih besar | new class lebih bebas dipelajari, risiko bias ke new class naik |

Nilai awal yang disarankan:

| Dataset | `alpha` |
|---|---:|
| CCH5000 | 0.7 |
| HAM10000 | 0.5 |
| EyePACS | 0.3 |

### 9.2 Distribution margin loss

```yaml
distribution_margin_loss:
  enabled: true
  factor: 0.4
  margin: 0.4
  noise_std: 1.0
  use_noise: true
  intra_factor: 1.0
```

| Parameter | Makna |
|---|---|
| `factor` | bobot `lambda_d` |
| `margin` | jarak minimum old-new |
| `noise_std` | skala noise Gaussian untuk range distribusi |
| `intra_factor` | bobot intra-class compactness term |

Efek `factor`:

| Nilai | Dampak |
|---|---|
| lebih kecil | training lebih fleksibel, tetapi old-new overlap bisa tinggi |
| lebih besar | separasi distribusi lebih kuat, tetapi embedding bisa terlalu kaku |

### 9.3 Knowledge distillation

```yaml
distillation_loss:
  factor: 0.75
  T: 2.0
```

| Parameter | Makna |
|---|---|
| `factor` | bobot `lambda_k` |
| `T` | temperature distillation |

Efek `factor`:

| Nilai | Dampak |
|---|---|
| lebih kecil | new class lebih fleksibel dipelajari, forgetting bisa naik |
| lebih besar | old knowledge lebih kuat dijaga, new class bisa tertahan |

### 9.4 Adaptive loss

```yaml
adaptive_loss:
  enabled: true
  warmup_epochs: 5
  ema: 0.9

  adaptive_kd:
    enabled: true
    base: 0.75
    min: 0.25
    max: 1.25
    strength: 1.0
    signal: confidence_drop

  adaptive_margin:
    enabled: false
    base: 0.4
    min: 0.1
    max: 0.8
    strength: 1.0
    signal: margin_violation

  adaptive_alpha:
    enabled: false
    base: 0.5
    min: 0.2
    max: 0.9
    strength: 0.3
    signal: old_new_conf_gap
```

| Parameter | Makna |
|---|---|
| `warmup_epochs` | beberapa epoch awal tetap memakai bobot fixed |
| `ema` | smoothing sinyal adaptif |
| `base` | nilai awal parameter |
| `min`, `max` | batas agar parameter tidak liar |
| `strength` | sensitivitas terhadap sinyal |

Rumus konseptual adaptive KD:

```text
lambda_k_t = clip(lambda_k_base * (1 + strength * EMA(confidence_drop)), min, max)
```

Rumus konseptual adaptive margin:

```text
lambda_d_t = clip(lambda_d_base * (1 + strength * EMA(margin_violation)), min, max)
```

Rumus konseptual adaptive alpha:

```text
alpha_t = clip(alpha_base - strength * EMA(old_new_conf_gap), min, max)
```

---

## 10. Skenario pengujian yang disarankan

### Tahap 1, wajib

| Dataset | Setting | Model |
|---|---|---|
| HAM10000 | 3+2 | `lo2ln_baseline`, `cbdm_fixed`, `calb_kd` |
| CCH5000 | 4+2 | `lo2ln_baseline`, `cbdm_fixed`, `calb_kd` |

### Tahap 2, jika Tahap 1 stabil

| Dataset | Setting | Model |
|---|---|---|
| HAM10000 | 3+1 | `cbdm_fixed`, `calb_kd`, `calb_kd_dm` |
| CCH5000 | 4+1 | `cbdm_fixed`, `calb_kd`, `calb_kd_dm` |

### Tahap 3, eksplorasi

| Model | Tujuan |
|---|---|
| `calb_full` | menguji adaptive `alpha`, tetapi ini paling sensitif |

---

## 11. Apa yang harus dibandingkan

Untuk setiap skenario, catat:

| Metric | Fungsi |
|---|---|
| Average Accuracy | metric utama seperti LO2LN dan paper imbalance |
| Average Forgetting | bukti old knowledge preservation |
| Final Accuracy | performa akhir |
| Old Accuracy | apakah kelas lama lebih aman |
| New Accuracy | apakah kelas baru tetap dipelajari |
| `lambda_k` curve | apakah adaptive KD bekerja |
| `lambda_d` curve | apakah adaptive margin bekerja |
| `alpha` curve | apakah adaptive alpha terlalu agresif |

---

## 12. Catatan metodologis

Agar perbandingan tetap fair:

1. Gunakan backbone yang sama untuk semua model.
2. Gunakan memory size yang sama.
3. Gunakan class order yang sama.
4. Jangan campur perubahan backbone seperti BiomedCLIP pada tabel utama.
5. Jalankan minimal 3 class order, sesuai protokol LO2LN dan paper imbalance.
6. Jangan klaim unggul jika selisih hanya sangat kecil tanpa uji beberapa run.

---

## 13. Keterbatasan repository

Repository ini memuat framework dan implementasi riset, tetapi belum menyertakan hasil eksperimen final. Dataset gambar asli juga tidak disertakan. Kamu tetap perlu menyiapkan dataset dan menjalankan training sendiri.

Komponen `cbdm_fixed` adalah implementasi plug-in dalam framework LO2LN, bukan klaim reproduksi resmi dari penulis paper imbalance. Angka akhir bisa berbeda karena detail preprocessing, random seed, library version, dan detail implementasi yang tidak sepenuhnya tersedia di paper.

---

## 14. Citation note

Jika memakai repository ini untuk tulisan akademik, sitasi minimal:

```bibtex
@inproceedings{chee2023lo2ln,
  title={Leveraging old knowledge to continually learn new classes in medical images},
  author={Chee, Evelyn and Lee, Mong Li and Hsu, Wynne},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2023}
}

@article{hao2024addressing,
  title={Addressing Imbalance for Class Incremental Learning in Medical Image Classification},
  author={Hao, Xuze and Ni, Wenqian and Jiang, Xuhao and Tan, Weimin and Yan, Bo},
  year={2024},
  note={arXiv:2407.13768}
}
```
