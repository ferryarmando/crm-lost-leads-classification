# CRM Lost Leads Reason Classification (Text + Tabular)

[![CI Verification & Privacy Gate](https://github.com/ferryarmando/crm-lost-leads-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/ferryarmando/crm-lost-leads-classification/actions/workflows/ci.yml)
[![Open 01_eda in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferryarmando/crm-lost-leads-classification/blob/main/01_eda.ipynb)
[![Open 02_baseline in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferryarmando/crm-lost-leads-classification/blob/main/02_baseline_tfidf.ipynb)
[![Open 03_indobert in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferryarmando/crm-lost-leads-classification/blob/main/03_indobert.ipynb)

Repositori ini berisi eksplorasi, review literatur, proposal mini project M11 (`SI_11250`), dan prototipe klasifikasi alasan *lost leads* pada *funnel* aplikasi pembiayaan berbasis data teks dan atribut CRM yang telah dianonimkan/sintetik.

## 1. Latar Belakang Masalah
Pada *funnel* akuisisi nasabah (*marketing*, survei reguler, KYC, hingga *credit approval*), alasan pembatalan atau penolakan tercatat di kolom yang berbeda dengan format teks yang tidak seragam—mulai dari kode baku hingga catatan bebas penuh singkatan dan *typo*. Tanpa klasifikasi terstruktur, tim bisnis sulit memetakan penyebab *drop-off* yang paling dominan di tiap tahap.

## 2. Referensi Utama
- **Paper:** Groll, A., Punsmann, M., & Zeldin, L. (2026). *Text Data Analysis and Classification Methods - Insights from Customer Letters in Life Insurance*. [arXiv:2608.29699v1](https://arxiv.org/html/2608.29699v1).
  - *Yang dipakai:* gagasan kelas penampung *other/no reason* dan perhatian pada *class imbalance*.
  - *Yang belum diterapkan:* alur dua tahap, *one-vs-rest*, dan *oversampling*. Data paper berupa surat nasabah asuransi berbahasa Jerman, bukan catatan CRM, dan paper itu tidak menguji TF-IDF dengan Logistic Regression, XGBoost, atau BERT.
- **Repositori:** [aws-samples/churn-prediction-with-text-and-interpretability](https://github.com/aws-samples/churn-prediction-with-text-and-interpretability).
  - *Yang dipakai:* inspirasi menggabungkan teks dan atribut tabular.
  - *Yang belum diterapkan:* di repositori ini *bi-modal* berarti TF-IDF + fitur tabular. *Embedding* IndoBERT belum digabung dengan tabular.

## 3. Taksonomi Label Alasan Lost Leads
1. `HARGA_DAN_SKEMA` — ketidakcocokan angsuran, DP, LTV, atau struktur kredit
2. `KELAYAKAN_KREDIT` — kapasitas bayar (DSR/DIR), riwayat kredit, atau kebijakan risiko
3. `BATAL_ATAU_KOMPETITOR` — pembatalan nasabah, beli tunai, atau pindah ke kompetitor
4. `UNIT_DAN_DEALER` — ketersediaan unit (indent), perubahan tipe/warna, atau kendala dealer
5. `DATA_DAN_KONTAK` — tidak bisa dihubungi, dokumen kurang, atau kesalahan input data
6. `FRAUD_DAN_HUKUM` — indikasi *fraud* atau ketidaksesuaian identitas pengaju
7. `OTHER_NO_REASON` — catatan kosong atau tidak informatif

## 4. Ringkasan Dataset Publik & Hasil EDA (`01_eda.ipynb`)
Untuk reproduksibilitas publik tanpa mengekspos data internal, repositori ini menyertakan sampel sintetik seimbang (`data/sample_anon.csv`, **70 baris**, 10 baris per kategori di 4 tahap *funnel*: `REJECT_OR_CANCEL_CA`, `CANCEL_MKT`, `CANCEL_KYC`, dan `CANCEL_SURVEY`). Rata-rata panjang teks alasan adalah **23,29 karakter** (**3,46 kata**, rentang 2–33 karakter).

![Distribusi Kategori Alasan Lost Leads](assets/eda_class_distribution.png)
![Proporsi Kategori Alasan per Tahap Funnel](assets/eda_stage_vs_category.png)

## 5. Hasil Baseline pada Sampel Publik (`02_baseline_tfidf.ipynb`)

> **Baca dulu:** pada sampel ini label sama persis dengan keluaran aturan kata kunci (100%), dan aturan itu juga direvisi sambil melihat sampel ini. Angka di bawah mengukur **seberapa baik model meniru aturan**, bukan akurasi terhadap penilaian manusia.

Evaluasi: *stratified group 5-fold*, 20 kali ulang, teks hampir sama tidak dipisah, skor dari prediksi *out-of-fold* (n = 70). Angka lengkap ada di [docs/results_public.csv](docs/results_public.csv).

| Model | Accuracy | Macro F1 (rentang antar-repeat) |
|---|---:|---:|
| Kelas mayoritas | 0,143 | 0,036 (0,036–0,036) |
| Aturan kata kunci (tanpa latihan) | 1,000 | 1,000 (1,000–1,000) |
| TF-IDF kata + Logistic Regression | 0,734 | 0,735 (0,679–0,779) |
| TF-IDF karakter + Logistic Regression | 0,682 | 0,680 (0,629–0,729) |
| TF-IDF kata + XGBoost | 0,522 | 0,493 (0,421–0,545) |
| TF-IDF + tabular + XGBoost | 0,404 | 0,410 (0,361–0,465) |
| Tahap funnel saja + Logistic Regression | 0,275 | 0,204 (0,169–0,232) |

**Uji ketahanan (Macro F1):**

| Model | Teks ber-*typo* | Kata kunci baru | Kata kunci dihapus |
|---|---:|---:|---:|
| Aturan kata kunci (tanpa latihan) | 0,589 (0,496–0,681) | - | - |
| TF-IDF kata + Logistic Regression | 0,539 (0,454–0,620) | 0,531 (0,467–0,565) | 0,327 (0,262–0,377) |
| TF-IDF karakter + Logistic Regression | 0,623 (0,523–0,704) | 0,475 (0,418–0,530) | 0,355 (0,309–0,401) |
| TF-IDF kata + XGBoost | 0,248 (0,194–0,319) | 0,271 (0,229–0,319) | 0,185 (0,143–0,250) |
| TF-IDF + tabular + XGBoost | 0,253 (0,185–0,316) | 0,270 (0,217–0,325) | 0,203 (0,163–0,243) |

- *Teks ber-typo:* latih pada teks asli, uji pada teks dengan kesalahan ketik buatan.
- *Kata kunci baru:* baris dengan kata kunci pemicu yang sama ditaruh pada satu fold (pendekatan, bukan jaminan penuh).
- *Kata kunci dihapus:* semua kata kunci aturan dibuang dari teks latih dan uji.

![Macro F1 per model dan protokol](assets/baseline_model_comparison.png)
![Confusion matrix dirata-ratakan](assets/baseline_confusion_matrix.png)

**Yang bisa disimpulkan dari sampel ini:**
1. Belum ada model yang menambah nilai di atas aturan pada teks bersih. Ini konsekuensi label yang dibuat sejalan dengan aturan.
2. Model linear lebih tinggi daripada XGBoost, dan menambah fitur tabular menurunkan skor XGBoost (0,493 menjadi 0,410).
3. Pada teks ber-*typo*, aturan turun ke 0,589. TF-IDF karakter 0,623, tetapi rentang keduanya tumpang tindih sehingga keunggulannya belum terbukti.
4. Tanpa kata kunci, Logistic Regression turun ke 0,327–0,355. Model terutama membaca kata kunci.

**Batas:** rentang di atas hanya variasi pembagian fold dan *seed typo*, bukan ketidakpastian sampel. Dengan n = 70, interval Wilson 95% untuk accuracy 0,734 kira-kira 0,621–0,824. Sampel sintetik juga tidak mewakili sebaran data nyata.

Angka lama (accuracy 0,8095 dari satu split 49/21) diganti karena hasil satu split sekecil itu berubah besar mengikuti *seed*.

## 6. IndoBERT (`03_indobert.ipynb`)

**Klaim lama ditarik.** Uji coba Colab melaporkan accuracy dan Macro F1 1,0000 pada 7.500 data uji ([tangkapan layar lama](assets/colab_indobert_result.png)). Angka itu tidak boleh dibaca sebagai akurasi:
- untuk input Parquet, notebook lama hanya membaca kolom teks, sehingga label dibuat oleh aturan dari teks yang sama;
- pembagian dilakukan per baris, sehingga teks kembar dapat berada di data latih dan data uji.

Notebook sekarang membuang teks kembar sebelum membagi data, membandingkan IndoBERT dengan TF-IDF dan aturan pada data uji yang sama, menamai metrik sebagai *agreement* bila label berasal dari aturan, dan dapat menilai pada *gold set* (`CRM_GOLD_PATH`). CI menguji jalannya kode dengan model mini acak.

**Hasil Uji Coba Colab T4 GPU (Data Privat Terdeduplikasi):**
Setelah pengelompokan *near-duplicate* (`585` grup teks unik; split `409` train / `88` val / `88` test; `indobenchmark/indobert-base-p1`, `3 epoch`, `max_len=32`, `Tesla T4`):

| Sistem (`n test = 88` teks unik) | Accuracy (vs Aturan) | Macro F1 (vs Aturan) |
|---|---:|---:|
| `indobert` (`indobert-base-p1`, 3 epoch) | `0,6364` | `0,4997` |
| `tfidf_logreg` | `0,8750` | `0,7824` |
| `keyword_rules` | `0,9659` | `0,9718` |

> **Makna ilmiah:** angka di atas adalah **kesepakatan terhadap aturan kata kunci** (bukan akurasi terhadap manusia). Penurunan IndoBERT dari `1,0000` menjadi `0,4997` membuktikan bahwa skor `1,0000` sebelumnya semata-mata berasal dari teks kembar yang bocor ke set uji. Angka akurasi nyata menunggu anotasi *gold set* manusia (`CRM_GOLD_PATH`).

## 7. Cara Mendapatkan Angka Akurasi (Gold Set)
1. `python scripts/gold_set.py sample --data <data-privat.parquet> --n 400`
2. Dua penilai mengisi lembar masing-masing mengikuti [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md).
3. `python scripts/gold_set.py score` menghitung Cohen *kappa*, menyiapkan adjudikasi, lalu memberi accuracy dan Macro F1 aturan beserta interval *bootstrap*.
4. Jalankan notebook 03 dengan `CRM_GOLD_PATH=outputs/gold/gold.csv`.

Alur proses: normalisasi teks, *weak labeling* berbasis aturan, baseline ML, IndoBERT, lalu evaluasi pada gold set. Kode anonimisasi data privat tidak ada di repositori ini.

## 8. Dokumentasi Akademik & Sinkronisasi CI/CD
- **Proposal Mini Project M11 (11 Bagian Wajib RPS `SI_11250` + Draf Forum):** [docs/PROPOSAL_MINI_PROJECT.md](docs/PROPOSAL_MINI_PROJECT.md)
- **Panduan CI/CD GitHub Actions & Sinkronisasi GitHub ↔ Google Colab:** [docs/CICD_AND_COLAB_SYNC.md](docs/CICD_AND_COLAB_SYNC.md)

## 9. Struktur Repositori
```text
.
├── .github/workflows/ci.yml
├── .security_patterns.example.json
├── assets/                  # gambar EDA, baseline, dan tangkapan layar lama
├── data/sample_anon.csv
├── docs/
│   ├── ANNOTATION_GUIDE.md
│   ├── CICD_AND_COLAB_SYNC.md
│   ├── PROPOSAL_MINI_PROJECT.md
│   └── results_public.csv
├── scripts/
│   ├── gold_set.py
│   ├── make_tiny_bert.py
│   └── security_check.py
├── src/
│   ├── evaluation.py
│   └── text_cleaning.py
├── tests/
│   ├── test_evaluation.py
│   └── test_text_cleaning.py
├── 01_eda.ipynb
├── 02_baseline_tfidf.ipynb
└── 03_indobert.ipynb
```

## 10. Cara Menjalankan
```bash
pip install -r requirements.txt
python scripts/security_check.py
pytest -v
jupyter notebook
```
Angka pada bagian 5 dibuat dengan Python 3.13 dan versi pustaka di `requirements.txt`. Secara *default*, notebook membaca `data/sample_anon.csv`. Untuk eksperimen privat dengan dataset Parquet lokal/Drive, set variabel lingkungan `CRM_DATA_PATH` sebelum menjalankan notebook. Hasil data privat ditulis ke `outputs/` yang diabaikan Git.

## 11. Catatan Privasi
Seluruh data internal perusahaan, PII, file `.parquet`, dan dokumen arsitektur produksi privat tidak disimpan di repositori publik ini. Data pada `data/sample_anon.csv` sepenuhnya merupakan sampel sintetik untuk keperluan reproduksibilitas dan *smoke-test* CI.
