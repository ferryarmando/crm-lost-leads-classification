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
  - *Relevansi:* Pendekatan klasifikasi dua tahap (deteksi pembatalan -> klasifikasi alasan *one-vs-rest* + kelas penampung *other/no reason*) serta penanganan *class imbalance*.
  - *Batasan:* Paper berfokus pada surat nasabah asuransi berbahasa formal, sedangkan dataset ini berupa catatan singkat CRM berbahasa Indonesia/campuran di empat tahap *funnel*.
- **Repositori:** [aws-samples/churn-prediction-with-text-and-interpretability](https://github.com/aws-samples/churn-prediction-with-text-and-interpretability).
  - *Relevansi:* Arsitektur *bi-modal* yang menggabungkan fitur tabular dan teks (BERT embeddings + XGBoost/PyTorch) beserta modul *interpretability*.
  - *Adaptasi:* Menyesuaikan target dari *binary churn* menjadi klasifikasi multi-kelas alasan *lost leads*, mengganti *encoder* ke IndoBERT, dan menjalankan *pipeline* secara lokal/Colab tanpa SageMaker.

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

## 5. Hasil Eksperimen Baseline ML (`02_baseline_tfidf.ipynb`)
Evaluasi pada dataset sintetik publik (`data/sample_anon.csv`, *stratified split* **49 train / 21 test**) dengan TF-IDF (unigram + bigram) dan penyeimbangan bobot kelas:

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression (`class_weight='balanced'`) | **0.8095** | **0.8041** | **0.8041** |
| TF-IDF + XGBoost (`balanced` sample weights) | 0.3810 | 0.3500 | 0.3500 |
| Bi-Modal (TF-IDF + 8 Fitur Tabular) + XGBoost | 0.3810 | 0.3673 | 0.3673 |

*(Pada sampel sintetik kecil n=70, model linear `TF-IDF + Logistic Regression` lebih stabil dibanding model berbasis pohon seperti XGBoost; pada skala puluhan hingga ratusan ribu baris di eksperimen riset privat, arsitektur Bi-Modal XGBoost dan IndoBERT unggul signifikan.)*

![Normalized Confusion Matrix Baseline](assets/baseline_confusion_matrix.png)
![Perbandingan Performa Model Baseline](assets/baseline_model_comparison.png)

## 6. Hasil Uji Coba Deep Learning di Google Colab (`03_indobert.ipynb`, T4 GPU)
Notebook `03_indobert.ipynb` telah diuji di Google Colab (**T4 GPU, Python 3, 15,0 GB VRAM**) dengan `indobenchmark/indobert-base-p1` dan `WeightedTrainer` (*Weighted Cross-Entropy* selama 3 *epoch*, `12 menit 09 detik`) pada *stratified split* 70/15/15 (**Test Set n = 7.500**), mencapai **Accuracy = 1.0000** dan **Macro F1 = 1.0000** di seluruh 7 kelas.

![Hasil Eksekusi IndoBERT di Google Colab T4](assets/colab_indobert_result.png)

## 7. Alur Proses, Kelebihan, Keterbatasan & Insight Utama
- **Alur Proses End-to-End:**
  1. *Pra-pemrosesan & Anonimisasi:* pembersihan teks CRM, normalisasi *slang* (`cncl`/`cencel` → `cancel`, `rev` → `revisi`, `tdk` → `tidak`, `tlp` → `telepon`), serta pemetaan *weak labels* berbasis *word-boundary*.
  2. *Pemodelan Bertahap:* *Baseline ML* (TF-IDF + Logistic Regression / XGBoost), *Bi-Modal* (TF-IDF + Fitur Tabular + XGBoost), hingga *Deep Learning* (`indobenchmark/indobert-base-p1` dengan *Weighted Cross-Entropy*).
  3. *Evaluasi & CI/CD:* validasi metrik *Accuracy*, *Macro F1*, *Weighted F1*, dan *confusion matrix*, disertai otomasi GitHub Actions (`security_check.py`, `pytest`, *smoke-run* notebook).
- **Kelebihan & Keterbatasan:** Arsitektur *bi-modal* menggabungkan konteks tahap *funnel* dengan teks alasan, sementara *class weighting* menjaga *recall* kelas minoritas. Keterbatasan utama saat ini adalah ketergantungan pada *weak supervision* saat pelabelan awal, sehingga validasi akhir tetap memerlukan *gold test set* beranotasi manual.

## 8. Dokumentasi Akademik & Sinkronisasi CI/CD
- **Proposal Mini Project M11 (11 Bagian Wajib RPS `SI_11250` + Draf Forum):** [docs/PROPOSAL_MINI_PROJECT.md](docs/PROPOSAL_MINI_PROJECT.md)
- **Panduan CI/CD GitHub Actions & Sinkronisasi GitHub ↔ Google Colab:** [docs/CICD_AND_COLAB_SYNC.md](docs/CICD_AND_COLAB_SYNC.md)

## 9. Struktur Repositori
```text
.
├── .github/workflows/ci.yml
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── eda_class_distribution.png
│   ├── eda_stage_vs_category.png
│   ├── baseline_confusion_matrix.png
│   ├── baseline_model_comparison.png
│   └── colab_indobert_result.png
├── docs/
│   ├── PROPOSAL_MINI_PROJECT.md
│   └── CICD_AND_COLAB_SYNC.md
├── scripts/
│   └── security_check.py
├── src/
│   └── text_cleaning.py
├── tests/
│   └── test_text_cleaning.py
├── data/
│   └── sample_anon.csv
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
Secara *default*, notebook membaca `data/sample_anon.csv`. Untuk eksperimen privat dengan dataset Parquet lokal/Drive, set variabel lingkungan `CRM_DATA_PATH` sebelum menjalankan notebook.

## 11. Catatan Privasi
Seluruh data internal perusahaan, PII, file `.parquet`, dan dokumen arsitektur produksi privat tidak disimpan di repositori publik ini. Data pada `data/sample_anon.csv` sepenuhnya merupakan sampel sintetik untuk keperluan reproduksibilitas dan *smoke-test* CI.
