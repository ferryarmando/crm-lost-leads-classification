# Dokumentasi CI/CD & Sinkronisasi GitHub ↔ Google Colab

Dokumen ini menjelaskan alur otomasi pengujian (*Continuous Integration*) serta sinkronisasi dua arah antara repositori GitHub publik dan Google Colab.

---

## 1. Arsitektur CI/CD (GitHub Actions)

Workflow CI didefinisikan pada [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) dan berjalan otomatis pada setiap `push` ke branch `main`, `pull_request` ke `main`, maupun pemicu manual (`workflow_dispatch`).

Tahapan verifikasi di job `ci-verify` (`ubuntu-latest`, Python 3.13):
1. **Security & Privacy Gate (`python scripts/security_check.py`):**
   - Menolak file `.parquet`, `*raw*`, `*pii*`, dan `.security_patterns.json` yang ter-*track* di Git.
   - Pola umum (email, nomor telepon Indonesia, NIK 16 digit) ada di dalam skrip.
   - Pola khusus organisasi **tidak boleh ditulis di repositori publik**. Simpan di *repository secret* `SECURITY_PATTERNS` (JSON `{"nama_aturan": "regex"}`); untuk pemakaian lokal, salin `.security_patterns.example.json` menjadi `.security_patterns.json` (sudah diabaikan Git). Tanpa pola khusus, skrip memberi peringatan dan hanya menjalankan pola umum.
2. **Unit Tests (`pytest -v`):**
   - Aturan teks (`tests/test_text_cleaning.py`), pengelompokan teks mirip, penyamaran kata kunci, serta *sampling* dan *bootstrap* gold set (`tests/test_evaluation.py`).
3. **Validasi Sintaks & Kesiapan Colab:**
   - Memeriksa sintaks AST seluruh sel kode Python di ketiga notebook.
   - Memastikan setiap notebook memiliki *badge* **Open in Colab** dan blok *bootstrap* `IN_COLAB`.
4. **Smoke-Run Eksekusi Notebook:**
   - Menjalankan `01_eda.ipynb`, `02_baseline_tfidf.ipynb` (`CRM_EVAL_REPEATS=2`), dan `03_indobert.ipynb` pada sampel publik.
   - Notebook 03 memakai model BERT mini acak (`scripts/make_tiny_bert.py`). Yang diuji hanya jalannya kode, bukan mutu model.

---

## 2. Alur Sinkronisasi GitHub ↔ Google Colab

Setiap notebook memiliki tombol **Open in Colab**:
- **01_eda.ipynb:** `https://colab.research.google.com/github/ferryarmando/crm-lost-leads-classification/blob/main/01_eda.ipynb`
- **02_baseline_tfidf.ipynb:** `https://colab.research.google.com/github/ferryarmando/crm-lost-leads-classification/blob/main/02_baseline_tfidf.ipynb`
- **03_indobert.ipynb:** `https://colab.research.google.com/github/ferryarmando/crm-lost-leads-classification/blob/main/03_indobert.ipynb`

Saat dibuka di Colab, blok *bootstrap* otomatis melakukan `git clone` ke `/content/crm-lost-leads-classification` agar modul di `src/` langsung terbaca. Secara *default*, notebook menggunakan `data/sample_anon.csv`; untuk dataset riset privat di Google Drive, cukup set `os.environ["CRM_DATA_PATH"]` pada sesi Colab setelah *mount* Drive.

---

## 3. Best Practice Pemilihan Runtime Google Colab (`Python 3`)

| Notebook | Beban Kerja Utama | Runtime Rekomendasi | Alasan Teknis |
|---|---|---|---|
| `01_eda.ipynb` | Baca Parquet, deduplikasi, agregasi & visualisasi | **CPU + High-RAM** | Komputasi Pandas/PyArrow berjalan di CPU; High-RAM mencegah OOM saat memuat dataset besar tanpa memboroskan *compute units* GPU. |
| `02_baseline_tfidf.ipynb` | *Stratified Group 5-Fold CV × 20*, TF-IDF, LogReg & XGBoost (`hist`) | **CPU + High-RAM** | Pipeline `scikit-learn` & `XGBClassifier` berbasis CPU; High-RAM menjaga kestabilan memori matriks *sparse*. |
| `03_indobert.ipynb` | Deduplikasi + *fine-tuning* `indobert-base-p1` (`max_len=32`, `fp16`) | **T4 GPU** *(atau **L4 GPU**)* **+ High-RAM** | VRAM T4 (15 GB) sudah sangat mencukupi untuk teks pendek `max_len=32`; A100/H100 tidak diperlukan dan TPU (`v5e-1`/`v6e-1`) tidak kompatibel langsung dengan PyTorch CUDA `Trainer`. |
