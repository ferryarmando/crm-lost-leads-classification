# Dokumentasi CI/CD & Sinkronisasi GitHub ↔ Google Colab

Dokumen ini menjelaskan alur otomasi pengujian (*Continuous Integration*) serta sinkronisasi dua arah antara repositori GitHub publik dan Google Colab.

---

## 1. Arsitektur CI/CD (GitHub Actions)

Workflow CI didefinisikan pada [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) dan berjalan otomatis pada setiap `push` ke branch `main`, `pull_request` ke `main`, maupun pemicu manual (`workflow_dispatch`).

Tahapan verifikasi di job `ci-verify` (`ubuntu-latest`, Python 3.11):
1. **Security & Privacy Gate (`python scripts/security_check.py`):**
   - Memastikan tidak ada file `.parquet`, `*raw*`, atau `*pii*` yang ter-*track* di Git.
   - Memindai seluruh file yang ter-*track* dari potensi kebocoran nama entitas internal, kode/path privat, volume produksi internal, nomor telepon, email, maupun NIK 16 digit.
2. **Unit Tests (`pytest -v`):**
   - Menjalankan [`tests/test_text_cleaning.py`](../tests/test_text_cleaning.py) untuk menguji `normalize_reason_text()` dan `map_weak_label()`, termasuk regresi *word-boundary* (`\bdir\b`, `\btes\b`, `\bdp\b`).
3. **Validasi Sintaks & Kesiapan Colab:**
   - Memeriksa sintaks AST seluruh sel kode Python di `01_eda.ipynb`, `02_baseline_tfidf.ipynb`, dan `03_indobert.ipynb`.
   - Memastikan setiap notebook memiliki *badge* **Open in Colab** dan blok *bootstrap* `IN_COLAB`.
4. **Smoke-Run Eksekusi Notebook:**
   - Menjalankan `01_eda.ipynb` dan `02_baseline_tfidf.ipynb` secara *end-to-end* menggunakan `CRM_DATA_PATH=data/sample_anon.csv` melalui `jupyter nbconvert --execute`.

---

## 2. Alur Sinkronisasi GitHub ↔ Google Colab

Setiap notebook memiliki tombol **Open in Colab**:
- **01_eda.ipynb:** `https://colab.research.google.com/github/ferryarmando/crm-lost-leads-classification/blob/main/01_eda.ipynb`
- **02_baseline_tfidf.ipynb:** `https://colab.research.google.com/github/ferryarmando/crm-lost-leads-classification/blob/main/02_baseline_tfidf.ipynb`
- **03_indobert.ipynb:** `https://colab.research.google.com/github/ferryarmando/crm-lost-leads-classification/blob/main/03_indobert.ipynb`

Saat dibuka di Colab, blok *bootstrap* otomatis melakukan `git clone` ke `/content/crm-lost-leads-classification` agar modul `src/text_cleaning.py` langsung terbaca. Secara *default*, notebook menggunakan `data/sample_anon.csv`; untuk dataset riset privat di Google Drive, cukup set `os.environ["CRM_DATA_PATH"]` pada sesi Colab setelah *mount* Drive.
