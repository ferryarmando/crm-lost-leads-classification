# Proposal Mini Project — M11 Implementation Artificial Intelligence (`SI_11250`)

> **Mata Kuliah:** The Implementation of Artificial Intelligence (`SI_11250`) — MMSI Universitas Gunadarma (2026/2027 Term 01-A)  
> **Pertemuan:** M11 — Literasi Paper, Eksplorasi GitHub, dan Proposal Mini Project

---

## 1. Judul Proyek
**Klasifikasi Multi-Kelas Alasan *Lost Leads* pada *Funnel* Pembiayaan CRM Menggunakan Pendekatan Hibrida *Machine Learning* (TF-IDF + Tabular) dan *Deep Learning* (IndoBERT)**

## 2. Latar Belakang Masalah
Pada sistem *Customer Relationship Management* (CRM) di industri pembiayaan, perjalanan calon nasabah (*leads*) melewati empat tahap *funnel* utama sebelum menjadi kontrak aktif: *marketing* (`CANCEL_MKT`), survei reguler (`CANCEL_SURVEY`), *Know Your Customer* (`CANCEL_KYC`), dan *credit approval* (`REJECT_OR_CANCEL_CA`). Ketika pengajuan berhenti (*lost*), alasan pembatalan atau penolakan dicatat di kolom yang berbeda-beda per tahap *funnel* dalam bentuk teks bebas (*free-text*) berbahasa Indonesia dan campuran istilah Inggris.

Catatan alasan tersebut sangat tidak seragam: bercampur antara kode *workflow*, singkatan tidak baku (`cncl`, `cencel`, `rev`, `tdk`, `tlp`), *typo*, hingga teks non-informatif (`OK`, `SLA`, `TEST`). Pendekatan berbasis *Natural Language Processing* (NLP) yang dipadukan dengan fitur tabular CRM dibutuhkan untuk mengotomatisasi klasifikasi alasan *lost leads* ke dalam 7 kategori bisnis yang terstruktur.

## 3. Rumusan Masalah
1. Bagaimana membersihkan, menormalisasi, dan melakukan *weak-supervision labeling* terhadap catatan teks *lost leads* lintas empat tahap *funnel* dengan tetap menjaga anonimitas dan kepatuhan privasi data (**UU PDP**)?
2. Bagaimana performa model *baseline Machine Learning* (TF-IDF + Logistic Regression dan TF-IDF + XGBoost) serta arsitektur *bi-modal* (TF-IDF + fitur tabular CRM) dalam mengklasifikasikan 7 kategori alasan *lost leads*?
3. Sejauh mana *fine-tuning* model *Deep Learning* berbasis Transformer berbahasa Indonesia (`indobenchmark/indobert-base-p1`) dengan *Weighted Cross-Entropy* mampu menangani variasi bahasa tidak standar, singkatan, dan *typo*?

## 4. Tujuan Proyek
1. Membangun *pipeline* pra-pemrosesan teks CRM teranonimkan dan taksonomi target 7 kategori alasan *lost leads*.
2. Mengimplementasikan dan membandingkan performa tiga model *baseline* ML (TF-IDF + Logistic Regression, TF-IDF + XGBoost, dan Bi-Modal TF-IDF + Tabular XGBoost) menggunakan metrik *Accuracy*, *Macro F1*, *Weighted F1*, dan *confusion matrix*.
3. Menyediakan *pipeline fine-tuning* IndoBERT yang dapat direproduksi di Google Colab (GPU T4) dengan penanganan *class imbalance*, serta terintegrasi dengan CI/CD GitHub Actions.

## 5. Tinjauan Pustaka
- **Paper Utama:** Groll, A., Punsmann, M., & Zeldin, L. (2026). *Text Data Analysis and Classification Methods - Insights from Customer Letters in Life Insurance* ([arXiv:2608.29699v1](https://arxiv.org/html/2608.29699v1)). Acuan klasifikasi dua tahap (*deteksi pembatalan* -> *klasifikasi alasan one-vs-rest* dengan kelas penampung *other/no reason*) serta strategi penanganan *class imbalance*.
- **Repositori Referensi:** [`aws-samples/churn-prediction-with-text-and-interpretability`](https://github.com/aws-samples/churn-prediction-with-text-and-interpretability). Acuan arsitektur *bi-modal* (fitur tabular + teks menggunakan BERT embeddings + XGBoost/PyTorch) beserta modul *interpretability*.
- **Landasan Teori RPS:** Géron (2019), Goldberg (2017), serta Goodfellow, Bengio, & Courville (2016).

## 6. Dataset dan Sumber Data
- **Skema & Taksonomi:** Data mencakup teks alasan ter-*masking* (`reason_text_masked`), tahap *funnel* (`lost_stage`), serta atribut konteks (`current_form_desc`, `finance_type`, `asset_category`, `channel_type`, `usia_bucket`, `pendapatan_bucket`, `tenor`).
- **Tata Kelola Privasi (UU PDP):** Repositori GitHub publik hanya menyertakan **70 baris sampel sintetik** (`data/sample_anon.csv`, 10 baris per kategori) untuk reproduksibilitas dan *smoke-test* CI. Dataset riset berskala besar yang telah dianonimkan (penghapusan PII, *hashing* SHA-256, *bucketing*, dan *masking* token) disimpan terpisah di lingkungan privat dan tidak pernah diunggah ke GitHub.

## 7. Metodologi & Pendekatan Teknis
1. **Normalisasi Teks & *Weak Labeling* (`src/text_cleaning.py`):** *Case folding*, penghapusan *token masking*, ekspansi kamus singkatan, pembersihan tanda baca, dan pemetaan aturan *word-boundary* ke 7 kategori (`DATA_DAN_KONTAK`, `HARGA_DAN_SKEMA`, `BATAL_ATAU_KOMPETITOR`, `KELAYAKAN_KREDIT`, `UNIT_DAN_DEALER`, `FRAUD_DAN_HUKUM`, `OTHER_NO_REASON`).
2. **Baseline ML (`02_baseline_tfidf.ipynb`):** TF-IDF (`ngram_range=(1, 2)`) dengan Logistic Regression (`class_weight='balanced'`), XGBoost, dan Bi-Modal (TF-IDF + `OneHotEncoder` 8 fitur tabular via `ColumnTransformer`).
3. **Deep Learning (`03_indobert.ipynb`):** *Fine-tuning* `indobenchmark/indobert-base-p1` (`max_length=128`, `learning_rate=2e-5`, 3 *epoch*, `fp16`) menggunakan `WeightedTrainer` (`nn.CrossEntropyLoss` berbobot kelas seimbang).

## 8. Eksperimen Awal
- **Baseline Publik (`data/sample_anon.csv`, split 49 train / 21 test):** `TF-IDF + Logistic Regression` mencapai **Accuracy 0.8095** dan **Macro F1 0.8041** (unggul pada sampel kecil dibanding model pohon).
- **Uji Coba IndoBERT di Google Colab (GPU T4, 3 epoch, 12m 09s):** `indobenchmark/indobert-base-p1` dengan `WeightedTrainer` pada eksperimen *stratified split* 70/15/15 (**Test Set n = 7.500**) mencapai **Accuracy 1.0000** dan **Macro F1 1.0000** di seluruh 7 kelas.

## 9. Rencana Implementasi dan Evaluasi
- **M11 (Selesai):** Proposal, audit privasi, prototipe EDA, *baseline* ML + Bi-Modal, *pipeline* CI/CD GitHub Actions, serta uji coba IndoBERT di Colab T4.
- **M12–M13:** Penyusunan *gold test set* beranotasi manual (300–500 sampel) untuk evaluasi bebas bias antara ML *baseline* vs IndoBERT.
- **M14–M15:** Penyusunan laporan ilmiah format IEEE/APA dan presentasi + demo *pipeline* klasifikasi.

## 10. Kesimpulan Sementara
Prototipe klasifikasi teks dan *bi-modal* berhasil memetakan 7 kategori alasan *lost leads* secara terstruktur dengan mekanisme perlindungan privasi yang ketat. Validasi lanjutan pada *gold test set* beranotasi manusia akan menjadi fokus utama tahap berikutnya.

## 11. Referensi
- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (2nd ed.). O'Reilly Media.
- Goldberg, Y. (2017). *Neural Network Methods for Natural Language Processing*. Morgan & Claypool.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
- Groll, A., Punsmann, M., & Zeldin, L. (2026). Text Data Analysis and Classification Methods - Insights from Customer Letters in Life Insurance. *arXiv preprint arXiv:2608.29699v1*. https://arxiv.org/html/2608.29699v1
- AWS Samples. (2024). *Churn Prediction with Text and Interpretability* [Computer software]. GitHub. https://github.com/aws-samples/churn-prediction-with-text-and-interpretability
