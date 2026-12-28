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
1. Bagaimana membersihkan, menormalisasi, dan melakukan *weak-supervision labeling* terhadap catatan *lost leads* lintas empat tahap *funnel* dengan tetap menjaga anonimitas dan kepatuhan privasi (**UU PDP**)?
2. Seberapa besar nilai tambah model *machine learning* (TF-IDF + Logistic Regression, XGBoost, dan TF-IDF + tabular) di atas aturan kata kunci, diukur pada label manusia?
3. Apakah *fine-tuning* IndoBERT (`indobenchmark/indobert-base-p1`) lebih tahan terhadap singkatan, *typo*, dan kata yang tidak tercakup aturan dibandingkan TF-IDF?

## 4. Tujuan Proyek
1. Membangun *pipeline* pra-pemrosesan teks CRM teranonimkan dan taksonomi 7 kategori alasan *lost leads*.
2. Membandingkan aturan kata kunci, *baseline* ML, dan IndoBERT dengan *Accuracy*, *Macro F1*, *Weighted F1*, dan *confusion matrix* pada evaluasi yang bebas teks kembar.
3. Menyusun *gold set* beranotasi dua penilai sebagai dasar tunggal klaim akurasi, serta *pipeline* yang dapat direproduksi.

## 5. Tinjauan Pustaka
- **Klasifikasi alasan dari teks nasabah:** Groll dkk. (2026) memakai alur dua tahap pada surat asuransi berbahasa Jerman; penulisnya menilai klasifikasi alasan pada tahap kedua masih lemah.
- **Weak supervision:** Ratner dkk. (2017) memperkenalkan paradigma *data programming* pada kerangka Snorkel yang mengubah *labeling functions* (heuristik/aturan) menjadi label latih probabilistik melalui *generative denoising*. Zhu dkk. (2023) menunjukkan pada tugas berbahasa Inggris bahwa keunggulan metode *weak supervision* bergantung pada validasi bersih.
- **Kebocoran dan teks kembar:** Kapoor & Narayanan (2023) memetakan *leakage* sebagai sumber hasil yang tidak dapat direproduksi. Wardhana & Lestarini (2026) melaporkan skor SVM pada intent layanan pelanggan Indonesia turun ketika teks mirip dikelompokkan sebelum dibagi.
- **Metode:** evaluasi sistematis pembobotan istilah TF-IDF pada *vector space model* (Salton & Buckley, 1988), sistem *gradient tree boosting* yang skalabel (XGBoost; Chen & Guestrin, 2016), arsitektur *deep bidirectional Transformer* BERT (Devlin dkk., 2019), serta *benchmark* IndoNLU (12 tugas, korpus Indo4B ~4 miliar kata) dan model `indobert-base-p1` (Wilie dkk., 2020).
- **Landasan Teori RPS:** Géron (2019), Goldberg (2017), serta Goodfellow, Bengio, & Courville (2016) sebagai buku acuan utama mata kuliah `SI_11250`.
- **Celah yang dituju:** seberapa besar nilai tambah model di atas aturan kata kunci untuk alasan *lost leads* pembiayaan berbahasa Indonesia. Pencarian literatur belum sistematis, jadi celah ini belum dapat diklaim sebagai yang pertama.

## 6. Dataset dan Sumber Data
- **Skema & Taksonomi:** Data mencakup teks alasan ter-*masking* (`reason_text_masked`), tahap *funnel* (`lost_stage`), serta atribut konteks (`current_form_desc`, `finance_type`, `asset_category`, `channel_type`, `usia_bucket`, `pendapatan_bucket`, `tenor`).
- **Tata Kelola Privasi (UU PDP):** Repositori GitHub publik hanya menyertakan **70 baris sampel sintetik** (`data/sample_anon.csv`, 10 baris per kategori) untuk reproduksibilitas dan *smoke-test* CI. Dataset riset berskala besar disimpan terpisah di lingkungan privat dan tidak pernah diunggah ke GitHub. Proses anonimisasinya (penghapusan PII, *hashing*, *bucketing*, *masking*) berada di luar repositori ini sehingga tidak dapat diverifikasi dari sini.

## 7. Metodologi & Pendekatan Teknis
1. **Normalisasi Teks & *Weak Labeling* (`src/text_cleaning.py`):** *Case folding*, penghapusan *token masking*, ekspansi kamus singkatan, pembersihan tanda baca, dan pemetaan aturan *word-boundary* ke 7 kategori (`DATA_DAN_KONTAK`, `HARGA_DAN_SKEMA`, `BATAL_ATAU_KOMPETITOR`, `KELAYAKAN_KREDIT`, `UNIT_DAN_DEALER`, `FRAUD_DAN_HUKUM`, `OTHER_NO_REASON`).
2. **Baseline ML (`02_baseline_tfidf.ipynb`):** aturan kata kunci dan kelas mayoritas sebagai pembanding; TF-IDF kata (`ngram_range=(1, 2)`) dan karakter (3–5) dengan Logistic Regression; XGBoost; TF-IDF + `OneHotEncoder` 8 fitur tabular.
3. **Deep Learning (`03_indobert.ipynb`):** *fine-tuning* IndoBERT (`max_length=32`, `learning_rate=2e-5`, 3 *epoch*, *weighted cross-entropy*) pada data tanpa teks kembar.
4. **Evaluasi:** *stratified group 5-fold* berulang (teks hampir sama satu fold), uji *typo*, uji kata kunci baru, dan uji kata kunci dihapus.
5. **Gold set (`scripts/gold_set.py`):** 300–500 teks unik, dua penilai, Cohen *kappa*, adjudikasi, interval *bootstrap*.

## 8. Eksperimen Awal
Semua angka berikut berasal dari sampel sintetik publik (n = 70). Label sampel sama dengan keluaran aturan, sehingga angka ini adalah **kesepakatan dengan aturan**, bukan akurasi.

| Model (Macro F1, 5-fold × 20) | Teks bersih | Teks ber-*typo* | Kata kunci dihapus |
|---|---:|---:|---:|
| Aturan kata kunci | 1,000 | 0,589 | - |
| TF-IDF kata + Logistic Regression | 0,735 | 0,539 | 0,327 |
| TF-IDF karakter + Logistic Regression | 0,680 | 0,623 | 0,355 |
| TF-IDF kata + XGBoost | 0,493 | 0,248 | 0,185 |
| TF-IDF + tabular + XGBoost | 0,410 | 0,253 | 0,203 |

Uji coba IndoBERT di Colab sebelumnya melaporkan 1,0000 pada 7.500 data uji. Angka tersebut ditarik karena pembagian dilakukan per baris tanpa deduplikasi dan label berasal dari aturan pada teks yang sama. Pada eksperimen ulang di **Colab Tesla T4** setelah deduplikasi *near-duplicate* (**585** grup teks unik; *split* **409** train / **88** val / **88** test; `3 epoch`, `max_len=32`), kesepakatan terhadap aturan kata kunci adalah:

| Sistem (`n test = 88` teks unik) | Accuracy (vs Aturan) | Macro F1 (vs Aturan) |
|---|---:|---:|
| `indobert` (`indobert-base-p1`, 3 epoch) | `0,6364` | `0,4997` |
| `tfidf_logreg` | `0,8750` | `0,7824` |
| `keyword_rules` | `0,9659` | `0,9718` |

Penurunan skor ini membuktikan bahwa angka `1,0000` sebelumnya disebabkan oleh duplikasi teks di data latih dan uji. Akurasi nyata terhadap label manusia tetap menunggu penyelesaian *gold set*.

## 9. Rencana Implementasi dan Evaluasi
- **M11:** proposal, EDA, *baseline* ML, evaluasi bebas teks kembar, CI.
- **M12:** anotasi percontohan 50 teks, perbaikan pedoman, penetapan ambang *kappa*.
- **M13:** anotasi *gold set* 300–500 teks; aturan dibekukan sebelum anotasi dimulai.
- **M14:** IndoBERT dan *baseline* dinilai pada *gold set* yang sama; analisis kesalahan per kelas.
- **M15:** laporan format IEEE/APA, presentasi, dan demo.

**Kriteria keberhasilan:** model disebut bernilai tambah hanya bila selisih Macro F1 terhadap aturan pada *gold set* bernilai positif dan intervalnya tidak memuat nol. Bila tidak, aturan kata kunci dipakai dan hasil itu dilaporkan apa adanya.

## 10. Kesimpulan Sementara
Kerangka klasifikasi 7 kategori dan *pipeline* evaluasinya sudah berjalan pada sampel publik. Belum ada bukti bahwa model lebih akurat daripada aturan kata kunci, karena label yang tersedia berasal dari atau sejalan dengan aturan itu. *Gold set* beranotasi manusia menjadi penentu tahap berikutnya.

## 11. Referensi
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785–794. https://doi.org/10.1145/2939672.2939785
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171–4186. https://doi.org/10.18653/v1/N19-1423
- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (2nd ed.). O'Reilly Media.
- Goldberg, Y. (2017). *Neural Network Methods for Natural Language Processing*. Morgan & Claypool. https://doi.org/10.1007/978-3-031-02165-7
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
- Groll, A., Punsmann, M., & Zeldin, L. (2026). Text data analysis and classification methods - Insights from customer letters in life insurance. *arXiv:2608.29699v1*. https://arxiv.org/html/2608.29699v1
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
- Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). Snorkel: Rapid training data creation with weak supervision. *Proceedings of the VLDB Endowment, 11*(3), 269–282. https://doi.org/10.14778/3157794.3157797
- Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523. https://doi.org/10.1016/0306-4573%2888%2990021-0
- Wardhana, P. C., & Lestarini, D. (2026). Informal language normalization in Indonesian customer service intent classification: SVM vs. IndoBERT. *Journal of Applied Informatics and Computing, 10*(6), 6310–6323. https://doi.org/10.30871/jaic.v10i6.14240
- Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., Soleman, S., Mahendra, R., Fung, P., Bahar, S., & Purwarianti, A. (2020). IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding. *Proceedings of AACL-IJCNLP 2020*, 843–857. https://doi.org/10.18653/v1/2020.aacl-main.85
- Zhu, D., Shen, X., Mosbach, M., Stephan, A., & Klakow, D. (2023). Weaker than you think: A critical look at weakly supervised learning. *Proceedings of ACL 2023*, 14229–14253. https://doi.org/10.18653/v1/2023.acl-long.796
- AWS Samples. (t.t.). *Churn prediction with text and interpretability* [Computer software]. GitHub. https://github.com/aws-samples/churn-prediction-with-text-and-interpretability
