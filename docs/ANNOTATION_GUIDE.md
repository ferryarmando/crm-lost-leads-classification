# Pedoman Anotasi Gold Set Alasan Lost Leads

Gold set adalah satu-satunya dasar untuk menyebut angka sebagai **akurasi**. Dua penilai bekerja sendiri-sendiri dan tidak melihat label aturan (`key.csv`) maupun keluaran model.

## Label

| Label | Pakai bila catatan menyatakan | Contoh ilustratif |
|---|---|---|
| `HARGA_DAN_SKEMA` | angsuran, uang muka, LTV, tenor, atau struktur kredit tidak cocok | uang muka terlalu tinggi |
| `KELAYAKAN_KREDIT` | kapasitas bayar, riwayat kredit, atau kebijakan risiko tidak terpenuhi | riwayat pembayaran buruk |
| `BATAL_ATAU_KOMPETITOR` | nasabah membatalkan, membeli tunai, atau pindah ke pembiayaan lain | pilih leasing lain |
| `UNIT_DAN_DEALER` | unit indent, ganti tipe atau warna, kendala di dealer | unit belum tersedia |
| `DATA_DAN_KONTAK` | tidak bisa dihubungi, dokumen kurang, salah input | nomor tidak aktif |
| `FRAUD_DAN_HUKUM` | indikasi fraud, identitas tidak sesuai atau dipalsukan, nasabah merasa tidak pernah mengajukan | identitas tidak sesuai pengaju |
| `OTHER_NO_REASON` | kosong atau tidak menjelaskan alasan | ok |

## Aturan bila ragu

1. Pilih **penyebab**, bukan akibat. "Angsuran terlalu besar, pilih leasing lain" diberi `HARGA_DAN_SKEMA`.
2. Negasi dibaca apa adanya. "Tidak ada indikasi fraud" bukan `FRAUD_DAN_HUKUM`.
3. Bila alasan tidak dapat disimpulkan dari teks, pilih `OTHER_NO_REASON`. Jangan menebak dari kebiasaan.
4. `FRAUD_DAN_HUKUM` hanya bila teks menyatakannya.

## Alur

```bash
python scripts/gold_set.py sample --data <data-privat.parquet> --n 400
# Penilai 1 mengisi outputs/gold/annotator_1.csv, penilai 2 mengisi annotator_2.csv
python scripts/gold_set.py score          # kappa; perbedaan ditulis ke adjudication.csv
# Penilai ketiga mengisi adjudication.csv
python scripts/gold_set.py score          # gold.csv dan skor baseline aturan
```

Tetapkan ambang kappa yang dianggap memadai **sebelum** anotasi dimulai. Bila tidak tercapai, perbaiki pedoman ini lalu ulangi pada sampel uji coba. Folder `outputs/` berisi teks asli dan tidak boleh di-commit.

Jangan memakai `gold.csv` untuk menyusun aturan, memilih *epoch*, atau *tuning*.
