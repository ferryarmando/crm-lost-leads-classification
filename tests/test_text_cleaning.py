import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.text_cleaning import map_weak_label, normalize_reason_text


def test_normalize_reason_text_basic():
    assert normalize_reason_text("  CNCL - Salah Inputan!  ") == "cancel salah inputan"
    assert normalize_reason_text("CENCEL oleh [INTERNAL_ROLE]") == "cancel oleh"
    assert normalize_reason_text("Nasabah TDK bisa dihubungi via [PHONE]") == "nasabah tidak bisa dihubungi via"
    assert normalize_reason_text("REV struktur kredit [PRODUCT]") == "revisi struktur kredit"


def test_normalize_reason_text_non_string():
    assert normalize_reason_text(None) == ""
    assert normalize_reason_text(12345) == ""


def test_map_weak_label_all_categories():
    assert map_weak_label("ANGSURAN TIDAK SESUAI") == "HARGA_DAN_SKEMA"
    assert map_weak_label("PERUBAHAN DP") == "HARGA_DAN_SKEMA"
    assert map_weak_label("DSR/DIR TINGGI (KAPASITAS RENDAH)") == "KELAYAKAN_KREDIT"
    assert map_weak_label("NASABAH BERMASALAH") == "KELAYAKAN_KREDIT"
    assert map_weak_label("TOLAKAN LEASING LAIN") == "BATAL_ATAU_KOMPETITOR"
    assert map_weak_label("HANYA TES/COBA-COBA") == "BATAL_ATAU_KOMPETITOR"
    assert map_weak_label("GANTI WARNA ATAU GANTI UNIT") == "UNIT_DAN_DEALER"
    assert map_weak_label("PERUBAHAN UNIT") == "UNIT_DAN_DEALER"
    assert map_weak_label("NASABAH TIDAK BISA DIHUBUNGI") == "DATA_DAN_KONTAK"
    assert map_weak_label("INPUT ULANG") == "DATA_DAN_KONTAK"
    assert map_weak_label("TERINDIKASI FRAUD") == "FRAUD_DAN_HUKUM"
    assert map_weak_label("OK") == "OTHER_NO_REASON"
    assert map_weak_label("CANCEL") == "OTHER_NO_REASON"


def test_map_weak_label_word_boundary_regressions():
    # 'dir' inside 'sendiri' or 'hadir' must not trigger KELAYAKAN_KREDIT
    assert map_weak_label("DATANG SENDIRI") == "OTHER_NO_REASON"
    # 'tes' inside 'test' or 'terbatas' must not trigger BATAL_ATAU_KOMPETITOR
    assert map_weak_label("TEST") == "OTHER_NO_REASON"
    assert map_weak_label("KUOTA TERBATAS") == "OTHER_NO_REASON"


def test_map_weak_label_audit_regressions():
    # substring collisions
    assert map_weak_label("cashflow tidak cukup") == "OTHER_NO_REASON"
    # affixed forms must still match
    assert map_weak_label("pembatalan oleh nasabah") == "BATAL_ATAU_KOMPETITOR"
    assert map_weak_label("angsurannya terlalu besar") == "HARGA_DAN_SKEMA"
    # negation and identity, following the taxonomy
    assert map_weak_label("tidak ada indikasi fraud nasabah batal") == "BATAL_ATAU_KOMPETITOR"
    assert map_weak_label("identitas tidak sesuai pengaju") == "FRAUD_DAN_HUKUM"
    assert map_weak_label("identitas belum lengkap") == "DATA_DAN_KONTAK"
    assert map_weak_label("merasa tidak pernah pengajuan") == "FRAUD_DAN_HUKUM"
    # synonyms that used to fall through
    assert map_weak_label("uang muka terlalu tinggi") == "HARGA_DAN_SKEMA"
    assert map_weak_label("nomor tidak aktif") == "DATA_DAN_KONTAK"
