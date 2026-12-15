import re

SLANG_MAP = {
    r"\bcncl\b": "cancel",
    r"\bcencel\b": "cancel",
    r"\brev\b": "revisi",
    r"\btdk\b": "tidak",
    r"\btidak sesua\b": "tidak sesuai",
    r"\bnasabah tdk\b": "nasabah tidak",
    r"\btlp\b": "telepon",
    r"\bunit indent\b": "indent unit",
    r"\bappr\b": "approval",
    r"\brejc\b": "reject",
}

NO_REASON_EXACT = {
    "",
    "ok",
    "p",
    "ya",
    "iya",
    "baik",
    "test",
    "dummy",
    "sla",
    "na",
    "n a",
    "cancel",
    "reject",
    "tidak sesuai",
}


def _has_any(text: str, phrases: list[str], word_patterns: list[str] | None = None) -> bool:
    if any(p in text for p in phrases):
        return True
    if word_patterns:
        return any(re.search(pat, text) for pat in word_patterns)
    return False


def normalize_reason_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = text.lower().strip()
    t = re.sub(r"\[(company|product|internal_role|phone)\]", " ", t)
    for pattern, repl in SLANG_MAP.items():
        t = re.sub(pattern, repl, t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def map_weak_label(text: str) -> str:
    t = normalize_reason_text(text)
    if t in NO_REASON_EXACT:
        return "OTHER_NO_REASON"
    if _has_any(t, ["fraud", "hukum", "tidak pernah membuat pengajuan"]):
        return "FRAUD_DAN_HUKUM"
    if _has_any(t, ["angsuran", "ltv", "pencairan", "struktur kredit"], [r"\bdp\b"]):
        return "HARGA_DAN_SKEMA"
    if _has_any(
        t,
        [
            "biro kredit",
            "karakter",
            "rekening",
            "history payment",
            "red area",
            "blacklist",
            "coverage",
            "policy",
            "high risk",
            "nasabah bermasalah",
        ],
        [r"\bdsr\b", r"\bdir\b"],
    ):
        return "KELAYAKAN_KREDIT"
    if _has_any(
        t,
        [
            "leasing lain",
            "pembiayaan lain",
            "cash",
            "tunai",
            "permintaan dari debitur",
            "coba coba",
            "pasangan",
            "batal",
        ],
        [r"\btes\b"],
    ):
        return "BATAL_ATAU_KOMPETITOR"
    if _has_any(
        t,
        [
            "indent",
            "ganti unit",
            "ganti warna",
            "perubahan unit",
            "atas nama",
            "dealer",
            "type unit",
        ],
    ):
        return "UNIT_DAN_DEALER"
    if _has_any(
        t,
        [
            "dihubungi",
            "diangkat",
            "nomor telepon",
            "dokumen",
            "revisi",
            "salah input",
            "salah penginputan",
            "kesalahan input",
            "double input",
            "input ulang",
            "penginputan ulang",
            "ganti inputan",
            "dukcapil",
            "identitas",
            "data tidak sesuai",
            "data debitur tidak sesuai",
            "data belum sesuai",
            "data salah",
            "perubahan data",
            "nasabah tidak valid",
        ],
    ):
        return "DATA_DAN_KONTAK"
    return "OTHER_NO_REASON"
