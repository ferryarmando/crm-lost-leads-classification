import re

SLANG_MAP = {
    r"\bcncl\b": "cancel",
    r"\bcncel\b": "cancel",
    r"\bcencel\b": "cancel",
    r"\brev\b": "revisi",
    r"\btdk\b": "tidak",
    r"\btidak sesua\b": "tidak sesuai",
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

# Common Indonesian affixes, so "pembatalan" matches "batal" but "cashflow" does not match "cash".
_PREFIX = r"(?:di|me|mem|men|pe|pem|pen|ter|ber)?"
_SUFFIX = r"(?:an|kan|nya|annya|kannya)?"
# Short or ambiguous tokens: no affixes except the possessive "-nya".
_STRICT = {"dp", "dsr", "dir", "tes", "cash", "ltv", "policy"}


def _compile(keyword: str) -> re.Pattern:
    if keyword in _STRICT:
        return re.compile(rf"\b{keyword}(?:nya)?\b")
    return re.compile(rf"\b{_PREFIX}{keyword}{_SUFFIX}\b")


# First matching category wins, so the order below is part of the labelling rule.
_RULES = [
    ("FRAUD_DAN_HUKUM", [
        "fraud", "hukum", "tidak pernah membuat pengajuan", "tidak pernah pengajuan",
        "tidak pernah mengajukan",
    ]),
    ("HARGA_DAN_SKEMA", ["angsuran", "ltv", "pencairan", "struktur kredit", "dp", "uang muka"]),
    ("KELAYAKAN_KREDIT", [
        "biro kredit", "karakter", "rekening", "history payment", "red area", "blacklist",
        "coverage", "policy", "high risk", "nasabah bermasalah", "dsr", "dir",
    ]),
    ("BATAL_ATAU_KOMPETITOR", [
        "leasing lain", "pembiayaan lain", "cash", "tunai", "permintaan dari debitur",
        "coba coba", "pasangan", "batal", "tes",
    ]),
    ("UNIT_DAN_DEALER", [
        "indent", "ganti unit", "ganti warna", "perubahan unit", "atas nama", "dealer", "type unit",
    ]),
    ("DATA_DAN_KONTAK", [
        "dihubungi", "diangkat", "nomor telepon", "nomor tidak aktif", "telepon tidak aktif",
        "dokumen", "revisi", "salah input", "salah penginputan", "kesalahan input", "double input",
        "input ulang", "penginputan ulang", "ganti inputan", "dukcapil", "identitas",
        "data tidak sesuai", "data debitur tidak sesuai", "data belum sesuai", "data salah",
        "perubahan data", "nasabah tidak valid",
    ]),
]
RULE_PATTERNS = [(label, [_compile(k) for k in keywords]) for label, keywords in _RULES]

# Identity mismatch or forgery belongs to fraud (taxonomy); a merely incomplete identity does not.
_IDENTITY_FRAUD = re.compile(r"\bidentitas(?: \w+)? (?:tidak sesuai|palsu|berbeda)\b")
_NEGATED_FRAUD = re.compile(
    r"\b(?:tidak|bukan)(?: ada)?(?: indikasi| terindikasi| unsur)? (?:fraud|hukum)\b"
)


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
    t = _NEGATED_FRAUD.sub(" ", t)
    if _IDENTITY_FRAUD.search(t):
        return "FRAUD_DAN_HUKUM"
    for label, patterns in RULE_PATTERNS:
        if any(p.search(t) for p in patterns):
            return label
    return "OTHER_NO_REASON"
