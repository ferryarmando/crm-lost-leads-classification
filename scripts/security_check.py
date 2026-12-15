"""Pre-commit and CI security & privacy gate for crm-lost-leads-classification."""

import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_FILE_PATTERNS = [
    re.compile(r"\.parquet$", re.IGNORECASE),
    re.compile(r"(^|/|\\).*raw.*", re.IGNORECASE),
    re.compile(r"(^|/|\\).*pii.*", re.IGNORECASE),
]

SCAN_EXTENSIONS = {".py", ".md", ".ipynb", ".yml", ".yaml", ".csv", ".txt"}
EXCLUDED_PATHS = {"scripts/security_check.py"}

SENSITIVE_PATTERNS = {
    "internal_muf": re.compile(r"\bmuf\b", re.IGNORECASE),
    "internal_mandiri": re.compile(r"\bmandiri\b", re.IGNORECASE),
    "internal_sigmatech": re.compile(r"\bsigmatech\b", re.IGNORECASE),
    "internal_codes": re.compile(
        r"\b(vertel|ormas|fo01|fo02|kode_objek_pembiayaan|kode_finance_type|kode_jenis_channel)\b",
        re.IGNORECASE,
    ),
    "private_paths": re.compile(r"D:[\\/]crm_lost_leads|MyDrive/crm_lost_leads", re.IGNORECASE),
    "exact_prod_volumes": re.compile(
        r"2[.,]797[.,]831|2073201|2[.,]073[.,]201|623474|623[.,]474|1459859|1[.,]459[.,]859"
    ),
    "email": re.compile(r"[\w.-]+@[\w.-]+\.\w+"),
    "phone_id": re.compile(r"\b(?:\+62|62|0)8\d{7,12}\b"),
    "nik_16": re.compile(r"\b\d{16}\b"),
}


def get_tracked_files() -> list[str]:
    out = subprocess.check_output(["git", "ls-files"], text=True)
    return [line.strip() for line in out.splitlines() if line.strip()]


def main() -> int:
    tracked = get_tracked_files()
    violations: list[str] = []

    for rel in tracked:
        norm_rel = rel.replace("\\", "/")
        for pat in FORBIDDEN_FILE_PATTERNS:
            if pat.search(norm_rel):
                violations.append(f"Forbidden tracked file: {norm_rel}")

        if norm_rel in EXCLUDED_PATHS:
            continue

        path = Path(rel)
        if not path.exists() or path.suffix.lower() not in SCAN_EXTENSIONS:
            continue

        content = path.read_text(encoding="utf-8", errors="ignore")
        for label, pat in SENSITIVE_PATTERNS.items():
            matches = pat.findall(content)
            if matches:
                violations.append(
                    f"Sensitive pattern '{label}' found in {norm_rel} ({len(matches)} hit(s))"
                )

    if violations:
        print("SECURITY CHECK FAILED:")
        for v in violations:
            print(f"  - {v}")
        return 1

    print(f"SECURITY_SCAN_CLEAN ({len(tracked)} tracked files checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
