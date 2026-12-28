"""Pre-commit and CI security and privacy gate.

Generic patterns live here. Organisation-specific patterns (names, internal codes,
paths, volumes) must never be committed: provide them as JSON {"label": "regex"} in the
environment variable SECURITY_PATTERNS (a CI secret) or in .security_patterns.json
(git-ignored). See .security_patterns.example.json.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

LOCAL_PATTERNS = ".security_patterns.json"

FORBIDDEN_FILE_PATTERNS = [
    re.compile(r"\.parquet$", re.IGNORECASE),
    re.compile(r"(^|/|\\).*raw.*", re.IGNORECASE),
    re.compile(r"(^|/|\\).*pii.*", re.IGNORECASE),
    re.compile(re.escape(LOCAL_PATTERNS) + "$"),
]

SCAN_EXTENSIONS = {".py", ".md", ".ipynb", ".yml", ".yaml", ".csv", ".txt", ".json"}

GENERIC_PATTERNS = {
    "email": re.compile(r"[\w.-]+@[\w.-]+\.\w+"),
    "phone_id": re.compile(r"\b(?:\+62|62|0)8\d{7,12}\b"),
    "nik_16": re.compile(r"\b\d{16}\b"),
}


def load_private_patterns() -> dict:
    text = os.environ.get("SECURITY_PATTERNS", "")
    if not text and Path(LOCAL_PATTERNS).exists():
        text = Path(LOCAL_PATTERNS).read_text(encoding="utf-8")
    if not text.strip():
        return {}
    return {label: re.compile(rx, re.IGNORECASE) for label, rx in json.loads(text).items()}


def get_tracked_files() -> list[str]:
    out = subprocess.check_output(["git", "ls-files"], text=True)
    return [line.strip() for line in out.splitlines() if line.strip()]


def main() -> int:
    private = load_private_patterns()
    if not private:
        print("WARNING: no private patterns loaded; only generic checks run.")
    patterns = {**GENERIC_PATTERNS, **private}
    tracked = get_tracked_files()
    violations: list[str] = []

    for rel in tracked:
        norm_rel = rel.replace("\\", "/")
        for pat in FORBIDDEN_FILE_PATTERNS:
            if pat.search(norm_rel):
                violations.append(f"Forbidden tracked file: {norm_rel}")

        path = Path(rel)
        if not path.exists() or path.suffix.lower() not in SCAN_EXTENSIONS:
            continue

        content = path.read_text(encoding="utf-8", errors="ignore")
        for label, pat in patterns.items():
            count = len(pat.findall(content))
            if count:
                # Report the count only, so the matched value never reaches CI logs.
                violations.append(f"Sensitive pattern '{label}' in {norm_rel} ({count} match)")

    if violations:
        print("SECURITY CHECK FAILED:")
        for v in violations:
            print(f"  - {v}")
        return 1

    print(f"SECURITY_SCAN_CLEAN ({len(tracked)} tracked files checked, {len(private)} private patterns)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
