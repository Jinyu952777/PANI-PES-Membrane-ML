#!/usr/bin/env python3
"""Validate hashes of the published reproducibility package."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for row in (ROOT/"SHA256SUMS.txt").read_text().splitlines():
    expected, name = row.split("  ", 1)
    actual = sha256((ROOT/name).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {name}")
print("PASS all listed release-file SHA-256 checks")
