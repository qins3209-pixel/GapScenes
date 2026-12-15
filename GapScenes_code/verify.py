"""Integrity check for the code archive or for the optional weight directory."""

import argparse, csv, hashlib
from pathlib import Path


def verify(folder):
    folder = folder.resolve()
    if (folder / "SHA256SUMS.txt").exists():
        lines = (folder / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        checks = [line.split("  ", 1) for line in lines if line]
    else:
        with (folder / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            checks = [(r["sha256"], r["file"]) for r in csv.DictReader(f)]
        if len(checks) != 21:
            raise ValueError("Expected 21 weights")
    for digest, name in checks:
        path = (folder / name).resolve()
        path.relative_to(folder)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("File differs from the manifest: " + name)
    print("Verified", len(checks), "files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=Path(__file__).parent)
    verify(p.parse_args().folder)
