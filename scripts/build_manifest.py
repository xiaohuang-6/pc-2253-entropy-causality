#!/usr/bin/env python3
"""Build SHA-256 manifest.json for the PC-2253 repository."""
import hashlib
import json
import os
import pathlib
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.\n")
    sys.exit(2)

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {".git", "__pycache__", "work"}
EXCLUDE_FILES = {"manifest.json", "scripts/crosscheck_bin"}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files() -> dict:
    entries = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        parts = set(p.relative_to(ROOT).parts[:-1])
        if parts & EXCLUDE_DIRS:
            continue
        if rel in EXCLUDE_FILES or rel.endswith((".pyc", ".pyo", ".o")):
            continue
        entries[rel] = sha256_file(p)
    return dict(sorted(entries.items()))


def main() -> None:
    files = collect_files()
    manifest = {
        "schema": "pc-manifest/1",
        "problem": "PC-2253",
        "hash_algorithm": "sha256",
        "file_count": len(files),
        "files": files,
    }
    out = ROOT / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out.name} with {len(files)} entries.")


if __name__ == "__main__":
    main()
