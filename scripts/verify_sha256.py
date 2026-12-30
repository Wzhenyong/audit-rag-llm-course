"""Verify files in the delivery package against SHA256.json.

Usage:
  python scripts/verify_sha256.py                 # verify all entries listed in SHA256.json
  python scripts/verify_sha256.py --git-only      # only verify files tracked by git (for git clone users)
  python scripts/verify_sha256.py --allow-missing # report missing files without failing the exit code

Notes:
  SHA256.json describes the complete local delivery folder. A fresh `git clone`
  intentionally excludes models/, data/raw/pdf/, data/raw/zips/ and FAISS index
  files, so `git clone` users should pass --git-only (or download the resources
  first and run the full check).
  Text files tolerate LF vs CRLF line-ending conversion performed by Git
  (core.autocrlf) on checkout; binary files are always hashed byte-for-byte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


TEXT_SUFFIXES = {
    ".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".cmd", ".bat",
    ".ps1", ".yml", ".yaml", ".toml", ".cfg", ".ini",
}
TEXT_NAMES = {".gitignore", ".gitattributes"}


def digest_matches(path: Path, expected: str) -> bool:
    """Match exact bytes, or text content normalized to LF (Git autocrlf safe)."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return True
    if path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_NAMES:
        lf = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(lf).hexdigest() == expected:
            return True
        crlf = lf.replace(b"\n", b"\r\n")
        return hashlib.sha256(crlf).hexdigest() == expected
    return False


def verify_entries(root: Path, entries: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    """Return (ok_paths, mismatch_paths, missing_paths) for the given mapping."""
    ok, mismatch, missing = [], [], []
    for rel in sorted(entries):
        p = root / rel
        if not p.is_file():
            missing.append(rel)
        elif not digest_matches(p, entries[rel]):
            mismatch.append(rel)
        else:
            ok.append(rel)
    return ok, mismatch, missing


def _git_tracked_files(root: Path) -> set[str] | None:
    try:
        out = subprocess.check_output(["git", "ls-files", "-z"], cwd=str(root))
        return {p for p in out.decode("utf-8").split("\x00") if p}
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify SHA256.json checksums")
    ap.add_argument("--git-only", action="store_true", help="only check files currently tracked by git")
    ap.add_argument("--allow-missing", action="store_true", help="do not fail exit code on missing files")
    args = ap.parse_args()

    sha_file = ROOT / "SHA256.json"
    if not sha_file.exists():
        print(f"ERROR: not found {sha_file}")
        return 2
    entries: dict[str, str] = json.loads(sha_file.read_text(encoding="utf-8"))

    if args.git_only:
        tracked = _git_tracked_files(ROOT)
        if tracked is None:
            print("ERROR: git ls-files unavailable, cannot use --git-only")
            return 2
        entries = {k: v for k, v in entries.items() if k in tracked}

    ok, mismatch, missing = verify_entries(ROOT, entries)
    print(f"checked={len(entries)}, ok={len(ok)}, mismatch={len(mismatch)}, missing={len(missing)}")
    for p in mismatch[:20]:
        print(f"  [MISMATCH] {p}")
    for p in missing[:20]:
        print(f"  [MISSING]  {p}")

    if mismatch:
        return 1
    if missing and not (args.allow_missing or args.git_only):
        return 1
    print("SHA256 verification PASSED" if not mismatch else "SHA256 verification FAILED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
