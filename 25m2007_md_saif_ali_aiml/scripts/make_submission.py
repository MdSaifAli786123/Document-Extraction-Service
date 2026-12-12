#!/usr/bin/env python3
"""Build the submission zip: the repository with its .git folder, nothing else.

  python scripts/make_submission.py 23b0001_rohan_verma_aiml.zip

Excludes secrets (.env), environments and caches, local run data (data/ holds model-response
caches with document text) and the material supplied with the assignment (sample/, contract/,
tools/, ASSIGNMENT.md). Refuses to build if the working tree has uncommitted changes or if a
key-like string appears in any file that would be zipped.
"""
from __future__ import annotations

import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "data", "sample", "contract",
                "tools", ".mypy_cache", ".ruff_cache"}
EXCLUDE_FILES = {".env", "ASSIGNMENT.md", "data_server.log"}
KEY_RE = re.compile(rb"sk-or-v1-[0-9a-f]{20,}")


def main() -> int:
    if len(sys.argv) != 2 or not re.fullmatch(r"[a-z0-9]+_[a-z]+(_[a-z]+)+_aiml\.zip", sys.argv[1]):
        print("usage: make_submission.py <rollno>_<firstname>_<lastname>_aiml.zip  (lowercase)")
        return 2
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        print("refusing: commit everything first:\n" + dirty)
        return 1
    # The zip ships working-tree bytes; they must match what git stores (LF, see .gitattributes),
    # or the unzipped repository shows files as modified on another machine.
    eol = subprocess.run(["git", "ls-files", "--eol"], cwd=ROOT, capture_output=True, text=True).stdout
    crlf = [line.split()[-1] for line in eol.splitlines() if "w/crlf" in line and "i/lf" in line]
    if crlf:
        print("refusing: working tree has CRLF copies of LF files (re-checkout them):\n  " + "\n  ".join(crlf))
        return 1
    out = ROOT.parent / sys.argv[1]
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            if any(part in EXCLUDE_DIRS for part in rel.parts) or rel.name in EXCLUDE_FILES or p.suffix == ".zip":
                continue
            if p.is_file():
                data = p.read_bytes()
                if KEY_RE.search(data):
                    print(f"refusing: API key found in {rel}")
                    out.unlink(missing_ok=True)
                    return 1
                zf.writestr(str(rel).replace("\\", "/"), data)
                n += 1
    print(f"wrote {out} ({n} files, {out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
