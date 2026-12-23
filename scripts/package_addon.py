"""Create the installable Blender add-on ZIP (run with any Python 3)."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "armorform_blender"
VERSION = "0.1.0"
OUT = ROOT / "release" / f"armorform_blender-{VERSION}.zip"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted(PKG.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        files.append(path)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in files:
            arcname = path.relative_to(ROOT).as_posix()
            zf.write(path, arcname)
    with zipfile.ZipFile(OUT) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"corrupt zip member: {bad}")
        print("PACKAGED", OUT, "bytes", OUT.stat().st_size, "files", len(zf.namelist()))
        for name in zf.namelist():
            print(" ", name)


if __name__ == "__main__":
    main()
