#!/usr/bin/env python3
"""构建静态壳：HTML/CSS/JS/config + data JSON，不含 images/thumbs（走 R2）。"""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "site"
DIST = ROOT / "dist-shell"

if DIST.exists():
    shutil.rmtree(DIST)
DIST.mkdir(parents=True)

for name in ("index.html", "styles.css", "app.js", "config.js", "favicon.svg"):
    p = SRC / name
    if p.exists():
        shutil.copy2(p, DIST / name)

(DIST / "data").mkdir()
for p in (SRC / "data").glob("*.js"):
    shutil.copy2(p, DIST / "data" / p.name)
for p in (SRC / "data").glob("*.json"):
    shutil.copy2(p, DIST / "data" / p.name)

headers = DIST / "_headers"
headers.write_text(
    "/*\n"
    "  X-Content-Type-Options: nosniff\n"
    "  X-Frame-Options: DENY\n"
    "  Referrer-Policy: strict-origin-when-cross-origin\n"
    "\n"
    "/index.html\n"
    "  Cache-Control: public, max-age=0, must-revalidate\n"
    "\n"
    "/app.js\n"
    "  Cache-Control: public, max-age=604800\n"
    "\n"
    "/styles.css\n"
    "  Cache-Control: public, max-age=604800\n"
    "\n"
    "/config.js\n"
    "  Cache-Control: public, max-age=0, must-revalidate\n"
    "\n"
    "/data/*\n"
    "  Cache-Control: public, max-age=86400\n",
    encoding="utf-8",
)

files = [p for p in DIST.rglob("*") if p.is_file()]
size = sum(p.stat().st_size for p in files)
print("shell files:", len(files), "size: %.2f MB" % (size / 1024 / 1024))
